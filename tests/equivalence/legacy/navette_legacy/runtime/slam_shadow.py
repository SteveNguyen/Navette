"""SLAM in shadow mode (docs/SLAM.md, version 2; config [slam], off by default): the run builds a map, saves it
per home, and relocalises in it on START when its pose is unsure. Nothing here changes what the robot does,
except the relocalisation turn in place at such a START (RelocLook). The result is logged and shown on the
page; the navigator keeps its own map, rebuilt at every START as before. With [slam] live (off by default), the
navigator's pose and map follow the current chunk's loop closures (runtime.slam_live; published by _publish).

Chunks: the frames between two handlings (navette.runtime.handling: lifted / carried while sitting) form one
chunk with its own SLAM front end and keyframe image database, in the odometry frame. A chunk's place in the
map (T: map <- odom) is known when a relocalisation succeeded in it, or for the first chunk of a home that has
no map yet (its odometry frame becomes the map frame).

The reference to relocalise against: the saved map of the home and every chunk of this run whose place is known
(moved by its T), built when a look ends (robot test 2026-11-22: with only the first chunk, places explored after
a relocalisation could not be found again). At every STOP (request_checkpoint) and on exit (save): CONFIRMED
chunks are merged into the home map (their
submaps and keyframe images moved by T); the others are saved apart (<home>.unmerged-<date>.npz, T in the meta)
for later analysis, never forced in. Confirmed: the first chunk of a new home, or a chunk whose image vote the
floor scan refined (refine_agree). Robot test 2026-11-22: two chunks placed by their image votes alone (0.3-0.6 m,
up to ~18 deg off) were merged; the map then had doubled walls, later scan fits slid on them and a look in the
doubled room found 1 agreeing view. The floor-scan reference (refinement) holds confirmed chunks only; the image
reference keeps every placed chunk (within the run, a vote's error is tolerable for finding a place again).

Refinement (refine_agree): an accepted image vote (~0.3 m, up to ~18 deg off) gives the chunk its T at once; once
the robot has driven REFINE_M after the look, the floor scan of the look alone and of the look + that drive are
fitted in the reference's submaps around the vote, and when the two fits agree the driven one replaces the vote.

Placement updates (_update_placement): each full look of the explorer (state LOOK, every look360_m driven) of a
placed chunk is relocalised too (its keyframes as the views); a placement that agrees with the chunk's joins its
fixes and the chunk's T becomes their mean: one START relocalisation is ~0.3 m / 3 deg off, the mean of a few
looks ~0.1 m / 1 deg (robot 1, 2026-11-28, offline).

Retry while driving (_retry): a chunk without a place (its START's look failed) retries every RETRY_M driven with
its last RETRY_VIEWS place keyframes, placed relative to the newest by odometry (robot test 2026-11-22: a look one
view short of the threshold left the whole drive unplaced). Accepted: as a look (refined, confirmed).

Keyframe images (place_keyframe): one every KF_MOVE_M driven or every view_deg turned (>= KF_GAP_S apart),
turns in place included, while the base drives; ORB features only (~60 ms each on the CM4). Turns included:
robot test 2026-11-22, with the dataset rule (no image while turning faster than 10 deg/s) a map of 100 s had
18 images, all facing the driving direction, and a relocalisation look of 12 views around matched 1; the
explorer's 360 deg looks (every 2.5 m) are the views a relocalisation look needs (blur at 0.4-0.6 rad/s:
< 1 deg over a normal exposure).

Inspection (out_dir: the run folder): <out_dir>/slam/look_<n>/ holds each look's views (jpg) and votes.json
(every vote: the view, the map image's entry and tag = its capture time, the inliers, the pose it votes for;
the result), and <out_dir>/slam/chunk_<k>.npz each chunk's map in its own frame with its T in the meta.

threaded=True (the runtime): the work runs in a worker thread fed by a queue; the perception loop only hands
over. Robot test 2026-11-22: inline, a spin submap's closing (match + graph optimisation, ~0.8 s on the CM4)
stopped the navigator outputs and the stale-perception watchdog halted the run. A backlog over MAX_QUEUE drops
the oldest frames (logged). The handling detector stays in the caller's thread (cheap).
"""
import math
import os
import queue
import threading
from datetime import datetime

import numpy as np

from navette_legacy.runtime.handling import HandlingDetector
from navette_legacy.slam import mapstore
from navette_legacy.slam.frontend import SlamFrontEnd
from navette_legacy.slam.metrics import compose, inverse, wrap

MAX_QUEUE = 300  # frames waiting for the worker (~40 s at 7.5 Hz) before the oldest are dropped
KF_MOVE_M = 0.5  # place keyframes: driven this far
KF_GAP_S = 0.3   # ... at least this long after the last one
# Scan refinement of an accepted image vote (refine_agree; offline, 12 looks of 5 recorded runs: 7 refined, 0
# wrong, median error 0.27 -> 0.12 m, heading 13-18 -> < 1.5 deg; the fits' own scores and sigmas cannot tell a
# wrong fit from a right one). 2026-11-26, the fit searched about the points' centre with 10 cm walls
# (reloc.local) in a +-2.5 m / 15 deg window: 9 refined, 0 wrong, median 0.10 m (its own checks alone: 1 of 12)
REFINE_M = 1.0        # the second fit: the look + the submaps begun within this distance driven after it
REFINE_MAX_M = 3.0    # ... or what is closed when this far driven (a long open submap)
REFINE_AGREE_M = 0.2  # the two fits must agree within this ...
REFINE_AGREE_DEG = 5.0
REFINE_MAX_JUMP_M = 1.0  # ... and the second stay this close to the vote
REFINE_XY_M = 2.5     # the fits' window around the vote
REFINE_TH_DEG = 15.0
CELL_M = 0.05         # a fit's points: one per cell of this size (the submaps' grid resolution)
# Retry while driving (a chunk without a place: its START's look failed): every RETRY_M driven, the last
# RETRY_VIEWS place keyframes (poses relative to the newest by odometry) vote as a look's views. Offline (9
# consistent chunks of 5 recorded runs): 11 of 29 queries right, 0 wrong; 0 false of 24 with the area unmapped
RETRY_M = 2.0
RETRY_VIEWS = 12
# Placement updates (_update_placement): every full look of the explorer (state LOOK) of a placed chunk is
# relocalised too; its placement, when within FIX_GATE_M / FIX_GATE_DEG of the chunk's, joins its fixes and T
# becomes their mean. Robot 1, 2026-11-28 (offline, the run's 5 looks): one START fix was 0.34 m / 2.7 deg off the
# chunk's whole-scan fit (the corridor visibly turned); with 3 looks 0.11 m / 0.8 deg; no look gated; the looks'
# heading errors -1.2 .. +2.7 deg around 0 (no bias to average away)
FIX_GATE_M = 0.5
FIX_GATE_DEG = 10.0
FIX_MIN_VIEWS = 6  # a full look with fewer views (stopped early) is not relocalised
VIEW_S = 3.0  # the page's map picture: redrawn this often while mapping (and after a relocalisation / handling)


def place_keyframe(last, t, x, y, cam, view_deg):
    """A new place keyframe at (t, x, y, camera heading)? last: the previous one (t, x, y, cam) or None."""
    if last is None:
        return True
    if t - last[0] < KF_GAP_S:
        return False
    return math.hypot(x - last[1], y - last[2]) >= KF_MOVE_M or abs(math.degrees(wrap(cam - last[3]))) >= view_deg


def refine_agree(vote, look_fit, driven_fit):
    """Is the scan refinement of an image vote trusted? (ok, reason). look_fit: the floor-scan fit of the look's
    submaps alone, driven_fit: of the look + REFINE_M driven after it (map poses, or None when there was nothing
    to fit). Both fits search a wide window around the vote; each one alone jumps to a wrong place now and then
    (offline: the look alone 1 of 12, with the drive 2 of 12, scoring as high as right fits), but never both to
    the same place: the drive's points are new. (A third fit after more driving would mostly repeat the second:
    it holds the same points; continuous correction is the map-frame SLAM's loop closures, SLAM.md step 2.)"""
    if look_fit is None or driven_fit is None:
        return False, "no fit"
    d = math.hypot(look_fit[0] - driven_fit[0], look_fit[1] - driven_fit[1])
    dth = abs(math.degrees(wrap(look_fit[2] - driven_fit[2])))
    if d > REFINE_AGREE_M or dth > REFINE_AGREE_DEG:
        return False, f"fits disagree by {d:.2f} m {dth:.0f} deg"
    jump = math.hypot(driven_fit[0] - vote[0], driven_fit[1] - vote[1])
    if jump > REFINE_MAX_JUMP_M:
        return False, f"fit {jump:.2f} m from the vote"
    return True, "ok"


class Chunk:
    def __init__(self, vocab):
        from navette_legacy.slam.places import PlaceDB

        self.fe = SlamFrontEnd()
        self.db = PlaceDB(vocab)
        self.last_kf = None    # (t, x, y, camera heading) of the last place keyframe
        # map <- this chunk's loop-corrected frame (fe.poses: corrected pose = correction o odometry), once known.
        # Built from look anchors moved by the correction at their frame (SlamShadow._placement): every user
        # (as_map, places, the prior, goto) applies it to corrected poses. Robot 1, 2026-11-29: built from raw
        # odometry anchors, after loop closures of +6 deg the fixes disagreed and the averaged T lagged.
        self.T = None
        self.confirmed = False  # T exact enough to merge (see the module docstring)
        self.frames = 0
        self.cum = []          # odometry distance driven at each frame (fe's frame indices)
        self.last_odom = None
        self.kf_frames = []    # fe frame index of each place keyframe (db entry)
        self.last_retry = 0.0  # cum at the last retry while driving
        self.refine = None     # an accepted look waiting for its scan refinement (SlamShadow._try_refine)
        self.fixes = []        # placements (T) that agree: the relocalisation's, then the full looks' (T = their mean)
        self.loops = 0         # loop closures accepted so far (the version of its published correction)
        self.n_logged = 0      # its front end's matches written to slam/matches.csv so far

    def as_map(self, T=None):
        """This chunk as a SavedMap in the map frame (T, default its own)."""
        from navette_legacy.slam.places import PlaceDB

        T = np.asarray(self.T if T is None else T, float)
        self.fe.finish()
        m = mapstore.from_frontend(self.fe)
        m.poses = compose(np.broadcast_to(T, m.poses.shape), m.poses) if len(m.poses) else m.poses
        db = PlaceDB(self.db.vocab)
        db.extend(self.places(), tuple(T))
        m.places = db
        return m

    def places(self):
        """The keyframe images at their loop-corrected poses (chunk frame): each one's odometry pose moved by the
        front end's correction at its frame. Found 2026-11-24: saved at their odometry poses, the images of a
        33 min run were up to the run's drift (1.6 m, 33 deg) away from the corrected walls, and their votes."""
        from navette_legacy.slam.places import PlaceDB

        db = PlaceDB(self.db.vocab)
        corr = self.fe.corrections()
        for k in range(len(self.db)):
            pose = compose(corr[self.kf_frames[k]], np.asarray(self.db.poses[k], float))
            db.add(tuple(pose), self.db.kps[k], self.db.descs[k], self.db.tags[k], self.db.hists[k], self.db.xfs[k],
                   self.db.atts[k])
        return db


PRIOR_WALL_FRAC = 0.5  # prior_layers: a wall cell is an obstacle in more than this fraction of the submaps seeing it


def prior_layers(submaps, poses, res=CELL_M, wall_frac=PRIOR_WALL_FRAC):
    """A saved map as a goal's plan prior: (wall cell centres (N, 2), observed cell centres (M, 2)), map frame,
    on a grid of `res`. Per cell, the submaps that observed it and those with an obstacle point in it (each
    submap counts once); a wall: an obstacle in more than wall_frac of them. Robot 1, 2026-11-28: the union of
    the obstacle points of a map merged from runs that drifted made walls 0.3-0.5 m thick and closed every
    doorway (the floor there seen by every pass through it); by evidence (> 0.5), clean walls, doorways open,
    6409 -> 1681 cells."""
    from navette_legacy.slam.reloc import map_layers

    obs, hits = [], []
    for sm, p in zip(submaps, poses):
        h, o = map_layers([sm], [p])  # (obstacle points, observed cell centres)
        obs.append(np.unique(np.floor(np.vstack([o, h]) / res).astype(np.int64), axis=0))  # known: seen or hit
        hits.append(np.unique(np.floor(h / res).astype(np.int64), axis=0))
    empty = np.zeros((0, 2))
    if not obs or not sum(len(o) for o in obs):
        return empty, empty
    cells, n_obs = np.unique(np.vstack(obs), axis=0, return_counts=True)
    hit_cells, n_hit = (np.unique(np.vstack(hits), axis=0, return_counts=True) if sum(len(h) for h in hits)
                        else (np.zeros((0, 2), np.int64), np.zeros(0, np.int64)))
    # the hit cells are among the observed ones (added above): their observed counts by lookup
    idx = {tuple(c): k for k, c in enumerate(cells)}
    frac = n_hit / np.array([n_obs[idx[tuple(c)]] for c in hit_cells]) if len(hit_cells) else np.zeros(0)
    walls = hit_cells[frac > wall_frac]
    return (walls + 0.5) * res, (cells + 0.5) * res


def _lm_moved(lm, T, back=False):
    """An image's landmarks (n, 3) (nan rows: none), or None, moved by the pose T (x, y, heading; z unchanged):
    from T's frame to the map's; back: from the map's to T's."""
    if lm is None:
        return None
    x, y, th = T
    c, s = math.cos(th), math.sin(th)
    p = np.array(lm, np.float32)  # a copy
    if back:
        dx, dy = p[:, 0] - x, p[:, 1] - y
        p[:, 0], p[:, 1] = c * dx + s * dy, -s * dx + c * dy
    else:
        px, py = p[:, 0].copy(), p[:, 1].copy()
        p[:, 0], p[:, 1] = x + c * px - s * py, y + s * px + c * py
    return p


def merge(a, b):
    """Two SavedMaps in the same frame -> one (submaps re-indexed, keyframe images appended). The submaps are
    copied: b's may be a live chunk's own (a save at a STOP), whose front end indexes its graph by them."""
    import copy

    from navette_legacy.slam.places import PlaceDB

    subs = [copy.copy(s) for s in list(a.submaps) + list(b.submaps)]
    for k, s in enumerate(subs):
        s.index = k
    db = PlaceDB(a.places.vocab if a.places is not None else b.places.vocab)
    for m in (a, b):
        if m.places is not None:
            db.extend(m.places)
    poses = np.vstack([np.asarray(a.poses, float).reshape(-1, 3), np.asarray(b.poses, float).reshape(-1, 3)])
    meta = dict(a.meta)
    meta["runs"] = list(a.meta.get("runs", [])) + list(b.meta.get("runs", []))
    return mapstore.SavedMap(subs, poses, db, meta, a.runs_of_submaps() + b.runs_of_submaps())


CONSIST_FREE_MAX = 0.35  # MapCheck: a new submap disagrees when more than this fraction of its wall points ...
CONSIST_TOL_M = 0.15     # ... lie on the saved map's observed floor, farther than this from its walls
CONSIST_RES = 0.05
# MapCheck's walls: a cell is one when more than this fraction of the saved submaps seeing it hit it (prior_layers).
# Not the goto prior's 0.5: robot 1, 2026-11-29, against a map whose corridor walls were smeared over 0.3-0.4 m by
# earlier runs, the 0.5 walls were full of holes and good runs failed (53 of 80 submaps, 0-4% of their points off
# the union's walls); at 0.2: 2 of 80 and 2 of 92, and a drifted run's worst submaps (0.54-0.69) still out.
CONSIST_WALL_FRAC = 0.2


class MapCheck:
    """A new submap against the saved map (robot 1, 2026-11-29: a session's placement drifted 0.6-0.7 m along the
    corridor, its submaps were merged and trimmed the good ones away). free_fraction: the fraction of a submap's
    wall points (map frame) on the saved map's observed floor (prior_layers: observed, not a wall) farther than
    CONSIST_TOL_M from its walls; in a new area (nothing observed) 0. Offline on that session's 61 submaps against
    the map before it: the well placed ones 0.00-0.35 (near an old wall 0.75-1.0), the drifted corridor and the
    goto's end 0.36-0.89. A wheel-spin path entirely outside the map is not seen here (runtime.stuck_check)."""

    def __init__(self, saved):
        import cv2

        walls, seen = prior_layers(saved.submaps, np.asarray(saved.poses, float).reshape(-1, 3), CONSIST_RES,
                                   CONSIST_WALL_FRAC)
        self.empty = not len(seen)
        if self.empty:
            return
        both = np.vstack([walls, seen]) if len(walls) else seen
        # on prior_layers' own cell boundaries: a point and the cell centre it is in land in the same index
        self.lo = np.floor((both.min(0) - 1.0) / CONSIST_RES) * CONSIST_RES
        hi = both.max(0) + 1.0
        self.n = np.ceil((hi - self.lo) / CONSIST_RES).astype(int) + 1
        img = np.full(tuple(self.n), 255, np.uint8)
        if len(walls):
            ij = ((walls - self.lo) / CONSIST_RES).astype(int)
            img[ij[:, 0], ij[:, 1]] = 0
        self.dist = cv2.distanceTransform(img, cv2.DIST_L2, 5) * CONSIST_RES  # m to the nearest saved wall
        self.seen = np.zeros(tuple(self.n), bool)
        sj = ((seen - self.lo) / CONSIST_RES).astype(int)
        self.seen[sj[:, 0], sj[:, 1]] = True

    def free_fraction(self, sm, pose):
        from navette_legacy.slam.reloc import map_layers

        h, _ = map_layers([sm], [pose])
        if self.empty or not len(h):
            return 0.0
        q = ((h - self.lo) / CONSIST_RES).astype(int)
        ok = (q >= 0).all(1) & (q < self.n).all(1)
        on_free = np.zeros(len(h), bool)
        on_free[ok] = self.seen[q[ok, 0], q[ok, 1]] & (self.dist[q[ok, 0], q[ok, 1]] > CONSIST_TOL_M)
        return float(on_free.mean())

    def consistent_part(self, m, kf_frames):
        """m (a chunk as a map at its T: front-end submaps with first / last frames, its images in order) without
        the submaps that disagree and the images taken during them (kf_frames: each image's front-end frame).
        (m, the kept image indices, the number of submaps dropped)."""
        poses = np.asarray(m.poses, float).reshape(-1, 3)
        bad = [self.free_fraction(s, p) > CONSIST_FREE_MAX for s, p in zip(m.submaps, poses)]
        n_img = len(m.places) if m.places is not None else 0
        if not any(bad):
            return m, list(range(n_img)), 0
        spans = [(s.first, s.last if s.last is not None else math.inf) for s, b in zip(m.submaps, bad) if b]
        keep_img = [j for j in range(n_img) if not any(a <= kf_frames[j] <= b for a, b in spans)]
        db = None
        if m.places is not None:
            from navette_legacy.slam.places import PlaceDB

            src, db = m.places, PlaceDB(m.places.vocab)
            for j in keep_img:
                db.add(src.poses[j], src.kps[j], src.descs[j], src.tags[j], src.hists[j], src.xfs[j], src.atts[j],
                       src.lms[j])
        keep = [k for k, b in enumerate(bad) if not b]
        runs = m.runs_of_submaps()
        out = mapstore.SavedMap([m.submaps[k] for k in keep], poses[keep], db, dict(m.meta), [runs[k] for k in keep])
        return out, keep_img, sum(bad)


# Trimming at save. OFF: robot 1, 2026-11-29, it wrecked the home map twice in a day: sessions whose placement
# drifted (half their submaps disagreeing with the map) still had a few submaps that passed MapCheck, and those
# removed most of the map (62 old submaps by 3 new ones, 105 by 8). To come back with strict conditions (a long,
# consistent session: >= 15 submaps, < 10% disagreeing; never more than ~20% of the map per save).
TRIM = False
TRIM_WALL_M = 0.4     # trim(): a wall point of an old submap is confirmed within this of the new walls
TRIM_FRAC = 0.7       # ... and the old submap goes when this fraction of its wall points are
TRIM_DRES = 0.025     # distance grid resolution (m)


def trim(old, new_subs, new_poses, protect=()):
    """The indices of old's submaps to keep when new submaps (map frame poses) are merged in: an old submap goes
    when at least TRIM_FRAC of its wall (obstacle) points lie within TRIM_WALL_M of the new submaps' walls (its
    area seen again, its walls confirmed there: Cartographer's overlapping-submaps trimmer, coverage by the newer).
    Submaps of the runs in `protect` (the previous run) are kept whatever: the last two runs stay, so a single run
    never replaces the whole map alone. Robot 1, 2026-11-28 (docs/MAP_FUSION.md): two recent runs agreed to 5 cm
    while the map's older submaps made 0.3-0.5 m thick walls; trimmed, the obstacle cells per wall cell went 4.57
    -> 2.78 and the scan fits against the map got tighter."""
    import cv2

    from navette_legacy.slam.reloc import map_layers

    walls, _ = map_layers(new_subs, new_poses)
    runs = old.runs_of_submaps()
    if not len(walls):
        return list(range(len(old.submaps)))
    lo = walls.min(0) - (TRIM_WALL_M + TRIM_DRES)
    n = np.ceil((walls.max(0) + TRIM_WALL_M + TRIM_DRES - lo) / TRIM_DRES).astype(int) + 1
    occ = np.full((int(n[0]), int(n[1])), 255, np.uint8)
    ij = ((walls - lo) / TRIM_DRES).astype(int)
    occ[ij[:, 0], ij[:, 1]] = 0
    dist = cv2.distanceTransform(occ, cv2.DIST_L2, 5) * TRIM_DRES  # m to the nearest new wall cell
    keep = []
    for k, (sm, p) in enumerate(zip(old.submaps, np.asarray(old.poses, float).reshape(-1, 3))):
        h, _ = map_layers([sm], [p])
        if runs[k] in protect or not len(h):
            keep.append(k)
            continue
        q = ((h - lo) / TRIM_DRES).astype(int)
        inside = (q >= 0).all(1) & (q < np.array(dist.shape)).all(1)  # outside the grid: far from the new walls
        near = np.zeros(len(h), bool)
        near[inside] = dist[q[inside, 0], q[inside, 1]] <= TRIM_WALL_M
        if near.mean() < TRIM_FRAC:
            keep.append(k)
    return keep


class SlamShadow:
    """cfg: the robot config (its [slam] table and the adapter's calib); home: the map's name; run: this run's
    name (in the map's meta); out_dir: the run folder (inspection files), or None."""

    def __init__(self, cfg, home, run="", log=print, threaded=False, out_dir=None, reloc_process=False):
        from navette_legacy.slam.places import FloorCamera, Vocabulary

        self.cfg, self.home, self.run, self.log = cfg.slam, home, run, log
        self.vocab = Vocabulary.load(self.cfg.vocab)
        calib = cfg.adapter.get("calib")
        self.camera = FloorCamera.from_calib(calib) if calib and os.path.exists(calib) else None
        # [slam] reloc = "geo": XFeat features of every keyframe and view (navette.slam.georeloc); without the model
        # or the calibration, the ORB votes as before
        self.xfeat = None
        if self.cfg.reloc == "geo":
            if self.camera is not None and os.path.exists(self.cfg.xfeat_model):
                from navette_legacy.slam.xfeat import XFeat

                self.xfeat = XFeat(self.cfg.xfeat_model, width=self.cfg.xfeat_width)
            else:
                log(f"slam: reloc 'geo' needs {self.cfg.xfeat_model} and the camera calibration: ORB votes instead")
        self.maps_dir = os.path.expanduser(self.cfg.maps_dir)
        self.path = os.path.join(self.maps_dir, f"{home}.npz")
        self.saved = mapstore.load(self.path, self.vocab) if os.path.exists(self.path) else None
        # relocalisations in a low-priority process of their own (runtime.reloc_worker; the runtime: the loop's
        # timing must not suffer), else in the shadow's thread
        self.reloc = None
        if reloc_process:
            from navette_legacy.runtime.reloc_worker import RelocWorker

            self.reloc = RelocWorker(self.path, self.cfg.vocab, calib if calib and os.path.exists(calib) else None,
                                     log)
        self.out_dir = out_dir
        self.looks = 0
        self.handling = HandlingDetector()
        self.chunks = [Chunk(self.vocab)]
        if self.saved is None:
            self.chunks[0].T = (0.0, 0.0, 0.0)  # no map yet: this chunk's frame is the map frame
            self.chunks[0].confirmed = True
        self.look = None                 # relocalisation look under way: {anchor, views, last_h}
        self.status = f"map {home}: " + (f"{len(self.saved.submaps)} submaps, {len(self.saved.places)} images"
                                         if self.saved is not None else "new")
        self.last = None                 # last places.PlaceResult
        self.relocalising = False        # an end of look requested, not done yet
        self.dropped = 0
        self.saving = False              # a checkpoint save under way (request_checkpoint)
        self.fix_look = None             # an explorer's full look being collected for a placement fix
        self._written_key = ()           # _merged_key() of the last home map written: () = only the saved one
        self.correction = None           # [slam] live: the current chunk's corrections (runtime.slam_live)
        self.view_jpg = None            # the page's picture (_update_view), redrawn every VIEW_S while mapping
        self.view_frame = None          # how its pixels map to the map frame (SlamView.frame: the page's goal)
        self.goal = None                # the page's goal (x, y, heading; map frame), drawn on the picture
        self._walls = None              # the saved map's (obstacle points, observed cells) (prior_points)
        self._lms = {}                  # chunk index -> {its image index: landmarks in the chunk's frame, or None}
        self._check = None              # MapCheck of the saved map (built at the first save that needs it)
        self._dropped = {}              # chunk index -> submaps held out at the last save (logged on a change)
        self._view, self._view_t, self._view_failed = None, -math.inf, False
        self._q = queue.Queue() if threaded else None
        self._worker = None
        if threaded:
            self._worker = threading.Thread(target=self._work, daemon=True)
            self._worker.start()
            if self.saved is not None:  # a goto's prior, ready before its START (1.4 s on the CM4, 124 submaps)
                self._submit(self.prior_points)
        if self.saved is not None:
            # the page's grey map (and so its goal button, view_frame) at launch: idle frames never reach the
            # redraw in _step, so a goto on a saved map otherwise needed a drive first (beta base, 2026-11-30)
            self._submit(self._update_view)
        log(f"slam: {self.status}")

    @property
    def chunk(self):
        return self.chunks[-1]

    # --- inputs
    def add_imu(self, samples):
        for t, _, acc in samples:
            self.handling.add_accel(t, float(math.sqrt(sum(a * a for a in acc))))

    def set_moving(self, on, t):
        """The base is up (standing, driving, sitting down): handling detection pauses."""
        self.handling.set_balancing(on, t)

    def mark_stuck(self, t):
        """The wheels turned on the spot (runtime.stuck_check): the odometry is not trusted from there, as after
        a handling: the current chunk ends (its map so far kept) and the next START relocalises. Robot 1,
        2026-11-29: 15 m of wheel spin drawn as a drive wrecked the saved map."""
        self.handling.events.append((t, t))
        self.handling.handled = True

    def has_reference(self, include_current=False):
        """A saved map, or a chunk of this run with a known place and frames (the current one too if asked)."""
        chunks = self.chunks if include_current else self.chunks[:-1]
        return self.saved is not None or any(c.T is not None and c.frames for c in chunks)

    def needs_reloc(self):
        """START should relocalise first: a reference exists and the current chunk's place in it is unknown.
        Never waits for the worker: a handling it has not processed yet counts (it will end the current chunk)."""
        if self.handling.handled and not self.handling.active:
            return self.has_reference(include_current=True)
        return self.chunk.T is None and self.has_reference()

    def step(self, t, odom, scan, cam_h, cam_heading, gray, driving, up_c=None, cam_offset=(0.0, 0.0),
             full_look=False):
        """One navigation step's data (odom: base pose (x, y, theta) in odom; gray: the frame as a grayscale
        image or None; up_c: the 'up' the scan used, in the camera frame; cam_offset: the camera's horizontal
        offset from the base pose (forward, left m); full_look: the explorer is in a full look (state LOOK): its
        views refine the chunk's placement, _update_placement). The camera's attitude goes with the frame's
        images (PlaceDB.atts: the PnP relocalisation levels each image with it)."""
        self._submit(self._step, t, odom, scan, cam_h, cam_heading, gray, driving, up_c, cam_offset, full_look)

    def begin_look(self, cam_pose):
        """cam_pose: (x, y, camera heading) in odom at the look's start: its anchor (views are relative to its
        heading; the relocalised pose is the anchor's in the map, T = pose o anchor^-1)."""
        self.status = "relocalising: turning"
        self._submit(self._begin_look, cam_pose)

    def request_end_look(self):
        """End the look and relocalise (in the worker if threaded); relocalising is True until it is done."""
        self.relocalising = True
        self._submit(self.end_look)

    def set_goal(self, goal):
        """The page's goal (x, y, heading; map frame) or None: drawn on the picture (redrawn now, even idle)."""
        self.goal = None if goal is None else tuple(float(v) for v in goal)
        self._submit(self._update_view)

    def prior_points(self):
        """The saved map's (wall cell centres (N, 2), observed cell centres (M, 2)), map frame (empty without a
        saved map; prior_layers): the prior of a goal's plan (Navigator.set_goal, OccupancyGrid.set_prior).
        Computed once."""
        if self._walls is None:
            empty = np.zeros((0, 2))
            self._walls = (prior_layers(self.saved.submaps, np.asarray(self.saved.poses, float).reshape(-1, 3))
                           if self.saved is not None else (empty, empty))
        return self._walls

    def close(self, timeout_s=60.0):
        """Let the worker finish its queue, then stop it (and the relocalisation process)."""
        if self._worker is not None:
            self._q.put(None)
            self._worker.join(timeout_s)
            self._worker = None
        if self.reloc is not None:
            self.reloc.close()
            self.reloc = None

    def _submit(self, fn, *args):
        if self._q is None:
            fn(*args)
            return
        if fn is self._step and self._q.qsize() > MAX_QUEUE:
            self.dropped += 1
            if self.dropped == 1 or self.dropped % 100 == 0:
                self.log(f"slam: worker behind, {self.dropped} frames dropped")
            return
        self._q.put((fn, args))

    def _work(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            fn, args = item
            try:
                fn(*args)
            except Exception as e:  # the shadow must never take the run down
                self.log(f"slam: {fn.__name__} failed: {e!r}")
                if fn == self.end_look:
                    self.relocalising = False

    def _step(self, t, odom, scan, cam_h, cam_heading, gray, driving, up_c=None, cam_offset=(0.0, 0.0),
              full_look=False):
        self._after_handling()
        if self.fix_look is not None and not (full_look and driving):  # the full look is over
            look, self.fix_look = self.fix_look, None
            if len(look["views"]) >= FIX_MIN_VIEWS and look["chunk"] is self.chunk:
                self._update_placement(self.chunk, look)
        # only frames of a drive or of the relocalisation turn: idle frames add nothing, and the robot may be
        # handled while idle (robot test 2026-11-22: frames before the first START made a chunk without images,
        # which then was the reference of a relocalisation that could only fail); carried frames never
        if self.handling.active or not (driving or self.look is not None):
            return
        c = self.chunk
        c.fe.add(t, odom, scan, cam_h, cam_heading)
        if len(c.fe.matches) > c.n_logged:
            self._log_matches(c, t)
        if self.cfg.live:
            self._publish(c)
        c.cum.append(c.cum[-1] + math.hypot(odom[0] - c.last_odom[0], odom[1] - c.last_odom[1]) if c.cum else 0.0)
        c.last_odom = odom
        c.frames += 1
        if c.refine is not None and self.look is None:
            self._try_refine(c)
        cam = odom[2] + cam_heading
        att = None if up_c is None else np.r_[np.asarray(up_c, float), cam_h, cam_offset[0], cam_offset[1]]
        if self.look is not None:
            rel = wrap(cam - self.look["anchor"][2])
            if gray is not None and (self.look["last"] is None or
                                     abs(math.degrees(wrap(rel - self.look["last"]))) >= self.cfg.view_deg):
                from navette_legacy.slam.places import orb_features

                self.look["views"].append((*orb_features(gray), rel, self._xfeat(gray), att))
                self.look["grays"].append(gray)
                self.look["last"] = rel
        elif driving and gray is not None and place_keyframe(c.last_kf, t, odom[0], odom[1], cam, self.cfg.view_deg):
            from navette_legacy.slam.places import orb_features

            kp, desc = orb_features(gray)
            xf = self._xfeat(gray)
            c.db.add((odom[0], odom[1], cam), kp, desc, tag=t, xf=xf, att=att)
            c.last_kf = (t, odom[0], odom[1], cam)
            if full_look and c.T is not None and c.refine is None:
                # a full look of a placed chunk: its keyframes are also the views of a placement fix (relative
                # to its first one by odometry), relocalised when the look ends
                if self.fix_look is None:
                    self.fix_look = {"anchor": (odom[0], odom[1], cam), "views": [], "grays": [], "chunk": c,
                                     "start": c.frames - 1, "anchor_frame": c.frames - 1}
                a = np.asarray(self.fix_look["anchor"], float)
                rel = tuple(float(v) for v in compose(inverse(a[None]), np.array([[odom[0], odom[1], cam]]))[0])
                self.fix_look["views"].append((kp, desc, rel, xf, att))
            c.kf_frames.append(c.frames - 1)
            if (c.T is None and len(c.kf_frames) >= RETRY_VIEWS and c.cum[-1] - c.last_retry >= RETRY_M
                    and self.has_reference()):
                c.last_retry = c.cum[-1]
                self._retry(c)
        if t - self._view_t >= VIEW_S:
            self._view_t = t
            self._update_view()

    MATCH_COLS = ["t", "chunk", "query", "kind", "ref", "guess_x", "guess_y", "guess_th_deg", "dx", "dy", "dth_deg",
                  "score", "n", "n_obs", "sigma_xy", "sigma_th_deg", "accepted", "reason"]

    def _log_matches(self, c, t):
        """The front end's new matching attempts of chunk c: one row each in <out_dir>/slam/matches.csv (accepted
        or not, with the correction they asked for: pose - guess), and a log line per accepted loop closure.
        Robot 1, 2026-11-29: a correction moved the corridor's submaps 0.2-0.5 m off the odometry (the drift seen
        on the page) and nothing recorded which match it was."""
        new, c.n_logged = c.fe.matches[c.n_logged:], len(c.fe.matches)
        k = self.chunks.index(c)
        rows = []
        for m in new:
            g = m.guess if m.guess is not None else (math.nan,) * 3
            d = ((m.pose[0] - g[0], m.pose[1] - g[1], math.degrees(wrap(m.pose[2] - g[2])))
                 if m.pose is not None and m.guess is not None else (math.nan,) * 3)
            rows.append([f"{t:.3f}", k, m.query, m.kind, " ".join(str(r) for r in m.ref), f"{g[0]:.3f}", f"{g[1]:.3f}",
                         f"{math.degrees(g[2]):.2f}", f"{d[0]:.3f}", f"{d[1]:.3f}", f"{d[2]:.2f}", f"{m.score:.3f}",
                         m.n, m.n_obs, f"{m.sigma_xy:.3f}", f"{math.degrees(m.sigma_th):.2f}", int(m.accepted),
                         m.reason])
            if m.accepted:
                self.log(f"slam: loop closure: chunk {k} submap {m.query} ({m.kind}) on {list(m.ref)}: moved "
                         f"{d[0]:+.2f} {d[1]:+.2f} m {d[2]:+.1f} deg (score {m.score:.2f}, sigma {m.sigma_xy:.2f} m)")
        if self.out_dir:
            import csv

            path = os.path.join(self.out_dir, "slam", "matches.csv")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            first = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.writer(f)
                if first:
                    w.writerow(self.MATCH_COLS)
                w.writerows(rows)

    def _xfeat(self, gray):
        """The frame's XFeat features ([slam] reloc = "geo"), else None."""
        return self.xfeat.features(gray) if self.xfeat is not None else None

    def _publish(self, c):
        """[slam] live: after a new loop closure of chunk c, its corrections for the navigator (runtime.slam_live;
        a new object: the perception loop reads it without a lock)."""
        from navette_legacy.runtime.slam_live import Correction

        n = sum(m.edge is not None for m in c.fe.matches)
        if n != c.loops:
            c.loops = n
            self.correction = Correction(self.chunks.index(c), n, c.fe.times(), c.fe.corrections())

    # --- the page's picture (runtime.slam_view)
    def _update_view(self):
        """Redraw view_jpg: the saved map, the current chunk placed by its T, the robot. Never fails the step."""
        try:
            from navette_legacy.runtime.preview import jpeg
            from navette_legacy.runtime.slam_view import SlamView
            from navette_legacy.slam.reloc import map_layers

            if self._view is None:
                mp = map_layers(self.saved.submaps, self.saved.poses)[0] if self.saved is not None else []
                self._view = SlamView(mp)
            c = self.chunk
            if c.T is None or c.last_odom is None:
                img = self._view.draw(line1=self.status, line2="grey: saved map (this stretch not placed yet)",
                                      goal=self.goal)
            else:
                T = np.asarray(c.T, float)
                m = mapstore.from_frontend(c.fe)
                pts = map_layers(m.submaps, compose(np.broadcast_to(T, m.poses.shape), m.poses))[0] \
                    if len(m.submaps) else None
                # T is map <- corrected: the robot's odometry pose moved by the latest loop correction first
                robot = compose(T[None], compose(np.asarray(c.fe.map_to_odom(), float)[None],
                                                 np.asarray(c.last_odom, float)[None]))[0]
                how = "scan-confirmed" if c.confirmed else "images only, ~0.3 m"
                img = self._view.draw(pts, robot, self.status, f"grey: saved map  orange: here ({how})",
                                      goal=self.goal)
            self.view_frame = self._view.frame()
            self.view_jpg = jpeg(img) or self.view_jpg
        except Exception as e:  # the picture must never stop the mapping
            if not self._view_failed:
                self.log(f"slam: map view failed: {e!r}")
            self._view_failed = True

    # --- the relocalisation look
    def _begin_look(self, cam_pose):
        self._after_handling()
        self.look = {"anchor": tuple(float(v) for v in cam_pose), "views": [], "grays": [], "last": None,
                     "start": self.chunk.frames, "anchor_frame": self.chunk.frames}  # its first frame (next fed)

    def end_look(self):
        """Relocalise the look's views in the reference; on success the current chunk gets its T."""
        try:
            return self._end_look()
        finally:
            self.relocalising = False

    def _end_look(self):
        look, self.look = self.look, None
        if look is None or not self.has_reference():
            self.status = "relocalisation: no reference"
            return None
        return self._relocalise(look, "relocalised")

    def _retry(self, c):
        """Relocalise while driving: the last RETRY_VIEWS place keyframes as a look whose anchor is the newest
        (views placed relative to it by odometry); on success as a look (refined after REFINE_M driven: the
        look's submaps are those of the views' stretch)."""
        n = len(c.db)
        anchor = np.asarray(c.db.poses[n - 1], float)
        views = [(c.db.kps[k], c.db.descs[k],
                  tuple(float(v) for v in compose(inverse(anchor[None]), np.asarray(c.db.poses[k], float)[None])[0]),
                  c.db.xfs[k], c.db.atts[k])
                 for k in range(n - RETRY_VIEWS, n)]
        look = {"anchor": tuple(float(v) for v in anchor), "views": views, "grays": [],
                "start": c.kf_frames[n - RETRY_VIEWS], "retry": True, "anchor_frame": c.kf_frames[n - 1]}
        r = self._relocalise(look, "relocalised while driving", quiet_fail=True)
        if not r.accepted:
            self.status = f"not relocalised (retrying every {RETRY_M:g} m driven: {r.reason})"

    def _locate(self, look):
        """The look's views relocalised in the reference (a places.PlaceResult: the look's anchor pose in the map).
        With reloc_process: in the low-priority worker process (reloc_worker)."""
        from navette_legacy.runtime.reloc_worker import entries_info, relocalise_reference
        from navette_legacy.slam.places import PlaceResult

        use_geo = self.xfeat is not None
        if self.reloc is not None:
            extras = [(c.places().arrays(), tuple(c.T)) for c in self.chunks[:-1] if c.T is not None]
            try:
                r, note, info = self.reloc.relocalise(look["views"], extras, use_geo)
            except RuntimeError as e:
                r, note, info = PlaceResult(False, str(e)), None, {}
        else:
            ref = self.reference()
            r, note = relocalise_reference(ref, look["views"], self.camera, use_geo)
            info = entries_info(ref, r)
        if note:
            self.log(f"slam: {note}")
        self._inspect(look, info, r)
        return r

    @staticmethod
    def _placement(c, pose, anchor, frame):
        """Chunk c's placement (map <- its corrected frame, see Chunk.T) from a look: `pose` the look anchor's
        pose in the map, `anchor` its odometry pose, at front-end frame `frame` (moved by the loop correction
        there; the last frame's if not fed yet, or frame None)."""
        corr = c.fe.corrections()
        a = np.asarray(anchor, float)[None]
        if len(corr):
            k = len(corr) - 1 if frame is None else min(max(int(frame), 0), len(corr) - 1)
            a = compose(corr[k][None], a)
        return compose(np.asarray(pose, float)[None], inverse(a))[0]

    def _update_placement(self, c, look):
        """A full look of placed chunk c relocalised: its placement (anchor in the map o anchor in odom^-1) joins
        c's fixes when within FIX_GATE_M / FIX_GATE_DEG of c's T (else it is a wrong match, or c's T is: either
        way not averaged); T = the fixes' mean (heading: circular). confirmed stays as it was."""
        if not self.has_reference():
            return
        r = self._locate(look)
        if not r.accepted:
            self.log(f"slam: full look not relocalised ({r.reason}): placement unchanged")
            return
        Tk = self._placement(c, r.pose, look["anchor"], look.get("anchor_frame"))
        T = np.asarray(c.T, float)
        d, dth = math.hypot(Tk[0] - T[0], Tk[1] - T[1]), math.degrees(wrap(Tk[2] - T[2]))
        if d > FIX_GATE_M or abs(dth) > FIX_GATE_DEG:
            self.log(f"slam: full look placed {d:.2f} m {dth:+.1f} deg from the placement: not used")
            return
        fixes = (c.fixes or [T]) + [Tk]
        F = np.asarray(fixes, float)
        new = (float(F[:, 0].mean()), float(F[:, 1].mean()),
               math.atan2(float(np.sin(F[:, 2]).mean()), float(np.cos(F[:, 2]).mean())))
        c.fixes, c.T = fixes, new
        self.status = (f"placement refined by {len(fixes) - 1} full look(s): moved "
                       f"{math.hypot(new[0] - T[0], new[1] - T[1]):.2f} m {math.degrees(wrap(new[2] - T[2])):+.1f} deg")
        self.log(f"slam: {self.status}")
        self._update_view()

    def _relocalise(self, look, what, quiet_fail=False):
        """The look's views voted in the reference; on success the current chunk gets its T (not confirmed: the
        scan refinement may confirm it)."""
        r = self._locate(look)
        self.last = r
        c = self.chunk
        if r.accepted:
            c.T = tuple(float(v) for v in self._placement(c, r.pose, look["anchor"], look.get("anchor_frame")))
            c.fixes = [c.T]
            c.confirmed = False
            c.refine = dict(vote=tuple(float(v) for v in r.pose), anchor=look["anchor"], start=look["start"],
                            end=c.frames, look_n=self.looks, retry=look.get("retry", False),
                            anchor_frame=look.get("anchor_frame"))
            self.handling.clear()
            self.status = (f"{what}: x {r.pose[0]:.2f} y {r.pose[1]:.2f} heading "
                           f"{math.degrees(r.pose[2]):.0f} deg ({r.cluster} of {len(look['views'])} views)")
        else:
            self.status = f"not relocalised: {r.reason} ({len(look['views'])} views)"
        if r.accepted or not quiet_fail:
            self.log(f"slam: {self.status}")
        self._update_view()
        return r

    def reference(self):
        """The place database to relocalise in: the saved map's and every earlier chunk's with a known place."""
        from navette_legacy.slam.places import PlaceDB

        db = PlaceDB(self.vocab)
        if self.saved is not None and self.saved.places is not None:
            db.extend(self.saved.places)
        for c in self.chunks[:-1]:
            if c.T is not None:
                db.extend(c.places(), tuple(c.T))
        return db

    def _inspect(self, look, info, r):
        """The look's views and votes in <out_dir>/slam/look_<n>/ (see the module docstring). info: {entry: (tag,
        pose)} of the voted map images."""
        if not self.out_dir:
            return
        import json

        import cv2

        self.looks += 1
        d = os.path.join(self.out_dir, "slam", f"look_{self.looks}")
        os.makedirs(d, exist_ok=True)
        for k, g in enumerate(look["grays"]):
            cv2.imwrite(os.path.join(d, f"view_{k:02d}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 85])
        votes = [dict(view=int(v[5]), entry=int(v[4]), entry_tag=info[int(v[4])][0], entry_pose=list(info[int(v[4])][1]),
                      inliers=int(v[3]), pose=[float(v[0]), float(v[1]), float(v[2])], in_cluster=int(v[4]) in r.entries)
                 for v in r.all_votes]
        with open(os.path.join(d, "votes.json"), "w") as f:
            json.dump(dict(anchor=list(look["anchor"]), views=[float(v[2]) if np.ndim(v[2]) == 0 else list(v[2]) for v in look["views"]], votes=votes,
                           accepted=r.accepted, reason=r.reason, pose=list(r.pose) if r.pose else None,
                           cluster=r.cluster, second=r.second), f, indent=1)

    # --- scan refinement of an accepted look (refine_agree)
    def _try_refine(self, c):
        """Refine c's place once the look's submaps and REFINE_M driven after it are closed (or REFINE_MAX_M
        driven, with what is closed then)."""
        f = c.refine
        if f["end"] == 0 or f["end"] >= len(c.cum):  # not driven yet after the look
            return
        at_end = c.cum[f["end"] - 1]
        closed = [s for s in c.fe.submaps if s.points is not None and s.first >= f["start"]]
        look = [s for s in closed if s.first < f["end"]]
        after = [s for s in closed if s.first >= f["end"] and c.cum[s.first] - at_end < REFINE_M]
        covered = max((c.cum[s.last] for s in after), default=at_end) - at_end
        if covered < REFINE_M and c.cum[-1] - at_end < REFINE_MAX_M:
            return
        c.refine = None
        if f.get("retry"):
            # a retry's "look" is the stretch its views were taken along (~6 m): the look-only and the +REFINE_M
            # fits would share most of their points and agree even when both are wrong (robot test 2026-11-22
            # evening: rotated 7 deg). Two independent fits instead: its first half, and its second half + the drive
            mid = 0.5 * (c.cum[f["start"]] + at_end)
            first = [s for s in look if c.cum[s.first] < mid]
            self._refine(c, f, first, [s for s in look if s not in first] + after)
        else:
            self._refine(c, f, look, look + after)

    def _refine(self, c, f, look_subs, driven_subs):
        """Fit the look alone and the look + drive (a retry: the two halves of its stretch, the second with the
        drive) in the floor-scan reference around the vote; when the fits agree (refine_agree), the second gives
        c's place. Each fit's points: one per CELL_M cell (overlapping submaps see the same walls: stacked, the
        walls seen most would weigh most)."""
        import time

        from navette_legacy.slam.reloc import RelocParams, local, map_layers

        t0 = time.monotonic()
        vote, anchor = np.asarray(f["vote"], float), np.asarray(f["anchor"], float)
        subs, poses = self._scan_reference()
        rp, ro = map_layers(subs, poses)
        params = RelocParams(local_xy_m=REFINE_XY_M, local_th_deg=REFINE_TH_DEG, max_cond_m=0.15)

        def fit(sms):
            """The submaps' points in the look's anchor frame, fitted around the vote (None: nothing to fit)."""
            if not sms:
                return None
            rel = [compose(inverse(anchor[None]), np.asarray(s.anchor_odom, float)[None])[0] for s in sms]
            pts = np.vstack([compose(np.broadcast_to(r, (len(s.points), 3)),
                                     np.column_stack([s.points, np.zeros(len(s.points))]))[:, :2]
                             for r, s in zip(rel, sms)])
            # one point per cell, kept where it is (rounding to the cell centres would shift the fit by up to a cell)
            pts = pts[np.unique(np.floor(pts / CELL_M).astype(np.int64), axis=0, return_index=True)[1]]
            return local(rp, ro, pts, vote, params, floor_at_guess=True).pose

        a, b = fit(look_subs), fit(driven_subs)
        ok, why = refine_agree(vote, a, b)
        if ok:
            c.T = tuple(float(v) for v in self._placement(c, b, anchor, f.get("anchor_frame")))
            c.fixes = [c.T]  # the refined placement replaces the vote's as the first fix
            c.confirmed = True
            self.status = (f"relocalised, refined: x {b[0]:.2f} y {b[1]:.2f} heading {math.degrees(b[2]):.0f} deg "
                           f"({math.hypot(b[0] - vote[0], b[1] - vote[1]):.2f} m, "
                           f"{abs(math.degrees(wrap(b[2] - vote[2]))):.0f} deg from the images)")
        else:
            self.status = f"relocalised (images; scan refinement not used: {why})"
        self.log(f"slam: {self.status}, {time.monotonic() - t0:.1f} s")
        self._update_view()
        if self.out_dir and f["look_n"]:
            import json

            d = os.path.join(self.out_dir, "slam", f"look_{f['look_n']}")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "refine.json"), "w") as fh:
                json.dump(dict(vote=list(vote), look_fit=list(a) if a else None, driven_fit=list(b) if b else None,
                               used=ok, reason=why, look_submaps=len(look_subs), driven_submaps=len(driven_subs)),
                          fh, indent=1)

    def _scan_reference(self):
        """(submaps, map poses) to fit in: the saved map's and every earlier confirmed chunk's."""
        subs, poses = [], []
        if self.saved is not None:
            subs += list(self.saved.submaps)
            poses += [tuple(p) for p in np.asarray(self.saved.poses, float).reshape(-1, 3)]
        for c in self.chunks[:-1]:
            if c.T is not None and c.confirmed and c.frames:
                c.fe.finish()
                m = mapstore.from_frontend(c.fe)
                subs += list(m.submaps)
                poses += [tuple(p) for p in compose(np.broadcast_to(np.asarray(c.T, float), m.poses.shape), m.poses)]
        return subs, poses

    # --- saving: at every STOP (checkpoint) and at the end of the run (save)
    def _merged_key(self):
        """What the home map written would hold: the confirmed chunks (each one's frames and place). The same key
        as at the last write: nothing new to save."""
        return tuple((id(c), c.frames, tuple(c.T)) for c in self.chunks if c.T is not None and c.confirmed and c.frames)

    def request_checkpoint(self):
        """The robot stopped (IDLE): save the home map now if it would change, in the worker (after the frames
        queued before it). Robot 1, 2026-11-28: the robot lost power as the run's exit began, and the whole run's
        map, saved only at exit, was lost. saving is True until it is written. A START does not wait (robot 1,
        2026-11-28: 30-45 s each time was too long): the frames driven meanwhile queue behind the save (MAX_QUEUE)
        and the worker catches up; a run's later saves only build the images since the last one."""
        if self._merged_key() == self._written_key or self.saving:
            return
        self.saving = True
        self.status = "saving the map"
        self._submit(self._checkpoint)

    def _checkpoint(self):
        try:
            self._write(final=False)
        finally:
            self.saving = False

    def save(self):
        """End of the run: merge the chunks with a known place into the home map and save it (unless a checkpoint
        already wrote the same); the others apart. Returns the paths written. Stops the worker first (after its
        queue)."""
        self.close()
        return self._write(final=True)

    def _write(self, final):
        """The home map = the saved one + every confirmed chunk (moved by its T), written when it differs from
        the last write. self.saved is never replaced: each write merges from it again (no chunk twice).
        final: also each chunk in its own frame (run folder) and the unconfirmed ones apart (maps folder)."""
        os.makedirs(self.maps_dir, exist_ok=True)
        written, home = [], self.saved
        spans = []  # (chunk index, its first image's index in home.places, the chunk's indices of its images) merged
        meta = {"runs": [self.run]}
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        key = self._merged_key()
        merged = []  # (chunk index, its map) to merge, confirmed
        for k, c in enumerate(self.chunks):
            if c.frames == 0:
                continue
            confirmed = c.T is not None and c.confirmed
            if not final and not confirmed:
                continue
            m = c.as_map(c.T if c.T is not None else (0.0, 0.0, 0.0))
            m.meta, m.sub_runs = dict(meta), [self.run] * len(m.submaps)
            if final and self.out_dir:  # inspection: the chunk in its own frame, its T in the meta
                own = c.as_map((0.0, 0.0, 0.0))
                own.meta = dict(meta, chunk=k, T=list(c.T) if c.T is not None else None)
                os.makedirs(os.path.join(self.out_dir, "slam"), exist_ok=True)
                mapstore.save(os.path.join(self.out_dir, "slam", f"chunk_{k}.npz"), own)
            if not confirmed:
                p = os.path.join(self.maps_dir, f"{self.home}.unmerged-{stamp}-{k}.npz")
                m.meta["T"] = list(c.T) if c.T is not None else None  # placed by an image vote alone, or not
                mapstore.save(p, m)
                written.append(p)
                continue
            kept_img = list(range(len(m.places) if m.places is not None else 0))
            if self.saved is not None:  # its submaps that disagree with the saved map: not merged, nor trimming
                if self._check is None:
                    self._check = MapCheck(self.saved)
                n_all = len(m.submaps)
                m, kept_img, n_bad = self._check.consistent_part(m, c.kf_frames)
                if n_bad and self._dropped.get(k) != n_bad:
                    self._dropped[k] = n_bad
                    self.log(f"slam: {n_bad} of the {n_all} submaps of chunk {k} disagree with the saved map "
                             f"(drift?): not merged, with their images")
            merged.append((k, m, kept_img))
        # the saved map's submaps this run's cover go (trim; its images stay), when TRIM is on
        if TRIM and home is not None and merged:
            home = self._trimmed(home, [(k, m) for k, m, _ in merged])
        for k, m, kept_img in merged:
            n0 = len(home.places) if home is not None and home.places is not None else 0
            home = m if home is None else merge(home, m)  # (merge appends m's images after home's)
            spans.append((k, n0, kept_img))
        if home is not None and home is not self.saved and key != self._written_key:
            home.meta.setdefault("home", self.home)
            if self.xfeat is not None and self.camera is not None and home.places is not None:
                # the 3D points of this run's map images for the PnP relocalisation (partners among all the
                # images); the saved map's images keep theirs, and a chunk's images built at an earlier save of
                # this run keep theirs too (kept in the image's own frame, moved to its current pose: the chunk's
                # T refined and its loop corrections since).
                # Robot 1, 2026-11-28: all of them again at every save, 445 images, 57 s alone on the CM4 and
                # 171 s during a run (the loop's thread and the GIL); then each STOP of a run rebuilt the run's
                # images from its start (71, 83, 95, ... images, 28-44 s each)
                import time

                from navette_legacy.slam.georeloc import build_landmarks

                t0 = time.monotonic()
                db, todo = home.places, []
                for k, n0, idx in spans:  # idx: the chunk's image index of each merged image (some held out)
                    built = self._lms.setdefault(k, {})
                    for pos, j in enumerate(idx):
                        if j in built:
                            db.lms[n0 + pos] = _lm_moved(built[j], db.poses[n0 + pos])
                        else:
                            todo.append(n0 + pos)
                n_lm = build_landmarks(db, self.camera, only=todo)
                for k, n0, idx in spans:  # the ones just built, kept for the next save
                    built = self._lms[k]
                    for pos, j in enumerate(idx):
                        if j not in built:
                            built[j] = _lm_moved(db.lms[n0 + pos], db.poses[n0 + pos], back=True)
                self.log(f"slam: {n_lm} landmarks in the {len(todo)} new images of {len(home.places)}, "
                         f"{time.monotonic() - t0:.0f} s")
            mapstore.save(self.path, home)
            written.append(self.path)
            self._written_key = key
        self.log(f"slam: saved {', '.join(written) if written else 'nothing new'}")
        if not final:
            self.status = f"map saved ({len(home.places) if home is not None and home.places is not None else 0} " \
                "images)" if written else self.status
        return written

    # --- helpers
    def _trimmed(self, saved, merged):
        """The saved map without the submaps this run's (merged: (chunk index, map) at their T) cover (trim); the
        previous run's kept. The first time a home loses submaps, its file as it was is copied to
        <home>.before-trim.npz (once: to compare, or go back)."""
        import shutil

        subs = [s for _, m in merged for s in m.submaps]
        poses = [p for _, m in merged for p in np.asarray(m.poses, float).reshape(-1, 3)]
        before = [r for r in saved.meta.get("runs", []) if r != self.run]
        keep = trim(saved, subs, poses, protect={before[-1]} if before else set())
        if len(keep) == len(saved.submaps):
            return saved
        backup = os.path.join(self.maps_dir, f"{self.home}.before-trim.npz")
        if os.path.exists(self.path) and not os.path.exists(backup):
            shutil.copy2(self.path, backup)
        runs = saved.runs_of_submaps()
        self.log(f"slam: map trimmed: {len(saved.submaps) - len(keep)} of its {len(saved.submaps)} submaps covered "
                 f"by this run's {len(subs)}")
        return mapstore.SavedMap([saved.submaps[k] for k in keep],
                                 np.asarray(saved.poses, float).reshape(-1, 3)[keep], saved.places,
                                 dict(saved.meta), [runs[k] for k in keep])

    def _after_handling(self):
        """A handling seen (and not cleared): the current chunk ends; the next one's place is unknown."""
        if not self.handling.handled or self.handling.active:
            return
        self.handling.clear()
        if self.chunk.frames == 0:  # nothing mapped since the last place was known: only its place is lost
            if self.has_reference():
                self.chunk.T = None
            return
        self.chunks.append(Chunk(self.vocab))
        self.status = "handled: pose unsure, relocalising at the next START"
        self.log(f"slam: {self.status}")
        self._update_view()


class RelocLook:
    """A navigator wrapper for a START that relocalises first: once the controller drives (is_driving()), turn
    in place look_deg at look_w (the collision monitor always allows a turn in place), feeding the navigator's
    map (observe) and the shadow's views; then shadow.request_end_look() (relocalised in the shadow's worker,
    ~2-4 s on the CM4: never in the perception loop, whose outputs the stale-perception watchdog needs) while the
    robot holds still (shadow.relocalising); then the navigator takes over, or with then_stop (the page's
    relocalise mode) the output says finished: the controller stops the robot."""

    def __init__(self, nav, shadow, cfg, is_driving, log=print, then_stop=False):
        self.nav, self.shadow, self.cfg, self.is_driving, self.log = nav, shadow, cfg.slam, is_driving, log
        self.turned, self.last_h, self.done, self.then_stop = 0.0, None, False, then_stop

    def __getattr__(self, name):  # grid, observe, set_request, ... of the navigator
        return getattr(self.nav, name)

    def step(self, t, dt, pose, scan, cam_h, a, v, w, v_prev):
        from navette_legacy.runtime.loop import NavOut

        if self.done and self.shadow.relocalising:  # relocalising: hold still
            self.nav.observe(t, pose, scan, cam_h)
            return NavOut(0.0, 0.0, 0.0, 0.0, "RELOC", False)
        if self.done and self.then_stop:  # relocalised (or not): the relocalise mode is over
            self.nav.observe(t, pose, scan, cam_h)
            return NavOut(0.0, 0.0, 0.0, 0.0, "RELOC", True)
        if self.done:
            return self.nav.step(t, dt, pose, scan, cam_h, a, v, w, v_prev)
        if not self.is_driving():
            return NavOut(0.0, 0.0, 0.0, 0.0, "RELOC", False)
        if self.last_h is None:  # the look starts now (after the stand-up's sway): its anchor = this camera pose
            self.last_h = pose[2]
            self.shadow.begin_look(pose)
        self.turned += abs(wrap(pose[2] - self.last_h))
        self.last_h = pose[2]
        self.nav.observe(t, pose, scan, cam_h)
        if self.turned >= math.radians(self.cfg.look_deg):
            self.done = True
            self.shadow.request_end_look()
            return NavOut(0.0, 0.0, 0.0, 0.0, "RELOC", False)
        return NavOut(0.0, self.cfg.look_w, 0.0, self.cfg.look_w, "RELOC", False)
