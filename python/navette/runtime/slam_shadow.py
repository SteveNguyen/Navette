"""SLAM in shadow mode (docs/SLAM.md, version 2; config [slam], off by default): the run builds a map, saves it
per home, and relocalises in it on START when its pose is unsure. Nothing here changes what the robot does,
except the relocalisation turn in place at such a START (RelocLook). The result is logged and shown on the
page; the navigator keeps its own map, rebuilt at every START as before.

Chunks: the frames between two handlings (navette.runtime.handling: lifted / carried while sitting) form one
chunk with its own SLAM front end and keyframe image database, in the odometry frame. A chunk's place in the
map (T: map <- odom) is known when a relocalisation succeeded in it, or for the first chunk of a home that has
no map yet (its odometry frame becomes the map frame).

The reference to relocalise against: the saved map of the home, else (no map yet, after a handling) the run's
first chunk. On exit (save): chunks with a T are merged into the home map (their submaps and keyframe images
moved by T); the others are saved apart (<home>.unmerged-<date>.npz) for later analysis, never forced in.

Keyframe images (place_keyframe): one every KF_MOVE_M driven or every view_deg turned (>= KF_GAP_S apart),
turns in place included, while the base drives; ORB features only (~60 ms each on the CM4). Turns included:
robot test 2026-11-22, with the dataset rule (no image while turning faster than 10 deg/s) a map of 100 s had
18 images, all facing the driving direction, and a relocalisation look of 12 views around matched 1; the
explorer's 360 deg looks (every 2.5 m) are the views a relocalisation look needs (blur at 0.4-0.6 rad/s:
< 1 deg over a normal exposure).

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

from navette.runtime.handling import HandlingDetector
from navette.slam import mapstore
from navette.slam.frontend import SlamFrontEnd
from navette.slam.metrics import compose, inverse, wrap

MAX_QUEUE = 300  # frames waiting for the worker (~40 s at 7.5 Hz) before the oldest are dropped
KF_MOVE_M = 0.5  # place keyframes: driven this far
KF_GAP_S = 0.3   # ... at least this long after the last one


def place_keyframe(last, t, x, y, cam, view_deg):
    """A new place keyframe at (t, x, y, camera heading)? last: the previous one (t, x, y, cam) or None."""
    if last is None:
        return True
    if t - last[0] < KF_GAP_S:
        return False
    return math.hypot(x - last[1], y - last[2]) >= KF_MOVE_M or abs(math.degrees(wrap(cam - last[3]))) >= view_deg


class Chunk:
    def __init__(self, vocab):
        from navette.slam.places import PlaceDB

        self.fe = SlamFrontEnd()
        self.db = PlaceDB(vocab)
        self.last_kf = None    # (t, x, y, camera heading) of the last place keyframe
        self.T = None          # map <- odom of this chunk, once known
        self.frames = 0

    def as_map(self, T=None):
        """This chunk as a SavedMap in the map frame (T, default its own)."""
        from navette.slam.places import PlaceDB

        T = np.asarray(self.T if T is None else T, float)
        self.fe.finish()
        m = mapstore.from_frontend(self.fe)
        m.poses = compose(np.broadcast_to(T, m.poses.shape), m.poses) if len(m.poses) else m.poses
        db = PlaceDB(self.db.vocab)
        for (x, y, h), kp, d in zip(self.db.poses, self.db.kps, self.db.descs):
            px, py, ph = compose(T[None], np.array([[x, y, h]]))[0]
            db.add((px, py, ph), kp, d)
        m.places = db
        return m


def merge(a, b):
    """Two SavedMaps in the same frame -> one (submaps re-indexed, keyframe images appended)."""
    from navette.slam.places import PlaceDB

    subs = list(a.submaps) + list(b.submaps)
    for k, s in enumerate(subs):
        s.index = k
    db = PlaceDB(a.places.vocab if a.places is not None else b.places.vocab)
    for m in (a, b):
        if m.places is not None:
            for p, kp, d in zip(m.places.poses, m.places.kps, m.places.descs):
                db.add(p, kp, d)
    poses = np.vstack([np.asarray(a.poses, float).reshape(-1, 3), np.asarray(b.poses, float).reshape(-1, 3)])
    meta = dict(a.meta)
    meta["runs"] = list(a.meta.get("runs", [])) + list(b.meta.get("runs", []))
    return mapstore.SavedMap(subs, poses, db, meta)


class SlamShadow:
    """cfg: the robot config (its [slam] table and the adapter's calib); home: the map's name; run: this run's
    name (in the map's meta)."""

    def __init__(self, cfg, home, run="", log=print, threaded=False):
        from navette.slam.places import FloorCamera, Vocabulary

        self.cfg, self.home, self.run, self.log = cfg.slam, home, run, log
        self.vocab = Vocabulary.load(self.cfg.vocab)
        calib = cfg.adapter.get("calib")
        self.camera = FloorCamera.from_calib(calib) if calib and os.path.exists(calib) else None
        self.maps_dir = os.path.expanduser(self.cfg.maps_dir)
        self.path = os.path.join(self.maps_dir, f"{home}.npz")
        self.saved = mapstore.load(self.path, self.vocab) if os.path.exists(self.path) else None
        self.ref = self.saved            # what relocalisation matches against
        self.handling = HandlingDetector()
        self.chunks = [Chunk(self.vocab)]
        if self.saved is None:
            self.chunks[0].T = (0.0, 0.0, 0.0)  # no map yet: this chunk's frame is the map frame
        self.look = None                 # relocalisation look under way: {anchor, views, last_h}
        self.status = f"map {home}: " + (f"{len(self.saved.submaps)} submaps, {len(self.saved.places)} images"
                                         if self.saved is not None else "new")
        self.last = None                 # last places.PlaceResult
        self.relocalising = False        # an end of look requested, not done yet
        self.dropped = 0
        self._q = queue.Queue() if threaded else None
        self._worker = None
        if threaded:
            self._worker = threading.Thread(target=self._work, daemon=True)
            self._worker.start()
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

    def needs_reloc(self):
        """START should relocalise first: a reference exists and the current chunk's place in it is unknown.
        Never waits for the worker: a handling it has not processed yet counts."""
        if self.handling.handled and not self.handling.active:
            return self.ref is not None or self.chunk.frames > 0
        return self.ref is not None and self.chunk.T is None

    def step(self, t, odom, scan, cam_h, cam_heading, gray, driving):
        """One navigation step's data (odom: base pose (x, y, theta) in odom; gray: the frame as a grayscale
        image or None)."""
        self._submit(self._step, t, odom, scan, cam_h, cam_heading, gray, driving)

    def begin_look(self, cam_pose):
        """cam_pose: (x, y, camera heading) in odom at the look's start: its anchor (views are relative to its
        heading; the relocalised pose is the anchor's in the map, T = pose o anchor^-1)."""
        self.status = "relocalising: turning"
        self._submit(self._begin_look, cam_pose)

    def request_end_look(self):
        """End the look and relocalise (in the worker if threaded); relocalising is True until it is done."""
        self.relocalising = True
        self._submit(self.end_look)

    def close(self, timeout_s=60.0):
        """Let the worker finish its queue, then stop it."""
        if self._worker is not None:
            self._q.put(None)
            self._worker.join(timeout_s)
            self._worker = None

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

    def _step(self, t, odom, scan, cam_h, cam_heading, gray, driving):
        self._after_handling()
        # only frames of a drive or of the relocalisation turn: idle frames add nothing, and the robot may be
        # handled while idle (robot test 2026-11-22: frames before the first START made a chunk without images,
        # which then was the reference of a relocalisation that could only fail); carried frames never
        if self.handling.active or not (driving or self.look is not None):
            return
        c = self.chunk
        c.fe.add(t, odom, scan, cam_h, cam_heading)
        c.frames += 1
        cam = odom[2] + cam_heading
        if self.look is not None:
            rel = wrap(cam - self.look["anchor"][2])
            if gray is not None and (self.look["last"] is None or
                                     abs(math.degrees(wrap(rel - self.look["last"]))) >= self.cfg.view_deg):
                from navette.slam.places import orb_features

                self.look["views"].append((*orb_features(gray), rel))
                self.look["last"] = rel
        elif driving and gray is not None and place_keyframe(c.last_kf, t, odom[0], odom[1], cam, self.cfg.view_deg):
            from navette.slam.places import orb_features

            c.db.add((odom[0], odom[1], cam), *orb_features(gray))
            c.last_kf = (t, odom[0], odom[1], cam)

    # --- the relocalisation look
    def _begin_look(self, cam_pose):
        self._after_handling()
        self.look = {"anchor": tuple(float(v) for v in cam_pose), "views": [], "last": None}

    def end_look(self):
        """Relocalise the look's views in the reference; on success the current chunk gets its T."""
        try:
            return self._end_look()
        finally:
            self.relocalising = False

    def _end_look(self):
        from navette.slam.places import PlaceParams, relocalise_views

        look, self.look = self.look, None
        if look is None or self.ref is None or self.ref.places is None:
            self.status = "relocalisation: no reference images"
            return None
        r = relocalise_views(self.ref.places, look["views"], PlaceParams(), camera=self.camera)
        self.last = r
        if r.accepted:
            self.chunk.T = tuple(float(v) for v in compose(np.array([r.pose]), inverse(np.array([look["anchor"]])))[0])
            self.handling.clear()
            self.status = (f"relocalised: x {r.pose[0]:.2f} y {r.pose[1]:.2f} heading "
                           f"{math.degrees(r.pose[2]):.0f} deg ({r.cluster} of {len(look['views'])} views)")
        else:
            self.status = f"not relocalised: {r.reason} ({len(look['views'])} views)"
        self.log(f"slam: {self.status}")
        return r

    # --- end of the run
    def save(self):
        """Merge the chunks with a known place into the home map, save it; the others apart. Returns the paths
        written. Stops the worker first (after its queue)."""
        self.close()
        os.makedirs(self.maps_dir, exist_ok=True)
        written, home = [], self.saved
        meta = {"runs": [self.run]}
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        for k, c in enumerate(self.chunks):
            if c.frames == 0:
                continue
            m = c.as_map(c.T if c.T is not None else (0.0, 0.0, 0.0))
            m.meta = dict(meta)
            if c.T is None:
                p = os.path.join(self.maps_dir, f"{self.home}.unmerged-{stamp}-{k}.npz")
                mapstore.save(p, m)
                written.append(p)
                continue
            home = m if home is None else merge(home, m)
        if home is not None and home is not self.saved:
            home.meta.setdefault("home", self.home)
            mapstore.save(self.path, home)
            written.append(self.path)
        self.log(f"slam: saved {', '.join(written) if written else 'nothing'}")
        return written

    # --- helpers
    def _after_handling(self):
        """A handling seen (and not cleared): the current chunk ends; the next one's place is unknown."""
        if not self.handling.handled or self.handling.active:
            return
        self.handling.clear()
        if self.chunk.frames == 0:  # nothing mapped since the last place was known: only its place is lost
            if self.ref is not None:
                self.chunk.T = None
            return
        if self.ref is None and self.chunk.T is not None:  # no map yet: the first chunk is the reference
            self.ref = self.chunk.as_map()
        self.chunks.append(Chunk(self.vocab))
        self.status = "handled: pose unsure, relocalising at the next START"
        self.log(f"slam: {self.status}")


class RelocLook:
    """A navigator wrapper for a START that relocalises first: once the controller drives (is_driving()), turn
    in place look_deg at look_w (the collision monitor always allows a turn in place), feeding the navigator's
    map (observe) and the shadow's views; then shadow.request_end_look() (relocalised in the shadow's worker,
    ~2-4 s on the CM4: never in the perception loop, whose outputs the stale-perception watchdog needs) while the
    robot holds still (shadow.relocalising); then the navigator takes over."""

    def __init__(self, nav, shadow, cfg, is_driving, log=print):
        self.nav, self.shadow, self.cfg, self.is_driving, self.log = nav, shadow, cfg.slam, is_driving, log
        self.turned, self.last_h, self.done = 0.0, None, False

    def __getattr__(self, name):  # grid, observe, set_request, ... of the navigator
        return getattr(self.nav, name)

    def step(self, t, dt, pose, scan, cam_h, a, v, w, v_prev):
        from navette.runtime.loop import NavOut

        if self.done and self.shadow.relocalising:  # relocalising: hold still
            self.nav.observe(t, pose, scan, cam_h)
            return NavOut(0.0, 0.0, 0.0, 0.0, "RELOC", False)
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
