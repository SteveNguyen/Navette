"""SLAM shadow mode (navette.runtime.slam_shadow): the map of a home across runs, relocalisation at START with
the turn in place (RelocLook), chunks split by a handling, and the loop with [slam] on. The image voting itself
is tested in test_slam_places; here it is replaced by its result where a test needs one."""
import json
import math
import os
import threading
import time

import numpy as np
import pytest

pytest.importorskip("cv2")

from navette import config  # noqa: E402
from navette.runtime import cli, loop, slam_shadow  # noqa: E402
from navette.runtime import controller as ctl  # noqa: E402
from navette.runtime.slam_shadow import RelocLook, SlamShadow  # noqa: E402
from navette.slam import mapstore, places  # noqa: E402
from navette.slam.metrics import compose, inverse, wrap  # noqa: E402
from navette.testing.fakes import FakeNavigator, FakeRobot, FakeUpFilter, FakeWorld  # noqa: E402

from sim_slam import scenario  # noqa: E402
from test_runtime_loop import ROBOT_TOML, fake_config  # noqa: E402


def slam_cfg(tmp_path, **kw):
    cfg = config.load(ROBOT_TOML)
    return cfg.replace("slam", enabled=True, maps_dir=str(tmp_path / "maps"), **kw)


@pytest.fixture(scope="module")
def seq():
    return scenario(seed=0, odom_kw=dict(scale=0.0, yaw_scale=0.0, bias_deg_min=0.0, noise_s=0.0, noise_th=0.0,
                                         noise_th0_deg=0.0))


def feed(sh, seq, lo=0, hi=None, offset=(0.0, 0.0, 0.0), driving=True):
    """Frames lo..hi of the scenario into the shadow, their odometry moved by `offset` (another run's odometry
    frame); no images (the voting is not under test here)."""
    off = np.asarray(offset, float)
    for i in range(lo, len(seq) if hi is None else hi):
        odom = compose(off[None], np.asarray(seq.odom[i], float)[None])[0]
        sh.step(seq.t[i], tuple(odom), seq.scan(i), seq.cam_h[i], 0.0, None, driving)


def test_slam_table_is_optional_and_the_cli_switch(tmp_path):
    cfg = config.load(ROBOT_TOML)
    assert not cfg.slam.enabled and cfg.slam.vocab.endswith("orb_vocab_k1000.npz") and os.path.isabs(cfg.slam.vocab)
    text = open(ROBOT_TOML).read()
    i, j = text.index("[slam]"), text.index("[adapter]")
    p = tmp_path / "noslam.toml"
    p.write_text(text[:i] + text[j:])
    p2 = tmp_path / "calib"
    p2.symlink_to(ROBOT_TOML.parent / "calib")
    assert config.load(str(p)).slam == config.SLAM_OFF
    args = cli.build_parser().parse_args(["--robot", str(p), "--out", "o", "--slam"])
    with pytest.raises(SystemExit, match="no \\[slam\\]"):
        cli.load_config(args)
    args = cli.build_parser().parse_args(["--robot", str(ROBOT_TOML), "--out", "o", "--slam", "--home", "flat-2"])
    assert cli.load_config(args).slam.enabled and args.home == "flat-2"


def test_first_run_makes_the_map_second_relocalises_and_merges(tmp_path, seq, monkeypatch):
    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    assert not a.needs_reloc() and a.chunk.T == (0.0, 0.0, 0.0)   # no map: this run's frame is the map's
    feed(a, seq)
    paths = a.save()
    assert paths == [str(tmp_path / "maps" / "flat.npz")]
    m1 = mapstore.load(paths[0], a.vocab)
    assert len(m1.submaps) > 5 and m1.meta["runs"] == ["run1"]

    # run 2: its odometry frame is another one (started elsewhere): map <- odom2 = T
    T = np.array([1.5, -0.4, math.radians(30)])
    b = SlamShadow(cfg, "flat", "run2", log=lambda m: None)
    assert b.needs_reloc() and len(b.saved.submaps) == len(m1.submaps)
    odom2 = inverse(T[None])[0]   # odom2 pose of the map's origin... any anchor will do:
    anchor = compose(inverse(T[None]), np.array([[1.1, 2.0, 0.0]]))[0]  # the scenario's start, in odom2
    b.begin_look(anchor)
    feed(b, seq, 0, 40, offset=inverse(T[None])[0])
    truth = compose(T[None], anchor[None])[0]   # = (1.1, 2.0, 0): the anchor in the map
    monkeypatch.setattr(places, "relocalise_views",
                        lambda *a, **k: places.PlaceResult(True, "ok", tuple(truth), votes=6, cluster=6))
    r = b.end_look()
    assert r.accepted and not b.needs_reloc() and b.status.startswith("relocalised")
    assert np.allclose(b.chunk.T, T, atol=1e-9)
    feed(b, seq, 40, 200, offset=odom2)
    b.save()
    m2 = mapstore.load(str(tmp_path / "maps" / "flat.npz"), b.vocab)
    assert len(m2.submaps) > len(m1.submaps) and m2.meta["runs"] == ["run1", "run2"]
    # run 2's submaps land on run 1's: same anchors (the same frames of the scenario) in the map frame
    new = m2.poses[len(m1.submaps):]
    assert np.allclose(new[0][:2], m1.poses[0][:2], atol=1e-6)


def test_the_map_is_saved_at_each_stop_once_and_mapping_goes_on(tmp_path, seq):
    """A checkpoint (the robot stopped) writes the home map; another one with nothing new writes nothing; driving
    on after it and saving again holds every frame once (no chunk merged twice); the exit adds nothing new."""
    cfg = slam_cfg(tmp_path)
    path = str(tmp_path / "maps" / "flat.npz")
    full = SlamShadow(cfg, "flat", "full", log=lambda m: None)  # the same frames without a checkpoint
    feed(full, seq)
    n_full = len(full.chunk.as_map().submaps)

    logs = []
    a = SlamShadow(cfg, "flat", "run1", log=logs.append)
    a.request_checkpoint()                    # nothing driven yet: nothing to save
    assert not a.saving and not os.path.exists(path)
    feed(a, seq, 0, 150)
    a.request_checkpoint()
    assert not a.saving and os.path.exists(path) and a.status.startswith("map saved")
    m1 = mapstore.load(path, a.vocab)
    mtime = os.path.getmtime(path)
    a.request_checkpoint()                    # stopped again, nothing new: not written again
    assert os.path.getmtime(path) == mtime
    feed(a, seq, 150)                         # driving on after the save
    a.request_checkpoint()
    m2 = mapstore.load(path, a.vocab)
    assert len(m2.submaps) > len(m1.submaps)
    assert a.save() == [] and logs[-1] == "slam: saved nothing new"  # the exit: already saved
    # every frame once: the submaps of the run without checkpoints (each stop may split one; merged twice would
    # give ~1.7x as many)
    assert n_full <= len(m2.submaps) <= n_full + 2


def test_trim_drops_the_old_submaps_whose_walls_the_new_ones_confirm():
    """docs/MAP_FUSION.md: an old submap goes when most of its walls lie within TRIM_WALL_M of the new submaps'
    walls (here a copy 0.25 m off: a drifted run); one with walls elsewhere stays, and so does the protected run's."""
    from navette.slam.frontend import Submap

    def wall(x0, y0, y1, run):
        pts = np.column_stack([np.full(41, x0), np.linspace(y0, y1, 41)])
        return Submap(index=0, kind="travel", first=-1, last=-1, anchor_odom=(0.0, 0.0, 0.0), points=pts,
                      observed=pts - [0.3, 0.0]), run

    old = [wall(1.25, 0, 2, "a"), wall(5.0, 0, 2, "a"), wall(1.2, 0, 2, "b"), wall(1.0, 0.0, 6.0, "a")]
    saved = mapstore.SavedMap([s for s, _ in old], np.zeros((4, 3)), None, {}, [r for _, r in old])
    new, _ = wall(1.0, 0, 2, "c")
    assert slam_shadow.trim(saved, [new], [np.zeros(3)]) == [1, 3]  # the 6 m wall: only a third confirmed
    assert slam_shadow.trim(saved, [new], [np.zeros(3)], protect={"b"}) == [1, 2, 3]
    unknown = mapstore.SavedMap(saved.submaps, saved.poses, None, {})  # a map from before: runs unknown
    assert slam_shadow.trim(unknown, [new], [np.zeros(3)], protect={"b"}) == [1, 3]


def _room_submap(walls, observed, first=-1, last=-1):
    from navette.slam.frontend import Submap

    return Submap(index=0, kind="travel", first=first, last=last, anchor_odom=(0.0, 0.0, 0.0),
                  points=np.asarray(walls, float), observed=np.asarray(observed, float))


def _square(x0, y0, side, step=0.05):
    """Walls of a side x side room at (x0, y0) and its floor (cell centres)."""
    s = np.arange(0.0, side + 1e-9, step)
    walls = np.vstack([np.c_[x0 + s, np.full_like(s, y0)], np.c_[x0 + s, np.full_like(s, y0 + side)],
                       np.c_[np.full_like(s, x0), y0 + s], np.c_[np.full_like(s, x0 + side), y0 + s]])
    g = np.arange(step, side, step)
    floor = np.array([[x0 + a, y0 + b] for a in g for b in g])
    return walls, floor


def test_a_submap_whose_walls_lie_on_the_saved_floor_disagrees():
    """Robot 1, 2026-11-29: a drifted session's corridor walls landed on the old map's floor (0.36-0.89 of their
    points) while well placed submaps stayed under 0.35. A submap on the saved walls agrees, one across the saved
    floor does not, one in a new area (nothing observed there) is not judged."""
    walls, floor = _square(0.0, 0.0, 3.0)
    saved = mapstore.SavedMap([_room_submap(walls, floor)], np.zeros((1, 3)), None, {})
    check = slam_shadow.MapCheck(saved)
    same = _room_submap(walls + [0.05, 0.0], floor)                  # 5 cm off: a well placed run
    across = _room_submap(np.c_[np.linspace(0.5, 2.5, 41), np.full(41, 1.5)], floor)  # a wall through the room
    new_area = _room_submap(walls + [10.0, 0.0], floor + [10.0, 0.0])
    assert check.free_fraction(same, np.zeros(3)) < 0.05
    assert check.free_fraction(across, np.zeros(3)) > 0.9
    assert check.free_fraction(new_area, np.zeros(3)) == 0.0


def test_a_good_submap_agrees_with_a_smeared_saved_map():
    """Robot 1, 2026-11-29: earlier runs had smeared the corridor walls over 0.3-0.4 m, each copy hit by fewer
    than half the submaps seeing it; with the goto prior's walls (> 0.5) the check found no wall there and failed
    the good runs (53 of 80 submaps). Saved: 5 submaps of the room, its x = 0 wall at x = 0 / 0.15 / 0.3 (2, 2
    and 1 of them). A new submap on one copy agrees; one across the floor still does not."""
    walls, floor = _square(0.0, 0.0, 3.0)
    on_x0 = np.abs(walls[:, 0]) < 1e-9
    subs = [_room_submap(np.where(on_x0[:, None], walls + [dx, 0.0], walls), floor) for dx in (0, 0, .15, .15, .3)]
    saved = mapstore.SavedMap(subs, np.zeros((5, 3)), None, {})
    check = slam_shadow.MapCheck(saved)
    good = _room_submap(walls[on_x0] + [0.15, 0.0], floor)
    across = _room_submap(np.c_[np.full(41, 1.5), np.linspace(0.5, 2.5, 41)], floor)
    assert check.free_fraction(good, np.zeros(3)) < 0.05
    assert check.free_fraction(across, np.zeros(3)) > 0.9


def test_a_disagreeing_submap_is_held_out_with_its_images():
    walls, floor = _square(0.0, 0.0, 3.0)
    saved = mapstore.SavedMap([_room_submap(walls, floor)], np.zeros((1, 3)), None, {})
    check = slam_shadow.MapCheck(saved)
    vocab = places.Vocabulary.load(config.load(ROBOT_TOML).slam.vocab)
    db = places.PlaceDB(vocab)
    kp, desc, hist = np.zeros((1, 2)), np.zeros((1, 32), np.uint8), np.zeros(vocab.k, np.float32)
    for j in range(6):
        db.add((0.1 * j, 0.0, 0.0), kp, desc, tag=float(j), hist=hist)
    good = _room_submap(walls, floor, first=0, last=9)
    bad = _room_submap(np.c_[np.linspace(0.5, 2.5, 41), np.full(41, 1.5)], floor, first=10, last=19)
    good2 = _room_submap(walls, floor, first=20, last=29)
    m = mapstore.SavedMap([good, bad, good2], np.zeros((3, 3)), db, {}, ["r"] * 3)
    kf_frames = [2, 8, 12, 18, 22, 28]  # images 2 and 3 taken during the bad submap
    out, kept_img, n_bad = check.consistent_part(m, kf_frames)
    assert n_bad == 1 and out.submaps == [good, good2] and out.sub_runs == ["r", "r"]
    assert kept_img == [0, 1, 4, 5] and out.places.tags == [0.0, 1.0, 4.0, 5.0]
    same, kept_all, n0 = check.consistent_part(mapstore.SavedMap([good], np.zeros((1, 3)), db, {}), kf_frames)
    assert n0 == 0 and same.places is db and kept_all == list(range(6))


def test_a_misplaced_run_is_not_merged_and_does_not_trim(tmp_path, seq):
    """A second run placed 1 m and 20 deg off (a drifted placement, confirmed all the same): its submaps that land
    on the saved map's floor are neither merged nor used to trim it (those landing outside what the map observed
    are not judged); well placed, they all are."""
    cfg = slam_cfg(tmp_path)
    path = str(tmp_path / "maps" / "flat.npz")
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    feed(a, seq)
    a.save()
    n1 = len(mapstore.load(path).submaps)
    run1 = open(path, "rb").read()
    logs = []
    b = SlamShadow(cfg, "flat", "run2", log=logs.append)
    b.chunk.T, b.chunk.confirmed = (1.0, 0.0, math.radians(20)), True
    feed(b, seq)
    b.request_checkpoint()
    m = mapstore.load(path)
    assert m.sub_runs.count("run2") < n1 // 2 and m.sub_runs.count("run1") == n1  # nothing of run1 trimmed
    assert any("disagree with the saved map" in x for x in logs)
    open(path, "wb").write(run1)  # the control: the same run well placed
    c = SlamShadow(cfg, "flat", "run2", log=logs.append)
    c.chunk.T, c.chunk.confirmed = (0.0, 0.0, 0.0), True
    feed(c, seq)
    c.request_checkpoint()
    assert mapstore.load(path).sub_runs.count("run2") == n1


def test_every_matching_attempt_is_recorded_and_accepted_loops_are_logged(tmp_path, seq):
    """Robot 1, 2026-11-29: a loop correction moved the corridor's submaps 0.2-0.5 m and nothing recorded it."""
    import csv

    logs = []
    a = SlamShadow(slam_cfg(tmp_path), "flat", "run1", log=logs.append, out_dir=str(tmp_path / "run"))
    feed(a, seq)
    rows = list(csv.DictReader(open(tmp_path / "run" / "slam" / "matches.csv")))
    fe = a.chunk.fe
    assert len(rows) == len(fe.matches) > 0 and list(rows[0]) == SlamShadow.MATCH_COLS
    accepted = [r for r in rows if r["accepted"] == "1"]
    assert len(accepted) == sum(m.accepted for m in fe.matches)
    assert sum(x.startswith("slam: loop closure:") for x in logs) == len(accepted)
    for r, m in zip(rows, fe.matches):
        assert int(r["query"]) == m.query and r["kind"] == m.kind
        if m.pose is not None and m.guess is not None:
            assert float(r["dx"]) == pytest.approx(m.pose[0] - m.guess[0], abs=1e-3)


def test_saves_do_not_trim_while_trim_is_off(tmp_path, seq):
    """TRIM off (robot 1, 2026-11-29: it wrecked the map twice): a second run over the same place adds its
    submaps and removes none."""
    assert not slam_shadow.TRIM
    cfg = slam_cfg(tmp_path)
    path = str(tmp_path / "maps" / "flat.npz")
    n = []
    for run in ("run1", "run2", "run3"):
        s = SlamShadow(cfg, "flat", run, log=lambda m: None)
        if s.saved is not None:
            s.chunk.T, s.chunk.confirmed = (0.0, 0.0, 0.0), True
        feed(s, seq)
        s.request_checkpoint()
        n.append(mapstore.load(path).sub_runs.count("run1"))
    assert n[0] == n[1] == n[2] > 0


def test_each_run_trims_the_map_the_previous_one_kept(tmp_path, seq, monkeypatch):
    """Three runs over the same place (T = 0): the second keeps the first's submaps (the previous run is
    protected), the third drops them (its walls confirm them) and keeps the second's. The file as it was before
    the first trimming is copied once to <home>.before-trim.npz. (TRIM on for this test.)"""
    monkeypatch.setattr(slam_shadow, "TRIM", True)
    cfg = slam_cfg(tmp_path)
    path, backup = str(tmp_path / "maps" / "flat.npz"), str(tmp_path / "maps" / "flat.before-trim.npz")
    counts, logs = [], []
    for run in ("run1", "run2", "run3"):
        s = SlamShadow(cfg, "flat", run, log=logs.append)
        if s.saved is not None:
            s.chunk.T, s.chunk.confirmed = (0.0, 0.0, 0.0), True  # placed (the scenario's frame)
        feed(s, seq)
        s.request_checkpoint()
        m = mapstore.load(path)
        counts.append({r: m.sub_runs.count(r) for r in set(m.sub_runs)})
        if run == "run2":  # run1 protected: nothing trimmed, no backup
            assert set(counts[1]) == {"run1", "run2"} and counts[1]["run1"] == counts[0]["run1"]
            assert not os.path.exists(backup)
        if run == "run3":
            mtime = os.path.getmtime(backup)
            s.chunk.T = (0.0, 0.0, 1e-4)  # a refined place: written again, trimmed again, the backup kept
            s.request_checkpoint()
            assert os.path.getmtime(backup) == mtime
    assert set(counts[2]) == {"run2", "run3"} and counts[2]["run2"] == counts[1]["run2"], counts
    assert os.path.exists(backup) and set(mapstore.load(backup).sub_runs) == {"run1", "run2"}
    assert any(m.startswith("slam: map trimmed:") for m in logs)


def test_a_later_save_builds_only_the_images_since_the_last_one(tmp_path, seq, monkeypatch):
    """Robot 1, 2026-11-28: each STOP rebuilt the landmarks of the run's images from its start (71, 83, 95, ...
    images, 28-44 s each). Now only those since the last save; the others keep theirs, moved with their image when
    its pose changed since (here: the chunk's place refined)."""
    from navette.slam import georeloc

    calls = []

    def fake_build(db, camera, p=None, image_width=640, only=None):
        """Each image's landmark: one point at its pose (x, y) and z 0.5."""
        only = list(only)
        calls.append((only, [None if lm is None else lm.copy() for lm in db.lms], [tuple(p) for p in db.poses]))
        for i in only:
            db.lms[i] = np.array([[db.poses[i][0], db.poses[i][1], 0.5]], np.float32)
        return len(only)

    monkeypatch.setattr(georeloc, "build_landmarks", fake_build)
    a = SlamShadow(slam_cfg(tmp_path, reloc="geo"), "flat", "run1", log=lambda m: None)
    a.xfeat, a.camera = FakeXFeat(), object()  # the camera: only its presence matters here
    gray = np.full((36, 64), 128, np.uint8)

    def drive(lo, hi):  # with images (keyframes)
        for i in range(lo, hi):
            a.step(seq.t[i], tuple(seq.odom[i]), seq.scan(i), seq.cam_h[i], 0.0, gray, True)

    drive(0, 300)
    a.request_checkpoint()
    n1 = len(calls[0][0])
    assert calls[0][0] == list(range(n1)) and n1 > 2
    a.chunk.T = (0.3, -0.2, math.radians(10))  # the chunk's place refined before the next save
    drive(300, 600)
    a.request_checkpoint()
    only, lms, poses = calls[1]
    assert only == list(range(n1, len(lms))) and len(only) > 0
    for i in range(n1):  # built at the first save, moved with their image
        assert np.allclose(lms[i], [[poses[i][0], poses[i][1], 0.5]], atol=1e-5)


def test_a_stop_save_onto_a_saved_map_leaves_the_live_chunk_intact(tmp_path, seq, monkeypatch):
    """Robot 1, 2026-11-28: the save at a STOP merged the chunk into the saved map, and the merge renumbered the
    chunk's own submaps (index 104+ of 21): every later step and picture failed (IndexError)."""
    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    feed(a, seq)
    a.save()
    logs = []
    b = SlamShadow(cfg, "flat", "run2", log=logs.append)
    anchor = np.array([1.1, 2.0, 0.0])   # the same frame as the map's (T = 0)
    b.begin_look(anchor)
    feed(b, seq, 0, 40)
    monkeypatch.setattr(places, "relocalise_views",
                        lambda *a, **k: places.PlaceResult(True, "ok", tuple(anchor), votes=6, cluster=6))
    assert b.end_look().accepted
    feed(b, seq, 40, 150)
    b.chunk.confirmed = True              # merged at the checkpoint (only confirmed chunks are)
    b.request_checkpoint()
    assert b.status.startswith("map saved")
    feed(b, seq, 150)                     # driving on after the save
    assert not [m for m in logs if "failed" in m], logs
    assert len(b.chunk.as_map().submaps) > 0


def full_look(sh, seq, t0, n_views, full=True):
    """A full look of the explorer: turning in place at the scenario's first pose, one frame per 31 deg (a
    keyframe each: view_deg 30), then one frame of driving on (the look is over)."""
    gray = np.zeros((90, 160), np.uint8)
    x, y, th = seq.odom[0]
    for k in range(n_views):
        sh.step(t0 + k, (x, y, th + math.radians(31 * k)), seq.scan(0), seq.cam_h[0], 0.0, gray, True, full_look=full)
    sh.step(t0 + n_views, (x, y, th + math.radians(31 * n_views)), seq.scan(0), seq.cam_h[0], 0.0, gray, True)
    return np.array([x, y, th])


@pytest.mark.parametrize("fix_off, moves", [((0.0, 0.0, 0.0), True), ((2.0, 0.0, 0.0), False)])
def test_a_full_look_refines_the_placement_when_it_agrees(tmp_path, seq, fix_off, moves):
    """Placed 0.3 m / 3 deg off; a full look relocalised exactly (fix_off 0): T = the mean of the two fixes,
    halfway to the truth. A fix 2 m away (a wrong match): not used."""
    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    feed(a, seq)
    a.save()
    logs = []
    b = SlamShadow(cfg, "flat", "run2", log=logs.append)
    T_true = np.array([1.0, -0.5, math.radians(20)])
    T_off = compose(T_true[None], np.array([[0.3, 0.0, math.radians(3)]]))[0]
    b.chunk.T, b.chunk.fixes, b.chunk.confirmed = tuple(T_off), [tuple(T_off)], True
    seen = []

    def locate(look):
        seen.append(look)
        anchor = np.asarray(look["anchor"], float)
        pose = compose(np.asarray(fix_off, float)[None], compose(T_true[None], anchor[None]))[0]
        return places.PlaceResult(True, "ok", tuple(pose), votes=6, cluster=6)

    b._locate = locate
    full_look(b, seq, 100.0, 12)
    assert len(seen) == 1 and len(seen[0]["views"]) == 12  # one fix, its views the look's keyframes
    rel = np.array([v[2] for v in seen[0]["views"]])
    assert np.allclose(rel[:, :2], 0.0, atol=1e-9)  # turned in place: views relative to the first by odometry
    assert math.degrees(wrap(rel[-1, 2])) == pytest.approx(math.degrees(wrap(math.radians(31 * 11))))
    T = np.asarray(b.chunk.T, float)
    if moves:
        assert len(b.chunk.fixes) == 2 and b.chunk.confirmed
        want = (T_off + T_true) / 2
        assert T[:2] == pytest.approx(want[:2], abs=1e-6) and wrap(T[2] - want[2]) == pytest.approx(0.0, abs=1e-6)
        assert "placement refined by 1 full look" in logs[-1]
    else:
        assert np.allclose(T, T_off) and len(b.chunk.fixes) == 1 and "not used" in logs[-1]


def test_a_short_look_or_an_unplaced_chunk_gives_no_fix(tmp_path, seq):
    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    feed(a, seq)
    a.save()
    b = SlamShadow(cfg, "flat", "run2", log=lambda m: None)
    calls = []
    b._locate = lambda look: calls.append(look)
    full_look(b, seq, 100.0, 12)               # not placed yet: nothing to refine
    b.chunk.T = (0.0, 0.0, 0.0)
    full_look(b, seq, 200.0, slam_shadow.FIX_MIN_VIEWS - 1)  # placed, but the look stopped early
    full_look(b, seq, 300.0, 12, full=False)  # turning, not a full look (a SPIN toward a target)
    assert calls == []


def test_refine_agree():
    from navette.runtime.slam_shadow import refine_agree

    vote = (0.0, 0.0, 0.0)
    assert refine_agree(vote, (0.3, 0.1, 0.1), (0.35, 0.05, 0.12)) == (True, "ok")
    assert not refine_agree(vote, (0.3, 0.1, 0.1), (0.6, 0.1, 0.1))[0]                 # 0.3 m apart
    assert not refine_agree(vote, (0.3, 0.1, 0.1), (0.3, 0.1, 0.1 + math.radians(8)))[0]  # 8 deg apart
    assert not refine_agree(vote, (1.2, 0.0, 0.0), (1.25, 0.0, 0.0))[0]                 # agree, but far from the vote
    assert refine_agree(vote, None, (0.0, 0.0, 0.0)) == (False, "no fit")


def test_an_accepted_vote_is_refined_by_the_floor_scan_after_a_metre(tmp_path, seq, monkeypatch):
    """Run 1 makes the map; run 2 (another odometry frame) relocalises with the scenario's first spin as its look
    and an image vote 0.35 m / 12 deg off: after ~1 m driven, the two scan fits agree and correct the place."""
    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    feed(a, seq)
    a.save()

    T = np.array([1.5, -0.4, math.radians(30)])           # map <- odom2
    odom2 = inverse(T[None])[0]                              # run 2's odometry: the scenario's moved by T^-1
    out = tmp_path / "run"
    b = SlamShadow(cfg, "flat", "run2", log=lambda m: None, out_dir=str(out))
    s0, s1 = seq.meta["spins"][0]
    anchor = compose(odom2[None], np.asarray(seq.odom[s0], float)[None])[0]
    truth = compose(T[None], anchor[None])[0]                # the anchor in the map
    vote = (truth[0] + 0.3, truth[1] - 0.18, truth[2] + math.radians(12))
    b.begin_look(anchor)
    feed(b, seq, s0, s1, offset=odom2)
    monkeypatch.setattr(places, "relocalise_views", lambda *a, **k: places.PlaceResult(
        True, "ok", vote, votes=6, cluster=6, entries=[], all_votes=[]))
    assert b.end_look().accepted and b.chunk.refine is not None
    T_vote = np.array(b.chunk.T)
    i = s1
    while b.chunk.refine is not None and i < len(seq):    # drive on until the refinement ran
        feed(b, seq, i, i + 1, offset=odom2)
        i += 1
    driven = float(np.sum(np.hypot(*np.diff(np.array(seq.odom[s1:i])[:, :2], axis=0).T)))
    assert b.chunk.refine is None and 1.0 <= driven <= 3.0
    assert b.status.startswith("relocalised, refined"), b.status
    assert np.hypot(*(T_vote[:2] - T[:2])) > 0.3
    assert np.hypot(*(np.array(b.chunk.T[:2]) - T[:2])) < 0.05 and abs(b.chunk.T[2] - T[2]) < math.radians(1)
    r = json.load(open(out / "slam" / "look_1" / "refine.json"))
    assert r["used"] and r["look_submaps"] >= 1 and r["driven_submaps"] > r["look_submaps"]


def test_only_confirmed_chunks_are_merged(tmp_path, seq, monkeypatch):
    """A chunk placed by its image vote alone (the scan refinement not trusted) guides the run but is saved apart
    with its T; a refined one is merged (robot test 2026-11-22: vote-only chunks doubled the map's walls)."""
    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    feed(a, seq)
    a.save()
    n1 = len(mapstore.load(str(tmp_path / "maps" / "flat.npz")).submaps)
    s0, s1 = seq.meta["spins"][0]
    monkeypatch.setattr(places, "relocalise_views", lambda *a, **k: places.PlaceResult(
        True, "ok", tuple(seq.odom[s0]), votes=6, cluster=6, entries=[], all_votes=[]))
    for trusted in (False, True):
        monkeypatch.setattr(slam_shadow, "refine_agree", lambda *a, ok=trusted: (ok, "ok" if ok else "disagree"))
        b = SlamShadow(cfg, "flat", "run2", log=lambda m: None)
        b.begin_look(tuple(seq.odom[s0]))
        feed(b, seq, s0, s1)
        b.end_look()
        feed(b, seq, s1, s1 + 150)
        assert b.chunk.refine is None and b.chunk.T is not None and b.chunk.confirmed == trusted
        written = b.save()
        n = len(mapstore.load(str(tmp_path / "maps" / "flat.npz")).submaps)
        if trusted:
            assert n > n1 and str(tmp_path / "maps" / "flat.npz") in written
        else:
            assert n == n1 and len(written) == 1 and ".unmerged-" in written[0]
            assert mapstore.load(written[0]).meta["T"] is not None


def test_a_failed_look_is_retried_while_driving(tmp_path, seq, monkeypatch):
    """The look fails; every RETRY_M driven the last RETRY_VIEWS keyframes (poses relative to the newest) vote;
    once one is accepted the chunk has its place, and the retries stop."""
    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    feed(a, seq, 0, 200)
    a.save()
    b = SlamShadow(cfg, "flat", "run2", log=lambda m: None)
    calls = []

    def vote(db, views, *a, **k):
        calls.append([v[2] for v in views])
        ok = len(calls) == 3                     # the look, a failed retry, then an accepted one
        return places.PlaceResult(ok, "ok" if ok else "1 agreeing views < 4", (1.0, 2.0, 0.5) if ok else None,
                                  votes=6, cluster=6 if ok else 1, entries=[], all_votes=[])

    monkeypatch.setattr(places, "relocalise_views", vote)
    b.begin_look(tuple(seq.odom[0]))
    feed(b, seq, 0, 30)
    b.end_look()
    assert b.chunk.T is None and len(calls) == 1                                 # the look failed
    gray = np.full((36, 64), 128, np.uint8)
    for i in range(30, len(seq)):
        b.step(seq.t[i], tuple(seq.odom[i]), seq.scan(i), seq.cam_h[i], 0.0, gray, True)
        if b.chunk.T is not None:
            break
    assert len(calls) == 3 and b.status.startswith("relocalised while driving")
    rel = np.array(calls[2])
    assert rel.shape == (slam_shadow.RETRY_VIEWS, 3) and np.allclose(rel[-1], 0.0)   # relative to the newest
    assert b.chunk.refine is not None and not b.chunk.confirmed and b.chunk.refine["retry"]
    assert b.chunk.cum[-1] >= 2 * slam_shadow.RETRY_M
    fits = []
    monkeypatch.setattr(SlamShadow, "_refine", lambda self, c, f, s1, s2: fits.append((list(s1), list(s2))))
    n = len(calls)
    feed(b, seq, i + 1, min(i + 200, len(seq)))
    assert len(calls) == n                                                       # placed: no more retries
    # the retry's two fits: independent (the stretch's two halves, the second with the drive): no shared submap
    assert len(fits) == 1 and fits[0][0] and fits[0][1]
    assert not {s.index for s in fits[0][0]} & {s.index for s in fits[0][1]}
    assert max(s.index for s in fits[0][0]) < min(s.index for s in fits[0][1])


class FakeXFeat:
    """navette.slam.xfeat.XFeat's interface: features of a frame."""

    def __init__(self):
        self.n = 0

    def features(self, gray):
        self.n += 1
        return np.zeros((3, 2), np.float32), np.full((3, 64), self.n % 100, np.int8)


def test_with_reloc_process_the_worker_relocalises_and_a_failure_is_clean(tmp_path, seq, monkeypatch):
    """reloc_process: the look goes to the worker (runtime.reloc_worker) with this run's placed stretches; a worker
    failure is a failed relocalisation (logged reason), nothing else."""
    from navette.runtime import reloc_worker

    calls = []

    class FakeWorker:
        def __init__(self, map_path, vocab_path, calib_path, log=print):
            self.map_path = map_path

        def relocalise(self, views, extras, use_geo):
            calls.append((len(views), [T for _, T in extras], use_geo))
            if len(calls) == 2:
                raise RuntimeError("relocalisation worker silent for 180 s")
            return places.PlaceResult(False, "0 agreeing views < 2", votes=0), None, {}

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(reloc_worker, "RelocWorker", FakeWorker)
    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    feed(a, seq, 0, 200)
    a.save()
    logs = []
    b = SlamShadow(cfg, "flat", "run2", log=logs.append, reloc_process=True)
    assert b.reloc.map_path == str(tmp_path / "maps" / "flat.npz")
    gray = np.full((36, 64), 128, np.uint8)
    for _ in range(2):
        b.begin_look(tuple(seq.odom[0]))
        for i in range(0, 30):
            b.step(seq.t[i], tuple(seq.odom[i]), seq.scan(i), seq.cam_h[i], 0.3 * i, gray, False)
        r = b.end_look()
        assert not r.accepted
    assert calls[0][0] > 0 and calls[0][1] == [] and r.reason.startswith("relocalisation worker silent")
    assert b.status.startswith("not relocalised: relocalisation worker silent")
    b.save()
    assert calls[-1] == "closed"


def test_the_camera_attitude_goes_with_keyframes_and_views_and_is_saved(tmp_path, seq, monkeypatch):
    """step(up_c, cam_offset): every keyframe and look view keeps (up, height, offset) (the PnP relocalisation levels
    each image with its own); saved with the map."""
    from navette.slam import georeloc

    cfg = slam_cfg(tmp_path, reloc="geo")
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    a.xfeat = FakeXFeat()
    gray = np.full((36, 64), 128, np.uint8)
    up = (0.01, -0.92, -0.39)  # ~23 deg down
    for i in range(0, 200):
        a.step(seq.t[i], tuple(seq.odom[i]), seq.scan(i), seq.cam_h[i], 0.0, gray, True, up_c=up,
               cam_offset=(0.057, 0.0))
    att = a.chunk.db.atts[0]
    assert np.allclose(att[:3], up) and att[3] == pytest.approx(seq.cam_h[0]) and tuple(att[4:]) == (0.057, 0.0)
    a.save()
    saved = mapstore.load(str(tmp_path / "maps" / "flat.npz"), a.vocab).places
    assert all(np.allclose(x, y) for x, y in zip(saved.atts, a.chunk.db.atts))

    calls = []
    monkeypatch.setattr(georeloc, "relocalise_geo", lambda db, views, cam, *x, **k: calls.append(views)
                        or places.PlaceResult(False, "no", votes=0))
    b = SlamShadow(cfg, "flat", "run2", log=lambda m: None)
    b.xfeat = FakeXFeat()
    b.begin_look(tuple(seq.odom[0]))
    for i in range(0, 30):
        b.step(seq.t[i], tuple(seq.odom[i]), seq.scan(i), seq.cam_h[i], 0.3 * i, gray, False, up_c=up)
    b.end_look()
    assert np.allclose(calls[-1][0][4][:3], up)


def test_geo_relocalisation_keeps_xfeat_features_and_uses_them(tmp_path, seq, monkeypatch):
    """[slam] reloc = "geo": every keyframe and view gets XFeat features (saved with the map); a reference with them
    relocalises with georeloc, one without (an older map) with the ORB votes."""
    from navette.slam import georeloc

    cfg = slam_cfg(tmp_path, reloc="geo")
    logs = []
    a = SlamShadow(cfg, "flat", "run1", log=logs.append)
    assert a.xfeat is None and any("ORB votes instead" in m for m in logs)  # no model file in the repository
    a.xfeat = FakeXFeat()
    gray = np.full((36, 64), 128, np.uint8)
    for i in range(0, 200):
        a.step(seq.t[i], tuple(seq.odom[i]), seq.scan(i), seq.cam_h[i], 0.0, gray, True)
    assert len(a.chunk.db) > 3 and a.chunk.db.has_xfeat
    a.save()
    saved = mapstore.load(str(tmp_path / "maps" / "flat.npz"), a.vocab).places
    assert saved.has_xfeat and len(saved) == len(a.chunk.db)

    calls = []
    monkeypatch.setattr(georeloc, "relocalise_geo", lambda db, views, cam, *x, **k: calls.append(("geo", views))
                        or places.PlaceResult(False, "no", votes=0))
    monkeypatch.setattr(places, "relocalise_views", lambda db, views, *x, **k: calls.append(("votes", views))
                        or places.PlaceResult(False, "no", votes=0))
    b = SlamShadow(cfg, "flat", "run2", log=lambda m: None)
    b.xfeat = FakeXFeat()
    b.begin_look(tuple(seq.odom[0]))
    for i in range(0, 30):
        b.step(seq.t[i], tuple(seq.odom[i]), seq.scan(i), seq.cam_h[i], 0.3 * i, gray, False)
    b.end_look()
    # views: (ORB kp, desc, rel, XFeat, attitude); no 'up' given here: no attitude
    assert calls[-1][0] == "geo" and len(calls[-1][1][0]) == 5 and calls[-1][1][0][3] is not None
    assert calls[-1][1][0][4] is None

    b.saved.places.xfs[0] = None  # an image saved before XFeat: the votes
    b.begin_look(tuple(seq.odom[0]))
    for i in range(0, 30):
        b.step(seq.t[i], tuple(seq.odom[i]), seq.scan(i), seq.cam_h[i], 0.3 * i, gray, False)
    b.end_look()
    assert calls[-1][0] == "votes"


def test_the_page_picture_shows_the_stretch_on_the_saved_map(tmp_path, seq, monkeypatch):
    """view_jpg: drawn while mapping; before a place, the saved map only; once placed, this stretch's walls
    (orange) on the saved map's (grey): with the right T they overlap."""
    import cv2

    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    feed(a, seq, 0, 200)
    assert a.view_jpg is not None                                  # a new home: the chunk is the map
    a.save()
    b = SlamShadow(cfg, "flat", "run2", log=lambda m: None)
    feed(b, seq, 0, 1, driving=False)
    b._update_view()

    def colours(jpg):
        """(grey-ish, orange-ish) pixel masks (JPEG's chroma subsampling washes 2 px dots out: loose tests)."""
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR).astype(int)
        b, g, r = img[..., 0], img[..., 1], img[..., 2]
        grey = (r < 215) & (np.abs(r - b) < 25) & (np.abs(r - g) < 25)
        orange = (r - b > 50) & (r > 150)
        return grey, orange

    grey, orange = colours(b.view_jpg)
    assert grey.sum() > 100 and orange.sum() < 10                   # not placed: the saved map only
    monkeypatch.setattr(places, "relocalise_views", lambda *a, **k: places.PlaceResult(
        True, "ok", tuple(seq.odom[0]), votes=6, cluster=6, entries=[], all_votes=[]))
    b.begin_look(tuple(seq.odom[0]))
    feed(b, seq, 0, 200)
    b.end_look()
    b._update_view()
    map_only = grey
    grey, orange = colours(b.view_jpg)
    assert orange.sum() > 100
    k = np.ones((7, 7), np.uint8)              # orange within ~3 px of the saved map's walls (drawn over them)
    near_grey = cv2.dilate(map_only.astype(np.uint8), k).astype(bool)
    assert (orange & near_grey).sum() > 0.7 * orange.sum()


def test_the_saved_map_is_drawn_at_launch(tmp_path, seq):
    """Beta base 2026-11-30: a run launched on a saved map showed no grey map and no goal button (view_frame)
    until its first drive: idle frames never reach the redraw. Now drawn once when the saved map is loaded."""
    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    feed(a, seq, 0, 200)
    a.save()
    b = SlamShadow(cfg, "flat", "run2", log=lambda m: None)   # no frame fed: launched, idle
    assert b.view_jpg is not None and b.view_frame is not None
    assert SlamShadow(cfg, "other", "run3", log=lambda m: None).view_jpg is None   # new map: nothing to show yet


def test_saved_images_follow_the_loop_corrections(tmp_path, seq):
    """2026-11-24: the keyframe images were saved at their odometry poses while the submaps were loop-corrected
    (a 33 min run: up to 1.6 m apart). Each image is moved by the front end's correction at its frame."""
    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    gray = np.full((36, 64), 128, np.uint8)
    for i in range(80):
        a.step(seq.t[i], tuple(seq.odom[i]), seq.scan(i), seq.cam_h[i], 0.0, gray, True)
    c = a.chunk
    assert len(c.db) >= 2 and len(c.kf_frames) == len(c.db)
    n = len(c.fe.times())
    corr = np.zeros((n, 3))
    corr[:, 1] = np.arange(n) * 0.01          # a correction growing along the path (as a loop bends it)
    c.fe.corrections = lambda: corr
    m = c.as_map((0.0, 0.0, 0.0))
    for k in range(len(c.db)):
        d = np.asarray(m.places.poses[k]) - np.asarray(c.db.poses[k]) - [0, 0.01 * c.kf_frames[k], 0]
        d[2] = wrap(d[2])
        assert np.allclose(d, 0, atol=1e-9)


def test_the_picture_grows_to_show_a_chunk_off_the_saved_map():
    from navette.runtime.slam_view import ORANGE, ROBOT, SlamView

    v = SlamView(np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]))
    chunk = np.array([[8.0, 9.0], [9.0, 9.0], [9.0, 10.0]])   # 7 m away: a misplaced stretch
    img = v.draw(chunk, (9.5, 9.5, 0.0))
    assert (img == ORANGE).all(-1).sum() >= 3 * 4 and (img == ROBOT).all(-1).any()
    assert max(img.shape[:2]) <= 480 + 40 + 1                   # still the page's size: the scale changed
    inside = v.draw(np.array([[1.0, 1.0]]), (1.0, 1.0, 0.0))   # back inside: the frame is kept
    assert inside.shape == img.shape


def test_not_relocalised_is_saved_apart(tmp_path, seq, monkeypatch):
    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    feed(a, seq, 0, 200)
    a.save()
    b = SlamShadow(cfg, "flat", "run2", log=lambda m: None)
    b.begin_look((0.0, 0.0, 0.0))
    monkeypatch.setattr(places, "relocalise_views",
                        lambda *a, **k: places.PlaceResult(False, "1 agreeing views < 4", votes=1, cluster=1))
    b.end_look()
    assert b.needs_reloc() and b.status.startswith("not relocalised")
    feed(b, seq, 0, 100)
    written = b.save()
    assert len(written) == 1 and ".unmerged-" in written[0]
    assert len(mapstore.load(str(tmp_path / "maps" / "flat.npz"), b.vocab).submaps) == \
        len(mapstore.load(str(tmp_path / "maps" / "flat.npz"), a.vocab).submaps)   # the home map untouched


def lift_samples(t0, dur=4.0, g=9.742, hz=100.0):
    return [(t, (0, 0, 0), (0.0, 0.0, g + 2.0 * math.sin(2 * math.pi * (t - t0) / dur * 2)))
            for t in np.arange(t0, t0 + dur, 1 / hz)]


def test_a_handling_starts_a_new_chunk_to_relocalise(tmp_path, seq):
    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    a.add_imu([(t, (0, 0, 0), (0.0, 0.0, 9.742)) for t in np.arange(0.0, 10.0, 0.01)])
    feed(a, seq, 0, 150)
    assert not a.needs_reloc()
    a.add_imu(lift_samples(20.0))
    a.add_imu([(t, (0, 0, 0), (0.0, 0.0, 9.742)) for t in np.arange(24.0, 30.0, 0.01)])
    assert a.needs_reloc()                       # before the worker processed it (needs_reloc never waits)
    feed(a, seq, 150, 250)
    assert len(a.chunks) == 2 and a.has_reference() and a.needs_reloc()   # the first chunk is the reference
    written = a.save()   # chunk 1 (T known) is the map, chunk 2 apart
    assert any(p.endswith("flat.npz") for p in written) and any(".unmerged-" in p for p in written)


def test_idle_frames_and_handling_before_any_drive_keep_the_first_run_the_map(tmp_path, seq):
    """Robot test 2026-11-22: the robot was placed (handled) before the first START; the idle frames must not
    become a chunk, and the run must still become the home map."""
    cfg = slam_cfg(tmp_path)
    a = SlamShadow(cfg, "flat", "run1", log=lambda m: None)
    feed(a, seq, 0, 50, driving=False)                 # idle before START: not mapped
    assert a.chunk.frames == 0
    a.add_imu([(t, (0, 0, 0), (0.0, 0.0, 9.742)) for t in np.arange(0.0, 10.0, 0.01)])
    a.add_imu(lift_samples(20.0))
    a.add_imu([(t, (0, 0, 0), (0.0, 0.0, 9.742)) for t in np.arange(24.0, 30.0, 0.01)])
    assert not a.needs_reloc() and len(a.chunks) == 1 and a.chunk.T == (0.0, 0.0, 0.0)
    feed(a, seq, 50, 250)
    assert a.save() == [str(tmp_path / "maps" / "flat.npz")]


class Nav:
    def __init__(self):
        self.steps, self.observed = 0, 0

    def step(self, *a):
        self.steps += 1
        return loop.NavOut(0.1, 0.0, 0.1, 0.0, "DRIVE", False)

    def observe(self, *a):
        self.observed += 1


def test_reloc_look_turns_then_hands_over(tmp_path):
    cfg = slam_cfg(tmp_path)
    driving = [False]
    calls = []

    class Shadow:
        relocalising = False

        def begin_look(self, pose):
            calls.append(("begin", tuple(pose)))

        def request_end_look(self):  # the relocalisation takes time: the wrapper holds meanwhile
            self.relocalising = True
            calls.append(("end",))

    shadow = Shadow()

    nav = Nav()
    look = RelocLook(nav, shadow, cfg, lambda: driving[0])
    out = look.step(0.0, 0.1, (0, 0, 0.0), None, 0.3, 0, 0, 0, 0)
    assert (out.v, out.w, out.state) == (0.0, 0.0, "RELOC") and calls == []    # standing up: hold
    driving[0] = True
    th, t, n = 0.3, 1.0, 0
    while not look.done:
        out = look.step(t, 0.1, (0, 0, th), None, 0.3, 0, 0, 0, 0)
        if not look.done:
            assert out.w == cfg.slam.look_w and out.v == 0.0
        th += 0.04
        t += 0.1
        n += 1
    assert calls == [("begin", (0, 0, 0.3)), ("end",)]                    # relocalising in the worker
    out = look.step(t, 0.1, (0, 0, th), None, 0.3, 0, 0, 0, 0)
    assert (out.v, out.w, out.state) == (0.0, 0.0, "RELOC") and nav.steps == 0   # holds, outputs keep coming
    shadow.relocalising = False
    assert abs(n * 0.04 - math.radians(cfg.slam.look_deg)) < 0.1 and nav.observed >= n - 1 and nav.steps == 0
    look.step(t, 0.1, (0, 0, th), None, 0.3, 0, 0, 0, 0)
    assert nav.steps == 1                                                  # the navigator drives now


def test_the_loop_with_slam_on_saves_a_map(tmp_path):
    """loop.run on the fake robot with a SlamShadow: START, drive, STOP, exit -> a home map."""
    cfg = fake_config().replace("slam", enabled=True, maps_dir=str(tmp_path / "maps"))
    world = FakeWorld(wall_x=3.0)
    robot, navs, logs, ctrls = FakeRobot(world), [], [], []
    sh = SlamShadow(cfg, "flat", "run", log=logs.append, threaded=True)
    stop = threading.Event()
    out = tmp_path / "run"
    out.mkdir()

    def make_navigator(odometry, behaviour="explore"):
        navs.append(FakeNavigator(odometry, v=0.3, stop_m=1.0))
        return navs[-1]

    th = threading.Thread(target=loop.run, daemon=True, args=(robot, cfg, str(out), stop, make_navigator, FakeUpFilter),
                          kwargs={"on_controller": ctrls.append, "log": logs.append, "slam": sh})
    th.start()
    t_end = time.monotonic() + 5
    while not (ctrls and navs and navs[0].steps):
        assert time.monotonic() < t_end, logs
        time.sleep(0.01)
    ctrls[0].start()
    t_end = time.monotonic() + 20
    while not (ctrls[0].state == ctl.DRIVING and world.x > 1.0):
        assert time.monotonic() < t_end and th.is_alive(), logs
        time.sleep(0.02)
    stop.set()
    th.join(8)
    assert not th.is_alive()
    assert os.path.exists(tmp_path / "maps" / "flat.npz"), logs
    assert sum(c.frames for c in sh.chunks) > 10 and any("slam: saved" in m for m in logs)
    assert json.load(open(out / "meta.json"))["args"]["behaviour"]


def test_the_relocalise_mode_turns_relocalises_and_stops(tmp_path):
    """The page's START with mode relocalise: the turn in place (RelocLook), the relocalisation (here: no
    reference, so not placed), then the robot stops by itself; the steps say the mode."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    import csv

    from fastapi.testclient import TestClient

    from navette.runtime import page

    cfg = fake_config().replace("slam", enabled=True, maps_dir=str(tmp_path / "maps"), look_deg=60.0)
    world = FakeWorld(wall_x=3.0)
    robot, navs, logs, ctrls = FakeRobot(world), [], [], []
    sh = SlamShadow(cfg, "flat", "run", log=logs.append, threaded=True)
    stop, app = threading.Event(), page.new_app()
    out = tmp_path / "run"
    out.mkdir()

    def make_navigator(odometry, behaviour="explore"):
        navs.append((behaviour, FakeNavigator(odometry, v=0.3, stop_m=1.0)))
        return navs[-1][1]

    th = threading.Thread(target=loop.run, daemon=True, args=(robot, cfg, str(out), stop, make_navigator, FakeUpFilter),
                          kwargs={"on_controller": ctrls.append, "log": logs.append, "slam": sh, "web_app": app})
    th.start()
    t_end = time.monotonic() + 5
    while not (ctrls and navs and navs[0][1].steps):
        assert time.monotonic() < t_end, logs
        time.sleep(0.01)
    c = TestClient(app)
    assert c.get("/api/status").json()["modes"] == ["explore", "relocalise", "goto", "teleop"]
    assert c.post("/api/start", json={"mode": "relocalise"}).json()["ok"]
    t_end = time.monotonic() + 20
    while not (ctrls[0].state == ctl.IDLE and ctrls[0].reason):
        assert time.monotonic() < t_end and th.is_alive(), logs
        time.sleep(0.02)
    assert ctrls[0].reason == "exploration finished" and world.x < 0.05  # turned in place only, then stopped
    assert navs[-1][0] == "explore" and any("relocalisation: no reference" in m or "slam:" in m for m in logs)
    stop.set()
    th.join(8)
    with open(out / "steps.csv") as f:
        modes = {r["mode"] for r in csv.DictReader(f) if r["ctrl"] != "IDLE"}
    assert modes == {"relocalise"}


def test_a_goto_navigator_has_its_goal_from_its_first_step(tmp_path):
    """Robot 1, 2026-11-28: the goal was given only once the base drove; the navigator's steps while it got ready
    (2.4 s) explored, found the run's exploration over and began its last look, then finished. Every step of a
    goto START's navigator now has the goal, while STARTING too."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from navette.runtime import page

    class GoalNavigator(FakeNavigator):
        goal_state = "going"

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.goal, self.goal_at_step = None, []

        def set_goal(self, x, y, theta):
            self.goal = (x, y, theta)

        def step(self, *a):
            self.goal_at_step.append(self.goal is not None)
            return super().step(*a)

    cfg = fake_config().replace("slam", enabled=True, maps_dir=str(tmp_path / "maps"))
    world = FakeWorld(wall_x=3.0)
    robot, navs, logs, ctrls = FakeRobot(world), [], [], []
    robot.base.start_s = 1.0  # the base takes a while to get ready: STARTING for 1 s
    sh = SlamShadow(cfg, "flat", "run", log=logs.append, threaded=True)  # no saved map: placed (T = 0)
    stop, app = threading.Event(), page.new_app()
    out = tmp_path / "run"
    out.mkdir()

    def make_navigator(odometry, behaviour="explore"):
        navs.append(GoalNavigator(odometry, v=0.3, stop_m=1.0))
        return navs[-1]

    th = threading.Thread(target=loop.run, daemon=True, args=(robot, cfg, str(out), stop, make_navigator, FakeUpFilter),
                          kwargs={"on_controller": ctrls.append, "log": logs.append, "slam": sh, "web_app": app})
    th.start()
    t_end = time.monotonic() + 5
    while not (ctrls and navs and navs[0].steps):
        assert time.monotonic() < t_end, logs
        time.sleep(0.01)
    c = TestClient(app)
    assert c.post("/api/goal", json={"x": 2.0, "y": 0.0, "theta": 0.0}).json()["ok"]
    assert c.post("/api/start", json={"mode": "goto"}).json()["ok"]
    t_end = time.monotonic() + 20
    while not (ctrls[0].state == ctl.DRIVING and len(navs) > 1 and len(navs[-1].steps) > 5):
        assert time.monotonic() < t_end and th.is_alive(), logs
        time.sleep(0.02)
    stop.set()
    th.join(8)
    goto_nav = navs[-1]
    assert goto_nav.goal_at_step and all(goto_nav.goal_at_step), goto_nav.goal_at_step[:10]


def test_place_keyframes_every_half_metre_and_every_view_while_turning():
    from navette.runtime.slam_shadow import place_keyframe

    assert place_keyframe(None, 0.0, 0, 0, 0.0, 30)
    last = (0.0, 0.0, 0.0, 0.0)
    assert not place_keyframe(last, 1.0, 0.3, 0, 0.0, 30)                    # 0.3 m
    assert place_keyframe(last, 1.0, 0.5, 0, 0.0, 30)                        # 0.5 m
    assert place_keyframe(last, 1.0, 0.0, 0, math.radians(31), 30)           # turned in place 31 deg
    assert not place_keyframe(last, 0.1, 0.0, 0, math.radians(31), 30)       # too soon
    # a 380 deg spin at 0.4 rad/s seen at 7.5 Hz: ~12-13 keyframes
    n, last = 0, None
    for k in range(int(math.radians(380) / 0.4 * 7.5)):
        t = k / 7.5
        cam = 0.4 * t
        if place_keyframe(last, t, 0.0, 0.0, cam, 30):
            n, last = n + 1, (t, 0.0, 0.0, cam)
    assert 12 <= n <= 14


def test_reference_has_every_located_chunk_and_inspection_files(tmp_path, seq, monkeypatch):
    """No saved map: chunk 0 is the map; after a handling, chunk 1 relocalises (T); after another, the reference of
    chunk 2's look holds chunk 0's and chunk 1's images (chunk 1's moved by its T). With out_dir, the look's views
    and votes and each chunk's map are written."""
    cfg = slam_cfg(tmp_path)
    out = tmp_path / "run"
    sh = SlamShadow(cfg, "flat", "run1", log=lambda m: None, out_dir=str(out))
    rng = np.random.default_rng(0)
    kp, d = np.zeros((10, 2), np.float32), rng.integers(0, 256, (10, 32), dtype=np.uint8)
    feed(sh, seq, 0, 60)
    sh.chunk.db.add((1.0, 0.0, 0.0), kp, d, tag=5.0)
    sh.chunk.kf_frames.append(sh.chunk.frames - 1)  # as _step: every image with its front-end frame

    def lift(t0):
        sh.add_imu([(t, (0, 0, 0), (0.0, 0.0, 9.742)) for t in np.arange(t0, t0 + 10.0, 0.01)])
        sh.add_imu(lift_samples(t0 + 10.0))
        sh.add_imu([(t, (0, 0, 0), (0.0, 0.0, 9.742)) for t in np.arange(t0 + 14.0, t0 + 20.0, 0.01)])

    lift(100.0)
    assert sh.needs_reloc()
    feed(sh, seq, 60, 61)                     # the worker's next step ends chunk 0
    assert len(sh.chunks) == 2 and len(sh.reference()) == 1
    T1 = (0.5, 0.0, math.pi / 2)
    sh.begin_look((0.0, 0.0, 0.0))
    gray = np.full((36, 64), 128, np.uint8)
    for k in range(3):
        sh.step(200.0 + k, (0.0, 0.0, math.radians(40 * k)), seq.scan(0), seq.cam_h[0], 0.0, gray, True)
    monkeypatch.setattr(places, "relocalise_views", lambda *a, **k: places.PlaceResult(
        True, "ok", T1, votes=1, cluster=1, entries=[0], all_votes=[(0.5, 0.0, math.pi / 2, 40.0, 0, 1)]))
    assert sh.end_look().accepted and np.allclose(sh.chunk.T, T1)
    look = out / "slam" / "look_1"
    v = json.load(open(look / "votes.json"))
    assert len(list(look.glob("view_*.jpg"))) == 3 and v["accepted"] and v["votes"][0]["entry_tag"] == 5.0
    feed(sh, seq, 61, 120)
    sh.chunk.db.add((1.0, 0.0, 0.0), kp, d, tag=7.0)
    sh.chunk.kf_frames.append(sh.chunk.frames - 1)
    lift(300.0)
    feed(sh, seq, 120, 121)
    ref = sh.reference()
    assert len(sh.chunks) == 3 and len(ref) == 2 and sorted(ref.tags) == [5.0, 7.0]
    assert np.allclose(ref.poses[1], (0.5, 1.0, math.pi / 2))   # chunk 1's (1, 0, 0) moved by T1
    sh.save()
    metas = [mapstore.load(str(out / "slam" / f"chunk_{k}.npz")).meta for k in range(3)]
    assert metas[0]["T"] == [0.0, 0.0, 0.0] and np.allclose(metas[1]["T"], T1) and metas[2]["T"] is None

