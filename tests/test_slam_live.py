"""SLAM live (navette.runtime.slam_live, [slam] live): the navigator's pose and map follow the SLAM's loop
closures. Correction lookup, keyframe re-posing, the rebuild on a copy and its swap, START and chunks, the drift
scenario (the live map ends as the batch-corrected one, nearer the truth than odometry's), and the loop."""
import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")

from navette import OccupancyGrid  # noqa: E402
from navette.runtime import loop  # noqa: E402
from navette.runtime import controller as ctl  # noqa: E402
from navette.runtime.slam_live import Correction, SlamLive, moved  # noqa: E402
from navette.runtime.slam_shadow import SlamShadow  # noqa: E402
from navette.slam.metrics import compose, wrap  # noqa: E402
from navette.testing.fakes import FakeNavigator, FakeRobot, FakeUpFilter, FakeWorld  # noqa: E402

from sim_slam import START, scenario, world  # noqa: E402
from test_runtime_loop import fake_config  # noqa: E402
from test_slam_shadow import slam_cfg  # noqa: E402


def test_correction_at_the_nearest_frame():
    c = Correction(0, 1, [0.0, 1.0, 2.0], [(0, 0, 0), (1, 0, 0), (2, 0, 0)])
    assert np.allclose(c.at([-5.0, 0.4, 0.6, 1.5001, 9.0])[:, 0], [0, 0, 1, 2, 2])
    one = Correction(0, 1, [3.0], [(1, 2, 0.5)])
    assert np.allclose(one.at([0.0, 5.0]), [(1, 2, 0.5)] * 2)


def test_moved_replaces_the_held_correction_by_the_new_one():
    """A keyframe at t holds H(t) o q; moved gives C(t) o q (both by the frame nearest t)."""
    q = np.array([[1.0, 0.5, 0.3], [2.0, -1.0, -0.2]])
    T1, T2 = np.array([0.2, -0.1, 0.05]), np.array([-0.3, 0.4, -0.1])
    held = Correction(0, 1, [0.0, 6.0], [np.zeros(3), T1])     # t = 2 -> frame 0, t = 7 -> frame 6
    times = np.array([2.0, 7.0])
    poses = np.array([q[0], compose(T1, q[1])])
    C = Correction(0, 2, [0.0, 10.0], [T2, T2 + [0.1, 0, 0]])  # t = 2 -> frame 0, t = 7 -> frame 10
    out = moved(C, held, times, poses)
    assert np.allclose(out, [compose(T2, q[0]), compose(T2 + [0.1, 0, 0], q[1])])
    assert moved(C, held, [], np.zeros((0, 3))).shape == (0, 3)


class Shadow:
    """The SlamShadow attributes SlamLive reads."""

    def __init__(self):
        self.correction, self.chunks = None, [object()]


def wait_rebuild(live):
    if live.job is not None:
        live.job["thread"].join(10)


def test_rebuild_on_a_copy_then_swap_with_the_keyframes_taken_meanwhile():
    """A new correction: the pose stays on the old one while the copy is rebuilt (the map and the pose change
    together); the keyframes taken meanwhile are moved too; after the swap, every keyframe is C o its odometry."""
    from test_occupancy_grid import WALL, scan

    sh, logs = Shadow(), []
    live = SlamLive(sh, log=logs.append)
    nav = SimpleNamespace(grid=OccupancyGrid(size_m=10))
    odoms = [(0.1 * k, 0.0, 0.02 * k) for k in range(12)]
    for k in range(6):
        p = live.pose(float(k), odoms[k])
        assert p == pytest.approx(odoms[k])  # no correction yet: the odometry
        nav.grid.update(float(k), p, scan(WALL), force=True)
        live.poll(nav)
    T = np.array([0.3, -0.2, math.radians(10)])
    sh.correction = Correction(0, 1, np.arange(12.0), np.repeat(T[None], 12, 0))
    live.poll(nav)                              # the rebuild starts
    assert live.job is not None
    wait_rebuild(live)
    for k in range(6, 9):                       # the navigator goes on meanwhile, on the old correction
        p = live.pose(float(k), odoms[k])
        assert p == pytest.approx(odoms[k])
        nav.grid.update(float(k), p, scan(WALL), force=True)
    live.poll(nav)                              # the swap
    assert live.job is None and live.applied == (0, 1) and "corrected" in live.status
    expect = compose(np.repeat(T[None], 9, 0), np.array(odoms[:9]))
    assert np.allclose(nav.grid.keyframes, expect)
    full = nav.grid.copy()
    full.replay()
    assert np.array_equal(full.log_odds, nav.grid.log_odds)
    assert live.pose(9.0, odoms[9]) == pytest.approx(tuple(compose(T, np.array(odoms[9]))))
    assert any("loop 1 of chunk 0" in m for m in logs)
    live.poll(nav)                              # the same correction again: nothing to do
    assert live.job is None


def test_start_takes_the_latest_correction_and_ignores_older_chunks():
    sh = Shadow()
    T = (0.5, 0.0, 0.0)
    sh.correction = Correction(0, 3, [0.0, 1.0], [T, T])
    live = SlamLive(sh, log=lambda m: None)
    live.pose(1.0, (0.0, 0.0, 0.0))
    sh.chunks.append(object())                  # a handling: chunk 1, current at the next START
    live.start()
    assert live.pose(2.0, (1.0, 0.0, 0.0)) == (1.0, 0.0, 0.0)  # chunk 0's correction is not this chunk's
    nav = SimpleNamespace(grid=None)
    live.poll(nav)
    assert live.applied is None                 # chunk 0's (older than START): ignored
    sh.correction = Correction(1, 1, [2.5, 3.0], [(0.0, 1.0, 0.0)] * 2)
    live.poll(nav)                              # chunk 1's, begun after START: taken
    assert live.applied == (1, 1) and live.pose(3.0, (1.0, 0.0, 0.0)) == pytest.approx((1.0, 1.0, 0.0))
    live.start()                                # STOP / START in the same chunk: no jump
    assert live.pose(4.0, (1.0, 0.0, 0.0)) == pytest.approx((1.0, 1.0, 0.0))


def test_a_start_that_keeps_the_map_keeps_the_correction_its_keyframes_hold():
    """start(keep=True) (runtime.loop.keep_live_map gave the new navigator the old grid): the held correction,
    per frame, stays the one of the keyframes, and a new loop closure is still taken once."""
    sh = Shadow()
    live = SlamLive(sh, log=lambda m: None)
    C1 = Correction(0, 1, [0.0, 1.0], [(0.0, 0.0, 0.0), (0.5, 0.0, 0.1)])
    sh.correction = C1
    live.poll(SimpleNamespace(grid=None))       # applied: the held correction is C1, per frame
    assert live.held is C1
    live.start(keep=True)
    assert live.held is C1 and live.applied == (0, 1)
    sh.correction = Correction(0, 2, [0.0, 1.0], [(0.0, 0.0, 0.0), (0.6, 0.0, 0.1)])
    live.poll(SimpleNamespace(grid=None))
    assert live.applied == (0, 2)


def wall_distance(pts, walls):
    """Distance of each point (N, 2) to the nearest wall segment (M, 4)."""
    a, b = walls[None, :, :2], walls[None, :, 2:]
    e = b - a
    u = np.clip(np.sum((pts[:, None] - a) * e, -1) / np.sum(e * e, -1), 0, 1)
    return np.min(np.hypot(*(a + u[..., None] * e - pts[:, None]).transpose(2, 0, 1)), axis=1)


def obstacle_error(grid):
    """Median distance (m) of the grid's obstacle cells to the true walls (odom -> world: the start pose)."""
    obst, _ = grid.masks()
    pts = grid.centres(np.argwhere(obst).astype(np.int64))
    world_pts = compose(np.broadcast_to(np.array(START), (len(pts), 3)), np.column_stack([pts, np.zeros(len(pts))]))
    return float(np.median(wall_distance(world_pts[:, :2], world())))


def test_drift_scenario_the_live_map_is_the_corrected_one(tmp_path):
    """Twice around the scenario's loop with drifting odometry: the shadow closes loops; the navigator's grid fed
    through SlamLive ends with every keyframe at the shadow's corrected pose (as an offline batch correction),
    and its walls nearer the true ones than a grid fed the raw odometry."""
    seq = scenario(seed=0, loops=2)
    sh = SlamShadow(slam_cfg(tmp_path, live=True), "flat", "run", log=lambda m: None)
    live = SlamLive(sh, log=lambda m: None)
    nav = SimpleNamespace(grid=OccupancyGrid(size_m=12))
    raw = OccupancyGrid(size_m=12)
    job_at, swaps = None, 0
    for i in range(len(seq)):
        t, odom, s = seq.t[i], tuple(seq.odom[i]), seq.navette_scan(i)
        nav.grid.update(t, live.pose(t, odom), s, h=seq.cam_h[i])
        raw.update(t, odom, s, h=seq.cam_h[i])
        sh.step(t, odom, seq.scan(i), seq.cam_h[i], 0.0, None, True)
        if live.job is not None and i >= job_at + 3:  # 3 frames taken during each rebuild (the tail)
            wait_rebuild(live)
        before, job = live.applied, live.job
        live.poll(nav)
        swaps += live.applied != before
        if live.job is not None and live.job is not job:
            job_at = i
    while live.job is not None or live.applied != (sh.correction.chunk, sh.correction.version):  # the last one
        wait_rebuild(live)
        live.poll(nav)
    fe = sh.chunk.fe
    assert fe.stats()["accepted"] >= 2 and swaps >= 2
    # every keyframe at the shadow's final corrected pose (keyframes are frames of the chunk here)
    idx = np.searchsorted(fe.times(), nav.grid.keyframe_times)
    d = np.array(nav.grid.keyframes) - fe.scan_poses()[idx]
    d[:, 2] = wrap(d[:, 2])
    assert np.abs(d).max() < 1e-6, np.abs(d).max(axis=0)
    e_live, e_raw = obstacle_error(nav.grid), obstacle_error(raw)
    print(f"\nwalls: median error {e_raw:.3f} m (odometry) -> {e_live:.3f} m (live)")
    assert e_live < 0.7 * e_raw


def test_the_loop_with_slam_live_moves_the_pose_with_a_correction(tmp_path):
    """loop.run on the fake robot, [slam] live: a correction published by the shadow moves the navigator's pose
    (the fake navigator has no map: the pose alone), the page's line says so; the shadow keeps the odometry."""
    cfg = fake_config().replace("slam", enabled=True, live=True, maps_dir=str(tmp_path / "maps"))
    world_, navs, logs, ctrls = FakeWorld(wall_x=3.0), [], [], []
    robot = FakeRobot(world_)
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
    while not (ctrls[0].state == ctl.DRIVING and world_.x > 0.5):
        assert time.monotonic() < t_end and th.is_alive(), logs
        time.sleep(0.02)
    sh.correction = Correction(0, 1, [0.0], [(0.0, 2.0, 0.0)])  # as the worker publishes it
    t_end = time.monotonic() + 5
    while not any("slam live" in m for m in logs):
        assert time.monotonic() < t_end and th.is_alive(), logs
        time.sleep(0.02)
    n = len(navs[-1].steps)
    t_end = time.monotonic() + 5
    while len(navs[-1].steps) < n + 3:
        assert time.monotonic() < t_end and th.is_alive(), logs
        time.sleep(0.02)
    stop.set()
    th.join(8)
    assert not th.is_alive()
    ys = [s[2][1] for s in navs[-1].steps]
    assert abs(ys[0]) < 1e-6 and abs(ys[-1] - 2.0) < 1e-6   # the corrected pose: y + 2 m
    assert all(abs(o[1]) < 1e-6 for o in sh.chunks[0].fe.odometry())  # the shadow: odometry, uncorrected
