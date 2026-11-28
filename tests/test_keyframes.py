"""Keyframe recording (--record keyframes): the selector, the loop calling Camera.save, the Reachy camera's
save and disk guard, the command line and the replay refusing a keyframes run."""
import json
import math
import threading
import time

import numpy as np
import pytest

from navette.runtime import cli
from navette.runtime import controller as ctl
from navette.runtime import loop
from navette.runtime.keyframes import KeyframeSelector, heading_diff_deg
from navette.testing.fakes import FakeNavigator, FakeRobot, FakeUpFilter, FakeWorld

from test_runtime_loop import fake_config


def drive(sel, t0, t1, hz, pose_at):
    """Times of the frames sel keeps between t0 and t1 at hz, pose_at(t) -> (x, y, heading rad)."""
    return [t for t in np.arange(t0, t1, 1.0 / hz) if sel.want(t, pose_at(t))]


def test_heading_diff_wraps():
    assert heading_diff_deg(10, 350) == pytest.approx(20)
    assert heading_diff_deg(350, 10) == pytest.approx(-20)


def test_straight_drive_keeps_a_frame_every_half_metre():
    sel = KeyframeSelector()
    kept = drive(sel, 0.0, 20.0, 8.0, lambda t: (0.15 * t, 0.0, 0.0))  # 3 m at 0.15 m/s
    assert kept[0] == 0.0  # the first frame
    gaps = np.diff([0.15 * t for t in kept])
    # 0, 0.51, ..., 2.53 m (the next one would be past 3 m)
    assert len(kept) == 6 and all(0.5 <= g < 0.5 + 0.15 / 8 + 1e-9 for g in gaps)
    assert sel.n == len(kept)


def test_no_frame_while_turning_in_place_then_one_after_the_turn():
    sel = KeyframeSelector()
    assert sel.want(0.0, (0.0, 0.0, 0.0))
    # in-place turn of 90 deg at 25 deg/s: nothing kept, although the heading changed by > 20 deg
    turn = drive(sel, 0.125, 3.6, 8.0, lambda t: (0.0, 0.0, math.radians(25.0 * t)))
    assert turn == []
    # stopped at 90 deg: the first still frame is kept (turned 90 deg since the last kept), then none
    still = drive(sel, 3.6, 6.0, 8.0, lambda t: (0.0, 0.0, math.radians(90.0)))
    assert len(still) == 1 and still[0] == pytest.approx(3.725)


def test_slow_arc_is_kept_and_the_gap_is_respected():
    sel = KeyframeSelector()
    # an arc at 5 deg/s (below the 10 deg/s limit): kept on the heading change every 20 deg = 4 s
    kept = drive(sel, 0.0, 13.0, 8.0, lambda t: (0.0, 0.0, math.radians(5.0 * t)))
    assert len(kept) == 4 and np.diff(kept) == pytest.approx([4.0] * 3, abs=0.13)
    # big jumps of pose between frames: still at most one frame per 1.5 s
    sel = KeyframeSelector()
    kept = drive(sel, 0.0, 6.0, 8.0, lambda t: (1.0 * t, 0.0, 0.0))
    assert np.diff(kept) == pytest.approx([1.5] * (len(kept) - 1), abs=0.13)


def test_same_time_twice_is_not_kept():
    sel = KeyframeSelector()
    assert sel.want(1.0, (0.0, 0.0, 0.0))
    assert not sel.want(1.0, (5.0, 0.0, 0.0))


class SavingRobot(FakeRobot):
    """FakeRobot whose camera has save(): the frames the loop keeps, with where they were taken."""

    def __init__(self, world):
        super().__init__(world)
        self.saved = []
        self.camera.save = lambda frame: self.saved.append((frame.index, frame.truth))


def test_loop_saves_the_keyframes_through_the_camera(tmp_path):
    world = FakeWorld(wall_x=3.0)
    robot, navs, ctrls, logs = SavingRobot(world), [], [], []
    stop_event = threading.Event()

    def make_navigator(odometry, behaviour="explore"):
        navs.append(FakeNavigator(odometry, v=0.3, stop_m=1.0))
        return navs[-1]

    sel = KeyframeSelector()
    th = threading.Thread(target=loop.run, daemon=True, args=(robot, fake_config(), str(tmp_path), stop_event,
                                                             make_navigator, FakeUpFilter),
                          kwargs={"on_controller": ctrls.append, "log": logs.append, "keyframes": sel})
    th.start()
    t_end = time.monotonic() + 5
    while not (ctrls and navs and navs[0].steps):
        assert time.monotonic() < t_end, logs
        time.sleep(0.01)
    ctrls[0].start()
    t_end = time.monotonic() + 20
    while not (ctrls[0].state == ctl.DRIVING and world.x > 0.3 and world.v == 0.0):  # driven, stopped at the wall
        assert time.monotonic() < t_end and th.is_alive(), logs
        time.sleep(0.02)
    stop_event.set()
    th.join(8)
    xs = [truth[0] for _, truth in robot.saved]
    assert len(xs) >= 3 and xs[0] < 0.1  # the first DRIVING frame (none before START), then every >= 0.5 m
    assert all(d >= 0.5 - 0.02 for d in np.diff(xs))  # 0.02: the pose read at the frame (fake base, no lag)
    meta = json.load(open(tmp_path / "meta.json"))
    assert meta["record"] == "keyframes" and meta["keyframes"] == len(robot.saved) == sel.n


def test_loop_without_keyframes_records_all(tmp_path):
    from test_runtime_loop import Run

    r = Run(tmp_path, FakeWorld())
    _, _, meta = r.end()
    assert meta["record"] == "all" and "keyframes" not in meta


# ------------------------------------------------------------------ the Reachy camera's save and disk guard

class Frame:
    def __init__(self, index, t, image):
        self.index, self.t, self.image = index, t, image


def reachy_camera(tmp_path, monkeypatch, free, save_all=False):
    pytest.importorskip("cv2")
    from navette.robots.reachy_poussah import robot as rr

    monkeypatch.setattr(rr, "free_gb", lambda path: free[0])
    logs = []
    cam = rr.ReachyCamera(None, None, None, None, None, str(tmp_path), 0.05, save_all=save_all, log=logs.append)
    return rr, cam, logs


def test_reachy_camera_saves_kept_frames_with_their_arrival_time(tmp_path, monkeypatch):
    rr, cam, logs = reachy_camera(tmp_path, monkeypatch, [50.0])
    img = np.zeros((36, 64, 3), np.uint8)
    cam.save(Frame(7, 12.0, img))
    cam.close()
    assert (tmp_path / "frames" / "000007.jpg").exists() and logs == []
    rows = (tmp_path / "frames.csv").read_text().splitlines()
    assert rows == ["idx,t", "7,12.050000"]  # arrival = capture + the camera's lag, as frames.csv has it


def test_reachy_camera_stops_saving_when_the_disk_is_nearly_full(tmp_path, monkeypatch):
    from navette.robots.reachy_poussah import robot as rr

    monkeypatch.setattr(rr, "MAX_PENDING_FRAMES", 1000)  # saved faster than written here: none dropped
    free = [50.0]
    rr, cam, logs = reachy_camera(tmp_path, monkeypatch, free)
    img = np.zeros((36, 64, 3), np.uint8)
    free[0] = 0.5  # below MIN_FREE_GB: seen at the next check, every DISK_CHECK_EVERY frames
    for i in range(rr.DISK_CHECK_EVERY + 10):
        cam.save(Frame(i, float(i), img))
    cam.close()
    assert len(list((tmp_path / "frames").iterdir())) == rr.DISK_CHECK_EVERY
    assert cam.disk_full and len(logs) == 1 and "no longer saved" in logs[0]


def test_a_slow_disk_never_blocks_the_loop(tmp_path, monkeypatch):
    """The writer thread saves the frames: with the disk stuck, save() still returns at once, frames past
    MAX_PENDING_FRAMES are dropped (counted, logged once), the queued ones are written when it recovers."""
    import threading
    import time

    cv2 = pytest.importorskip("cv2")
    rr, cam, logs = reachy_camera(tmp_path, monkeypatch, [50.0])
    stuck = threading.Event()
    real = cv2.imwrite
    monkeypatch.setattr(cv2, "imwrite", lambda *a, **k: stuck.wait() and real(*a, **k))
    img = np.zeros((36, 64, 3), np.uint8)
    n = rr.MAX_PENDING_FRAMES + 10
    t0 = time.perf_counter()
    for i in range(n):
        cam.save(Frame(i, float(i), img))
    assert time.perf_counter() - t0 < 0.5
    assert 9 <= cam.dropped <= 10 and len(logs) == 1 and "not keeping up" in logs[0]
    stuck.set()
    cam.close()
    assert len(list((tmp_path / "frames").iterdir())) == n - cam.dropped
    assert len((tmp_path / "frames.csv").read_text().splitlines()) == 1 + n - cam.dropped


def test_reachy_camera_checks_the_disk_at_start(tmp_path, monkeypatch):
    rr, cam, logs = reachy_camera(tmp_path, monkeypatch, [0.2])
    cam.save(Frame(0, 0.0, np.zeros((36, 64, 3), np.uint8)))
    cam.close()
    assert cam.disk_full and len(logs) == 1 and list((tmp_path / "frames").iterdir()) == []


# ------------------------------------------------------------------ command line

CLOSE_SCRIPT = """
import sys, time
from navette.runtime import cli

class Robot:
    def __init__(self, s):
        self.s = s
    def close(self):
        time.sleep(self.s)  # a shutdown step that does not return in time

cli.close_robot(Robot(float(sys.argv[1])), print, deadline_s=0.5)
time.sleep(1.0)  # the deadline, if left armed, would end the process here
print("exited normally")
"""


@pytest.mark.parametrize("close_s,hangs", [(0.05, False), (60.0, True)])
def test_a_hanging_robot_shutdown_is_cut_with_the_stacks_in_the_log(close_s, hangs):
    """close_robot: a shutdown stuck past its deadline prints every thread's stack and ends the process (exit
    code 1, within seconds, not the 60 s); one that returns in time disarms the deadline."""
    import subprocess
    import sys

    t0 = time.monotonic()
    r = subprocess.run([sys.executable, "-c", CLOSE_SCRIPT, str(close_s)], capture_output=True, text=True,
                       timeout=30)
    if hangs:
        assert r.returncode != 0 and time.monotonic() - t0 < 20
        assert "Timeout" in r.stderr and "close" in r.stderr and "exited normally" not in r.stdout
    else:
        assert r.returncode == 0 and "exited normally" in r.stdout

def test_record_option_and_the_replay_skips_a_keyframes_run(tmp_path, capsys):
    ap = cli.build_parser()
    assert ap.parse_args(["--robot", "r", "--out", "o"]).record == "all"
    assert ap.parse_args(["--robot", "r", "--out", "o", "--record", "keyframes"]).record == "keyframes"
    with pytest.raises(SystemExit):
        ap.parse_args(["--robot", "r", "--out", "o", "--record", "some"])
    run = tmp_path / "run"
    run.mkdir()
    assert not cli.recorded_keyframes_only(str(run))  # no meta.json: an old run, every frame
    (run / "meta.json").write_text(json.dumps({"record": "all"}))
    assert not cli.recorded_keyframes_only(str(run))
    (run / "meta.json").write_text(json.dumps({"record": "keyframes"}))
    assert cli.recorded_keyframes_only(str(run))
