"""The microduck adapter (navette.robots.microduck) against a fake duck: robotd's and mediad's sockets served by
this test (robot.state, head_imu.stream, robot.move with a dead-man, media.floorSubscribe), on this machine's
clock. The conformance suite passes on it, the legs are refused or given up whenever someone else holds them,
and the timing rules measured on the DVT are applied (the camera and the head IMU on one clock, robot.state
read state_lead_s earlier)."""
import json
import math
import os
import socket
import tempfile
import threading
import time

import numpy as np
import pytest

from navette import config
from navette.interfaces import DRIVING, FAULT, STOPPED, StartRefused
from navette.robots.microduck import lens
from navette.robots.microduck.duck import DuckClock
from navette.robots.microduck.robot import decode_mask, open_robot, qmat
from navette.testing import conformance as conf

ROBOT_TOML = os.path.join(os.path.dirname(__file__), "..", "robots", "microduck.toml")
# The DVT's camera, in the 320x192 mask's pixels (mediad's intrinsics, 2026-12-04).
DVT = {"fx": 173.9054057822202, "fy": 185.605577794647, "cx": 156.49351345182777, "cy": 96.59484274679535,
       "distortion": [-0.368607360841971, 0.13550162561831905, 0.00012682873881955374, 0.0008719998338708391,
                      -0.022368269599378002]}
W, H = 320, 192
PITCH_DOWN = math.radians(15)
CAM_POS = [0.065, 0.0, 0.123]


def quat_of(R):
    """Scalar-first quaternion of a rotation matrix."""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [w, x, y, z]


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# camera (OpenCV: x right, y down, z forward) in the trunk, looking ahead and pitched down
CV_IN_HEAD = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # columns: camera x, y, z in head axes
# the head IMU's sensor axes in the head: a tilted mount, as the chip on the face board
SENSOR_IN_HEAD = rot_y(math.radians(-20)) @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)


class FakeDuck:
    """robotd and mediad on two Unix sockets. The legs integrate the last robot.move twist; robotd's dead-man
    zeroes it 0.5 s after the last one. `pad` makes the pad hold the legs; `policy` is the gait's."""

    DEADMAN_S = 0.5

    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="duck", dir="/tmp")
        self.robot_path, self.media_path = os.path.join(self.dir, "r.sock"), os.path.join(self.dir, "m.sock")
        self.lock = threading.Lock()
        self.x = self.y = self.yaw = 0.0
        self.twist, self.twist_t, self.source = (0.0, 0.0), -1e9, None
        self.pad, self.policy, self.autonomous = False, "walk", False
        self.head_pitch = lambda t: 0.0  # extra head pitch (rad) at time t, on the true (camera) clock
        self.state_lead_s = 0.021
        self.moves = []
        self.heads = []  # (time, robot.head params)
        self.tof_beams = []  # robot.model's
        self.tof_pose = {"pos": [0.07, 0.0, 0.11], "quat": quat_of(rot_y(PITCH_DOWN))}
        self.head_yaw = 0.0  # measured: follows the last robot.head at once
        self.stop = threading.Event()
        self.servers = [self._serve(self.robot_path, self._robot_client), self._serve(self.media_path, self._media_client)]
        self.t_last = time.monotonic()
        threading.Thread(target=self._physics, daemon=True).start()

    def _serve(self, path, handler):
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(path)
        srv.listen(8)
        srv.settimeout(0.2)

        def accept():
            while not self.stop.is_set():
                try:
                    c, _ = srv.accept()
                except socket.timeout:
                    continue
                threading.Thread(target=handler, args=(c,), daemon=True).start()
            srv.close()

        threading.Thread(target=accept, daemon=True).start()
        return srv

    def close(self):
        self.stop.set()

    # -- the world
    def _physics(self):
        while not self.stop.is_set():
            time.sleep(0.005)
            now = time.monotonic()
            with self.lock:
                dt, self.t_last = now - self.t_last, now
                v, w = self.twist if now - self.twist_t < self.DEADMAN_S else (0.0, 0.0)
                self.x += v * math.cos(self.yaw) * dt
                self.y += v * math.sin(self.yaw) * dt
                self.yaw += w * dt

    def head_R(self, t):
        """Head axes in the trunk at time t."""
        return rot_y(PITCH_DOWN + self.head_pitch(t))

    def state(self):
        # robot.state stamped t describes the robot at t; the camera and the head IMU stamp what happened at t
        # state_lead_s later (as measured on the DVT), all on the duck's one clock
        now = time.monotonic()
        stamp = now
        R_head = self.head_R(now)
        with self.lock:
            live = now - self.twist_t < self.DEADMAN_S
            src = "padd" if self.pad else self.source
            limited = [] if (self.pad or live) else ["deadman"]
            return {"t": stamp, "t_ns": int(stamp * 1e9), "policy": self.policy,
                    "move": {"requested": [0, 0, 0], "applied": [0, 0, 0], "source": src, "limited_by": limited},
                    "safety": {"fallen": False, "gravity": [0, 0, -1.0]},
                    "odom": {"position": [self.x, self.y, 0.119], "yaw": self.yaw},
                    "head": [0.0, PITCH_DOWN, 0.0, 0.0], "autonomous": self.autonomous,
                    "joints": [0.0] * 7 + [self.head_yaw] + [0.0] * 7,
                    "frames": {"camera": {"pos": CAM_POS, "quat": quat_of(R_head @ CV_IN_HEAD)},
                               "head_imu": {"pos": [0.07, 0, 0.1], "quat": quat_of(R_head @ SENSOR_IN_HEAD)},
                               "tof": self.tof_pose}}

    # -- robotd
    def _robot_client(self, c):
        f = c.makefile("rb")
        for line in f:
            msg = json.loads(line)
            m = msg.get("method")
            if m == "hello":
                c.sendall((json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"api_version": 73}}) + "\n").encode())
            elif m == "robot.move":
                p = msg["params"]
                with self.lock:
                    self.moves.append((p["vx"], p["vyaw"]))
                    if not self.pad:
                        self.twist, self.twist_t, self.source = (p["vx"], p["vyaw"]), time.monotonic(), "navette"
            elif m == "robot.model":
                c.sendall((json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"tof_beams": self.tof_beams}})
                           + "\n").encode())
            elif m == "robot.head":
                with self.lock:
                    self.heads.append((time.monotonic(), msg["params"]))
                    self.head_yaw = msg["params"]["head_yaw"]
            elif m == "robot.subscribe":
                self._stream(c, 50, lambda: ("robot.state", self.state()))
                return
            elif m == "head_imu.stream":
                self._stream(c, 60, self._imu_sample)
                return

    def _imu_sample(self):
        now = time.monotonic()
        R_s = self.head_R(now - self.state_lead_s) @ SENSOR_IN_HEAD  # sensor axes in the trunk (the trunk stays level here)
        with self.lock:
            w = self.twist[1] if now - self.twist_t < self.DEADMAN_S else 0.0
        acc = R_s.T @ np.array([0, 0, 9.81])
        gyro = R_s.T @ np.array([0, 0, w])
        return "head_imu.frame", {"t_ns": int(now * 1e9), "gyro": gyro.tolist(), "accel": acc.tolist(),
                                  "quat": [1, 0, 0, 0], "seq": 0, "at_us": 0, "temp_c": 40.0}

    def _stream(self, c, hz, make):
        try:
            c.sendall((json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"accepted": True}}) + "\n").encode())
            while not self.stop.is_set():
                method, params = make()
                c.sendall((json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n").encode())
                time.sleep(1 / hz)
        except OSError:
            pass
        finally:
            c.close()

    # -- mediad
    def _media_client(self, c):
        line = c.makefile("rb").readline()
        assert json.loads(line)["method"] == "media.floorSubscribe"

        def look():
            mask = np.zeros((H, W), bool)
            mask[110:] = True  # the floor's lower part of the picture
            flat = mask.ravel()
            runs, cur, n = [], False, 0
            for v in flat:
                if v == cur:
                    n += 1
                else:
                    runs.append(n)
                    cur, n = v, 1
            runs.append(n)
            t = time.monotonic() - 0.005
            return "media.floorSeen", {"t_ns": int(t * 1e9), "width": W, "height": H, "runs": runs,
                                       "walkable": float(flat.mean()), "took_ms": 45.0, "intrinsics": DVT}

        self._stream(c, 10, look)


@pytest.fixture
def duck():
    d = FakeDuck()
    yield d
    d.close()


def open_duck(duck, **kw):
    cfg = config.load(ROBOT_TOML)
    cfg.adapter.update(robot_socket=duck.robot_path, media_socket=duck.media_path)
    return open_robot(cfg, None, log=lambda m: None, **kw)


# ------------------------------------------------------------------ pieces

def test_the_config_loads():
    cfg = config.load(ROBOT_TOML)
    assert cfg.robot.adapter == "navette.robots.microduck"
    assert cfg.adapter["state_lead_s"] == 0.021 and cfg.explore.look360_m == 0.0


def test_masks_decode_as_mediad_encodes_them():
    m = decode_mask(4, 2, [3, 2, 1, 2])  # not-walkable first
    assert m.tolist() == [[False, False, False, True], [True, False, True, True]]
    assert m.flags.c_contiguous and m.dtype == bool
    with pytest.raises(ValueError):
        decode_mask(4, 2, [3, 2])


def test_the_duck_lens_rays_match_opencv_inside_the_fold_and_keep_their_order_past_it():
    cv2 = pytest.importorskip("cv2")
    rays, low = lens.mask_rays(DVT, W, H), lens.mask_rays(DVT, W, H, 0.5)
    R, L = rays.reshape(H, W, 3), low.reshape(H, W, 3)
    assert np.isfinite(rays).all()
    assert (R[1:, :, 1] > R[:-1, :, 1]).all() and (R[:, 1:, 0] > R[:, :-1, 0]).all() and (L[..., 1] > R[..., 1]).all()
    K = np.array([[DVT["fx"], 0, DVT["cx"]], [0, DVT["fy"], DVT["cy"]], [0, 0, 1]])
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    ref = cv2.undistortPoints(np.stack([u.ravel(), v.ravel()], 1).astype(float)[:, None, :], K,
                              np.array(DVT["distortion"]), criteria=(3, 50, 1e-12))[:, 0, :]
    inside = np.hypot(rays[:, 0], rays[:, 1]) < 0.97 * lens.fold_radius(DVT["distortion"])
    assert inside.mean() > 0.9
    assert np.abs(ref[inside] - rays[inside, :2]).max() < 1e-4
    # past the fold OpenCV folds back (a top-left corner ray nearer the centre than its neighbour); ours does not
    assert np.hypot(*R[0, 0, :2]) > np.hypot(*R[1, 1, :2])


def test_the_clock_offset_is_the_fastest_delivery():
    t = [100.0]
    c = DuckClock(clock=lambda: t[0])
    c.observe(int(5.000e9), arrival=100.030)
    c.observe(int(5.020e9), arrival=100.035)  # delivered fast: 15 ms
    c.observe(int(5.040e9), arrival=100.080)
    assert c.offset == pytest.approx(95.015)
    assert c.local(int(5.040e9)) == pytest.approx(100.055) and c.local(int(5.040e9)) <= 100.080


# ------------------------------------------------------------------ the adapter on the fake duck

def test_the_fake_duck_passes_the_conformance_checks(duck):
    robot = open_duck(duck)
    try:
        cfg = config.load(ROBOT_TOML)
        conf.check_camera(robot.camera, max_offset_m=cfg.footprint.radius / 2)
        # up in the camera: the head pitched down 15 deg -> up is -y tilted toward -z
        up_c = CV_IN_HEAD.T @ rot_y(PITCH_DOWN).T @ np.array([0, 0, 1.0])
        conf.check_imu(robot.imu, up_c=up_c, duration_s=0.3)
        conf.check_base(robot.base, drive_s=0.5, deadman_s=1.0, stop_s=0.2)
    finally:
        robot.close()


def test_a_frame_is_posed_by_the_robot_state_of_its_capture(duck):
    """The camera stamps a picture state_lead_s after the robot.state that has the same head: the frame stamped t
    takes the head of the state stamped t - state_lead_s."""
    duck.head_pitch = lambda t: 0.2 * math.sin(2 * math.pi * 1.0 * t)  # the head nods at 1 Hz
    robot = open_duck(duck)
    try:
        errs = []
        t_end = time.monotonic() + 2.0
        while time.monotonic() < t_end:
            f = robot.camera.read()
            if f is None:
                continue
            # what the frame shows: the head state_lead_s before its stamp (same machine: the clock offset is the
            # delivery, a few ms at most)
            true_R = duck.head_R(f.t - duck.state_lead_s) @ CV_IN_HEAD
            errs.append(math.degrees(np.arccos(np.clip((np.trace(true_R.T @ f.T_base_cam[:3, :3]) - 1) / 2, -1, 1))))
        # 50 Hz states: the nearest is 10 ms away at worst, 0.2 rad x 2 pi x 10 ms = 0.7 deg; without the lead
        # the error would reach 0.2 x 2 pi x 31 ms = 2.2 deg
        # The median: a loaded test machine delays a few states.
        assert len(errs) > 10 and np.median(errs) < 0.8, np.median(errs)
    finally:
        robot.close()


def test_the_legs_are_refused_to_anyone_but_a_free_walking_duck(duck):
    robot = open_duck(duck)
    try:
        base = robot.base
        duck.pad = True
        time.sleep(0.1)
        with pytest.raises(StartRefused, match="pad"):
            base.start()
        duck.pad, duck.policy = False, "sit"
        time.sleep(0.1)
        with pytest.raises(StartRefused, match="not walking"):
            base.start()
        duck.policy, duck.autonomous = "walk", True
        time.sleep(0.1)
        with pytest.raises(StartRefused, match="on its own"):
            base.start()
        duck.autonomous = False
        time.sleep(0.1)
        assert duck.moves == [], "nothing sent while refused"
        base.start()
        assert base.status().state == DRIVING
        base.command(0.1, 0.0)
        duck.pad = True  # the pad takes over mid-run
        time.sleep(0.1)
        st = base.status()
        assert st.state == FAULT and "padd" in st.fault
        base.stop()
        assert base.status().state == STOPPED
        time.sleep(0.1)  # the fake reads it on its own thread
        assert duck.moves[-1] == (0.0, 0.0), "stop sends one zero twist"
        n = len(duck.moves)
        base.command(0.2, 0.0)
        time.sleep(0.1)
        assert len(duck.moves) == n, "latched: nothing sent after stop()"
    finally:
        robot.close()


def test_a_dry_run_sends_nothing(duck):
    robot = open_duck(duck, dry_run=True)
    try:
        robot.base.start()
        for _ in range(5):
            robot.base.command(0.1, 0.2)
        robot.base.stop()
        assert duck.moves == []
    finally:
        robot.close()


def test_without_the_floor_model_open_says_so(duck):
    duck.close()
    cfg = config.load(ROBOT_TOML)
    cfg.adapter.update(robot_socket="/tmp/no-such-duck.sock", media_socket="/tmp/no-such-duck-m.sock")
    import navette.robots.microduck.robot as r

    old = r.OPEN_TIMEOUT_S
    r.OPEN_TIMEOUT_S = 0.5
    try:
        with pytest.raises(RuntimeError, match="no robot.state"):
            open_robot(cfg, None, log=lambda m: None)
    finally:
        r.OPEN_TIMEOUT_S = old


def test_the_preview_draws_the_mask_without_a_picture():
    """mediad sends masks, not pictures: the page's preview shows the mask on grey beside the map."""
    pytest.importorskip("cv2")
    from types import SimpleNamespace

    from navette.runtime import preview

    drive = np.zeros((H, W), bool)
    drive[120:] = True
    nav = SimpleNamespace(grid=None, frontier=np.zeros((0, 2)), path=None)
    scan = SimpleNamespace(bearing_deg=np.array([0.0]), free=lambda: np.array([np.nan]), obstacle=np.array([np.nan]))
    out = SimpleNamespace(state="IDLE", v=0.0, w=0.0, v_req=0.0, w_req=0.0)
    img = preview.view(None, drive, None, out, 0.24, 10.0, nav, (0.0, 0.0, 0.0), scan, "DRY")
    assert img.shape == (360, 1000, 3)
    assert img[10, 600].tolist() == [preview.NO_PICTURE] * 3 and img[350, 300, 1] > img[350, 300, 0]
    assert preview.jpeg(img)


def until(cond, timeout_s=3.0):
    t_end = time.monotonic() + timeout_s
    while not cond():
        if time.monotonic() > t_end:
            return False
        time.sleep(0.01)
    return True


def test_the_head_is_held_at_its_navigation_pose_and_turned_by_look_yaw(duck):
    robot = open_duck(duck)
    head = robot.head
    try:
        assert head is not None and head.glances is False
        t0 = time.monotonic()
        assert until(lambda: len(duck.heads) >= 10)
        rate = len(duck.heads) / (duck.heads[-1][0] - duck.heads[0][0] + 0.05)
        assert rate > 5, "resent several times a second: robotd's idle look-around (after 2 s) stays off"
        assert time.monotonic() - t0 < 2.0
        assert duck.heads[-1][1] == {"neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": 0.0}
        assert until(head.is_back)
        head.look_yaw(0.4)
        assert until(lambda: duck.heads[-1][1]["head_yaw"] == pytest.approx(0.4))
        assert until(lambda: not head.is_back()), "measured: turned"
        head.look_back()
        assert until(head.is_back)
        with pytest.raises(NotImplementedError):
            head.look_down()
    finally:
        robot.close()
    time.sleep(0.2)  # close()'s last robot.head, read by the fake on its own thread
    n = len(duck.heads)
    time.sleep(0.3)
    assert len(duck.heads) == n, "nothing sent after close"
    assert duck.heads[-1][1]["head_yaw"] == 0.0, "left at the navigation pose"


def test_without_head_nav_the_head_is_left_alone(duck):
    cfg = config.load(ROBOT_TOML)
    adapter = {k: v for k, v in cfg.adapter.items() if k != "head_nav"}
    adapter.update(robot_socket=duck.robot_path, media_socket=duck.media_path)
    import dataclasses

    robot = open_robot(dataclasses.replace(cfg, adapter=adapter), None, log=lambda m: None)
    try:
        time.sleep(0.3)
        assert robot.head is None and duck.heads == []
    finally:
        robot.close()


def test_the_duck_config_surveys_with_the_head():
    cfg = config.load(ROBOT_TOML)
    s = cfg.survey
    assert s.enabled and 0 < s.yaw_deg <= 90 and s.yaw_rate_dps <= 90.0 and s.still_s >= 0.5
    assert len(cfg.adapter["head_nav"]) == 4
