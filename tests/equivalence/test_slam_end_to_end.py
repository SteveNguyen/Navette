"""End to end: the old Python runtime with the old Python SLAM shadow (tests/equivalence/legacy/navette_legacy:
runtime.loop.run + runtime.slam_shadow.SlamShadow, [slam] live through runtime.slam_live) against the bound
runtime (navette.runtime.loop.run, the Rust loop) with the bound shadow (navette.runtime.slam_shadow.SlamShadow),
on the same synthetic fake-robot runs: two runs on one home (run 1 makes the map; run 2 starts elsewhere on it,
so its START turns in place to relocalise first, RelocLook), [slam] live on and off. Synthetic data only.

How the runs are made deterministic (both sides, so they can be compared exactly):
- the fake world runs on a ManualClock that only the camera moves: Lockstep.read() advances it by one camera
  period (PERIOD) per frame, so every frame time, odometry, IMU sample and scan is a function of the frame index;
- the controller's command thread (real time) is fenced around each clock step: before advancing the clock
  read() waits until the command thread has ticked twice (base.calls grew by 2: every tick of a non-IDLE
  controller commands, stops or parks the base) or the controller is IDLE (where a tick changes nothing), so the
  base gets the last navigator output at that frame's time; after advancing it, the same wait lets the
  controller's state transitions that depend on the world's clock (STARTING -> DRIVING, the park after a STOP)
  happen before the frame is processed. Extra ticks are idempotent (the same command at the same clock time).
  cmd_hz is raised to 1000 so this costs ~ms per frame;
- START / STOP / the end of the run are given from read() (the loop's thread) at frames decided by the scripted
  navigator's progress, not by the wall clock;
- the shadow runs threaded=False (its work inline in the loop's step: no frame dropped, its status and
  relocalisation results ready at the same frame on both sides), without the relocalisation process;
- the controller compares the real clock with the frames' (manual) times for its stale-perception watchdog:
  perception.stale_s is raised so that it never fires;
- the odometry drifts (DriftingBase: the true pose seen from a frame turning at DRIFT_DEG_MIN about the start, a
  gyro bias): a pure function of the true pose and the clock, however often the base is read, so the loop
  closures have something to correct;
- every frame gets a synthetic image (render: the room's textured walls and floor seen through the robot's
  calibration, the same pixels on both sides), so the shadow keeps place keyframes and run 2's look has views:
  the image relocalisation, the scan refinement and the merge run for real;
- the navigator is a scripted Python one (ScriptNav: forward until the scan is free for less than STOP_M ahead,
  then a 90 deg turn in place, around the room): the same object type on both sides, it has no map
  (grid None: [slam] live's corrections move its pose only, without the threaded map rebuild).

Compared exactly: the log lines (durations, run folders and the date stamps of file names masked), the shadow's
status at every frame, its chunks at the end (frames, T, confirmed, keyframe frames, number of images), its
`saved` map (submaps, poses) and live `correction`, steps.csv (every column but the timing ones: TIMING),
every .npz written (maps folder and run folder: every array's dtype, shape and bytes; the meta as JSON, without
time keys), the other files written (matches.csv byte for byte on the reference setup, JSON files as JSON), meta.json (but the clock's
values), where the robot ended. Loosely: the look's views (jpg, two JPEG encoders: decoded, the same size and
within JPEG_MEAN_DIFF on average), commands.csv, as its sequence of distinct (state, command, v, w) (the
number of rows is the number of ticks, real time; its t column is the real clock).

Known differences: crates/navette-runtime/DIFFERENCES.md.
"""
import csv
import functools
import io
import json
import math
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "legacy"))

cv2 = pytest.importorskip("cv2")

import navette_legacy.config as lconfig  # noqa: E402
import navette_legacy.interfaces as litf  # noqa: E402
import navette_legacy.runtime.controller as lctl  # noqa: E402
import navette_legacy.runtime.loop as lloop  # noqa: E402
import navette_legacy.runtime.slam_shadow as lshadow  # noqa: E402
import navette_legacy.testing.fakes as lfakes  # noqa: E402

from navette import config as bconfig  # noqa: E402
from navette import interfaces as bitf  # noqa: E402
from navette.runtime import controller as bctl  # noqa: E402
from navette.runtime import loop as bloop  # noqa: E402
from navette.runtime import slam_shadow as bshadow  # noqa: E402
from navette.testing import fakes as bfakes  # noqa: E402
from reference import POSE_TOL, same  # noqa: E402

ROOT = Path(__file__).parents[2]
ROBOT_TOML = ROOT / "robots" / "reachy_poussah.toml"

LEGACY = dict(name="legacy", config=lconfig, itf=litf, ctl=lctl, loop=lloop, shadow=lshadow, fakes=lfakes)
BOUND = dict(name="bound", config=bconfig, itf=bitf, ctl=bctl, loop=bloop, shadow=bshadow, fakes=bfakes)

PERIOD = 0.1             # s, camera period on the manual clock
V, W, STOP_M = 0.3, 0.8, 0.6   # the scripted navigator: forward speed, turn rate, stop distance ahead
START_FRAME = 3          # START given at this frame
IDLE_FRAMES = 10         # frames after STOP before the run ends
MAX_FRAMES = 1500
TICK_TIMEOUT_S = 10.0    # waiting for the command thread (real time)
DRIFT_DEG_MIN = 8.0      # odometry heading drift (a gyro bias), deg per minute of the manual clock
# the fake camera where the shadow's FloorCamera (places.FloorCamera defaults, the robot's calibration) puts it
CAM_PITCH_DEG, CAM_H = 15.0, 0.273
IMAGE_SCALE = 4          # synthetic images at 1/4 of the calibration's resolution (320 x 180)
WALL_H = 1.0             # m, height of the room's walls
HOME = "flat"
# run name, start pose of the base in the world, legs of the scripted navigator before STOP
RUNS = [("run1", (0.0, 0.0, 0.0), 8), ("run2", (0.4, -0.3, 0.5), 3)]
JPEG_MEAN_DIFF = 1.5     # the look's views (jpg): mean |difference| of the decoded pixels, two encoders
# steps.csv columns measured on this machine's clock
TIMING = {"seg_ms", "scan_ms", "nav_ms", "lat_ms", "wait_ms", "head_ms", "imu_ms", "save_ms", "preview_ms"}


def walls(f):
    """A 3 x 2 m room with a box in a corner (the scans see a corner that is not the room's)."""
    return np.vstack([f.box(-1.0, -1.0, 2.0, 1.0), f.box(1.5, 0.6, 2.0, 1.0)])


def config_of(m, maps_dir, live):
    cfg = m["config"].load(ROBOT_TOML)
    cfg = cfg.replace("camera", body_z=CAM_H)           # the fake camera's height
    cfg = cfg.replace("page", timeout_s=0.0)            # no page
    cfg = cfg.replace("perception", up_g_s=0.2, stale_s=1e6)   # manual frame clock vs the controller's real one
    cfg = cfg.replace("controller", cmd_hz=1000.0, v_max=V, w_max=W)
    return cfg.replace("slam", enabled=True, live=live, maps_dir=str(maps_dir), look_w=W)


# ------------------------------------------------------------------ the scripted navigator

class Out:
    """A navigator output (the fields the loop reads)."""

    def __init__(self, v, w, state):
        self.v, self.w, self.v_req, self.w_req = v, w, v, w
        self.state, self.finished, self.blind_stop = state, False, False


def ahead(scan):
    """Smallest free distance within +-10 deg of straight ahead (0 if nothing is seen there)."""
    d = np.asarray(scan.free())[np.abs(np.asarray(scan.bearing_deg)) <= 10]
    return float(np.nanmin(d)) if np.isfinite(d).any() else 0.0


class ScriptNav:
    """Forward at V until the free distance ahead is under STOP_M, then turn left in place at W by 90 deg (every
    other corner by 450 deg: a spin submap, the kind the front end matches for its loop closures), again: around
    the room. legs: the turns done. No map (grid None)."""

    grid, frontier, path, target = None, (), None, None

    def __init__(self, odometry=True, behaviour="explore"):
        self.odometry, self.behaviour = odometry, behaviour
        self.turning, self.legs, self.n = False, 0, 0
        self.h_last, self.turned, self.goal = 0.0, 0.0, 0.0

    def step(self, t, dt, pose, scan, cam_h, a, v, w, v_prev):
        self.n += 1
        if not self.turning:
            if ahead(scan) > STOP_M:
                return Out(V, 0.0, "FORWARD")
            self.turning, self.h_last, self.turned = True, pose[2], 0.0
            self.goal = math.radians(450.0 if self.legs % 2 else 90.0)
        self.turned += abs(math.remainder(pose[2] - self.h_last, 2 * math.pi))
        self.h_last = pose[2]
        if self.turned < self.goal:
            return Out(0.0, W, "TURN")
        self.turning, self.legs = False, self.legs + 1
        return Out(V, 0.0, "FORWARD")

    def observe(self, t, pose, scan, cam_h):
        pass

    def set_request(self, v, w, t):
        pass


# ------------------------------------------------------------------ synthetic images

@functools.lru_cache(maxsize=None)
def image_rays():
    """(h, w, 3) viewing rays (z = 1, camera frame) of the image pixels, through the robot's calibration (the
    file the shadow's FloorCamera.from_calib reads) at 1 / IMAGE_SCALE of its resolution."""
    calib = json.loads(Path(lconfig.load(ROBOT_TOML).adapter["calib"]).read_text())
    W, H = calib["image_resolution"]
    w, h = W // IMAGE_SCALE, H // IMAGE_SCALE
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    px = (np.stack([uu.ravel(), vv.ravel()], -1) + 0.5) * IMAGE_SCALE - 0.5
    n = cv2.undistortPoints(px.reshape(-1, 1, 2), np.array(calib["K"], float), np.array(calib["D"], float))
    return np.concatenate([n.reshape(h, w, 2), np.ones((h, w, 1))], -1)


@functools.lru_cache(maxsize=None)
def texture(n=1024, seed=5):
    return np.random.default_rng(seed).integers(20, 236, (n, n)).astype(np.uint8)


def render(segments, x, y, theta):
    """The camera's BGR image (uint8) at base pose (x, y, theta): walls (segments [xa, ya, xb, yb], WALL_H high)
    and floor textured with 8 cm / 10 cm blocks of a fixed random texture (corners for ORB), a flat sky."""
    tex = texture()
    p = math.radians(CAM_PITCH_DEG)
    level = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # x_c = -y_b, y_c = -z_b, z_c = x_b
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(theta), -math.sin(theta), 0], [math.sin(theta), math.cos(theta), 0], [0, 0, 1]])
    d = image_rays() @ (Rz @ Ry @ level).T                       # (h, w, 3) ray directions in the world
    dx, dy, dz = d[..., 0:1], d[..., 1:2], d[..., 2]
    a, e = segments[:, :2], segments[:, 2:] - segments[:, :2]      # origin + s d_xy = a + u e
    ax, ay = a[:, 0] - x, a[:, 1] - y
    den = dx * e[:, 1] - dy * e[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (ax * e[:, 1] - ay * e[:, 0]) / den
        u = (ax * dy - ay * dx) / den
        z = CAM_H + s * dz[..., None]
        hit = (den != 0) & (s > 0) & (u >= 0) & (u <= 1) & (z >= 0) & (z <= WALL_H)
        s = np.where(hit, s, np.inf)
        k = np.argmin(s, -1)
        s_wall = np.take_along_axis(s, k[..., None], -1)[..., 0]
        s_floor = np.where(dz < 0, -CAM_H / dz, np.inf)
    n = len(tex)
    img = np.full(dz.shape, 200, np.uint8)
    wall = np.isfinite(s_wall) & (s_wall < s_floor)
    floor = np.isfinite(s_floor) & ~wall
    uw = np.take_along_axis(u, k[..., None], -1)[..., 0] * np.hypot(e[k, 0], e[k, 1])
    zw = CAM_H + s_wall * dz
    img[wall] = tex[((uw[wall] / 0.08).astype(int) + 97 * k[wall]) % n, (zw[wall] / 0.08).astype(int) % n]
    fx, fy = x + s_floor * dx[..., 0], y + s_floor * dy[..., 0]
    img[floor] = 60 + tex[np.floor(fx[floor] / 0.1).astype(int) % n, np.floor(fy[floor] / 0.1).astype(int) % n] // 3
    return np.repeat(img[..., None], 3, -1)


# ------------------------------------------------------------------ the lockstep robot

class DriftingBase:
    """The fake base whose odometry drifts: the true pose in a frame turned by DRIFT_DEG_MIN per minute since
    t0 (about the world's origin). Everything else is the fake base's."""

    def __init__(self, base, odometry_type, t0):
        self._base, self._odometry, self._t0 = base, odometry_type, t0

    def __getattr__(self, name):
        return getattr(self._base, name)

    def odometry(self):
        o = self._base.odometry()
        a = math.radians(DRIFT_DEG_MIN) / 60.0 * (o.t - self._t0)
        c, s = math.cos(a), math.sin(a)
        return self._odometry(o.t, c * o.x - s * o.y, s * o.x + c * o.y, math.remainder(o.theta + a, 2 * math.pi),
                              o.v, o.w)


class _Camera:
    def __init__(self, rig):
        self._rig, self._cam = rig, rig.fake.camera

    def __getattr__(self, name):  # rays, rays_low, mask_shape, T_base_cam... of the fake camera
        return getattr(self._cam, name)

    def read(self):
        return self._rig.read()

    def segment(self, frame):
        return self._cam.segment(frame)


class Lockstep:
    """The fake robot on a ManualClock, its frames given one at a time in step with the controller's command
    thread (see the module docstring), the run scripted from read(): START at START_FRAME, STOP once the
    navigator made `legs` turns, the end IDLE_FRAMES later (stop_event)."""

    head = None

    def __init__(self, m, pose, legs, stop_event):
        f = m["fakes"]
        self.m, self.legs, self.stop_event = m, legs, stop_event
        self.clock = f.ManualClock()
        self.world = f.FakeWorld(self.clock, walls=walls(f), pose=pose)
        self.fake = f.FakeRobot(self.world, pitch_down_deg=CAM_PITCH_DEG, period_s=PERIOD, height=CAM_H)
        self.segments = walls(f)
        self.camera, self.imu = _Camera(self), self.fake.imu
        self.base = DriftingBase(self.fake.base, m["itf"].Odometry, self.clock.t)
        self.ctrl, self.shadow, self.navs = None, None, []
        self.k, self.k_stop, self.done = 0, None, False
        self.statuses = []   # the shadow's status before each frame
        self.error = None

    def on_stop(self, stop):
        self.fake.on_stop(stop)

    def meta(self):
        return self.fake.meta()

    def close(self):
        pass

    def make_navigator(self, odometry, behaviour="explore"):
        self.navs.append(ScriptNav(odometry, behaviour))
        return self.navs[-1]

    def _settle(self):
        """The command thread ticked twice since now (or the controller is IDLE: ticks change nothing)."""
        ctrl, idle = self.ctrl, self.m["ctl"].IDLE
        if ctrl is None:
            return
        base = self.fake.base
        n0 = len(base.calls)
        t_end = time.monotonic() + TICK_TIMEOUT_S
        while ctrl.state != idle and len(base.calls) < n0 + 2:
            if time.monotonic() > t_end:
                raise RuntimeError(f"command thread silent at frame {self.k} ({ctrl.state})")
            time.sleep(0.0002)

    def _script(self):
        ctrl = self.ctrl
        if self.k == START_FRAME:
            ok = ctrl.start()
            assert tuple(ok)[0], ok
        nav = self.navs[-1] if self.navs else None
        if self.k_stop is None and self.k > START_FRAME and (
                (nav is not None and nav.legs >= self.legs) or self.k >= MAX_FRAMES):
            ctrl.stop("test: STOP")
            self.k_stop = self.k
        if self.k_stop is not None and self.k >= self.k_stop + IDLE_FRAMES:
            self.done = True
            self.stop_event.set()

    def read(self):
        try:
            if self.done:
                return None
            self._settle()           # the last output commanded at the last frame's time
            self.clock.t += PERIOD
            self.k += 1
            self._script()
            if self.done:
                return None
            self._settle()           # what the new time changes in the controller, before the frame
            self.statuses.append(self.shadow.status)
            frame = self.fake.camera.read()
            assert frame is not None, self.k
            frame.image = render(self.segments, self.world.x, self.world.y, self.world.theta)
            return frame
        except BaseException as e:   # stop the run; raised by the test
            self.error = self.error or e
            self.done = True
            self.stop_event.set()
            return None


# ------------------------------------------------------------------ one run, one side

def side_dir(tmp, m):
    return tmp / m["name"]


def one_run(m, tmp, live, name, pose, legs):
    root = side_dir(tmp, m)
    out = root / name
    out.mkdir(parents=True)
    cfg = config_of(m, root / "maps", live)
    logs, stop = [], threading.Event()
    rig = Lockstep(m, pose, legs, stop)
    sh = m["shadow"].SlamShadow(cfg, HOME, name, log=logs.append, threaded=False, out_dir=str(out))
    rig.shadow = sh
    failure = []

    def target():
        try:
            m["loop"].run(rig, cfg, str(out), stop, rig.make_navigator, m["fakes"].FakeUpFilter,
                          on_controller=lambda c: setattr(rig, "ctrl", c), log=logs.append, session="equiv",
                          slam=sh)
        except BaseException as e:
            failure.append(e)

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(300)
    assert not th.is_alive(), f"{m['name']} {name}: the loop did not end ({rig.k} frames)"
    if rig.error is not None:
        raise rig.error
    if failure:
        raise failure[0]
    rig.world.advance()
    c = sh.correction
    saved = sh.saved
    return dict(
        logs=logs, statuses=rig.statuses, status=sh.status, frames=rig.k, k_stop=rig.k_stop,
        legs=[n.legs for n in rig.navs],
        world=(rig.world.x, rig.world.y, rig.world.theta),
        chunks=[{"frames": ch.frames, "T": None if ch.T is None else tuple(float(x) for x in ch.T),
                 "confirmed": bool(ch.confirmed), "kf_frames": [int(x) for x in ch.kf_frames],
                 "n_images": len(ch.db)} for ch in sh.chunks],
        saved=None if saved is None else (len(saved.submaps), np.asarray(saved.poses, float).tolist()),
        correction=None if c is None else (c.chunk, c.version, np.asarray(c.t, float).tolist(),
                                           np.asarray(c.T, float).reshape(-1, 3).tolist()),
        steps=read_csv(out / "steps.csv"), commands=read_csv(out / "commands.csv"),
        meta=json.loads((out / "meta.json").read_text()))


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


# ------------------------------------------------------------------ comparisons

_TIME = re.compile(r"\b\d+(\.\d+)? (s|ms)\b")
_STAMP = re.compile(r"\d{8}-\d{6}")
_TIME_KEY = re.compile(r"wall|time|clock|stamp|date|^t_|_t$|started|ended")


def norm_text(s, root):
    """A log line or a path without what differs between two runs: durations, the side's folder, date stamps."""
    return _STAMP.sub("<stamp>", _TIME.sub("<t>", str(s).replace(str(root), "<root>")))


def norm_json(x, root):
    """JSON data without its time keys, its strings normalised (norm_text)."""
    if isinstance(x, dict):
        return {k: norm_json(v, root) for k, v in x.items() if not _TIME_KEY.search(k)}
    if isinstance(x, list):
        return [norm_json(v, root) for v in x]
    if isinstance(x, str):
        return norm_text(x, root)
    return x


def written_files(root):
    """{normalised relative path: path} of every file under root."""
    return {norm_text(p.relative_to(root), root): p for p in sorted(root.rglob("*")) if p.is_file()}


def same_npz(a, b, ra, rb):
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        assert sorted(x.files) == sorted(y.files), a
        for k in x.files:
            u, v = x[k], y[k]
            assert u.dtype == v.dtype and u.shape == v.shape, (a, k, u.dtype, v.dtype, u.shape, v.shape)
            if k == "meta":
                assert same(norm_json(json.loads(str(u)), ra), norm_json(json.loads(str(v)), rb)), (a, k)
            elif u.dtype.kind == "U":
                assert (u == v).all(), (a, k)
            elif u.dtype.kind == "f" and POSE_TOL:  # poses after loop closures: see reference.POSE_TOL
                assert same(u, v), (a, k, float(np.abs(u - v).max()))
            else:
                assert u.tobytes() == v.tobytes(), (a, k)


def same_matches_csv(a, b):
    """matches.csv off the reference setup: same rows, integer and text fields (kind, refs, counts, accepted,
    reason) equal, printed floats within one printed digit plus 5 %. A match's sigmas come from the inverse of its
    information matrix, which Linux numpy's BLAS order moves more than the poses (CM4: sigma_xy 0.082 vs 0.084)."""
    ra, rb = list(csv.reader(io.StringIO(a))), list(csv.reader(io.StringIO(b)))
    if len(ra) != len(rb) or ra[:1] != rb[:1]:
        return False
    for u, v in zip(ra[1:], rb[1:]):
        if len(u) != len(v):
            return False
        for x, y in zip(u, v):
            if x == y:
                continue
            if "." not in x or "." not in y:  # integers, kind, refs: exact
                return False
            try:  # a reason string that differs fails here
                fx, fy = float(x), float(y)
            except ValueError:
                return False
            digit = 10.0 ** -len(x.partition(".")[2])  # the last printed digit: 0.001 for "%.3f"
            if not (fx == fy or abs(fx - fy) <= digit + 0.05 * abs(fx)):
                return False
    return True


def same_files(ra, rb):
    fa, fb = written_files(ra), written_files(rb)
    assert sorted(fa) == sorted(fb)
    for rel, pa in fa.items():
        pb = fb[rel]
        if pa.suffix == ".npz":
            same_npz(pa, pb, ra, rb)
        elif pa.suffix == ".jpg":  # another encoder (navette-vision's, DIFFERENCES.md): the same picture
            x, y = cv2.imread(str(pa), cv2.IMREAD_UNCHANGED), cv2.imread(str(pb), cv2.IMREAD_UNCHANGED)
            assert x is not None and y is not None and x.shape == y.shape, rel
            assert np.abs(x.astype(float) - y.astype(float)).mean() < JPEG_MEAN_DIFF, rel
        elif pa.suffix == ".json":
            assert same(norm_json(json.loads(pa.read_text()), ra), norm_json(json.loads(pb.read_text()), rb)), rel
        elif pa.name == "matches.csv" and POSE_TOL:
            assert same_matches_csv(pa.read_text(), pb.read_text()), rel
        elif pa.name not in ("steps.csv", "commands.csv"):   # compared apart (timing columns)
            assert norm_text(pa.read_text(), ra) == norm_text(pb.read_text(), rb), rel
    return sorted(fa)


def steps_without_timing(rows):
    keep = [k for k, c in enumerate(rows[0]) if c not in TIMING]
    return [[r[k] for k in keep] for r in rows]


def distinct_commands(rows):
    cols = rows[0]
    ix = [cols.index(c) for c in ("ctrl", "cmd", "v", "w")]
    seq = [tuple(r[k] for k in ix) for r in rows[1:]]
    return [s for k, s in enumerate(seq) if k == 0 or s != seq[k - 1]]


def compare_run(a, b, ra, rb, where):
    assert [norm_text(s, ra) for s in a["logs"]] == [norm_text(s, rb) for s in b["logs"]], where
    assert a["statuses"] == b["statuses"], where
    for k in ("status", "frames", "k_stop", "legs", "chunks", "saved", "correction"):
        assert same(a[k], b[k]), (where, k)   # poses after loop closures: reference.POSE_TOL
    assert a["world"] == pytest.approx(b["world"], abs=1e-12), where
    assert a["steps"][0] == b["steps"][0], where
    assert steps_without_timing(a["steps"]) == steps_without_timing(b["steps"]), where
    assert a["commands"][0] == b["commands"][0], where
    assert distinct_commands(a["commands"]) == distinct_commands(b["commands"]), where
    assert norm_json(a["meta"], ra) == norm_json(b["meta"], rb), where


def two_runs(m, tmp, live):
    return [one_run(m, tmp, live, name, pose, legs) for name, pose, legs in RUNS]


@pytest.mark.parametrize("live", [False, True], ids=["shadow", "live"])
def test_two_runs_on_one_home_are_the_same(tmp_path, live):
    legacy, bound = two_runs(LEGACY, tmp_path, live), two_runs(BOUND, tmp_path, live)
    ra, rb = side_dir(tmp_path, LEGACY), side_dir(tmp_path, BOUND)
    for (name, _, legs), a, b in zip(RUNS, legacy, bound):
        assert a["legs"][-1] >= legs or a["k_stop"] >= MAX_FRAMES, (name, a["legs"])   # the script went through
        compare_run(a, b, ra, rb, name)
    files = same_files(ra, rb)
    assert f"maps/{HOME}.npz" in files
    assert legacy[1]["logs"] and any("relocalis" in s for s in legacy[1]["logs"])   # run 2 tried to relocalise
