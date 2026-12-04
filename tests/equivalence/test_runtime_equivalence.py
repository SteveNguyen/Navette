"""The Python runtime as it was (tests/equivalence/legacy/navette_legacy) against its replacement, the bindings
of the Rust runtime (navette._core._rt behind python/navette/{config,interfaces,rays}.py, runtime/*,
testing/*), on synthetic inputs only: the fake robot, seeded random sequences, a ManualClock.

Deterministic parts are compared exactly (or to rounding): config parsing and its error messages, rays, the
controller step by step, the loop's helpers, the fakes, the conformance checks' verdicts and messages, and a
replay of a scripted run through the real navigator (steps.csv, the navigator's final map). The live loop runs
on real threads and the real clock, so two runs never match step for step: it is compared by what must not
depend on the timing (files, columns, log lines, commands' sequence, where the robot stopped).

Known differences are listed in crates/navette-py/DIFFERENCES.md.
"""
import csv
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

import navette_legacy.config as lconfig  # noqa: E402
import navette_legacy.interfaces as litf  # noqa: E402
import navette_legacy.rays as lrays  # noqa: E402
import navette_legacy.runtime.controller as lctl  # noqa: E402
import navette_legacy.runtime.glance as lglance  # noqa: E402
import navette_legacy.runtime.handling as lhandling  # noqa: E402
import navette_legacy.runtime.keyframes as lkeyframes  # noqa: E402
import navette_legacy.runtime.localization as llocalization  # noqa: E402
import navette_legacy.runtime.loop as lloop  # noqa: E402
import navette_legacy.runtime.pitch_check as lpitch  # noqa: E402
import navette_legacy.runtime.replay as lreplay  # noqa: E402
import navette_legacy.runtime.stuck_check as lstuck  # noqa: E402
import navette_legacy.runtime.up as lup  # noqa: E402
import navette_legacy.testing.conformance as lconf  # noqa: E402
import navette_legacy.testing.fakes as lfakes  # noqa: E402

from navette import config as bconfig  # noqa: E402
from navette import interfaces as bitf  # noqa: E402
from navette import rays as brays  # noqa: E402
from navette.runtime import controller as bctl  # noqa: E402
from navette.runtime import glance as bglance  # noqa: E402
from navette.runtime import handling as bhandling  # noqa: E402
from navette.runtime import keyframes as bkeyframes  # noqa: E402
from navette.runtime import localization as blocalization  # noqa: E402
from navette.runtime import loop as bloop  # noqa: E402
from navette.runtime import pitch_check as bpitch  # noqa: E402
from navette.runtime import replay as breplay  # noqa: E402
from navette.runtime import stuck_check as bstuck  # noqa: E402
from navette.runtime import up as bup  # noqa: E402
from navette.testing import conformance as bconf  # noqa: E402
from navette.testing import fakes as bfakes  # noqa: E402

ROOT = Path(__file__).parents[2]
ROBOTS = sorted((ROOT / "robots").glob("*.toml"))
ROBOT_TOML = ROOT / "robots" / "reachy_poussah.toml"

LEGACY = dict(config=lconfig, rays=lrays, ctl=lctl, glance=lglance, handling=lhandling, keyframes=lkeyframes,
              localization=llocalization, loop=lloop, pitch=lpitch, replay=lreplay, stuck=lstuck, up=lup,
              conf=lconf, fakes=lfakes)
BOUND = dict(config=bconfig, rays=brays, ctl=bctl, glance=bglance, handling=bhandling, keyframes=bkeyframes,
             localization=blocalization, loop=bloop, pitch=bpitch, replay=breplay, stuck=bstuck, up=bup,
             conf=bconf, fakes=bfakes)
IMPLS = pytest.mark.parametrize("m", [LEGACY, BOUND], ids=["legacy", "bindings"])


def both(fn, *args, **kw):
    """fn(implementation, ...) on the legacy runtime and on the bindings."""
    return fn(LEGACY, *args, **kw), fn(BOUND, *args, **kw)


def outcome(f, *args, **kw):
    """("ok", value) or (exception type name, message): what a call gave."""
    try:
        return "ok", f(*args, **kw)
    except Exception as e:  # noqa: BLE001
        return type(e).__name__, str(e)


def assert_same_values(a, b, path="", rtol=1e-12, atol=1e-12):
    """Equal nested values; floats and arrays to rounding."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), f"{path}: keys {list(a)} != {list(b)}"
        for k in a:
            assert_same_values(a[k], b[k], f"{path}.{k}", rtol, atol)
    elif isinstance(a, (list, tuple)) and not isinstance(b, np.ndarray):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), f"{path}: {a!r} != {b!r}"
        for k, (x, y) in enumerate(zip(a, b)):
            assert_same_values(x, y, f"{path}[{k}]", rtol, atol)
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol, atol=atol, err_msg=path)
    elif isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            assert a is b, f"{path}: {a!r} != {b!r}"
        elif math.isnan(a):
            assert math.isnan(b), f"{path}: {a!r} != {b!r}"
        else:
            assert b == pytest.approx(a, rel=rtol, abs=atol), f"{path}: {a!r} != {b!r}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


# ------------------------------------------------------------------ config

@pytest.mark.parametrize("path", ROBOTS, ids=[p.stem for p in ROBOTS])
def test_robot_configs_parse_the_same(path):
    a, b = lconfig.load(path), bconfig.load(path)
    assert_same_values(a.as_dict(), b.as_dict(), rtol=0, atol=0)
    assert a.safety_params() == b.safety_params()
    for section in ("robot", "footprint", "safety", "perception", "camera", "explore", "behaviour", "teleop",
                    "controller", "page", "glance", "slam"):
        sa, sb = getattr(a, section), getattr(b, section)
        assert repr(sa) == repr(sb)
        assert [getattr(sa, f.name) for f in __import__("dataclasses").fields(sa)] == [getattr(sb, k)
                                                                                         for k in sb._fields]
    # overrides, as cli.py makes them
    ra = a.replace("controller", v_max=0.1).replace("perception", stale_s=0.5)
    rb = b.replace("controller", v_max=0.1).replace("perception", stale_s=0.5)
    assert_same_values(ra.as_dict(), rb.as_dict(), rtol=0, atol=0)
    assert ra.safety_params() == rb.safety_params()


def _broken_cases():
    sys.path.insert(0, str(ROOT / "tests"))
    import test_config

    cases = [tuple(c.values) if hasattr(c, "values") else tuple(c)
             for c in test_config.test_bad_config_is_an_error.pytestmark[0].args[1]]
    # beyond the suite's: syntax, tables, types the suite does not cover
    cases += [
        (r"^\[safety\]$", "[safety", None),                                  # TOML syntax
        (r"^\[safety\]$", "safety = 1\n[safety2]", None),                    # a table that is a value
        (r"^\[glance\]$", "[glance]\nextra = 1", None),                      # an unknown key
        (r'^name = "reachy_poussah"$', "name = 3", None),                    # a str that is an int
        (r'^default = "explore"$', 'default = "dance"', None),               # an unknown behaviour
        (r"^\[adapter\]$", "[adapterz]", None),                              # an unknown table
    ]
    return cases


@pytest.mark.parametrize("old, new, _message", _broken_cases())
def test_broken_configs_give_the_same_error(tmp_path, old, new, _message):
    text = ROBOT_TOML.read_text()
    if not re.search(old, text, flags=re.M):
        pytest.skip(f"{old!r} not in the robot's file")
    p = tmp_path / "robot.toml"
    p.write_text(re.sub(old, new, text, count=1, flags=re.M))
    a, b = outcome(lconfig.load, p), outcome(bconfig.load, p)
    if a[0] == "ok":
        assert b[0] == "ok"
        assert_same_values(a[1].as_dict(), b[1].as_dict(), rtol=0, atol=0)
    else:
        assert b == a


# ------------------------------------------------------------------ rays

def calib(tmp_path, D):
    p = tmp_path / f"calib_{len(D)}.json"
    p.write_text(json.dumps({"image_resolution": [1280, 720], "K": [[822.0, 0, 640.0], [0, 822.0, 360.0], [0, 0, 1]],
                             "D": D}))
    return str(p)


@pytest.mark.parametrize("D", [[0.0] * 5, [-0.28, 0.09, 0.001, -0.0005, -0.012], "robot"],
                         ids=["ideal", "barrel", "robot"])
def test_rays_are_the_same(tmp_path, D):
    """An ideal lens, a mild barrel one and the reference robot's strong rational lens (robots/calib). (A made-up
    rational lens whose undistortion diverges in the image corners gives different garbage there: the
    fixed-point iteration is chaotic where it does not converge.)"""
    pytest.importorskip("cv2")  # the legacy rays need OpenCV
    if D == "robot":
        path = str(ROOT / "robots" / "calib" / "calib.json")
        D = json.loads(Path(path).read_text())["D"]
    else:
        path = calib(tmp_path, D)
    for kw in ({}, {"dv": 0.5}, {"w": 160, "h": 96}, {"w": 64, "h": 48, "dv": -0.25}):
        np.testing.assert_allclose(brays.mask_rays(path, **kw), lrays.mask_rays(path, **kw), atol=1e-7)
    rng = np.random.default_rng(3)
    uv = rng.uniform([0, 0], [1280, 720], (200, 2))
    K = np.array([[822.0, 0, 640.0], [0, 822.0, 360.0], [0, 0, 1]])
    np.testing.assert_allclose(brays.pixel_rays(uv, K, D), lrays.pixel_rays(uv, K, D), atol=1e-6)
    assert (brays.MASK_W, brays.MASK_H) == (lrays.MASK_W, lrays.MASK_H)


# ------------------------------------------------------------------ the fakes

def fake_trace(m, seed):
    f = m["fakes"]
    rng = np.random.default_rng(seed)
    clock = f.ManualClock()
    world = f.FakeWorld(clock, walls=np.vstack([f.box(-1.0, -1.5, 3.0, 1.5), f.box(1.2, -0.2, 1.5, 0.3)]))
    robot = f.FakeRobot(world)
    cam, imu, base = robot.camera, robot.imu, robot.base
    trace = [cam.rays, cam.rays_low, cam.mask_shape, imu.up_c, base.status()]
    base.start()
    for k in range(60):
        clock.t += 0.05
        trace.append(("status", base.status()))
        trace.append(("command", base.command(float(rng.uniform(-0.1, 0.3)), float(rng.uniform(-0.5, 0.5)))))
        fr = cam.read()
        if fr is not None:
            trace += [("frame", fr.t, fr.index, fr.T_base_cam), ("mask", cam.segment(fr))]
        trace.append(("imu", [(t, g, a) for t, g, a in imu.read()]))
        trace.append(("odometry", tuple(base.odometry())))
        if k == 40:
            base.fault("scripted")
        if k == 50:
            base.stop()
            trace.append(("park", base.park()))
    world.advance()
    trace.append(("world", world.x, world.y, world.theta, world.v, world.w, world.min_clearance))
    trace.append(("calls", [tuple(c) for c in base.calls]))
    return trace


def norm_trace(trace):
    out = []
    for e in trace:
        if hasattr(e, "state") and hasattr(e, "fault"):
            e = ("BaseStatus", e.state, e.fault, e.low_battery, e.notice)
        elif isinstance(e, tuple) and e and e[0] == "status":
            s = e[1]
            e = ("status", s.state, s.fault, s.low_battery, s.notice)
        elif isinstance(e, tuple) and e and e[0] == "imu":
            e = ("imu", [(t, list(np.asarray(g)), list(np.asarray(a))) for t, g, a in e[1]])
        out.append(e)
    return out


def test_fakes_give_the_same_world():
    a, b = both(fake_trace, 5)
    assert_same_values(norm_trace(a), norm_trace(b), rtol=1e-12, atol=1e-12)


# ------------------------------------------------------------------ helpers

def helpers_trace(m, seed):
    rng = np.random.default_rng(seed)
    out = []
    # LiveUp, with the test double and with the core's filter
    for make in (m["fakes"].FakeUpFilter, m["loop"].default_up_filter):
        up = m["up"].LiveUp(make, 0.3, 0.1)
        t = 0.0
        for k in range(40):
            samples = []
            for _ in range(int(rng.integers(0, 6))):
                t += 0.005
                tilt = 0.2 * math.sin(t)
                acc = np.array([0.0, math.sin(tilt), math.cos(tilt)]) * 9.79 + rng.normal(0, 0.05, 3)
                samples.append((t, rng.normal(0, 0.01, 3), acc))
            up.add(samples)
            out.append(("up", up.up_at(t - float(rng.uniform(0, 0.15)))))
    # localization
    loc = m["localization"].OdometryLocalization(True)
    itf = litf if m is LEGACY else bitf
    for k in range(30):
        o = itf.Odometry(k * 0.1, 0.1 * k, 0.02 * k, 0.05 * k, 0.1, 0.05) if k % 7 else None
        loc.update(o, k * 0.1 - 0.03)
        out.append(("pose", loc.pose()))
    # keyframes
    ks = m["keyframes"].KeyframeSelector()
    x = y = th = 0.0
    for k in range(200):
        th += float(rng.normal(0, 0.05))
        x += 0.03 * math.cos(th)
        y += 0.03 * math.sin(th)
        out.append(("kf", ks.want(k * 0.1, (x, y, th))))
    out.append(("kf_n", ks.n))
    out.append(("hd", m["keyframes"].heading_diff_deg(350.0, 10.0), m["keyframes"].heading_diff_deg(-170.0, 170.0)))
    # pitch check
    pc = m["pitch"].PitchCheck()
    for k in range(400):
        driving = (k // 120) % 2 == 0
        p = 2.0 + float(rng.normal(0, 0.5)) + (9.0 if 60 <= k % 120 < 70 else 0.0)
        out.append(("pitch", pc.update(k * 0.05, p, driving), pc.excess))
    out.append(("zone", m["pitch"].zone_ahead(0.3, -0.2, 0.7, 0.13)))
    # stuck check
    sc = m["stuck"].StuckCheck()
    # small_gray's images: whole grey levels in float32
    img = rng.integers(0, 256, (24, 32)).astype(np.float32)
    for k in range(300):
        driving = k < 250
        moving_view = k < 100
        if moving_view:
            img = rng.integers(0, 256, (24, 32)).astype(np.float32)
        out.append(("stuck", sc.update(k * 0.05, 0.3, img.copy(), driving), sc.change))
        out.append(("turn", sc.update_turn(k * 0.05, 0.5 if k > 150 else 0.0, 0.01, driving)))
    picture = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    out.append(("small_gray_shape", m["stuck"].small_gray(picture).shape))
    # handling detector
    hd = m["handling"].HandlingDetector()
    for k in range(600):
        t = k * 0.01
        if k == 100:
            hd.set_balancing(True, t)
        if k == 200:
            hd.set_balancing(False, t)
        acc = 9.81 + (3.0 if 450 <= k < 470 else 0.0) + float(rng.normal(0, 0.05))
        hd.add_accel(t, acc)
        hd.add_tilt(t, 1.0 + (10.0 if 520 <= k < 530 else 0.0))
        out.append(("handling", hd.active, hd.handled, list(hd.events), hd.g, hd.rest_tilt))
    # glance
    head = Head()
    g = m["glance"].Glance(head, n_frames=2, settle_s=0.3, cooldown_s=5.0)
    pose = (0.0, 0.0, 0.0)
    for k in range(120):
        t = k * 0.1
        pose = (pose[0] + 0.01, 0.0, 0.0)
        if k in (0, 30, 31, 80):
            out.append(("begin", g.begin(t, pose, force=(k == 80))))
        out.append(("glance", g.frame(t, pose), g.active, g.failed, g.count))
    out.append(("moves", list(head.moves)))
    out.append(("cap", m["ctl"].cap_speed(0.5, 1.0, 0.2, 0.6), m["ctl"].cap_speed(-0.1, 2.0, 0.2, 0.6)))
    return out


class Head:
    move_s = 0.5

    def __init__(self):
        self.moves = []

    def look_down(self):
        self.moves.append("down")

    def look_back(self):
        self.moves.append("back")

    def is_back(self):
        return len(self.moves) % 3 != 1  # back except right after a move down... sometimes


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_helpers_behave_the_same(seed):
    a, b = both(helpers_trace, seed)
    assert len(a) == len(b)
    for k, (x, y) in enumerate(zip(a, b)):
        if x[0] == "small_gray_shape":
            continue  # OpenCV's resize vs Rust's: DIFFERENCES.md (the shape is the same)
        assert_same_values(x, y, f"[{k}] {x[0]}", rtol=1e-9, atol=1e-9)


def test_small_gray_is_close_to_opencv():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    img = (np.ones((720, 1, 1)) * np.linspace(0, 255, 1280)[None, :, None]).astype(np.uint8) | (img & 15)
    a, b = lstuck.small_gray(img), bstuck.small_gray(img)
    assert a.shape == b.shape
    assert np.abs(np.asarray(a, float) - np.asarray(b, float)).mean() < 2.0


# ------------------------------------------------------------------ controller

def controller_trace(m, seed, page_timeout_s=0.0, dry_run=False):
    rng = np.random.default_rng(seed)
    f = m["fakes"]
    clock = f.ManualClock()
    world = f.FakeWorld(clock)
    base = f.FakeBase(world, start_s=0.2)
    records, logs = [], []
    ctrl = m["ctl"].Controller(base, 0.15, 0.6, dry_run=dry_run, stale_s=0.3, start_timeout_s=1.0, clock=clock,
                               on_command=lambda *r: records.append(r), log=logs.append,
                               page_timeout_s=page_timeout_s)
    out = []

    def snap(what):
        out.append((what, ctrl.state, ctrl.reason, ctrl.sent, ctrl.run, ctrl.notice, ctrl.snapshot()))

    snap("init")
    script = {5: "start", 60: "stop", 80: "start", 120: "fault", 140: "refuse", 150: "unrefuse", 160: "start",
              200: "stale", 230: "start", 260: "finished", 280: "start", 300: "transient", 340: "start"}
    stale = False
    for k in range(360):
        clock.t += 0.05
        what = script.get(k)
        if what == "start":
            out.append(("start", ctrl.start()))
        elif what == "stop":
            ctrl.stop("STOP (test)")
        elif what == "fault":
            base.fault("motor fault")
        elif what == "refuse":
            base.refuse = "not calibrated"
            out.append(("start refused", outcome(ctrl.start)))
        elif what == "unrefuse":
            base.refuse = None
        elif what == "stale":
            stale = True
        elif what == "transient":
            ctrl.stop("STOP")
        if not stale and ctrl.state == "DRIVING":
            v, w = float(rng.uniform(0, 0.3)), float(rng.uniform(-1, 1))
            nav_out = f.FakeNavOut(v, w, "GO", finished=(what == "finished"))
            ctrl.set_nav(nav_out, clock() - 0.05, ctrl.run)
        if k > 230:
            stale = False
        if page_timeout_s and k % 3 == 0 and k < 100:
            ctrl.page_alive()
        ctrl.tick()
        snap(k)
    return out, records, logs, [tuple(c) for c in base.calls]


@pytest.mark.parametrize("seed, page_timeout_s, dry_run", [(0, 0.0, False), (1, 0.0, True), (2, 1.0, False)])
def test_controller_step_by_step(seed, page_timeout_s, dry_run):
    (sa, ra, la, ca), (sb, rb, lb, cb) = both(controller_trace, seed, page_timeout_s, dry_run)
    assert_same_values(ra, rb, "commands", rtol=1e-12, atol=1e-12)
    assert ca == cb
    assert_same_values(sa, sb, "states", rtol=1e-12, atol=1e-12)
    assert la == lb


# ------------------------------------------------------------------ conformance

def conformance_cases():
    def plain(m):
        clock = m["fakes"].ManualClock()
        robot = m["fakes"].FakeRobot(m["fakes"].FakeWorld(clock, wall_x=2.0))
        m["conf"].check_robot(robot, up_c=robot.imu.up_c, drive=True, clock=clock, sleep=clock.sleep,
                              inject_fault=lambda: robot.base.fault("motor fault"))
        robot.world.advance()
        return robot.world.x, robot.world.theta, [tuple(c) for c in robot.base.calls]

    def base_kw(**kw):
        def run(m):
            clock = m["fakes"].ManualClock()
            base = m["fakes"].FakeBase(m["fakes"].FakeWorld(clock), **kw)
            m["conf"].check_base(base, clock=clock, sleep=clock.sleep)
        return run

    def camera(edit):
        def run(m):
            clock = m["fakes"].ManualClock()
            cam = m["fakes"].FakeCamera(m["fakes"].FakeWorld(clock))
            edit(cam)
            m["conf"].check_camera(cam, clock=clock, sleep=clock.sleep)
        return run

    def imu(edit, **kw):
        def run(m):
            clock = m["fakes"].ManualClock()
            i = m["fakes"].FakeImu(m["fakes"].FakeWorld(clock))
            edit(i)
            m["conf"].check_imu(i, clock=clock, sleep=clock.sleep, **kw)
        return run

    def scale(k):
        def edit(i):
            read = i.read
            i.read = lambda: [(t, g, a * k) for t, g, a in read()]
        return edit

    return {
        "fake passes": plain,
        "v sign": base_kw(v_sign=-1.0), "w sign": base_kw(w_sign=-1.0), "cm/s": base_kw(v_sign=100.0),
        "no dead-man": base_kw(deadman=False), "slow start": base_kw(start_s=60.0),
        "rays swapped": camera(lambda c: setattr(c, "rays", c.rays[:, [1, 0, 2]])),
        "rays_low": camera(lambda c: setattr(c, "rays_low", c.rays)),
        "future frames": camera(lambda c: setattr(c, "latency_s", -5.0)),
        "uint8 mask": camera(lambda c: setattr(c, "segment", (lambda s: lambda fr: s(fr).astype(np.uint8))(c.segment))),
        "camera far": camera(lambda c: c.T_base_cam.__setitem__((slice(0, 3), 3), [0.4, 0.0, 0.3])),
        "imu in g": imu(scale(1 / 9.81)), "gravity": imu(scale(-1.0)),
        "imu up": imu(lambda i: None, up_c=[0.0, 0.0, 1.0]),
        "no samples": imu(lambda i: setattr(i, "read", lambda: [])),
    }


CONFORMANCE = conformance_cases()


@pytest.mark.parametrize("case", list(CONFORMANCE))
def test_conformance_gives_the_same_verdict(case):
    a, b = both(lambda m: outcome(CONFORMANCE[case], m))
    assert a[0] == b[0]
    if a[0] == "ok":
        assert_same_values(a[1], b[1], rtol=1e-9, atol=1e-9)
    else:
        assert a[1] == b[1]


# ------------------------------------------------------------------ replay of a scripted run

class Recorded:
    """A replay robot (an adapter's open_replay) made from the fake robot driven by a script: Camera.read()
    returns the next frame and raises EOFError after the last."""

    def __init__(self, m, seed, n=120, head_frames=()):
        f = m["fakes"]
        self.rng = np.random.default_rng(seed)
        self.clock = f.ManualClock()
        walls = np.vstack([f.box(-1.0, -1.5, 3.0, 1.5), f.box(1.2, -0.2, 1.5, 0.3)])
        self.world = f.FakeWorld(self.clock, walls=walls)
        self.fake = f.FakeRobot(self.world)
        self.fake.base.start()
        self.camera, self.imu, self.base, self.head = self, self.fake.imu, self.fake.base, None
        self.rays, self.rays_low, self.mask_shape = self.fake.camera.rays, self.fake.camera.rays_low, \
            self.fake.camera.mask_shape
        self.n, self.k = n, 0

    def read(self):
        if self.k >= self.n:
            raise EOFError
        self.world.advance()
        self.world.v, self.world.w = float(self.rng.uniform(0.0, 0.2)), float(self.rng.uniform(-0.6, 0.6))
        self.world.t_zero = math.inf
        self.clock.t += 0.1
        self.k += 1
        frame = self.fake.camera.read()
        assert frame is not None
        return frame

    def segment(self, frame):
        return self.fake.camera.segment(frame)


def steps_csv(run_dir, rows, follow=None):
    """A robot run's steps.csv for the replay to follow: every other frame stepped, START at 0 and 60."""
    cols = lloop.STEP_COLS + lloop.LIVE_COLS + lloop.ATT_COLS + lloop.MODE_COLS
    with open(run_dir / "steps.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for idx in range(0, 120, 2):
            row = {c: "0" for c in cols}
            row.update(frame=str(idx), run=str(1 if idx < 60 else 2), v_prev=f"{0.05 * (idx % 3):.3f}",
                       state="GLANCE" if idx in (10, 12) else "GO", mode="explore")
            w.writerow([row[c] for c in cols])
    (run_dir / "meta.json").write_text(json.dumps({"args": {"behaviour": "v3", "forward_v": 0.1,
                                                            "dry_run": False}}))


def replay_run(m, tmp_path, seed, follow):
    robot = Recorded(m, seed)
    cfg = m["config"].load(ROBOT_TOML).replace("camera", body_z=0.35).replace("perception", up_g_s=0.2)
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    if follow:
        steps_csv(run_dir, None)
    navs, logs = [], []

    def make_navigator(behaviour, forward_v, odometry):
        navs.append(m["loop"].new_navigator(cfg, behaviour, forward_v, odometry))
        return navs[-1]

    out = tmp_path / ("out_" + ("legacy" if m is LEGACY else "bound"))
    rows = m["replay"].replay(robot, cfg, str(run_dir), str(out), make_navigator, m["loop"].default_up_filter,
                              log=logs.append, video=False)
    with open(out / "steps.csv") as f:
        written = list(csv.reader(f))
    return rows, written, navs, logs, m["replay"].robot_steps(str(run_dir)), m["replay"].run_args(str(run_dir))


TIMING = {"seg_ms", "scan_ms", "nav_ms"}


@pytest.mark.parametrize("follow", [False, True], ids=["free", "robot-run"])
def test_replay_of_a_scripted_run(tmp_path, follow):
    (ra, wa, na, la, fa, aa), (rb, wb, nb, lb, fb, ab) = both(replay_run, tmp_path, 7, follow)
    assert fa == fb and aa == ab
    keep = [k for k, c in enumerate(lloop.STEP_COLS + lloop.ATT_COLS) if c not in TIMING]
    assert len(ra) == len(rb) > 20
    assert [[r[k] for k in keep] for r in ra] == [[r[k] for k in keep] for r in rb]
    assert wa[0] == wb[0]
    assert [[r[k] for k in keep] for r in wa[1:]] == [[r[k] for k in keep] for r in wb[1:]]
    assert len(na) == len(nb)
    for x, y in zip(na, nb):  # the navigators' maps at the end
        np.testing.assert_array_equal(np.asarray(x.grid.log_odds), np.asarray(y.grid.log_odds))
    # the summary line: the same up to this machine's timings
    strip = lambda s: re.sub(r"ms median / p95:.*", "", s)  # noqa: E731
    assert [strip(s) for s in la] == [strip(s) for s in lb]


# ------------------------------------------------------------------ the live loop

def live_run(m, tmp_path):
    f, loop, ctl = m["fakes"], m["loop"], m["ctl"]
    world = f.FakeWorld(wall_x=1.6)
    robot = f.FakeRobot(world)
    navs, logs, holder = [], [], {}
    cfg = m["config"].load(ROBOT_TOML).replace("camera", body_z=0.35).replace("page", timeout_s=0.0)
    cfg = cfg.replace("perception", up_g_s=0.2)
    out = tmp_path / ("live_" + ("legacy" if m is LEGACY else "bound"))
    out.mkdir()
    stop = threading.Event()

    def make_navigator(odometry, behaviour="explore"):
        navs.append(f.FakeNavigator(odometry, v=0.3, stop_m=1.0))
        return navs[-1]

    th = threading.Thread(target=loop.run, daemon=True, args=(robot, cfg, str(out), stop, make_navigator,
                                                               f.FakeUpFilter),
                          kwargs={"on_controller": lambda c: holder.setdefault("ctrl", c), "log": logs.append,
                                  "session": "equiv"})
    th.start()

    def wait(cond, what, timeout_s=10.0):
        t_end = time.monotonic() + timeout_s
        while not cond():
            assert time.monotonic() < t_end and th.is_alive(), f"timeout waiting for {what}: {logs}"
            time.sleep(0.01)

    wait(lambda: "ctrl" in holder and navs and navs[0].steps, "the first step")
    ctrl = holder["ctrl"]
    assert ctrl.start() == (True, "starting")
    wait(lambda: ctrl.state == ctl.DRIVING and ctrl.sent[0] > 0, "driving")
    wait(lambda: ctrl.sent[0] == 0.0 and world.v == 0.0, "the stop at the wall", 20.0)
    robot.stop("button")
    wait(lambda: ctrl.state == ctl.IDLE, "idle")
    stop.set()
    th.join(10)
    assert not th.is_alive()
    world.advance()
    with open(out / "steps.csv") as fh:
        steps = list(csv.DictReader(fh))
    with open(out / "commands.csv") as fh:
        cmds = list(csv.DictReader(fh))
    meta = json.load(open(out / "meta.json"))
    return world, steps, cmds, meta, logs, ctrl.reason, sorted(p.name for p in out.iterdir())


def test_live_loop_runs_the_same(tmp_path):
    (wa, sa, ca, ma, la, reason_a, files_a), (wb, sb, cb, mb, lb, reason_b, files_b) = both(live_run, tmp_path)
    assert files_a == files_b
    assert list(sa[0]) == list(sb[0]) and list(ca[0]) == list(cb[0])
    assert reason_a == reason_b
    # the base calls in order, repeated commands merged: start, commands, stop, park
    seq = lambda cmds: [c["cmd"] for k, c in enumerate(cmds) if k == 0 or c["cmd"] != cmds[k - 1]["cmd"]]  # noqa: E731
    assert seq(ca) == seq(cb)
    # the robot stopped in front of the wall at the same place, to a step of the loop
    assert wb.x == pytest.approx(wa.x, abs=0.08) and abs(wb.y) < 1e-6 and wa.v == wb.v == 0.0
    # meta.json: the same keys and the same values but the clock's and the counts
    assert list(ma) == list(mb)
    timing = re.compile(r"wall|time|clock|^t_|_t$|frames|steps|keyframes|started|ended")
    for k in ma:
        if not timing.search(k):
            assert ma[k] == mb[k], k
    # the log: the same lines but their numbers (times, counts, folders)
    words = lambda logs: [re.sub(r"[-+]?\d+(\.\d+)?", "#", s.replace(str(tmp_path), "")) for s in logs]  # noqa: E731
    wa_, wb_ = words(la), words(lb)
    wa_ = [s.replace("live_legacy", "live_X") for s in wa_]
    wb_ = [s.replace("live_bound", "live_X") for s in wb_]
    assert wa_ == wb_
