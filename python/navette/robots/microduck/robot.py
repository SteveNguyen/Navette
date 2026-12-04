"""The microduck behind the contract (navette.interfaces), from its daemons' sockets (duck.py).

  camera   mediad's floor masks (media.floorSubscribe: the floor model on the duck's NPU), with the camera's
           intrinsics; rays from lens.py. The camera pose of each frame from robot.state's kinematics.
  imu      the head IMU (head_imu.stream, the LSM6DSV16X on the face board), rotated into the camera frame with
           the kinematic mount. It sits on the head with the camera: the Imu contract's "fixed to the camera".
  base     the legs: robot.move twists to robotd, odometry from robot.state. robotd's dead-man zeroes a twist
           nobody renews.
  head     with [adapter] head_nav: held at that pose (robot.head at HEAD_HZ, which also keeps robotd's idle
           look-around off: it moves the head of a duck left standing), turned by the [survey] sweep (look_yaw);
           it cannot glance down (glances False). Without head_nav: none, the head is left where it is.

Timing, measured on the DVT (cream-dvt-antoine, 2026-12-04, recordings of `robotctl nav record`):
  - the floor masks' capture stamps and the head IMU's stamps agree within +-5 ms (head yaw steps: the masks'
    change against the IMU's turn), so frames get no lag against the IMU (camera_latency_s = 0);
  - robot.state is stamped ~21 ms earlier than both for the same motion (the head IMU's gyro against the
    kinematics, standing and walking), so robot.state is read at a frame's capture minus state_lead_s, and its
    odometry is dated plus state_lead_s.
"""
import collections
import math
import threading
import time

import numpy as np

from navette.interfaces import DRIVING, FAULT, STOPPED, BaseStatus, Frame, Odometry, StartRefused
from navette.robots.microduck import lens
from navette.robots.microduck.duck import Commands, DuckClock, Feed, request

API_VERSION = 73
CLIENT = "navette"
HISTORY_S = 2.0          # robot.state kept to pair frames with
STATE_STALE_S = 1.0      # robot.state older than this: robotd is not answering
ODOM_SPAN_S = 0.2        # measured speed: odometry over this span
OPEN_TIMEOUT_S = 10.0
WALKING = ("walk", "stand")  # policies whose legs take a twist; anything else is somebody's choice
HEAD_HZ = 20.0           # robot.head resent this often (robotd's idle look-around waits for 2 s without one)
HEAD_MOVE_S = 0.8        # a move back from a 0.6 rad sweep under robotd's head smoothing ([control] head_alpha 0.2)
HEAD_BACK_RAD = 0.05     # measured head yaw this close to the navigation pose: back
HEAD_YAW = 7             # head_yaw in robot.state's joints (duck-ipc-proto JOINT_NAMES)


def qmat(q):
    """Rotation matrix of a scalar-first quaternion [w, x, y, z]."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def decode_mask(width, height, runs):
    """mediad's run-length mask: alternating runs, not-walkable first, row-major."""
    runs = np.asarray(runs, np.int64)
    if runs.sum() != width * height:
        raise ValueError(f"a {width}x{height} mask whose runs add up to {runs.sum()} pixels")
    values = np.arange(len(runs)) % 2 == 1
    return np.ascontiguousarray(np.repeat(values, runs).reshape(height, width))


class State:
    """robot.state as it arrives: the last HISTORY_S, and the duck's clock."""

    def __init__(self, clock, lead_s, camera_pitch_deg=0.0):
        self.clock, self.lead_ns = clock, int(round(lead_s * 1e9))
        self.tilt = camera_tilt(camera_pitch_deg)
        self.hist = collections.deque()
        self.lock = threading.Lock()
        self.arrived = None  # this process's time of the newest

    def on_message(self, p):
        if not p.get("t_ns") or not (p.get("frames") or {}).get("camera"):
            return
        now = self.clock.clock()
        self.clock.observe(p["t_ns"], now)
        with self.lock:
            self.hist.append(p)
            while self.hist and (p["t_ns"] - self.hist[0]["t_ns"]) * 1e-9 > HISTORY_S:
                self.hist.popleft()
            self.arrived = now

    def latest(self):
        with self.lock:
            return self.hist[-1] if self.hist else None

    def at(self, t_ns):
        """The sample nearest t_ns (duck clock)."""
        with self.lock:
            if not self.hist:
                return None
            return min(self.hist, key=lambda p: abs(p["t_ns"] - t_ns))

    def for_capture(self, t_ns):
        """The robot at a frame's or an IMU sample's instant: robot.state is stamped lead earlier."""
        return self.at(t_ns - self.lead_ns)

    def stale(self):
        return self.arrived is None or self.clock.clock() - self.arrived > STATE_STALE_S


def camera_tilt(pitch_deg):
    """The camera's rotation in its kinematic frame: pitch_deg > 0, it looks that much further down than the
    kinematics say (the camera module tilted in the head, or its calibration's cy; [adapter] camera_pitch_deg)."""
    a = math.radians(-pitch_deg)  # about the camera's x axis (right): + tilts the optical axis up (-y)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def camera_pose(p, tilt=None):
    """4x4 camera (OpenCV axes) in the trunk frame, from robot.state.frames.camera (and the camera's tilt)."""
    c = p["frames"]["camera"]
    T = np.eye(4)
    T[:3, :3] = qmat(c["quat"]) if tilt is None else qmat(c["quat"]) @ tilt
    T[:3, 3] = c["pos"]
    return T


def imu_to_camera(p, tilt=None):
    """Rotation taking the head IMU's sensor axes into the camera frame, from the kinematics of robot.state (both
    are on the head: constant), and the camera's tilt."""
    R_cam = qmat(p["frames"]["camera"]["quat"]) if tilt is None else qmat(p["frames"]["camera"]["quat"]) @ tilt
    return R_cam.T @ qmat(p["frames"]["head_imu"]["quat"])


class DuckCamera:
    def __init__(self, first, state, clock, log):
        self.state, self.clock, self.log = state, clock, log
        self.mask_shape = (first["height"], first["width"])
        self.intrinsics = first["intrinsics"]
        h, w = self.mask_shape
        self.rays = lens.mask_rays(self.intrinsics, w, h)
        self.rays_low = lens.mask_rays(self.intrinsics, w, h, 0.5)
        self.queue = collections.deque(maxlen=4)
        self.cv = threading.Condition()
        self.index = 0
        self.last_t_ns = 0
        self.dropped = 0

    def on_message(self, p):
        if (p["height"], p["width"]) != self.mask_shape or p.get("intrinsics") != self.intrinsics:
            # the rays were computed for the first look's camera: a mediad that changed it is a restart
            self.log("microduck: the mask size or intrinsics changed: restart the run")
            return
        with self.cv:
            if len(self.queue) == self.queue.maxlen:
                self.dropped += 1
            self.queue.append(p)
            self.cv.notify()

    def read(self):
        with self.cv:
            if not self.queue:
                self.cv.wait(0.05)
            if not self.queue:
                return None
            p = self.queue.popleft()
        if p["t_ns"] <= self.last_t_ns:
            return None
        t = self.clock.local(p["t_ns"])
        s = self.state.for_capture(p["t_ns"])
        if t is None or s is None:
            return None
        self.last_t_ns = p["t_ns"]
        frame = Frame(t=t, index=self.index, T_base_cam=camera_pose(s, self.state.tilt), ms={"model": float(p.get("took_ms", 0.0))})
        frame._look = p  # segment() decodes it
        self.index += 1
        return frame

    def segment(self, frame):
        p = frame._look
        return decode_mask(p["width"], p["height"], p["runs"])


class DuckImu:
    name = "head_imu (LSM6DSV16X)"

    def __init__(self, state, clock):
        self.state, self.clock = state, clock
        self.samples = []
        self.lock = threading.Lock()
        self.last_t = -math.inf

    def on_message(self, p):
        s = self.state.for_capture(p["t_ns"])
        t = self.clock.local(p["t_ns"])
        if s is None or t is None or not s["frames"].get("head_imu"):
            return
        R = imu_to_camera(s, self.state.tilt)
        gyro, acc = R @ np.asarray(p["gyro"], float), R @ np.asarray(p["accel"], float)
        if not (np.isfinite(gyro).all() and np.isfinite(acc).all()):
            return
        with self.lock:
            if t <= self.last_t:
                return
            self.last_t = t
            self.samples.append((t, gyro, acc))

    def read(self):
        with self.lock:
            out, self.samples = self.samples, []
        return out


class DuckBase:
    """The legs. A session is navette driving them: it opens only on a walking robot that nobody else drives
    (the duck on its own, the pad — which holds the legs while connected, even at rest — or navd), and it ends
    with a FAULT as soon as one of them takes over."""

    balancing = False

    def __init__(self, state, clock, commands, dry_run, log):
        self.state, self.clock, self.commands, self.dry_run, self.log = state, clock, commands, dry_run, log
        self.session = False
        self.sent_nonzero = False
        self.lock = threading.Lock()

    def odometry(self):
        with self.state.lock:
            hist = list(self.state.hist)
        if not hist:
            return None
        new = hist[-1]
        old = min(hist, key=lambda p: abs((new["t_ns"] - p["t_ns"]) * 1e-9 - ODOM_SPAN_S))
        t = self.clock.local(new["t_ns"] + self.state.lead_ns)
        if t is None:
            return None
        x, y = new["odom"]["position"][:2]
        th = new["odom"]["yaw"]
        dt = (new["t_ns"] - old["t_ns"]) * 1e-9
        v = w = 0.0
        if dt > 0:
            dx, dy = x - old["odom"]["position"][0], y - old["odom"]["position"][1]
            th0 = old["odom"]["yaw"]
            v = (math.cos(th0) * dx + math.sin(th0) * dy) / dt
            w = math.remainder(th - th0, 2 * math.pi) / dt
        # a stamp mapped from the duck's clock may be a hair later than now (the offset's minimum is not
        # instantaneous): the contract wants a time that already happened
        return Odometry(min(t, self.clock.clock()), float(x), float(y), float(th), float(v), float(w))

    def _someone_else(self, p):
        """Who else holds the legs, or None."""
        if p.get("autonomous"):
            return "the duck on its own (robotctl autonomous off)"
        m = p.get("move") or {}
        src = m.get("source")
        if src and src != CLIENT and "deadman" not in (m.get("limited_by") or []):
            return f"{src} (a connected pad holds the legs even at rest: switch it off)" if src == "padd" else src
        return None

    def _why_not(self, p):
        if p is None or self.state.stale():
            return "no robot.state from robotd"
        if p.get("safety", {}).get("fallen"):
            return "the robot is down"
        if p.get("policy") not in WALKING:
            return f"the robot is not walking (policy {p.get('policy')}): stand it up first"
        who = self._someone_else(p)
        return None if who is None else f"{who} drives the legs"

    def start(self):
        why = self._why_not(self.state.latest())
        if why is not None:
            raise StartRefused(why)
        with self.lock:
            self.session = True

    def command(self, v, w):
        with self.lock:
            if not self.session:
                return None
            self._send(v, w)
        return None

    def _send(self, v, w):
        if self.dry_run:
            return
        try:
            self.commands.send("robot.move", {"vx": float(v), "vy": 0.0, "vyaw": float(w)})
        except OSError as e:
            from navette.interfaces import BaseError

            raise BaseError(f"robotd: {e}") from e
        self.sent_nonzero = v != 0.0 or w != 0.0

    def stop(self):
        with self.lock:
            was = self.session
            self.session = False
            if was or self.sent_nonzero:
                self._send(0.0, 0.0)  # legs stop where they stand: one zero twist brakes

    def park(self):
        return True

    def status(self):
        with self.lock:
            session = self.session
        if not session:
            return BaseStatus(STOPPED)
        why = self._why_not(self.state.latest())
        if why is not None:
            return BaseStatus(FAULT, fault=why)
        return BaseStatus(DRIVING)


class DuckHead:
    """The Head (navette.interfaces) for the [survey] sweep: [neck_pitch, head_pitch, head_yaw, head_roll] = nav,
    plus a yaw while the survey turns it. A thread resends the target at HEAD_HZ until close()."""

    glances = False
    move_s = HEAD_MOVE_S

    def __init__(self, state, commands, nav, log):
        self.state, self.commands, self.nav, self.log = state, commands, [float(v) for v in nav], log
        self.yaw = 0.0
        self.stop_event = threading.Event()
        self._said = None
        self.thread = threading.Thread(target=self._run, name="duck-head", daemon=True)
        self.thread.start()

    def _target(self):
        n = self.nav
        return {"neck_pitch": n[0], "head_pitch": n[1], "head_yaw": n[2] + self.yaw, "head_roll": n[3]}

    def _run(self):
        while not self.stop_event.wait(1.0 / HEAD_HZ):
            try:
                self.commands.send("robot.head", self._target())
                self._said = None
            except OSError as e:
                if repr(e) != self._said:
                    self.log(f"microduck: robot.head: {e!r}")
                    self._said = repr(e)

    def look_down(self):
        raise NotImplementedError("the duck's head does not glance (glances = False)")

    def look_yaw(self, yaw):
        self.yaw = float(yaw)

    def look_back(self):
        self.yaw = 0.0

    def is_back(self):
        p = self.state.latest()
        joints = (p or {}).get("joints") or []
        return len(joints) > HEAD_YAW and abs(joints[HEAD_YAW] - self.nav[2]) < HEAD_BACK_RAD

    def close(self):
        """Back to the navigation pose, and robot.head no longer sent (robotd keeps that last target)."""
        self.yaw = 0.0
        self.stop_event.set()
        self.thread.join(timeout=1.0)
        try:
            self.commands.send("robot.head", self._target())
        except OSError:
            pass


class Microduck:
    """The Robot (navette.interfaces). Built by open_robot."""

    def __init__(self, camera, imu, base, feeds, commands, meta, log, head=None):
        self.camera, self.imu, self.base, self.head = camera, imu, base, head
        self.feeds, self.commands, self._meta, self.log = feeds, commands, meta, log

    def on_stop(self, stop):
        pass  # the duck has no stop control of its own here: the page's STOP, the pad, robotctl

    def meta(self):
        return {**self._meta, "frames_dropped": self.camera.dropped,
                "feeds": {f.name: f.why for f in self.feeds}}

    def close(self):
        for f in self.feeds:
            f.stop()
        if self.head is not None:
            self.head.close()
        if self.base is not None:
            try:
                self.base.stop()
            except Exception as e:  # noqa: BLE001 - closing: log and go on
                self.log(f"microduck: stop on close: {e!r}")
        if self.commands is not None:
            self.commands.close()


def _wait(what, cond, feeds, timeout_s=OPEN_TIMEOUT_S):
    t_end = time.monotonic() + timeout_s
    while not cond():
        if time.monotonic() > t_end:
            whys = "; ".join(f"{f.name}: {f.why}" for f in feeds if f.why)
            raise RuntimeError(f"microduck: no {what} in {timeout_s:.0f} s ({whys or 'nothing said'})")
        time.sleep(0.02)


def open_robot(cfg, out_dir, dry_run=False, use_base=True, log=print, record="all"):
    """The live robot, from the duck's daemons. The legs only move after a START. With [adapter] head_nav the head
    is held at that pose from here on (the survey turns it), even in a dry run (only the legs are dry); without
    it, the head is left alone."""
    a = cfg.adapter
    clock = DuckClock()
    state = State(clock, a["state_lead_s"], a.get("camera_pitch_deg", 0.0))
    feeds = []
    first = []
    robot_feed = Feed(a["robot_socket"], request("robot.subscribe", {"hz": None}), "robot.state", state.on_message,
                      log, name="robot.state")
    feeds.append(robot_feed)
    robot_feed.start()
    camera_holder = {}

    def on_floor(p):
        if "camera" in camera_holder:
            camera_holder["camera"].on_message(p)
        elif p.get("intrinsics"):
            first.append(p)

    floor_feed = Feed(a["media_socket"], request("media.floorSubscribe", {"hz": a["floor_hz"] or None}),
                      "media.floorSeen", on_floor, log, name="floor")
    feeds.append(floor_feed)
    imu = DuckImu(state, clock)
    imu_feed = Feed(a["robot_socket"], request("head_imu.stream"), "head_imu.frame", imu.on_message, log,
                    name="head_imu")
    feeds.append(imu_feed)
    commands, head = None, None
    try:
        _wait("robot.state", lambda: state.latest() is not None, feeds)
        floor_feed.start()
        imu_feed.start()
        _wait("floor look with the camera's intrinsics (is [floor_seg] enabled?)", lambda: bool(first), feeds)
        camera = DuckCamera(first[0], state, clock, log)
        camera_holder["camera"] = camera
        _wait("head IMU sample", lambda: bool(imu.samples), feeds)
        base = None
        if use_base or a.get("head_nav") is not None:
            commands = Commands(a["robot_socket"], CLIENT, API_VERSION, log)
        if use_base:
            base = DuckBase(state, clock, commands, dry_run, log)
        if a.get("head_nav") is not None:
            if len(a["head_nav"]) != 4:
                raise ValueError("[adapter] head_nav: [neck_pitch, head_pitch, head_yaw, head_roll], rad")
            head = DuckHead(state, commands, a["head_nav"], log)
        p = state.latest()
        meta = {"script": "navette.robots.microduck", "intrinsics": camera.intrinsics,
                "mask_shape": list(camera.mask_shape), "policy": p.get("policy"), "head": p.get("head"),
                "clock_offset_s": clock.offset, "state_lead_s": a["state_lead_s"],
                "camera_pitch_deg": a.get("camera_pitch_deg", 0.0),
                "R_cam_imu": imu_to_camera(p, state.tilt).tolist(), "T_base_cam": camera_pose(p, state.tilt).tolist()}
        log(f"microduck: robot.state, floor ({camera.mask_shape[1]}x{camera.mask_shape[0]}) and head IMU flowing; "
            f"policy {p.get('policy')}")
        return Microduck(camera, imu, base, feeds, commands, meta, log, head)
    except BaseException:
        for f in feeds:
            f.stop()
        if head is not None:
            head.stop_event.set()
        if commands is not None:
            commands.close()
        raise
