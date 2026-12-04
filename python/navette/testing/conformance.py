"""Conformance checks of a robot adapter against navette.interfaces. Each check raises AssertionError saying
what is wrong. The fake robot passes them (tests/test_conformance_fake.py); run them on a new adapter before
giving it to the runtime.

    check_camera(camera)
    check_imu(imu, up_c=...)        # robot standing still
    check_base(base)                # ROBOT MOTION: drives ~0.1 m forward, turns ~0.3 rad, then stops and parks

clock / sleep: the adapter's time base. A real robot uses the defaults (time.monotonic, time.sleep); the fake
robot on a ManualClock passes the clock and its sleep, and the checks run instantly.

The checks are the Rust runtime's (crates/navette-runtime src/testing/conformance.rs, bound in
navette._core._rt), same checks, same order, same messages. What only Python can see (a float that is an int,
a mask that is not C-contiguous, a state that is no state) is checked here first, on the adapter's way out,
by thin proxies handed to the Rust checks.
"""
import math
import time

import numpy as np

from navette._core import _rt
from navette.interfaces import DRIVING, FAULT, MAX_CAMERA_YAW_DEG, STARTING, STOPPED  # noqa: F401

STATES = (STOPPED, STARTING, DRIVING, FAULT)
PERIOD_S = _rt.conformance_PERIOD_S  # command period used here (20 Hz, as the controller)
# "Stopped" = the pose stays within STILL_M (forward) and STILL_RAD over STILL_WINDOW_S (balancing: wider)
STILL_WINDOW_S, STILL_RAD = _rt.conformance_STILL_WINDOW_S, _rt.conformance_STILL_RAD
STILL_M = {True: 0.03, False: 0.005}  # by Base.balancing


class _Camera:
    """The camera, its frames and masks type-checked as Python's checks did."""

    def __init__(self, camera):
        self._c = camera
        self.rays, self.rays_low, self.mask_shape = camera.rays, camera.rays_low, camera.mask_shape

    def read(self):
        frame = self._c.read()
        if frame is not None:
            assert isinstance(frame.t, float) and math.isfinite(frame.t), \
                f"Frame.t: time {frame.t!r} is not a finite float"
            T = np.asarray(frame.T_base_cam, float)
            assert T.shape == (4, 4) and np.allclose(T[3], [0, 0, 0, 1]), "Frame.T_base_cam: not a 4x4 pose"
        return frame

    def segment(self, frame):
        h, w = self.mask_shape
        mask = self._c.segment(frame)
        assert isinstance(mask, np.ndarray) and mask.dtype == bool and mask.shape == (h, w), \
            f"segment(): {type(mask).__name__} {getattr(mask, 'dtype', '')} {getattr(mask, 'shape', '')}, " \
            f"expected a bool array {(h, w)}"
        assert mask.flags.c_contiguous, "segment(): the mask must be C-contiguous (np.ascontiguousarray)"
        return mask


class _Imu:
    def __init__(self, imu):
        assert isinstance(imu.name, str), "Imu.name must be a str"
        self._i, self.name = imu, imu.name

    def read(self):
        return self._i.read()


class _Base:
    """The base, its odometry and status type-checked as Python's checks did."""

    def __init__(self, base):
        self._b = base

    @property
    def balancing(self):
        b = self._b.balancing
        assert isinstance(b, bool), "Base.balancing must be a bool"
        return b

    def odometry(self):
        o = self._b.odometry()
        if o is not None:
            assert len(o) == 6 and all(isinstance(x, float) and math.isfinite(x) for x in o), f"odometry(): {o!r}"
        return o

    def status(self):
        st = self._b.status()
        assert st.state in STATES, f"status().state {st.state!r} is not one of {STATES}"
        return st

    def start(self):
        return self._b.start()

    def command(self, v, w):
        return self._b.command(v, w)

    def stop(self):
        return self._b.stop()

    def park(self):
        return self._b.park()


def check_camera(camera, n_frames=5, timeout_s=10.0, max_yaw_deg=MAX_CAMERA_YAW_DEG, max_offset_m=0.05,
                 clock=time.monotonic, sleep=time.sleep):
    """Rays and mask shape; n_frames frames: capture times on the clock and strictly increasing, indices
    increasing, a proper camera pose within the mounting limits of the Camera contract, a C-contiguous bool
    mask of the right shape.
    max_yaw_deg: yaw of the optical axis off the base's +x. max_offset_m: horizontal distance of the camera
    from the base centre; pass half your footprint radius (the default is for a 0.1 m one)."""
    _rt.check_camera(_Camera(camera), n_frames, timeout_s, max_yaw_deg, max_offset_m, clock, sleep)


def check_imu(imu, up_c=None, duration_s=0.5, clock=time.monotonic, sleep=time.sleep):
    """Robot standing still for duration_s: samples arrive, each once, times on the clock and strictly
    increasing, acc ~9.81 m/s^2 (m/s^2, not g) pointing up, gyro ~0 (rad/s, not deg/s). Every sample is a
    measurement, from the very first one read() returns: finite, |acc| within 50 % of g.
    up_c: the expected 'up' in the camera frame (within 15 deg), if known; else only checked to point to the
    upper half of the image (camera y down: acc[1] < 0), which holds for a camera pitched less than 90 deg."""
    _rt.check_imu(_Imu(imu), up_c, duration_s, clock, sleep)


def check_base(base, v=0.1, w=0.3, drive_s=1.0, deadman_s=1.0, stop_s=0.3, start_timeout_s=10.0, inject_fault=None,
               clock=time.monotonic, sleep=time.sleep):
    """ROBOT MOTION on a real base (v m/s forward for drive_s, then w rad/s for drive_s, then two short
    forward drives; needs free floor).

    Checks, in order: no DRIVING and no motion before start(); start() reaches DRIVING through STARTING only;
    odometry on the clock; forward command -> x grows by about v * drive_s, measured v > 0; turn command ->
    theta grows (counter-clockwise), measured w > 0; the dead-man: the base stops by itself within deadman_s
    of the last command, and afterwards either the session goes on (the next command is applied) or the base
    reports FAULT with a reason (both allowed by the contract); stop() while driving brakes: the base is still
    (STILL_M, STILL_RAD over STILL_WINDOW_S) from stop_s after it on, having rolled at most about v * stop_s (a
    stop() that only latches leaves the base rolling until its dead-man); stop() is latched (commands
    ignored), park() returns True; then, if inject_fault is given (a function that makes the base fail), a new
    session reports FAULT with a reason.
    stop_s: the time the base needs to stop from v. It must be shorter than the base's dead-man time plus
    its braking, or a stop() that does not brake passes (the reference robot, 0.63 s of lag: 1.0)."""
    _rt.check_base(_Base(base), v, w, drive_s, deadman_s, stop_s, start_timeout_s, inject_fault, clock, sleep)


def check_robot(robot, up_c=None, drive=False, clock=time.monotonic, sleep=time.sleep, **base_kw):
    """Camera and IMU checks; with drive=True (ROBOT MOTION) the base's as well."""
    check_camera(robot.camera, clock=clock, sleep=sleep)
    check_imu(robot.imu, up_c=up_c, clock=clock, sleep=sleep)
    if drive and robot.base is not None:
        check_base(robot.base, clock=clock, sleep=sleep, **base_kw)
