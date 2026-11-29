"""Stuck: the wheels turn but the robot does not move (robot 1, 2026-11-29: pushing at an obstacle the floor model
took for floor, the wheels spun 15 m and 938 deg in 20 s while the gyro saw 10 deg; the wheel odometry drew that
phantom drive into the map, and the saved map was wrecked).

StuckCheck: while the base drives, the wheels' distance over the last WIN_S (the odometry's speed, from the
wheels) against the camera image change over the same WIN_S (mean absolute difference of SIZE grey images,
0-255). Stuck when, of the last N such checks with the wheels over MIN_M, at least N_OF changed less than THR.
Offline, run 20261129-100210 (~590 frames with the wheels driving): stuck frames changed 0.5-6.8 (median 2.3),
driving ones 1.0-52 (5th percentile 2.4, median 19.7); 5 of 6 below 4.0 fired in both wheel-spinning episodes
(within 1 s) and never while driving normally.

Not a stall: commanded forward with the wheels still (pushing a wall) looks like every start from standstill of
the balancing base (~1 s of lean before it rolls), so it is left to the pitch check and the floor model.

When it fires, the runtime stops the drive, warns on the page and ends the SLAM chunk there (as a handling: the
odometry since is not trusted; the next START relocalises).
"""
import math
from collections import deque

WIN_S = 1.0       # the change and the wheel distance over this long
MIN_M = 0.15      # a check only when the wheels drove this far in WIN_S
THR = 4.0         # image change below this: the view did not move
N, N_OF = 6, 5    # stuck when N_OF of the last N checks are below THR
SIZE = (32, 24)   # the grey image compared (w, h)
COOLDOWN_S = 3.0  # at most one firing per COOLDOWN_S
TURN_CMD = 0.3    # update_turn: a turn commanded at least this fast (rad/s) ...
TURN_MEAS = 0.05  # ... with the gyro under this (rad/s) ...
TURN_S = 3.0      # ... for this long: stuck


def small_gray(image):
    """The SIZE grey image (float32) of a BGR frame, or None."""
    if image is None:
        return None
    import cv2
    import numpy as np

    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.resize(g, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)


class StuckCheck:
    def __init__(self):
        self.frames = deque()   # (t, small grey image, wheel distance so far) of the last WIN_S + margin
        self.checks = deque(maxlen=N)  # the last checks: image change below THR?
        self.dist = 0.0         # wheel distance driven (m)
        self.t_prev = None
        self.last_fire = -math.inf
        self.change = None      # the last check's image change
        self.turn_since = None  # update_turn: since when a commanded turn has not happened

    def update(self, t, wheel_v, image_small, driving):
        """One step: t (s), the wheels' speed (m/s, the odometry's v), this frame's small_gray (or None),
        whether the base drives. True when it fires."""
        if not driving or image_small is None:
            self.frames.clear()
            self.checks.clear()
            self.t_prev = None
            return False
        if self.t_prev is not None:
            self.dist += abs(wheel_v) * max(t - self.t_prev, 0.0)
        self.t_prev = t
        self.frames.append((t, image_small, self.dist))
        while len(self.frames) > 1 and self.frames[1][0] <= t - WIN_S:
            self.frames.popleft()
        t0, img0, d0 = self.frames[0]
        if t - t0 < WIN_S or t - t0 > WIN_S + 0.5 or self.dist - d0 < MIN_M:
            return False
        import numpy as np

        self.change = float(np.abs(image_small - img0).mean())
        self.checks.append(self.change < THR)
        if len(self.checks) == N and sum(self.checks) >= N_OF and t - self.last_fire >= COOLDOWN_S:
            self.last_fire = t
            self.checks.clear()
            return True
        return False

    def update_turn(self, t, w_cmd, w_meas, driving):
        """A turn that does not happen: commanded |w_cmd| >= TURN_CMD (rad/s, the command sent) while the measured
        yaw rate (w_meas, the gyro's) stays under TURN_MEAS for TURN_S. Robot 1, 2026-11-29: the base leant 7.6 deg
        forward against a step, the explorer commanded -0.5 rad/s for 110 s, wheels and gyro at 0 (the wheel-spin
        check needs the wheels to turn). A turn in place starts at once on this base (no lean first, unlike a
        drive), so this does not fire on a normal start. True when it fires."""
        turning = driving and abs(w_cmd) >= TURN_CMD
        if not turning or abs(w_meas) >= TURN_MEAS:
            self.turn_since = None
            return False
        self.turn_since = t if self.turn_since is None else self.turn_since
        if t - self.turn_since >= TURN_S and t - self.last_fire >= COOLDOWN_S:
            self.last_fire, self.turn_since = t, None
            return True
        return False
