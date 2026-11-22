"""Keyframes: the few frames of a run worth keeping for a floor dataset (--record keyframes).

Consecutive frames of a run are nearly the same picture (7-8 Hz at 0.15 m/s: 2 cm apart). A frame is kept when
the camera has moved MIN_MOVE_M or turned MIN_TURN_DEG since the last kept one, at least MIN_GAP_S after it,
and never while turning faster than MAX_TURN_DPS (motion blur, and in-place turns add views of the same spot).
About 200 frames per 10 min of exploration instead of ~4,500.

The selection only needs the camera pose of each step (the navigator's pose: x, y, heading), so it is the same
on the robot and on a recorded steps.csv. floor_seg.dataset.import_run subsamples again with its own (finer)
thresholds: a keyframes run imports as is.
"""
import math

MIN_MOVE_M = 0.5      # m moved since the last kept frame
MIN_TURN_DEG = 20.0   # deg turned since the last kept frame
MIN_GAP_S = 1.5       # s since the last kept frame, at least
MAX_TURN_DPS = 10.0   # deg/s: turning faster than this, no frame (in-place turns run at ~20-30 deg/s)


def heading_diff_deg(a, b):
    """a - b wrapped to [-180, 180) (degrees)."""
    return (a - b + 180.0) % 360.0 - 180.0


class KeyframeSelector:
    """want(t, pose) once per navigation step, in time order: whether to keep this step's frame."""

    def __init__(self, min_move_m=MIN_MOVE_M, min_turn_deg=MIN_TURN_DEG, min_gap_s=MIN_GAP_S,
                 max_turn_dps=MAX_TURN_DPS):
        self.min_move_m, self.min_turn_deg = min_move_m, min_turn_deg
        self.min_gap_s, self.max_turn_dps = min_gap_s, max_turn_dps
        self.prev = None   # (t, x, y, heading_deg) of the previous call: the turn rate
        self.kept = None   # the same for the last kept frame
        self.n = 0         # frames kept

    def want(self, t, pose):
        """t: the frame's capture time (s); pose: (x m, y m, heading rad) of the camera."""
        cur = (t, pose[0], pose[1], math.degrees(pose[2]))
        prev, self.prev = self.prev, cur
        if prev is not None and t > prev[0]:
            if abs(heading_diff_deg(cur[3], prev[3])) / (t - prev[0]) > self.max_turn_dps:
                return False
        elif prev is not None:
            return False  # no time step: no turn rate, wait for the next frame
        if self.kept is not None:
            moved = math.hypot(cur[1] - self.kept[1], cur[2] - self.kept[2])
            turned = abs(heading_diff_deg(cur[3], self.kept[3]))
            if t - self.kept[0] < self.min_gap_s or (moved < self.min_move_m and turned < self.min_turn_deg):
                return False
        self.kept, self.n = cur, self.n + 1
        return True
