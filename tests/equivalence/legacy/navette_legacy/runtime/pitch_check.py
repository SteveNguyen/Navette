"""A step the base cannot climb: its pitch rises and stays up while it drives (robot 1, 2026-11-28: on the kitchen
doorstep the camera pitch rose from its usual ~19 deg to 26-35 deg for 3 s, rocking, the robot barely moving,
until the base tipped onto its front rest and cut its motors). The floor model calls such a doorstep floor, by
design (it must not seal the doorway), so nothing else sees it.

PitchCheck: the camera pitch (head IMU: the base's pitch plus the head's fixed navigation pitch) above its running
baseline (the median of the last BASE_S of driving) by more than THR_DEG for HOLD_S. Offline, the robot 1 runs of
2026-11-27 and 2026-11-28 (~30 min of driving): never above 6 deg for 0.3 s while driving normally (max 6.0 once,
briefly; 8 deg for 0.4 s once, a doorstep it crossed), and above it 3 s before the tip.

When it fires, the runtime marks a strip just ahead of the robot costly in the navigator's map (zone_ahead,
OccupancyGrid.forbid): the planner's paths pay to cross it (frontier COSTLY_K), so it goes another way when there
is one, and crosses it again when there is none. Not a wall (2026-11-29, the user's choice: as a wall, one bump on
the living-room doorstep closed the room and the exploration "finished"). No reverse: the camera does not see
behind.
"""
import math
from collections import deque

THR_DEG = 6.0     # pitch above the baseline ...
HOLD_S = 0.3      # ... for this long: fire
BASE_S = 10.0     # baseline: median pitch of the last BASE_S of driving ...
BASE_MIN_S = 2.0  # ... once it spans this long (none at a START: no check before)
COOLDOWN_S = 3.0  # at most one firing per COOLDOWN_S (the robot may stay pitched while it turns away)
ZONE_DEPTH_M = 0.2   # the costly strip: from the footprint's front edge this far ahead ...
ZONE_MARGIN_M = 0.05  # ... and this much wider than the footprint on each side


class PitchCheck:
    def __init__(self):
        self.samples = deque()  # (t, pitch deg) while driving, the last BASE_S
        self.above_since = None
        self.last_fire = -math.inf
        self.excess = 0.0       # the last step's pitch above the baseline (deg)

    def update(self, t, pitch_deg, driving):
        """One step: t (s), the camera pitch down (deg), whether the base drives. True when it fires."""
        if not driving:  # stopped, standing up, carried: a new baseline from the next drive
            self.samples.clear()
            self.above_since = None
            return False
        self.samples.append((t, pitch_deg))
        while self.samples and self.samples[0][0] < t - BASE_S:
            self.samples.popleft()
        if t - self.samples[0][0] < BASE_MIN_S:
            return False
        base = sorted(p for _, p in self.samples)[len(self.samples) // 2]
        self.excess = pitch_deg - base
        if self.excess <= THR_DEG:
            self.above_since = None
            return False
        self.above_since = t if self.above_since is None else self.above_since
        if t - self.above_since >= HOLD_S and t - self.last_fire >= COOLDOWN_S:
            self.last_fire = t
            return True
        return False


def zone_ahead(x, y, heading, radius, res=0.025):
    """Fixed-frame points (N, 2) covering the strip ahead of a robot at (x, y, heading) (the base's heading) of
    footprint radius: from the footprint's front edge to ZONE_DEPTH_M beyond, the footprint's width plus
    ZONE_MARGIN_M each side; every res."""
    import numpy as np

    d = np.arange(radius, radius + ZONE_DEPTH_M + 1e-9, res)
    s = np.arange(-(radius + ZONE_MARGIN_M), radius + ZONE_MARGIN_M + 1e-9, res)
    dd, ss = (a.ravel() for a in np.meshgrid(d, s))
    c, sn = math.cos(heading), math.sin(heading)
    return np.column_stack([x + c * dd - sn * ss, y + sn * dd + c * ss])
