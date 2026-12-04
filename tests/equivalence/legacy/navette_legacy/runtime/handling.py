"""Handling detection (docs/SLAM.md, version 2, item 1): was the robot lifted (and maybe carried) while it sat?

Then its odometry pose is not to be trusted (the wheels and gyro integrate a carry as nonsense, or not at all)
and the next START relocalises (navette.slam.reloc). A false alarm costs only that check; a missed lift leaves
the robot believing it is where it was picked up. So the detector leans sensitive.

Signals and thresholds, measured (lift test run 2026-11-22: 10 lifts, 3 nudges, knocks; base sitting):
- head accelerometer norm, mean over WINDOW_S, minus g: lifts 1.26-2.82 m/s2, nudges <= 0.17, rest (99.9th
  percentile) 0.05; ACC_DEV = 0.8;
- base tilt minus its rest tilt (max over the window): lifts 5-27 deg, nudges <= 1.6, rest 0.6; TILT_DEV = 4.
Either one over its threshold = handling. g and the rest tilt are learned while quiet (running averages), so a
sensor's offset does not matter (the head IMU read 9.74 m/s2 at rest). One knock (wheels spun to 12 rad/s) also
crossed them: accepted. Nudges (a few cm, a turn) stay under them: the base's wheels and gyro follow those.

While the base is not sitting still (standing up, balancing, sitting down) the detector does nothing, and for
SETTLE_S after it sat down (its own landing rocks it on the rest): a lift while balancing trips the base itself
(it stops, the run halts), and driving moves the head and tilts the base far more than a nudge. Recorded explore
runs: without this, their stand-ups, drives and sit-downs were one long "handling".

Use: add_accel(t, norm) per head IMU sample, add_tilt(t, deg) per base tilt reading, set_balancing(bool); handled
(bool) says whether a handling was seen since the last clear(); events lists (start, end) times.
"""
from collections import deque
from dataclasses import dataclass, field

WINDOW_S = 0.25
ACC_DEV = 0.8          # m/s2
TILT_DEV = 4.0         # deg
QUIET_S = 2.0          # an event ends after this long under both thresholds
SETTLE_S = 3.0         # ignored after the base sat down
LEARN_TC_S = 5.0       # time constant of the quiet-time averages of g and the rest tilt
G0 = 9.80665


@dataclass
class HandlingDetector:
    window_s: float = WINDOW_S
    acc_dev: float = ACC_DEV
    tilt_dev: float = TILT_DEV
    quiet_s: float = QUIET_S
    settle_s: float = SETTLE_S
    learn_tc_s: float = LEARN_TC_S
    handled: bool = False
    events: list = field(default_factory=list)   # [(start, end or None)]
    g: float = G0
    rest_tilt: float | None = None
    balancing: bool = False
    _acc: deque = field(default_factory=deque)    # (t, norm) within the window
    _tilt: deque = field(default_factory=deque)   # (t, deg) within the window
    _last_active: float | None = None
    _last_t: float | None = None
    _sat_at: float | None = None

    def set_balancing(self, on, t=None):
        """on: the base is not sitting still (any state but Stopped). The detector pauses while on, and for
        settle_s after it turns off at time t (and forgets its windows: driving is not a reference for rest)."""
        on = bool(on)
        if on != self.balancing:
            self._acc.clear()
            self._tilt.clear()
            if not on:
                self._sat_at = t
        self.balancing = on

    def add_accel(self, t, norm):
        self._push(self._acc, t, norm)
        self._step(t)

    def add_tilt(self, t, deg):
        self._push(self._tilt, t, deg)
        self._step(t)

    def clear(self):
        """The handling has been dealt with (relocalised): forget it."""
        self.handled = False

    @property
    def active(self):
        """An event is under way."""
        return bool(self.events) and self.events[-1][1] is None

    def _push(self, q, t, v):
        q.append((t, v))
        while q and q[0][0] < t - self.window_s:
            q.popleft()

    def _deviations(self):
        acc = abs(sum(v for _, v in self._acc) / len(self._acc) - self.g) if self._acc else 0.0
        tilt = max((abs(v - self.rest_tilt) for _, v in self._tilt), default=0.0) if self.rest_tilt is not None else 0.0
        return acc, tilt

    def _step(self, t):
        if self.balancing or (self._sat_at is not None and t - self._sat_at < self.settle_s):
            return
        dt = 0.0 if self._last_t is None else max(t - self._last_t, 0.0)
        self._last_t = t
        acc, tilt = self._deviations()
        if acc > self.acc_dev or tilt > self.tilt_dev:
            if not self.active:
                self.events.append((t, None))
            self.handled = True
            self._last_active = t
            return
        if self.active and t - self._last_active >= self.quiet_s:
            self.events[-1] = (self.events[-1][0], self._last_active)
        if self.active:
            return
        # quiet: learn g and the rest tilt (running averages; the first readings set them)
        k = min(dt / self.learn_tc_s, 1.0)
        if self._acc:
            m = sum(v for _, v in self._acc) / len(self._acc)
            self.g += k * (m - self.g)
        if self._tilt:
            m = sum(v for _, v in self._tilt) / len(self._tilt)
            self.rest_tilt = m if self.rest_tilt is None else self.rest_tilt + k * (m - self.rest_tilt)
