"""Map only standing still, sweeping the head slowly (config [survey]; off when the table is absent).

For a robot whose camera shakes while it moves (the microduck: walking, its camera pitches and rolls +-7 deg at
~1.5 Hz, and a frame taken mid-step puts the floor tens of cm off): its frames go into the map only once the base
has been still for still_s (Still; the loop switches Navigator.set_mapping). While it walks it plans on that map
and checks its commands against its current scan, as before.

Survey: at START and every every_m driven or every_deg turned, the robot stops, waits to be still, maps
straight ahead for settle_s, then sweeps the head, ahead -> yaw_deg left -> yaw_deg right -> ahead, at
yaw_rate_dps, every frame into the map (each frame's camera pose is measured, so the sweep's speed costs nothing
until the picture blurs). With turn_deg, it then turns the base that much in place (left, at up to turn_w), waits
to be still and looks again: a 90 deg sweep, a half turn and another sweep see all around. The head moves only if
the adapter's Head has look_yaw; without it the survey maps straight ahead only.

Survey.frame(t, still, pose) tells the loop what to do with each frame while active: HOLD (zero velocity, frame
not used), LOOK (zero velocity, frame into the map: Navigator.observe), TURN (turn in place at Survey.w rad/s,
frame not used); None when not active. Survey.notes: what went wrong, for the loop's log.
"""
import math

HOLD, LOOK, TURN = "hold", "look", "turn"
TURN_DONE_DEG = 5.0    # the half turn ends this close to its angle (the odometry places what is seen next) ...
TURN_SLOW_DEG = 30.0   # ... slowing over its last this many degrees, ...
TURN_MIN_W = 0.3       # ... to no slower than this (rad/s: the gait's slowest sure turn, explore.spin_w_min)


class Still:
    """The base has been still for still_s without a break."""

    def __init__(self, still_s):
        self.still_s, self.since = still_s, None

    def update(self, t, now):
        if not now:
            self.since = None
            return False
        self.since = t if self.since is None else self.since
        return t - self.since >= self.still_s


def still_now(cfg, sent, v, w):
    """No command sent and the odometry says the base does not move (cfg: config Survey)."""
    return tuple(sent) == (0.0, 0.0) and abs(v) < cfg.still_v and abs(w) < cfg.still_w


def sweep_yaw(s, yaw):
    """Head yaw (rad) after s rad of sweep: 0 -> +yaw -> -yaw -> 0 (4 yaw in all), then 0."""
    if s < yaw:
        return s
    if s < 3 * yaw:
        return 2 * yaw - s
    if s < 4 * yaw:
        return s - 4 * yaw
    return 0.0


class Survey:
    def __init__(self, cfg, head):
        """cfg: config Survey. head: the robot's Head, or None."""
        self.cfg = cfg
        self.head = head if head is not None and hasattr(head, "look_yaw") else None
        self.yaw = math.radians(cfg.yaw_deg) if self.head is not None else 0.0
        self.rate = math.radians(cfg.yaw_rate_dps)
        self.back_s = (self.head.move_s if self.head is not None else 0.0) + cfg.settle_s
        self.phase, self.t_phase, self.t_last, self.s = None, 0.0, None, 0.0
        self.retried, self.failed, self.anchor, self.count = False, False, None, 0
        self.turn = math.radians(cfg.turn_deg)
        self.legs = 2 if self.turn > 0 else 1  # looks: one, or one each side of the turn
        self.turn_timeout_s = self.turn / cfg.turn_w * 2 + 3.0 if self.turn > 0 else 0.0
        self.leg, self.w, self.turned, self.th_last, self.notes = 0, 0.0, 0.0, None, []

    @property
    def active(self):
        return self.phase is not None

    def due(self, pose):
        """The base moved every_m or turned every_deg since the last survey ended (pose: x, y, heading)."""
        if self.anchor is None:
            return True
        a = self.anchor
        turned = abs((pose[2] - a[2] + math.pi) % (2 * math.pi) - math.pi)
        c = self.cfg
        return (c.every_m > 0 and math.hypot(pose[0] - a[0], pose[1] - a[1]) >= c.every_m) or \
            (c.every_deg > 0 and turned >= math.radians(c.every_deg))

    def begin(self, t):
        if self.active:
            return False
        self.phase, self.t_phase, self.t_last, self.s, self.count = "stop", t, None, 0.0, self.count + 1
        self.leg, self.w = 0, 0.0
        return True

    def cancel(self):
        """A STOP: the head back ahead, no survey under way."""
        if self.active and self.head is not None:
            self.head.look_back()
        self.phase, self.w = None, 0.0

    def frame(self, t, still, pose):
        dt = 0.0 if self.t_last is None else max(t - self.t_last, 0.0)
        self.t_last = t
        if self.phase == "stop":
            if not still:
                return HOLD
            self.phase, self.t_phase = "ahead", t
        if self.phase == "ahead":
            if not still:
                return HOLD
            if t - self.t_phase < self.cfg.settle_s:
                return LOOK
            if self.yaw <= 0:
                return self._next(t, pose)
            self.phase, self.s = "sweep", 0.0
            dt = 0.0
        if self.phase == "sweep":
            if not still:  # the legs moved under it: hold the head where it is, map nothing
                return HOLD
            self.s += self.rate * dt
            if self.s < 4 * self.yaw:
                self.head.look_yaw(sweep_yaw(self.s, self.yaw))
                return LOOK
            self.head.look_back()
            self.phase, self.t_phase, self.retried = "back", t, False
        if self.phase == "back":
            if t - self.t_phase < self.back_s:
                return LOOK if still else HOLD
            if not self.head.is_back():
                if not self.retried:
                    self.retried, self.t_phase = True, t
                    self.head.look_back()
                    return HOLD
                self.failed = True
            return self._next(t, pose)
        if self.phase == "turn":
            d = pose[2] - self.th_last
            self.turned += (d + math.pi) % (2 * math.pi) - math.pi  # summed: a half turn crosses +-pi
            self.th_last = pose[2]
            left = self.turn - self.turned
            timed_out = t - self.t_phase > self.turn_timeout_s
            if left > math.radians(TURN_DONE_DEG) and not timed_out:
                self.w = min(self.cfg.turn_w, max(TURN_MIN_W, self.cfg.turn_w * left / math.radians(TURN_SLOW_DEG)))
                return TURN
            if timed_out:
                self.notes.append(f"survey: turned {math.degrees(self.turned):.0f} of {self.cfg.turn_deg:.0f} deg "
                                  f"in {self.turn_timeout_s:.0f} s; looking from there")
            self.w, self.phase, self.t_phase = 0.0, "stop", t  # wait to be still, then look again
            return HOLD
        return None

    def _next(self, t, pose):
        """One look done: turn for the next, or the survey is over."""
        self.leg += 1
        if self.leg < self.legs:
            self.phase, self.t_phase, self.turned, self.th_last = "turn", t, 0.0, pose[2]
            self.w = min(self.cfg.turn_w, max(TURN_MIN_W, self.cfg.turn_w))
            return TURN
        self.phase, self.anchor = None, tuple(pose)
        return None
