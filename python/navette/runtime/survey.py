"""Map only standing still, sweeping the head slowly (config [survey]; off when the table is absent).

For a robot whose camera shakes while it moves (the microduck: walking, its camera pitches and rolls +-7 deg at
~1.5 Hz, and a frame taken mid-step puts the floor tens of cm off): its frames go into the map only once the base
has been still for still_s (Still; the loop switches Navigator.set_mapping). While it walks it plans on that map
and checks its commands against its current scan, as before.

Survey: at START and every every_m driven or every_deg turned, the robot stops, waits to be still, maps
straight ahead for settle_s, then sweeps the head slowly, ahead -> yaw_deg left -> yaw_deg right -> ahead, at
yaw_rate_dps, every frame into the map (each frame's camera pose is measured: a slow sweep keeps the pose at the
capture right and the picture sharp). The head moves only if the adapter's Head has look_yaw; without it the
survey maps straight ahead only.

Survey.frame(t, still, pose) tells the loop what to do with each frame while active: HOLD (zero velocity, frame
not used), LOOK (zero velocity, frame into the map: Navigator.observe); None when not active.
"""
import math

HOLD, LOOK = "hold", "look"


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
        return True

    def cancel(self):
        """A STOP: the head back ahead, no survey under way."""
        if self.active and self.head is not None:
            self.head.look_back()
        self.phase = None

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
                return self._end(pose)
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
            return self._end(pose)
        return None

    def _end(self, pose):
        self.phase, self.anchor = None, tuple(pose)
        return None
