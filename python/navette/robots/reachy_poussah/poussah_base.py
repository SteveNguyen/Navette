"""The Poussah self-balancing base behind the Base contract (navette.interfaces), over a poussah_link.BaseLink.

What the contract's calls mean on this base (firmware docs/nav-link-api.md, sections 4 and 5):

  start()    refused unless a [nav] was received, the base is not in its Stopping state, and (except in a dry
             run) [hello] says protocol 1 and setup=7 (calibrated). From Stopped, also refused unless the wheels
             are still (REST_WHEEL_RAD_S) and, if [hello] gives the back fall limit (`back`), the base is on
             its back rest (tilt between REST_MIN_DEG and back + REST_ABOVE_DEG) or, with a warning, on its
             front rest (tilt between front - REST_ABOVE_DEG and -REST_MIN_DEG): the firmware's ready-to-stand
             bit was seen set with the base flat on its front and its wheels spinning (2026-11-20). A base disarmed
             by E1 (f bit 4 clear) is not refused: S0 re-arms it. Then: open the link's latch, claim control
             with nv0,0 (any nv from a link, while the base has no controller, makes that link its controller;
             allowed while sitting; S0 from a non-controller link is refused), and S0 (stand up) if the base
             sits. Events from before are history.
  command()  nv with the next sequence number (echoed by the base as cs). The controller's zero commands while
             STARTING and before the first navigator output are what keeps this base standing: without nv for
             0.5 s its dead-man zeroes the reference, and 3 s later its idle rule sits it down.
  stop()     ns (ramp to 0, keeps balancing), latched in the link: no nv goes out until the next start().
  park()     S1 (sit down) once the wheels are still. Decided on [nav] lines received after the stop only (an
             older line can predate S0 / the ns): STILL_LINES of them in a row with still wheels, or after
             STOP_TIMEOUT_S anyway. The reference vc / wc is 0 at once and says nothing: the measured wheel
             speeds are used. S1 is skipped only if such a line says the base sits (st 0) and no S0 was sent in
             this session (an S0 still on its way stands it up).
  status()   during a session, FAULT on: any [event] except the state changes of our own stand-up (to
             Liftoff while starting, to Balancing) and the `owner` event naming our link (the answer to our
             claim); no [nav] for NAV_STALE_S; once Balancing was reached: a [nav] in another state, or without
             our link's controller bit (our nv are then dropped by the base). So a tipped base, the dead-man,
             the firmware's estop (e.g. its runaway rule: both wheels past 16 rad/s for 0.25 s), a stop
             procedure started by the other link, a low-battery sit-down all halt the controller.
             STARTING until the first Balancing [nav] (after a stand-up: until its settle roll is over, see
             SETTLE_MIN_S), then DRIVING.
             Also the periodic tick: one clock-sync round trip (nq) per SYNC_S.
             Also the safety cut, in or out of a session: E1 (motor power stages off) on a `tipped` event, or
             when the base says Stopped with its motors on while a wheel spins past RUNAWAY_RAD_S for
             RUNAWAY_S. Measured 2026-11-20: after its forward cut-off the base reported Stopped, motors on,
             and drove both wheels at a steady 35-44 rad/s for 16 s with the robot on its front; ns and S1
             did nothing, only the power button (= E1) stopped them (a firmware bug, fixed there too).
  odometry() pose from the wheel angles and the base's gyro (poussah_link.Odometry); v from the wheel speeds,
             w from the gyro (gz) once its offset is known, else from the wheel speeds.

Dry run: the link's transport drops every command (poussah_link.LoggedTransport), so the base never stands
and never names us controller: start() skips the [hello] check and status() says DRIVING at once, without the
Balancing and controller checks. Events and the [nav] age are watched as in a real run.

After a watchdog halt (stop() without park()) the base keeps balancing; it sits down 3.5 s after the last nv:
the 0.5 s of its dead-man, then the 3 s of its idle rule (the firmware's pnk and pni).
"""
import time

from navette.interfaces import DRIVING, FAULT, STARTING, STOPPED, BaseStatus, Odometry, StartRefused
from navette.robots.reachy_poussah import poussah_link as pl

NAV_STALE_S = 0.3       # no [nav] for this long during a session: FAULT
STOP_TIMEOUT_S = 3.0    # stop -> S1 at the latest, wheels still or not
STILL_MS = 0.05         # wheel rim speed (m/s) under which a wheel counts as still
STILL_LINES = 3         # consecutive post-stop [nav] lines with still wheels: the base has stopped
# After a stand-up (S0) the base with the Mini on lurches ~14 cm BACK (the wheels roll under the centre of mass
# to lift it from its back rest), then sways ~14 cm FORWARD during its first ~2 s of balancing, whatever nv says
# (firmware and navigation floor tests). STARTING (zero commands only) lasts until it has balanced SETTLE_MIN_S
# with still wheels on the latest [nav], or SETTLE_MAX_S anyway; the navigator only drives after. The sway is
# not under the collision monitor: start with ~0.3 m clear ahead and behind.
SETTLE_MIN_S, SETTLE_MAX_S = 2.0, 4.0
SIT_SETTLE_S = 1.0  # after the base's own sit-down, time on its rest before a new stand-up is asked
SETTING_GAP_S = 0.03  # between two setting lines before a stand-up
WHEEL_R_DEFAULT = 0.0444  # m, the firmware's default wheel radius, if no [hello] gave r
SYNC_S = 1.0            # BaseLink.sync() period
RUNAWAY_RAD_S = 5.0     # a wheel faster than this while the base says Stopped with its motors on: runaway
RUNAWAY_S = 0.25        # ... for this long (two [nav] lines at 10 Hz), then E1
DISARM_REPEAT_S = 1.0   # E1 again if the runaway goes on (a lost line)
REST_WHEEL_RAD_S = 0.5  # START from Stopped: both wheels slower than this
# START from Stopped: on its back rest, tilt in [REST_MIN_DEG, back + REST_ABOVE_DEG]. [hello] back is the back
# fall limit, not the rest (no rest value on the link: ~14 deg with the Mini, other loads differ; firmware notes).
# REST_ABOVE_DEG 2.5, was 1: the beta base's back is its rest itself (14.96) and sat it read up to 16.4 deg
# (2026-11-30, START refused); the bound only has to catch a faulty IMU (-45 deg), the stops prevent more tilt.
REST_MIN_DEG, REST_ABOVE_DEG = 10.0, 2.5
# Base events outside a session are history, but some say the base is not well (2026-11-22: imu_fault twice, the
# accelerometer read ~0 g, the tilt swung around -45 deg and START was refused with no visible reason on the
# page): the last one, other than state / owner / stop / sit, is shown on the page (BaseStatus.notice) for NOTICE_S.
NOTICE_S = 60.0


def wheels_still(nav, r):
    """Both measured wheel speeds (wl, wr rad/s) below STILL_MS at the rim (r m): the base has stopped
    rolling. (vc / wc are only the reference, which ramps to 0 well before the base stops.)"""
    return max(abs(nav.wl), abs(nav.wr)) * r < STILL_MS


class PoussahBase:
    """link: a connected poussah_link.BaseLink. dry_run: the link's transport sends nothing that moves.
    clock: time source of the [nav] receive stamps (tests pass a fake). Calls are serialised by the controller
    (navette.interfaces), except odometry() which only reads the link."""

    balancing = True

    def __init__(self, link, dry_run=False, clock=time.monotonic, log=print, stand_settings=()):
        """stand_settings: setting lines (poussah_link.SETTING) sent before each stand-up, while Stopped, after
        the claim. The base keeps them in RAM only and boots with values that are NOT all right for the Mini
        (its wheel speed loop), so they are sent every time; see the robot config."""
        self.link, self.dry_run, self.clock, self.log = link, dry_run, clock, log
        self.stand_settings = tuple(stand_settings)
        for line in self.stand_settings:  # bad config: an error at start-up, not at the first START
            if not pl.SETTING.fullmatch(line):
                raise ValueError(f"stand_settings: not a balance setting line: {line!r}")
        self._ready_bit_seen = False  # [nav] f READY_TO_STAND seen once: this firmware has it
        self._session = False    # between start() and stop()
        self._ready = False      # Balancing reached in this session
        self._fault = None       # reason, kept until stop()
        self._stood = False      # S0 sent in this session: park() must sit the base whatever [nav] says
        self._t_stop = clock()   # time of the last stop()
        self._seen = None        # last [nav] counted by park() (each line counted once)
        self._still = 0          # consecutive post-stop [nav] lines with still wheels
        self._balancing_since = None  # first Balancing [nav] of this session (settle after a stand-up)
        # The base's own stop procedure (an [event] stop, e.g. its idle rule 3.5 s after the last nv) sits it down
        # and releases control; until it sits, a claim is ignored although [nav] still says Balancing (floor
        # test: our nv0,0 then went unanswered, no controller bit). START is refused until it has sat.
        self._sitting_down = False
        self._sat_at = None  # first Stopped [nav] seen by start() after such a stop
        self._next_sync = clock()
        self._spin_since = None  # first [nav] of the current Stopped-motors-on-wheels-spinning stretch
        self._disarmed_at = None  # last E1 sent
        self._notice = None       # (text, receive time) of the last base event outside a session (NOTICE_S)

    # --- contract
    def odometry(self):
        nav, pose = self.link.latest()
        hello = self.link.hello
        if nav is None or pose is None:  # no [nav] yet, or no [hello] with r and track
            return None
        # wheel speeds in the firmware's wheel sign (poussah_link.Odometry): forward = both negative
        v = -hello.r * (nav.wl + nav.wr) / 2
        # yaw rate from the base's gyro when its offset is known, as the pose's heading (poussah_link.Odometry)
        if nav.gz is not None and nav.f & pl.F_GZ_OK:
            w = nav.gz
        else:
            w = hello.r * (nav.wl - nav.wr) / hello.track
        return Odometry(nav.t_recv, pose[0], pose[1], pose[2], v, w)

    def start(self):
        # events from before START are history (logged), except a stop procedure, and the safety cut sees them
        nav = self.link.latest()[0]
        self._guard(nav, self._drain_events())
        if nav is None:
            raise StartRefused("no [nav] from the base")
        self._ready_bit_seen |= bool(nav.f & pl.F_READY_TO_STAND)
        if self._ready_bit_seen and nav.st == pl.STOPPED:
            # the firmware says when an S0 would pass its tilt check: no guessed delay
            if not nav.f & pl.F_READY_TO_STAND:
                raise StartRefused("the base is not ready to stand yet (still settling on its rest): try again",
                                   transient=True)
            self._sitting_down, self._sat_at = False, None
        if self._sitting_down and nav.st == pl.STOPPED:  # firmware without that bit
            # just landed: the base refuses S0 ("tilt filter off") while it still rocks on its rest (floor test:
            # S0 20 ms after Stopped, tilt still rising 10.8 -> 13.9 deg). Wait SIT_SETTLE_S after landing.
            if self._sat_at is None:
                self._sat_at = nav.t_recv
            if nav.t_recv - self._sat_at >= SIT_SETTLE_S:
                self._sitting_down, self._sat_at = False, None
        if nav.st not in (pl.STOPPED, pl.LIFTOFF, pl.BALANCING):
            raise StartRefused(f"base state {nav.st} (Stopping): try again", transient=True)
        if self._sitting_down:
            raise StartRefused("the base is sitting down after its own stop: try again once it sits", transient=True)
        if not self.dry_run:
            ok, why = self.link.hello_ok()
            if not ok:
                raise StartRefused(why)
            if nav.st == pl.STOPPED:
                self._check_on_rest(nav)
        self._session, self._ready, self._fault, self._stood = True, False, None, False
        self._balancing_since = None
        self.link.resume()
        self.link.send_velocity(0.0, 0.0)  # the claim
        if nav.st == pl.STOPPED:
            for i, line in enumerate(self.stand_settings):  # while Stopped, after the claim
                if i:
                    time.sleep(SETTING_GAP_S)  # the firmware's own tool spaces them so; 12 lines ~0.35 s
                self.link.setting(line)
            self._stood = True  # before the write: a stop must sit it even if the write fails half-way
            self.link.stand()

    def command(self, v, w):
        return self.link.send_velocity(v, w)  # None (nothing sent) while the link's latch is closed

    def stop(self):
        self._session, self._fault = False, None
        self._t_stop, self._seen, self._still = self.clock(), None, 0
        self.link.halt()  # the latch is set before the write, so it holds even if this raises LinkError

    def park(self):
        nav = self.link.latest()[0]
        post = nav is not None and nav.t_recv > self._t_stop  # received after the stop
        if post and nav is not self._seen:
            self._seen = nav
            self._still = self._still + 1 if wheels_still(nav, self._wheel_r()) else 0
        if self._still < STILL_LINES and self.clock() - self._t_stop <= STOP_TIMEOUT_S:
            return False
        sits = post and nav.st == pl.STOPPED and not self._stood
        if not sits:
            self.link.sit()
            self._sitting_down, self._sat_at = True, None  # as after its own stop: no S0 until it has landed
        self._stood = False
        return True

    def status(self):
        now = self.clock()
        if now >= self._next_sync:
            self._next_sync = now + SYNC_S
            self.link.sync()  # a dead link: the next write raises LinkError and the controller halts
        nav = self.link.latest()[0]
        if nav is not None:
            self._ready_bit_seen |= bool(nav.f & pl.F_READY_TO_STAND)
        events = self._drain_events()
        self._guard(nav, events)  # in or out of a session
        low = bool(nav is not None and nav.f & pl.F_LOW_BATTERY)
        silent = nav is None or now - nav.t_recv > NAV_STALE_S
        notice = ""
        if self._notice is not None and now - self._notice[1] <= NOTICE_S:
            notice = f"{self._notice[0]} {now - self._notice[1]:.0f} s ago"
        if not self._session:
            if silent:
                return BaseStatus(FAULT, f"no [nav] for {NAV_STALE_S} s", low, notice)
            return BaseStatus(STOPPED, "", low, notice)
        if self._fault is None:
            self._fault = self._judge(nav, events, silent)
        if self._fault is not None:
            return BaseStatus(FAULT, self._fault, low, notice)
        return BaseStatus(DRIVING if self._ready else STARTING, "", low, notice)

    # --- helpers
    def _check_on_rest(self, nav):
        """Raise StartRefused unless the sitting base is still and on one of its rests (see start in the module
        doc). The front rest (tilt in [front - REST_ABOVE_DEG, -REST_MIN_DEG], [hello] front) is allowed with a
        warning, logged and shown on the page: the base stands up from it too (robot 1, 2026-11-28: tipped onto
        it on a doorstep, START was refused and the robot had to be set back by hand)."""
        if max(abs(nav.wl), abs(nav.wr)) >= REST_WHEEL_RAD_S:
            raise StartRefused(transient=True, message=f"the wheels are turning ({nav.wl:+.1f} / {nav.wr:+.1f} rad/s): the base must sit "
                               "still on its rest")
        kv = self.link.hello.kv if self.link.hello is not None else {}
        back, front = kv.get("back"), kv.get("front")
        if not isinstance(back, (int, float)):
            return
        if REST_MIN_DEG <= nav.tilt <= back + REST_ABOVE_DEG:
            return
        if isinstance(front, (int, float)) and front - REST_ABOVE_DEG <= nav.tilt <= -REST_MIN_DEG:
            text = f"START from the FRONT rest (tilt {nav.tilt:+.1f} deg): the base stands up from its front"
            self.log(f"base: {text}")
            self._notice = (text, self.clock())
            return
        rests = f"{REST_MIN_DEG:.0f} to {back + REST_ABOVE_DEG:.0f}" + (
            f", or {front - REST_ABOVE_DEG:.0f} to {-REST_MIN_DEG:.0f} on the front rest"
            if isinstance(front, (int, float)) else "")
        raise StartRefused(f"the base is not on a rest (tilt {nav.tilt:+.1f} deg, expected {rests}): sit it on "
                           "its rest")

    def _guard(self, nav, events):
        """The safety cut (module doc, status): E1 on a `tipped` event, or on a Stopped base whose motors are
        on while a wheel spins past RUNAWAY_RAD_S for RUNAWAY_S; again every DISARM_REPEAT_S while it lasts."""
        now = self.clock()
        tipped = any(e.ev == "tipped" for e in events)
        spinning = (nav is not None and nav.st == pl.STOPPED and bool(nav.f & pl.F_MOTORS_ON)
                    and max(abs(nav.wl), abs(nav.wr)) > RUNAWAY_RAD_S)
        if not spinning:
            self._spin_since = None
        elif self._spin_since is None:
            self._spin_since = nav.t_recv
        runaway = spinning and nav.t_recv - self._spin_since >= RUNAWAY_S
        if not (tipped or runaway):
            return
        if self._disarmed_at is not None and now - self._disarmed_at < DISARM_REPEAT_S and not tipped:
            return
        self._disarmed_at = now
        why = "tipped" if tipped else f"Stopped with the motors on and the wheels at {nav.wl:+.1f} / {nav.wr:+.1f} rad/s"
        self.log(f"base: SAFETY CUT (E1, motors off): {why}")
        self.link.disarm()

    def _judge(self, nav, events, silent):
        """The reason this session must end, or None. Also notes that Balancing was reached."""
        for e in events:
            to = e.details.get("to")
            if e.ev == "state" and (to == pl.BALANCING or (not self._ready and to == pl.LIFTOFF)):
                continue  # a stand-up's own state changes
            if e.ev == "owner" and e.details.get("link") == self.link.link_name:
                continue  # our claim at START
            return f"event {e.ev} {e.details or ''}".strip()
        if silent:
            return f"no [nav] for {NAV_STALE_S} s"
        if not self._ready:
            # and the base answered our claim (controller bit), else our nv would go nowhere
            self._ready = self.dry_run or (self._settled(nav) and self.link.is_controller(nav) is not False)
            return None
        if not self.dry_run and nav.st != pl.BALANCING:
            return f"[nav] st {nav.st} while driving"
        if not self.dry_run and self.link.is_controller(nav) is False:
            return "this link is not the base's controller ([nav] f)"
        return None

    def _settled(self, nav):
        """Balancing, and, if this session stood the base up, past its settle roll (SETTLE_MIN_S / MAX_S)."""
        if nav.st != pl.BALANCING:
            return False
        if not self._stood:  # it was already balancing at START: no stand-up roll to wait for
            return True
        if self._balancing_since is None:
            self._balancing_since = nav.t_recv
        dt = nav.t_recv - self._balancing_since
        return dt >= SETTLE_MAX_S or (dt >= SETTLE_MIN_S and wheels_still(nav, self._wheel_r()))

    def _wheel_r(self):
        h = self.link.hello
        return h.r if h is not None and h.r else WHEEL_R_DEFAULT

    def _drain_events(self):
        out = []
        while not self.link.events.empty():
            e = self.link.events.get_nowait()
            self.log(f"[event] {e.ev} st={e.st} {e.details} (session {'open' if self._session else 'closed'})")
            if e.ev == "stop":
                self._sitting_down = True
            # sit: the base sits on its rest by itself after every stop, once the session has closed (routine)
            if not self._session and e.ev not in ("state", "owner", "stop", "sit"):
                self._notice = (f"base event {e.ev} {e.details or ''}".strip(), self.clock())
            out.append(e)
        return out
