"""Robot config: one TOML file per robot (robots/<name>.toml) -> typed parameters.

Every robot parameter the runtime uses comes from this file; none has a default in the code, so a missing or
misspelled key is an error at load time, not a silent fallback. The `[adapter]` table is the adapter's own
(link type, model and calibration files...): it is passed to the adapter as a dict, with the entries named in
`adapter.paths` resolved against the config file's folder.

    cfg = load("robots/reachy_poussah.toml")
    navette.SafetyParams(**cfg.safety_params())
"""
import dataclasses
import math
import os
import tomllib
from dataclasses import dataclass


@dataclass(frozen=True)
class RobotCfg:
    name: str
    adapter: str   # module with open(cfg, out_dir, ...) and open_replay(cfg, run_dir): navette.interfaces.Robot


@dataclass(frozen=True)
class Footprint:
    radius: float  # m, circle around the base frame's origin that contains the robot
    margin: float  # m, extra clearance kept by the collision monitor


@dataclass(frozen=True)
class Safety:
    """Collision monitor. Stopping distance planned at speed v: v * latency + v^2 / (2 decel), with
    latency = perception.stale_s + base_lag_s (Config.safety_params)."""
    v_max: float        # m/s, highest speed the monitor plans for (the controller's cap is controller.v_max)
    decel: float        # m/s^2, measured braking of the base
    base_lag_s: float   # s, measured delay between a stop command and the start of braking
    unseen_m: float     # m, where an obstacle is assumed in bearings the camera does not see
    reverse_max: float  # m/s, allowed reverse speed (the camera does not look back)
    step: float         # m, arc sampling
    n_speeds: int       # candidate speeds between 0 and the request


@dataclass(frozen=True)
class Perception:
    stale_s: float         # s, halt if the newest navigator output's frame was captured longer ago than this
    imu_max_age_s: float   # s, no navigation step if the newest IMU sample is older than this at the frame
    up_g_s: float          # s of IMU samples used to measure |g| before the attitude filter starts
    near_k: int            # near persistence: a scan sector's 'near' flag (obstacle filling the image bottom)
    near_n: int            # counts only if near in near_k of the last near_n scans; 1 of 1 = off (the core default)
    pose_at_capture: bool  # a frame's pose: the odometry interpolated at its capture time (Frame.t); false: the
    #                        latest odometry when the frame arrived (OdometryLocalization)
    map_size_m: float      # m, side of the navigator's map (OccupancyGrid size_m), centred where START happened


@dataclass(frozen=True)
class CameraCfg:
    body_z: float   # m, height of the base frame's origin (Frame.T_base_cam's reference) above the floor
    blind_m: float  # m, radius around the robot the camera cannot see at its navigation pose (the planner's
    #                 blind disk: about where the lowest image row meets the floor)


@dataclass(frozen=True)
class Explore:
    """Exploration behaviour (the arc controller)."""
    v_set: tuple  # m/s, candidate forward speeds. Those above safety.v_max are dropped (the collision monitor
    #               would cut them). controller.v_max is NOT applied here: the command is scaled down to it
    #               afterwards, so a candidate above it only says "as fast as allowed"
    near_known: bool  # the arcs put an obstacle off the image bottom at the clearance radius only where the map
    #                   does not explain it (the collision monitor's rule); false: everywhere (the core default)
    spin_flip_deg: float  # deg, latched turns in place: reverse only if the goal moved more than this since the
    #                       turn started (or on an overshoot); 0 = no latch (the core default)
    spin_lead_s: float    # s, the end of a turn in place is tested on heading + measured yaw rate x this
    spin_accel: float     # rad/s^2, slow down before the end of a turn in place (sqrt(2 a angle)); 0 = off
    spin_w_min: float     # rad/s, the lowest yaw rate of that slowdown (> 0)
    blocked_s: float      # s: blocked (recovery) after this long without an admissible arc / without progress
    blocked_progress: bool  # blocked only without progress (moved progress_m or turned progress_deg); false: the
    #                         prototype's rule, no admissible arc or no motion
    progress_m: float     # m
    progress_deg: float   # deg
    recover_replan: bool  # recovery: replan, turn toward the new path (same way or none: the previous turn's way);
    #                       false: 90 deg toward the freer side (the core default)
    recover_hold_s: float  # s, after that recovery the goal does not turn back toward the blocked way (0 = off)
    look360_m: float  # m, after driving this far since the last full look, turn in place a full circle (380 deg)
    #                   in one direction, for a complete local view (SLAM submaps); 0 = never (the core default)
    look_again_m: float  # m, with no reachable frontier left, drive to a viewpoint this close to an unreachable
    #                      one and do a full look there, each viewpoint once; 0 = never (the core default)


@dataclass(frozen=True)
class Behaviour:
    default: str      # "explore" (frontier exploration), "forward" (straight, through the collision monitor) or
    #                   "teleop" (driven from the phone page's joystick, through the collision monitor)
    forward_v: float  # m/s, the forward behaviour's request
    resume_n: int     # clear steps needed to move again after a stop (velocity smoother)
    resume_margin: float  # m, restart hysteresis: after a stop, a clear step must also fit with this much more
    #                       clearance than the collision monitor's margin (0 = none)


@dataclass(frozen=True)
class Teleop:
    """The teleop behaviour (phone joystick)."""
    timeout_s: float  # s, operator dead-man: no joystick update for this long -> request (0, 0)


@dataclass(frozen=True)
class ControllerCfg:
    v_max: float            # m/s, cap on what is sent to the base, after the collision monitor
    w_max: float            # rad/s
    cmd_hz: float           # command rate; must stay well above 1 / (the base's dead-man time)
    start_timeout_s: float  # s, halt if the base is not DRIVING this long after START


@dataclass(frozen=True)
class Page:
    port: int          # status page port
    timeout_s: float   # s, halt a run if the page has not polled for this long; 0 = off
    preview_s: float   # s between two previews (camera + map picture)


@dataclass(frozen=True)
class Glance:
    """Head glance at the ground just ahead (only used if the adapter provides a Head)."""
    n_frames: int       # settled head-down frames put into the map
    settle_s: float     # s waited after each head move
    cooldown_s: float   # s before another glance, unless the robot moved
    moved_m: float      # m: moved this far since the last glance = moved
    turned_deg: float   # deg: turned this much = moved
    retries: int        # times the move back is sent again if the head is not back


@dataclass(frozen=True)
class Slam:
    """SLAM shadow mode (navette.runtime.slam_shadow; docs/SLAM.md version 2). Optional table: absent = off.
    The run builds a map (submaps + keyframe images) and saves it per home; on START with a saved map and an
    unsure pose (first START, after a handling) the robot first turns in place and relocalises. Shadow: the
    result is logged and shown, the navigator is not changed."""
    enabled: bool
    maps_dir: str        # one map per home: <maps_dir>/<home>.npz (~ expanded)
    vocab: str           # place vocabulary (navette.slam.places), relative to the config file
    look_w: float        # rad/s of the relocalisation turn in place
    look_deg: float      # deg turned by it
    view_deg: float      # deg between two of its views
    live: bool           # the navigator's pose and map follow the current chunk's loop closures (runtime.slam_live;
    #                      needs enabled); false: shadow only
    reloc: str           # "votes" (places.relocalise_views: ORB, the place of the matched image) or "geo"
    #                      (slam.georeloc: XFeat, a relative pose per matched image; needs xfeat_model)
    xfeat_model: str     # XFeat network (.onnx, navette.slam.xfeat), relative to the config file; "" = none
    xfeat_width: int     # its input width (px; the model's: 320 for xfeat_320x160, 640 for xfeat_640x352)


@dataclass(frozen=True)
class Survey:
    """Map only standing still, sweeping the head slowly (navette.runtime.survey). Optional table: absent = off,
    and nothing changes. For a robot whose camera shakes while it moves (a legged robot): its frames go into the
    map only once the base has been still for still_s; every every_m driven or every_deg turned (and at each
    START, unless teleop) it stops, maps straight ahead for settle_s, then sweeps the head to yaw_deg left and
    right at yaw_rate_dps (if the adapter's Head has look_yaw), every frame into the map; then, with turn_deg,
    turns in place that much and looks again."""
    enabled: bool
    still_s: float       # s the base must have been still (no command sent, odometry under still_v, still_w)
    still_v: float       # m/s: odometry speed that counts as still
    still_w: float       # rad/s: odometry turn rate that counts as still
    every_m: float       # m driven since the last survey that starts the next (0: never on that count)
    every_deg: float     # deg turned since the last survey that starts the next (0: never on that count)
    yaw_deg: float       # deg of head yaw each side (0: straight ahead only)
    yaw_rate_dps: float  # deg/s of the head sweep
    settle_s: float      # s mapped straight ahead before the sweep, and waited after the head's move back
    turn_deg: float      # deg turned in place (left) between two looks (0: one look, no turn)
    turn_w: float        # rad/s of that turn, at most (it slows down over its last 30 deg)


SURVEY_OFF = Survey(False, 0.0, 0.02, 0.05, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.5)
SLAM_OFF = Slam(False, "~/navette/maps", "", 0.4, 380.0, 30.0, False, "votes", "", 320)
RELOC_METHODS = ("votes", "geo")


@dataclass(frozen=True)
class Config:
    path: str
    robot: RobotCfg
    footprint: Footprint
    safety: Safety
    perception: Perception
    camera: CameraCfg
    explore: Explore
    behaviour: Behaviour
    teleop: Teleop
    controller: ControllerCfg
    page: Page
    glance: Glance
    adapter: dict
    slam: Slam = SLAM_OFF
    survey: Survey = SURVEY_OFF

    def safety_params(self):
        """Keyword arguments of navette.SafetyParams. The latency is the oldest perception the watchdog lets
        drive (perception.stale_s) plus the base's own lag: raising one raises the planned stopping distance."""
        s = self.safety
        return {"radius": self.footprint.radius, "margin": self.footprint.margin, "v_max": s.v_max,
                "decel": s.decel, "latency": self.perception.stale_s + s.base_lag_s, "unseen_m": s.unseen_m,
                "reverse_max": s.reverse_max, "step": s.step, "n_speeds": s.n_speeds}

    def replace(self, section, **values):
        """A copy with some values of one section changed (command line overrides)."""
        return dataclasses.replace(self, **{section: dataclasses.replace(getattr(self, section), **values)})

    def as_dict(self):
        return dataclasses.asdict(self)


_SECTIONS = {"robot": RobotCfg, "footprint": Footprint, "safety": Safety, "perception": Perception,
             "camera": CameraCfg, "explore": Explore, "behaviour": Behaviour, "teleop": Teleop,
             "controller": ControllerCfg, "page": Page, "glance": Glance}
BEHAVIOURS = ("explore", "forward", "teleop")
_NUMBER = {"float": (int, float), "int": (int,), "str": (str,)}
# Ranges: every number is finite and >= 0; these are > 0 (a zero would divide, never time out, or stop
# nothing), and the page port is a port.
_OPTIONAL = {"slam": Slam, "survey": Survey}  # tables that may be absent (then: their *_OFF default)
_POSITIVE = {"safety": ("v_max", "decel", "step", "n_speeds"), "slam": ("look_w", "look_deg", "view_deg"),
             "survey": ("still_v", "still_w", "yaw_rate_dps", "turn_w"),
             "perception": ("stale_s", "imu_max_age_s", "near_k", "near_n", "map_size_m"),
             "camera": ("body_z",), "explore": ("spin_w_min",), "teleop": ("timeout_s",),
             "controller": ("v_max", "w_max", "cmd_hz", "start_timeout_s"),
             "page": ("port",), "glance": ("n_frames",)}


def _section(name, cls, raw):
    """One table -> its dataclass: every field present, no other key, the right type (ints accepted as
    floats; bool is not a number)."""
    names = {f.name: f.type if isinstance(f.type, str) else f.type.__name__ for f in dataclasses.fields(cls)}
    missing, extra = sorted(set(names) - set(raw)), sorted(set(raw) - set(names))
    if missing or extra:
        raise ValueError(f"[{name}]: " + "; ".join(
            f"{what} {keys}" for what, keys in (("missing", missing), ("unknown", extra)) if keys))
    for key, kind in names.items():
        v = raw[key]
        if kind == "tuple":  # a list of speeds
            if not isinstance(v, list) or not v or not all(
                    isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in v):
                raise ValueError(f"[{name}] {key} = {v!r}: expected a non-empty list of numbers > 0")
            continue
        if kind == "bool":  # a switch: true or false only
            if not isinstance(v, bool):
                raise ValueError(f"[{name}] {key} = {v!r}: expected bool")
            continue
        if isinstance(v, bool) or not isinstance(v, _NUMBER[kind]):
            raise ValueError(f"[{name}] {key} = {v!r}: expected {kind}")
        if kind != "str":
            positive = key in _POSITIVE.get(name, ())
            if not (math.isfinite(v) and (v > 0 if positive else v >= 0)):
                raise ValueError(f"[{name}] {key} = {v!r}: must be finite and {'> 0' if positive else '>= 0'}")
    if name == "page" and raw["port"] > 65535:
        raise ValueError(f"[page] port = {raw['port']!r}: must be at most 65535")
    if name == "perception" and raw["near_k"] > raw["near_n"]:
        raise ValueError(f"[perception] near_k = {raw['near_k']!r}: must be at most near_n ({raw['near_n']!r})")
    convert = {"float": float, "tuple": lambda v: tuple(float(x) for x in v)}
    return cls(**{k: convert.get(names[k], lambda v: v)(v) for k, v in raw.items()})


def load(path):
    """Read and check a robot config."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    unknown = sorted(set(raw) - set(_SECTIONS) - set(_OPTIONAL) - {"adapter"})
    absent = sorted(set(_SECTIONS) - set(raw))
    if unknown or absent:
        raise ValueError(f"{path}: " + "; ".join(
            f"{what} {keys}" for what, keys in (("missing tables", absent), ("unknown tables", unknown)) if keys))
    try:
        parts = {name: _section(name, cls, raw[name]) for name, cls in _SECTIONS.items()}
        parts.update({name: _section(name, cls, raw[name]) for name, cls in _OPTIONAL.items() if name in raw})
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    if parts["behaviour"].default not in BEHAVIOURS:
        raise ValueError(f"{path}: [behaviour] default must be 'explore', 'forward' or 'teleop'")
    adapter = dict(raw.get("adapter", {}))
    folder = os.path.dirname(os.path.abspath(path))
    for key in adapter.get("paths", []):  # files of the adapter, relative to the config file
        adapter[key] = os.path.normpath(os.path.join(folder, adapter[key]))
    if "slam" in parts and parts["slam"].vocab:
        parts["slam"] = dataclasses.replace(parts["slam"],
                                            vocab=os.path.normpath(os.path.join(folder, parts["slam"].vocab)))
    if "slam" in parts:
        s = parts["slam"]
        if s.reloc not in RELOC_METHODS:
            raise ValueError(f"{path}: [slam] reloc must be one of {', '.join(RELOC_METHODS)}")
        if s.reloc == "geo" and not s.xfeat_model:
            raise ValueError(f"{path}: [slam] reloc = 'geo' needs xfeat_model")
        if s.xfeat_model:
            parts["slam"] = dataclasses.replace(s, xfeat_model=os.path.normpath(os.path.join(folder, s.xfeat_model)))
    return Config(path=os.path.abspath(path), adapter=adapter, **parts)
