"""The navigation loop on a robot: camera -> floor mask -> scan -> navigator -> controller -> base.

One process owns everything. Threads:
  perception (caller's thread)  frame -> odometry -> IMU 'up' -> floor mask -> scan -> Navigator.step ->
                                Controller.set_nav
  command    (controller.cmd_hz) Controller.tick: watchdogs, START / STOP sequencing, Base.command with the
                                latest navigator output
  page                          the status page (navette.runtime.page), served by the caller
  + the adapter's own threads (base link, IMU reader, stop button...)

Run folder (written here; the adapter adds its own recordings next to them, see its module):
  meta.json      clock, config, "args" (behaviour, forward_v, dry_run, base: whether there is one), "session"
                 (the recording session's name, or null), "robot" (the adapter's data, refreshed at the end),
                 frames (count), "record" ("all": the adapter saves every frame, the run replays; "keyframes":
                 only the frames a KeyframeSelector keeps, through Camera.save, no replay), keyframes (count)
  steps.csv      one row per navigation step, STEP_COLS + LIVE_COLS + ATT_COLS (a replay follows frame, run,
                 v_prev, state, and in a teleop run v_req, w_req)
  commands.csv   every call the controller made to the base (or would have: no base / dry run)
"""
import csv
import json
import math
import os
import threading
import time
import dataclasses
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from navette import interfaces as itf
from navette.runtime import controller as ctl
from navette.runtime.glance import Glance
from navette.runtime.localization import OdometryLocalization
from navette.runtime.pitch_check import PitchCheck, zone_ahead
from navette.runtime.stuck_check import StuckCheck, small_gray
from navette.runtime.survey import HOLD as SURVEY_HOLD, LOOK as SURVEY_LOOK, TURN as SURVEY_TURN, Still, Survey, \
    still_now
from navette.runtime.up import LiveUp

# steps.csv columns shared by the robot run and the replay (step_row)
STEP_COLS = ["t", "frame", "x", "y", "heading_deg", "cam_h", "pitch_down_deg", "v", "w", "v_req", "w_req", "state",
             "seg_ms", "scan_ms", "nav_ms"]
# robot-only columns: controller state, navigator run id (+1 per START) and the v_prev passed (the replay
# follows both), IMU source, latency from the frame's capture to set_nav (ms; for choosing perception.stale_s),
# and where the loop's time goes outside the mask / scan / navigator: waiting for the frame, the adapter's
# own stages inside Camera.read (Frame.ms: head pose read, frame save), the IMU read + filter, and the
# previous iteration's preview render
LIVE_COLS = ["ctrl", "run", "v_prev", "imu", "lat_ms", "wait_ms", "head_ms", "imu_ms", "save_ms", "preview_ms"]
# the camera's full attitude for the dataset import (with cam_h and pitch_down_deg): the roll (roll_deg) and the
# 'up' the scan used, in the camera frame. Last, in the robot run and in the replay, so that the columns before
# keep their places (runs recorded before have none: read steps.csv by column name)
ATT_COLS = ["roll_deg", "up_x", "up_y", "up_z"]
# robot runs: the mode of the step's START (chosen on the page: MODES), after everything else for the same reason
MODE_COLS = ["mode"]
# the planner's choice at the step: its target (frontier or goal, fixed frame; empty: none) and how many frontier
# cells it saw, after everything else. Robot 1, 2026-11-29: the explorer turned in place again and again and
# nothing recorded what it was turning to
TARGET_COLS = ["target_x", "target_y", "n_frontier"]


def target_row(nav):
    """The TARGET_COLS of a steps.csv row from the navigator (a test double may have no planner)."""
    target = getattr(nav, "target", None)
    frontier = getattr(nav, "frontier", None)
    tx, ty = ("", "") if target is None else (f"{target[0]:.3f}", f"{target[1]:.3f}")
    return [tx, ty, "" if frontier is None else str(len(frontier))]
# The modes a START can run (the page's choice): explore (relocalise first when the pose is unsure, then explore),
# relocalise (turn in place, relocalise, stop: needs [slam]), goto (relocalise first when the pose is unsure, then
# go to the page's goal on the saved map: needs [slam]), teleop (the operator drives through the collision
# monitor). "forward" (a straight request, for tests) only when the run was launched with it.
MODES = ("explore", "relocalise", "goto", "teleop")
SLAM_MODES = ("relocalise", "goto")
GOTO_PRIOR_M, GOTO_PRIOR_DEG = 0.05, 1.0  # goto: the prior walls are moved again when the placement moves this much
STOP_WAIT_S = 4.0  # at exit: time given to the command thread to finish the stop (park)
# A camera that saves every frame (camera.pause_saving exists) stops saving after this long IDLE, and saves again
# from the next START. Robot 1, 2026-11-27: the Wi-Fi was lost, Navette stayed IDLE for an hour and its frames
# filled the disk. A short stop keeps its frames (the replay stays continuous).
IDLE_SAVE_S = 30.0


@dataclass
class NavOut:
    """What the runtime reads of a navigator output (navette.Navigator.step returns an object with these
    fields); also built here for the zero-velocity hold of a head glance."""
    v: float          # m/s, what to send
    w: float          # rad/s, > 0 counter-clockwise
    v_req: float      # what the behaviour asked for, before the collision monitor
    w_req: float
    state: str        # behaviour state (GLANCE: set by the loop)
    finished: bool    # exploration done
    blind_stop: bool = False  # forward motion stopped only by the never-seen blind zone (a head glance helps)


def camera_pose(T_base_cam, up_c, body_z):
    """(camera height m, camera heading rad in the base frame) from the camera pose in the base frame.
    A body can rest tilted (the reference robot: ~7 deg), so the height is taken along the measured 'up', not
    the base z axis. Heading: the optical axis (camera z) projected on the base's horizontal plane (x forward,
    y left)."""
    up_body = T_base_cam[:3, :3] @ up_c
    fwd = T_base_cam[:3, 2]
    return body_z + float(up_body @ T_base_cam[:3, 3]), math.atan2(fwd[1], fwd[0])


def finite_odometry(odom):
    """odom, or None if one of its values is not finite: that is no odometry (no pose, so no step: a NaN pose
    or velocity would go through the map and the tilt trust)."""
    return odom if odom is not None and all(math.isfinite(x) for x in odom) else None


def usable_camera_pose(cam_h, cam_heading):
    """The camera is above the floor at a finite height and heading. Otherwise the scan means nothing (it
    sees nothing at all with a NaN height), and the loop takes no step."""
    return math.isfinite(cam_h) and cam_h > 0 and math.isfinite(cam_heading)


def camera_mount_warning(T_base_cam, radius):
    """A warning if the camera's mounting is outside what the navigator supports (the Camera contract in
    navette.interfaces), else None. Limits: MAX_CAMERA_YAW_DEG of yaw, half the footprint radius of
    horizontal offset."""
    yaw, offset = itf.camera_mount(T_base_cam)
    if abs(yaw) > itf.MAX_CAMERA_YAW_DEG:
        return (f"WARNING: the camera looks {yaw:+.0f} deg off the base's forward axis (limit "
                f"{itf.MAX_CAMERA_YAW_DEG:.0f}): the navigator takes straight ahead in the image for the "
                f"driving direction, the robot may drive toward what it does not look at")
    if offset > 0.5 * radius:
        return (f"WARNING: the camera is {offset:.2f} m from the base centre horizontally (limit {0.5 * radius:.2f},"
                f" half the footprint radius): the offset is ignored, ranges are off by up to that much")
    return None


def pitch_down_deg(up_c):
    """Optical axis angle below the horizon (deg) from 'up' in the camera frame (z optical axis)."""
    return math.degrees(math.asin(float(np.clip(-up_c[2], -1, 1))))


def roll_deg(up_c):
    """Camera roll about its optical axis (deg) from 'up' in the camera frame (x right, y down, z optical axis):
    0 when the image's vertical axis is in the vertical plane; > 0 when the camera is turned clockwise as seen
    from behind it (its right side down). With pitch p down and roll r, up_c = (-sin r cos p, -cos r cos p,
    -sin p), so r = atan2(-up_x, -up_y), whatever the pitch (undefined only looking straight up or down)."""
    return math.degrees(math.atan2(-float(up_c[0]), -float(up_c[1])))


def attitude_row(up_c):
    """The ATT_COLS of a steps.csv row: roll (deg) and 'up' in the camera frame."""
    return [f"{roll_deg(up_c):.2f}"] + [f"{float(u):.6f}" for u in up_c]


class BaseMotion:
    """(a, v, w) for the navigator's tilt trust, from the base's measured velocity (Odometry.v, w): a = dv/dt
    between steps, low-passed with tau_s (a balancing base rocks its wheels back and forth). Measured, not
    commanded: the reference ramps to 0 well before the base stops, and is 0 when a person pushes or carries
    the robot. One odometry sample per step: the base's telemetry is sampled at the frame rate (aliasing
    accepted)."""

    def __init__(self, tau_s=0.2):
        self.tau_s, self.v_prev, self.a = tau_s, None, 0.0

    def update(self, odom, dt):
        """odom: navette.interfaces.Odometry, or None (no base): still."""
        if odom is None:
            return 0.0, 0.0, 0.0
        if self.v_prev is not None and dt > 0:
            self.a += ((odom.v - self.v_prev) / dt - self.a) * min(1.0, dt / self.tau_s)
        self.v_prev = odom.v
        return self.a, odom.v, odom.w


def step_row(t_rel, idx, pose, cam_h, pitch, out, ms):
    """One steps.csv row (STEP_COLS); pose (x, y, heading) as passed to the navigator, ms (seg, scan, nav)."""
    return [f"{t_rel:.3f}", idx, f"{pose[0]:.3f}", f"{pose[1]:.3f}", f"{math.degrees(pose[2]):.1f}", f"{cam_h:.3f}",
            f"{pitch:.1f}", f"{out.v:.3f}", f"{out.w:.3f}", f"{out.v_req:.3f}", f"{out.w_req:.3f}", out.state,
            f"{ms[0]:.1f}", f"{ms[1]:.1f}", f"{ms[2]:.1f}"]


class Status:
    """What the perception loop shows on the page (written by one thread, read by the page: plain attributes).
    v_req, w_req: what the behaviour asked for at the last step (teleop: the joystick as the navigator took it);
    v_ok, w_ok: what the collision monitor and the resume gate allowed of it (before the controller's caps)."""

    def __init__(self, behaviour="", modes=()):
        self.hz, self.frames, self.imu, self.cam_h, self.pitch = 0.0, 0, "", None, None
        self.nav_state, self.preview, self.message = "", None, "starting"
        self.behaviour, self.v_req, self.w_req, self.v_ok, self.w_ok = behaviour, 0.0, 0.0, 0.0, 0.0
        self.modes = list(modes) or ([behaviour] if behaviour else [])  # what the page may choose for a START
        self.slam_map = None  # the SLAM shadow's picture (JPEG bytes; slam_view), or None
        self.slam_frame = None  # its pixels -> map frame (SlamView.frame), for the page's goal
        self.goal = None        # the page's goal (x, y, heading; the saved map's frame), for the goto mode
        self.goal_state = ""    # goto: the navigator's goal_state
        self.goal_path = None   # goto: the planned path (list of [x, y], map frame), drawn by the page

    def snapshot(self):
        return {"hz": round(self.hz, 1), "frames": self.frames, "imu": self.imu, "nav_state": self.nav_state,
                "cam_h": self.cam_h, "pitch": self.pitch, "message": self.message, "behaviour": self.behaviour,
                "modes": self.modes, "slam_frame": self.slam_frame,
                "goal": list(self.goal) if self.goal is not None else None, "goal_state": self.goal_state,
                "goal_path": self.goal_path,
                "v_req": round(self.v_req, 3), "w_req": round(self.w_req, 3), "v_ok": round(self.v_ok, 3),
                "w_ok": round(self.w_ok, 3), "slam_map": self.slam_map is not None}


class Joystick:
    """The operator's request of the teleop behaviour: set by the page (POST /api/teleop, any thread), read by
    the perception loop, which hands it to its navigator (Navigator.set_request) before each step: the
    navigator is used by one thread only. The navigator applies the operator's dead-man (teleop.timeout_s) on
    the time of the last set, on the clock of the frames (time.monotonic)."""

    def __init__(self, clock=time.monotonic):
        self.clock, self._lock, self._req = clock, threading.Lock(), None

    def set(self, v, w):
        with self._lock:
            self._req = (float(v), float(w), self.clock())

    def get(self):
        """(v, w, t of the set), or None before the first one."""
        with self._lock:
            return self._req


MOVING_V = 0.05  # m/s: applied speed from which the arc controller counts the robot as moving (its default)
# [slam] live: keyframes the navigator's map keeps (the core's 4000: ~33 min at one keyframe per 0.5 s). A rebuild
# after a loop closure starts from the kept keyframes only: with 4000 it would erase what the first of a longer
# run saw. 12000: ~100 min, ~90 MB (~7.5 KB each), twice that while a rebuild runs on a copy.
LIVE_MAX_KEYFRAMES = 12000
# Frontier choice (FrontierParams.gain_k): a frontier's cost divided by 1 + gain_k x its group's length (m). Robot 1,
# 2026-11-29 (replay of run 20261129-100210): nearest first, the open living-room door (a 1.8 m frontier, path
# 1.7-4.2 m) lost every time to the kitchen's slivers just ahead.
FRONTIER_GAIN_K = 2.0
# A target still a frontier NEAR_TIMEOUT_S after the robot came within NEAR_M and faced it is given up (the camera
# cannot see it from there; same replay: one held the robot 30 s, turning back and forth). OFF (NEAR_M 0): robot 1,
# 2026-11-29 afternoon, it gave nearby targets up one after the other (a door leaf, under furniture, a doorstep),
# the robot turning in place to each in turn, in and out of a room; to come back with the planner's target logged
# (TARGET_COLS) to see why such targets stay frontiers.
NEAR_M = 0.0
NEAR_TIMEOUT_S = 5.0
# A place banned (blocked on the way, not reached in time) GIVE_UP_BANS times is given up for good. Robot 1,
# 2026-11-29: with only banned frontiers left the planner retried the oldest at once, and two unreachable doorway
# targets alternated every 30 s (target_timeout_s), the robot turning between them.
GIVE_UP_BANS = 2


def navigator_params(cfg):
    """The core's parameter objects for a robot config: {"safety": SafetyParams, "grid": OccupancyGrid's
    keyword arguments, "frontier": FrontierParams, "explore": ExploreParams}. Everything that depends on the
    robot's geometry and speeds is derived here, in one place, from the config; the rest keeps the core's
    defaults (tuning, not geometry):
      footprint.radius            -> the footprint the grid marks free
      perception.map_size_m       -> the grid's size (and LIVE_MAX_KEYFRAMES keyframes with [slam] live)
      footprint.radius + margin   -> the distance the planner's paths keep from obstacles (the collision
                                     monitor's clearance)
      camera.blind_m              -> the planner's blind disk
      explore.v_set               -> the arc controller's candidate speeds, without those above safety.v_max
                                     (the collision monitor would cut them; if none is left: safety.v_max)
      "moving" threshold          -> MOVING_V, or half the slowest speed the robot is sent if that is less
                                     (the slowest candidate, or controller.v_max): a slow robot is not
                                     "blocked" for driving slowly
    The controller's cap (controller.v_max) is applied to the command afterwards (Controller, cap_speed), as
    the Python prototype did: it does not remove candidates here.
    The other [explore] keys (behaviour switches and timings: near_known, ...) are passed as they are, under
    the same names: their core defaults reproduce the prototype, a robot's config may turn them on."""
    import navette

    radius, margin = cfg.footprint.radius, cfg.footprint.margin
    v_set = [v for v in cfg.explore.v_set if v <= cfg.safety.v_max] or [cfg.safety.v_max]
    moving_v = min(MOVING_V, 0.5 * min(min(v_set), cfg.controller.v_max))
    switches = {f.name: getattr(cfg.explore, f.name) for f in dataclasses.fields(cfg.explore) if f.name != "v_set"}
    grid = {"robot_radius": radius, "size_m": cfg.perception.map_size_m}
    if cfg.slam.enabled and cfg.slam.live:
        grid["max_keyframes"] = LIVE_MAX_KEYFRAMES
    return {"safety": navette.SafetyParams(**cfg.safety_params()),
            "grid": grid,
            "frontier": navette.FrontierParams(clear=radius + margin, blind=cfg.camera.blind_m, gain_k=FRONTIER_GAIN_K,
                                               near_m=NEAR_M, near_timeout_s=NEAR_TIMEOUT_S,
                                               give_up_bans=GIVE_UP_BANS),
            "explore": navette.ExploreParams(v_set=v_set, moving_v=moving_v, rotate_in_place=True, **switches)}


def new_navigator(cfg, behaviour, forward_v, odometry):
    """A navette.Navigator for a robot config (navigator_params) with its resume gate (resume_n, and the
    restart hysteresis resume_margin), its near persistence (perception.near_k of near_n) and the teleop
    operator's dead-man (teleop.timeout_s). The single place where the runtime builds one."""
    import navette

    p = navigator_params(cfg)
    return navette.Navigator(p["safety"], behaviour=behaviour, odometry=odometry, resume_n=cfg.behaviour.resume_n,
                             forward_v=forward_v, grid=navette.OccupancyGrid(**p["grid"]), frontier=p["frontier"],
                             explore=p["explore"], resume_margin=cfg.behaviour.resume_margin,
                             near_k=cfg.perception.near_k, near_n=cfg.perception.near_n,
                             teleop_timeout_s=cfg.teleop.timeout_s)


def default_navigator(cfg, behaviour, forward_v):
    """run()'s make_navigator: (odometry, behaviour) -> new_navigator."""
    new_navigator(cfg, behaviour, forward_v, True)  # a bad parameter fails here, before the robot is opened
    return lambda odometry, b=behaviour: new_navigator(cfg, b, forward_v, odometry)


def run_modes(behaviour, slam):
    """The modes the page offers in a run launched with behaviour: MODES (relocalise and goto only with a SLAM
    shadow), the launch behaviour first (the default choice)."""
    modes = [m for m in MODES if m not in SLAM_MODES or slam is not None]
    return [behaviour] + [m for m in modes if m != behaviour]


def nav_behaviour(mode):
    """The navette.Navigator behaviour of a mode (relocalise: an explorer's, wrapped by RelocLook; goto: an
    explorer's with a goal, Navigator.set_goal)."""
    return "explore" if mode in SLAM_MODES else mode


class Goto:
    """The goto mode of one START: the page's goal (map frame) given to the navigator in its odometry frame
    through the current chunk's placement T (map <- odom; refined as the run goes, SlamShadow), and the saved
    map's walls as the grid's prior (moved again when T moves GOTO_PRIOR_M / GOTO_PRIOR_DEG). Without a placement
    once the START's relocalisation is over: why (the runtime stops).

    held: [slam] live, a function giving the loop correction the navigator's poses hold (SlamLive.held, nav =
    held o odom); None: the navigator is in the odometry frame. T is map <- the chunk's corrected frame
    (Chunk.T), corrected = C o odom with C the chunk's latest published correction (slam.correction), so
    map <- nav = T o C o held^-1 (= T once the live map holds C). Robot 1, 2026-11-29: without the live map,
    after loop closures of +6 deg the navigator's map was rotated against the saved map's walls and the goal:
    the plan crossed walls, the corridor's goal was unreachable."""

    def __init__(self, goal, slam, log, out_dir=None, held=None):
        self.goal, self.slam, self.log, self.out_dir = np.asarray(goal, float), slam, log, out_dir
        self.held = held
        self.prior_T, self.state, self.n_unreachable = None, "", 0

    def map_from_nav(self):
        """map <- the navigator's frame (x, y, theta), or None before the chunk is placed."""
        from navette.slam.metrics import compose, inverse

        T = self.slam.chunk.T
        if T is None:
            return None
        T = np.asarray(T, float)
        c, chunks = getattr(self.slam, "correction", None), getattr(self.slam, "chunks", None)
        if c is not None and chunks and c.chunk < len(chunks) and chunks[c.chunk] is self.slam.chunk:  # this chunk's: corrected <- odom
            T = compose(T[None], np.asarray(c.T[-1], float)[None])[0]
        if self.held is None:
            return T
        return compose(T[None], inverse(np.asarray(self.held(), float)[None]))[0]

    def update(self, nav, relocalising, pose=None):
        """Before a navigator step (pose: the one given to it, for unreachable()). Returns None, or the reason
        to stop."""
        from navette.slam.metrics import compose, inverse

        T = self.map_from_nav()
        if T is None:
            return None if relocalising else "goto: the robot's place in the saved map is unknown"
        Tinv = inverse(T[None])
        g = compose(Tinv, self.goal[None])[0]
        nav.set_goal(float(g[0]), float(g[1]), float(g[2]))
        moved = self.prior_T is None or math.hypot(*(T[:2] - self.prior_T[:2])) > GOTO_PRIOR_M or \
            abs(math.degrees(math.remainder(T[2] - self.prior_T[2], 2 * math.pi))) > GOTO_PRIOR_DEG
        if moved and nav.grid is not None and nav.grid.x0 is not None:
            def odom(p):  # map-frame points -> this navigator's odometry frame
                q = compose(np.broadcast_to(Tinv, (len(p), 3)), np.column_stack([p, np.zeros(len(p))]))
                return np.ascontiguousarray(q[:, :2]) if len(p) else np.zeros((0, 2))

            walls, seen = self.slam.prior_points()
            n = nav.grid.set_prior(odom(walls), odom(seen))
            self.prior_T = T
            self.log(f"goto: goal x {g[0]:.2f} y {g[1]:.2f} (odometry), {n} prior wall cells")
        state = nav.goal_state
        if state != self.state:
            self.state = state
            self.log(f"goto: {state}")
            if state == "unreachable" and pose is not None and nav.grid is not None and nav.grid.x0 is not None:
                self.unreachable(nav, pose, g)
        return None

    def unreachable(self, nav, pose, g):
        """Why no path (robot 1, 2026-11-28: unreachable from everywhere, not reproduced offline): the obstacle
        cells (blocked included) near the robot and the goal, logged; the grid saved to
        goto_unreachable_<n>.npz in the run folder."""
        grid = nav.grid
        obst, free = grid.masks()
        cells = np.argwhere(obst)
        centres = (cells + 0.5) * grid.res + [grid.x0, grid.y0]

        def near(p):  # (nearest obstacle cell centre's distance, obstacle cells within 0.3 m)
            d = np.hypot(*(centres - np.asarray(p[:2], float)).T) if len(centres) else np.array([np.inf])
            return float(d.min()), int((d < 0.3).sum())

        (dr, nr), (dg, ng) = near(pose), near(g)
        self.log(f"goto: unreachable from x {pose[0]:.2f} y {pose[1]:.2f}: nearest obstacle {dr:.2f} m "
                 f"({nr} cells within 0.3 m, {int(np.asarray(grid.forbidden).sum())} blocked in all); goal: "
                 f"nearest obstacle {dg:.2f} m ({ng} within 0.3 m)")
        if self.out_dir:
            path = os.path.join(self.out_dir, f"goto_unreachable_{self.n_unreachable}.npz")
            np.savez_compressed(path, obst=obst, free=free, forbidden=np.asarray(grid.forbidden),
                                log_odds=np.asarray(grid.log_odds), x0=grid.x0,
                                y0=grid.y0, res=grid.res, pose=np.asarray(pose, float), goal=np.asarray(g, float))
            self.n_unreachable += 1

    def path_map(self, nav, max_points=100):
        """The navigator's current path in the map frame (list of [x, y], at most max_points, for the page), or
        None (no path or no placement)."""
        from navette.slam.metrics import compose

        path, T = getattr(nav, "path", None), self.map_from_nav()
        if path is None or len(path) == 0 or T is None:
            return None
        p = np.asarray(path, float)[:, :2]
        p = p[np.unique(np.r_[np.arange(0, len(p), max(1, -(-len(p) // max_points))), len(p) - 1])]
        m = compose(np.broadcast_to(np.asarray(T, float), (len(p), 3)), np.column_stack([p, np.zeros(len(p))]))
        return np.round(m[:, :2], 3).tolist()


def keep_map(prev, nav, log):
    """Goto or explore START: the new navigator's grid takes the previous one's map (log-odds and costly cells)
    instead of starting empty. Robot 1, 2026-11-28: a goto after an explore had an empty live map; the plan crossed
    what the explore had just seen. 2026-11-29: each explore START re-explored the room it started in. Only valid
    in the same odometry frame (the caller: no handling since). Nothing to do without a grid or before its first
    update."""
    old, new = getattr(prev, "grid", None), getattr(nav, "grid", None)
    if old is None or new is None or old.x0 is None:
        return
    new.set_map(old.x0, old.y0, old.log_odds)
    blocked = np.argwhere(old.forbidden)
    if len(blocked):  # cell centres, back in the fixed frame
        new.forbid(np.ascontiguousarray((blocked + 0.5) * old.res + [old.x0, old.y0], dtype=float))
    driven = np.argwhere(old.driven)  # the path driven so far: the planner keeps it passable
    if len(driven):
        new.drive(np.ascontiguousarray((driven + 0.5) * old.res + [old.x0, old.y0], dtype=float))
    log(f"START: keeps this session's map ({int((np.abs(old.log_odds) > old.thr).sum())} cells known, "
        f"{len(blocked)} costly)")


def keep_live_map(prev, nav, log):
    """keep_map with [slam] live: the new navigator's grid takes the previous one's whole content (map, keyframes,
    costly and driven cells; OccupancyGrid.swap), so the next loop closure rebuilds what the earlier STARTs saw
    too (keep_map's copy forgets the keyframes). The previous navigator is not used again."""
    old, new = getattr(prev, "grid", None), getattr(nav, "grid", None)
    if old is None or new is None or old.x0 is None:
        return
    new.swap(old)
    log(f"START: keeps this session's map ({int((np.abs(new.log_odds) > new.thr).sum())} cells known, "
        f"{len(new.keyframes)} keyframes, {int(np.asarray(new.forbidden).sum())} costly)")


def default_up_filter(g):
    import navette

    return navette.UpFilter(g=g)


def free_space(camera):
    from navette import FreeSpace

    return FreeSpace(np.asarray(camera.rays, float), np.asarray(camera.rays_low, float), tuple(camera.mask_shape))


def write_meta(out_dir, meta):
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def run(robot, cfg, out_dir, stop_event, make_navigator, make_up_filter=default_up_filter, behaviour=None,
        forward_v=None, dry_run=False, web_app=None, on_controller=None, log=print, session=None, on_joystick=None,
        keyframes=None, slam=None):
    """The robot loop until stop_event.

    robot: navette.interfaces.Robot (already open). out_dir: the run folder (exists).
    make_navigator(odometry: bool, behaviour: str) -> a navette.Navigator (step, observe, grid); a new one at
    every START, for that START's mode (the page's choice among run_modes; behaviour: the default one).
    behaviour, forward_v: recorded in meta.json; each step's mode in steps.csv (the replay reads them). Mode
    "teleop": a Joystick takes the operator's request (the page's POST /api/teleop), given to the navigator
    before each step (Navigator.set_request).
    web_app: a FastAPI app to add the page routes to (served by the caller), or None.
    on_controller(ctrl): called once the Controller exists (other START / STOP sources); on_joystick(joystick):
    likewise for the teleop Joystick (other request sources, tests).
    session: a recording session's name, stored in meta.json ("session") for the dataset import.
    keyframes: a navette.runtime.keyframes.KeyframeSelector, or None (the adapter saves every frame). Asked at
    every navigation step while the controller is DRIVING (not the glance's frames); the frames it keeps go to
    camera.save(frame), which a camera opened for keyframes has.
    slam: a navette.runtime.slam_shadow.SlamShadow (config [slam] on), or None: fed every navigation step and the
    IMU samples; a START with an unsure pose turns in place first (RelocLook); the map is saved whenever the
    robot stops (IDLE again: SlamShadow.request_checkpoint, START waits meanwhile) and at exit. With
    [slam] live, the navigator's pose and map follow its loop closures (navette.runtime.slam_live)."""
    camera, imu, base = robot.camera, robot.imu, robot.base
    fs = free_space(camera)
    behaviour = behaviour or cfg.behaviour.default
    meta = {"clock": "time.monotonic", "started_wall": datetime.now().isoformat(), "config": cfg.as_dict(),
            "args": {"behaviour": behaviour,
                     "forward_v": cfg.behaviour.forward_v if forward_v is None else forward_v,
                     "dry_run": dry_run, "base": base is not None},
            "session": session, "robot": robot.meta(), "record": "all" if keyframes is None else "keyframes"}
    write_meta(out_dir, meta)
    status = Status(behaviour, run_modes(behaviour, slam))
    joystick = Joystick()  # used by the teleop mode's STARTs only
    if on_joystick is not None:
        on_joystick(joystick)
    threads_stop = threading.Event()
    files, ctrl, n_steps = [], None, 0
    try:
        cmd_f = open(os.path.join(out_dir, "commands.csv"), "w", newline="", buffering=1)
        files.append(cmd_f)
        cmd_w = csv.writer(cmd_f)
        cmd_w.writerow(["t", "ctrl", "cmd", "v", "w", "seq", "dry", "reason"])

        def on_command(t, state, cmd, v, w, seq, reason):
            cmd_w.writerow([f"{t:.4f}", state, cmd, f"{v:.4f}", f"{w:.4f}", "" if seq is None else seq,
                            int(dry_run or base is None), reason])

        ctrl = ctl.Controller(base, cfg.controller.v_max, cfg.controller.w_max, dry_run,
                              stale_s=cfg.perception.stale_s, start_timeout_s=cfg.controller.start_timeout_s,
                              on_command=on_command, log=log, page_timeout_s=cfg.page.timeout_s)
        threading.Thread(target=ctl.command_loop, args=(ctrl, threads_stop, log, cfg.controller.cmd_hz),
                         daemon=True).start()
        robot.on_stop(ctrl.stop)
        if on_controller is not None:
            on_controller(ctrl)
        if web_app is not None:
            from navette.runtime.page import add_routes

            add_routes(web_app, ctrl, status, cfg.page.timeout_s, cfg.page.preview_s, joystick)

        steps_f = open(os.path.join(out_dir, "steps.csv"), "w", newline="", buffering=1)
        files.append(steps_f)
        steps_w = csv.writer(steps_f)
        steps_w.writerow(STEP_COLS + LIVE_COLS + ATT_COLS + MODE_COLS + TARGET_COLS)
        up = LiveUp(make_up_filter, cfg.perception.up_g_s, cfg.perception.imu_max_age_s)
        loc = OdometryLocalization(cfg.perception.pose_at_capture)
        # odometry moves the pose only with a base that drives: not without a base, nor in a dry run (the robot
        # is carried while the base's wheels stay still: the map would smear)
        odometry = base is not None and not dry_run
        mode = status.behaviour
        nav, nav_run, motion = make_navigator(odometry, nav_behaviour(mode)), ctrl.run, BaseMotion()
        nav_chunk = slam.chunk if slam is not None else None  # the SLAM chunk when nav was made (keep_map)
        reloc_look, goto = None, None  # the current START's relocalisation turn (RelocLook) and goto (Goto)
        live = None
        if slam is not None and cfg.slam.live and odometry:  # the navigator follows the loop closures
            from navette.runtime.slam_live import SlamLive

            live = SlamLive(slam, log)
        glance, glance_pending = None, False
        if robot.head is not None and getattr(robot.head, "glances", True):  # a head may only turn (survey)
            g = cfg.glance
            glance = Glance(robot.head, g.n_frames, g.settle_s, g.cooldown_s, g.moved_m, g.turned_deg, g.retries)
        hold = NavOut(0.0, 0.0, 0.0, 0.0, "GLANCE", False)  # zero velocity while the head glances
        # [survey]: frames into the map only standing still, and stops that sweep the head (runtime.survey). The
        # navigator's clock leaves out the survey's stops (paused), so its timers (blocked_s, ...) count driving
        survey = Survey(cfg.survey, robot.head) if cfg.survey.enabled else None
        still = Still(cfg.survey.still_s)
        survey_pending, calm = False, True
        survey_hold = NavOut(0.0, 0.0, 0.0, 0.0, "SURVEY", False)
        paused, t_seen, nav_t_prev = 0.0, None, None
        preview = _preview_or_none(log)
        t0, t_prev, t_preview, preview_ms, w0 = None, None, 0.0, 0.0, None
        mount_checked = False
        idle_since = None  # frame time the controller became IDLE (IDLE_SAVE_S)
        pitch_check = PitchCheck()
        stuck_check = StuckCheck()
        status.message = "ready" + (" (DRY RUN)" if dry_run else "")
        log(status.message)
        while not stop_event.is_set():
            w0 = time.perf_counter() if w0 is None else w0  # from the end of the last frame's work
            frame = camera.read()  # blocks a few tens of ms at most; None: no new frame
            if frame is None:
                continue
            w1 = time.perf_counter()
            if not mount_checked:  # once: a warning, not a refusal (a head on a neck sits a few degrees off)
                mount_checked = True
                warning = camera_mount_warning(frame.T_base_cam, cfg.footprint.radius)
                if warning:
                    log(warning)
            # the base right now: the pose of this frame, at its capture time with perception.pose_at_capture
            # (else late by the camera's lag: 6 mm at 0.15 m/s, ~1 deg turning)
            odom = finite_odometry(base.odometry()) if base is not None else \
                itf.Odometry(frame.t, 0.0, 0.0, 0.0, 0.0, 0.0)
            loc.update(odom, frame.t)
            in_read = sum(frame.ms.values())  # the adapter's own stages inside read()
            wait_ms, w0 = (w1 - w0) * 1e3 - in_read, None
            t = frame.t
            dt_frame, t_seen = (0.0 if t_seen is None else max(t - t_seen, 0.0)), t
            if ctrl.state == ctl.IDLE:
                if idle_since is None and slam is not None:  # just stopped: save the map now, not only at exit
                    slam.request_checkpoint()
                idle_since = t if idle_since is None else idle_since
            else:
                idle_since = None
            pause = idle_since is not None and t - idle_since > IDLE_SAVE_S
            if pause != getattr(camera, "pause_saving", pause):  # a camera without it: nothing to do
                camera.pause_saving = pause
                log(f"frames: {'not saved (idle for' if pause else 'saved again (was idle'} > {IDLE_SAVE_S:g} s)")
            w2 = time.perf_counter()
            samples = imu.read()
            up.add(samples)
            if slam is not None:
                slam.add_imu(samples)
                slam.set_moving(ctrl.state != ctl.IDLE, frame.t)
            status.imu = imu.name
            w3 = time.perf_counter()
            status.frames = frame.index + 1
            up_c = up.up_at(t)
            # no step (no output: the stale-perception watchdog halts a drive) while the IMU is not started,
            # stale or gives no finite 'up', without a finite odometry, or with a camera pose that is not
            # usable: a navigator fed with any of these would answer from a scan that sees nothing
            if up_c is None or loc.pose() is None:
                status.message = "IMU not ready or stale" if up_c is None else "no finite odometry from the base"
                continue
            cam_h, cam_heading = camera_pose(frame.T_base_cam, up_c, cfg.camera.body_z)
            if not usable_camera_pose(cam_h, cam_heading):
                status.message = f"camera pose not usable (height {cam_h:.3f} m)"
                continue
            # START (below): the new navigator keeps the map in the same SLAM chunk (goto, explore), else empty
            keep = ctrl.run != nav_run and status.behaviour in ("goto", "explore") and slam is not None and \
                slam.chunk is nav_chunk
            if live is not None and ctrl.run != nav_run:
                live.start(keep=keep)
            # [slam] live: the SLAM-corrected pose (the odometry moved by the current loop-closure correction)
            x, y, th = loc.pose() if live is None else live.pose(t, loc.pose())
            pose = (x, y, th + cam_heading)  # heading: the base's + the camera's in the base frame
            if ctrl.run != nav_run:  # START: a new navigator from here (the mode chosen with it), empty map
                mode = status.behaviour
                prev, nav, nav_run, t_prev = nav, make_navigator(odometry, nav_behaviour(mode)), ctrl.run, None
                nav_t_prev = None
                if survey is not None:  # look around before moving (the operator drives in teleop)
                    survey.cancel()
                    survey_pending = mode != "teleop"
                # same odometry frame (not carried, nor stuck, since: the same SLAM chunk): what was seen still holds.
                # Explore too (robot 1, 2026-11-29: each START began with an empty map, re-explored the kitchen it
                # started in and never got to the living room)
                if keep:
                    (keep_map if live is None else keep_live_map)(prev, nav, log)
                nav_chunk = slam.chunk if slam is not None else None
                glance_pending = glance is not None  # the map is empty: look at the blind zone before moving
                # turn in place and relocalise first: always in the relocalise mode (then stop), when the pose is
                # unsure when exploring; never in teleop (the operator drives; a placeless chunk retries while
                # driving)
                reloc_look = None
                if slam is not None and (mode == "relocalise" or (mode != "teleop" and slam.needs_reloc())):
                    from navette.runtime.slam_shadow import RelocLook

                    nav = reloc_look = RelocLook(nav, slam, cfg, lambda: ctrl.state == ctl.DRIVING, log,
                                                 then_stop=mode == "relocalise")
                goto = Goto(status.goal, slam, log, out_dir,
                            held=None if live is None else (lambda: live.held.T[-1])) if mode == "goto" else None
                status.goal_path = None
            if glance_pending:
                # hold until the base is ready (STARTING -> DRIVING: a stand-up moves the camera a lot), then glance
                if ctrl.state == ctl.DRIVING and glance.begin(t, pose, force=True):
                    glance_pending = False
                elif ctrl.state not in (ctl.STARTING, ctl.DRIVING):  # stopped meanwhile
                    glance_pending = False
            g = glance.frame(t, pose) if glance is not None else None
            if glance is not None and glance.failed:
                log(f"glance: head not back at the navigation pose after {glance.retries} retries")
                glance.failed = False
            if g is None and glance_pending:
                g = "move"  # hold, frame not used
            ms_tail = [f"{wait_ms:.1f}", f"{frame.ms.get('head', 0.0):.1f}", f"{(w3 - w2) * 1e3:.1f}",
                       f"{frame.ms.get('save', 0.0):.1f}"]
            sv = None
            if survey is not None:
                calm = still.update(t, still_now(cfg.survey, ctrl.sent, odom.v, odom.w))
                nav.set_mapping(calm)
                if ctrl.state not in (ctl.STARTING, ctl.DRIVING):  # stopped: no survey
                    survey_pending = False
                    if survey.active:
                        survey.cancel()
                elif survey_pending and ctrl.state == ctl.DRIVING:  # after the stand-up, as the glance
                    survey_pending = not survey.begin(t)
                if g is None and survey.active:
                    sv = survey.frame(t, calm, (x, y, th))
                    if survey.failed:
                        log("survey: head not back ahead after its move back")
                        survey.failed = False
                    while survey.notes:
                        log(survey.notes.pop(0))
                if g is None and sv is None and survey_pending:
                    sv = SURVEY_HOLD
            if sv is not None:  # surveying: hold still (or turn); frames of a still base into the map only
                paused += dt_frame
                t0 = t if t0 is None else t0
                sv_out = survey_hold if sv != SURVEY_TURN else NavOut(0.0, survey.w, 0.0, survey.w, "SURVEY", False)
                if sv in (SURVEY_LOOK, SURVEY_TURN):  # the turn's frames: on the page, not in the map
                    c0 = time.perf_counter()
                    floor = camera.segment(frame)
                    c1 = time.perf_counter()
                    scan = fs.scan(floor, up_c, cam_h)
                    c2 = time.perf_counter()
                    if sv == SURVEY_LOOK:
                        nav.observe(t - paused, pose, scan, cam_h)
                    if preview is not None and t - t_preview > cfg.page.preview_s:  # the sweep on the page too
                        t_preview = t
                        status.preview = preview.jpeg(preview.view(
                            frame.image, floor, frame.under, sv_out, cam_h, pitch_down_deg(up_c), nav, pose,
                            scan, "SURVEY" + (" turn" if sv == SURVEY_TURN else "") + (" DRY" if dry_run else ""))) \
                            or status.preview
                    steps_w.writerow(step_row(t - t0, frame.index, pose, cam_h, pitch_down_deg(up_c), sv_out,
                                              ((c1 - c0) * 1e3, (c2 - c1) * 1e3, (time.perf_counter() - c2) * 1e3))
                                     + [ctrl.state, nav_run, f"{ctrl.sent[0]:.4f}", imu.name, ""] + ms_tail + [""]
                                     + attitude_row(up_c) + [mode] + target_row(nav))
                ctrl.set_nav(sv_out, t, nav_run)
                status.nav_state = "SURVEY"
                continue
            if g is not None:  # glancing: hold still; settled head-down frames go into the map only
                t0 = t if t0 is None else t0
                if g == "look":
                    c0 = time.perf_counter()
                    floor = camera.segment(frame)
                    c1 = time.perf_counter()
                    scan = fs.scan(floor, up_c, cam_h)
                    c2 = time.perf_counter()
                    nav.observe(t, pose, scan, cam_h)
                    steps_w.writerow(step_row(t - t0, frame.index, pose, cam_h, pitch_down_deg(up_c), hold,
                                              ((c1 - c0) * 1e3, (c2 - c1) * 1e3, (time.perf_counter() - c2) * 1e3))
                                     + [ctrl.state, nav_run, "0.0000", imu.name, ""] + ms_tail + [""]
                                     + attitude_row(up_c) + [mode] + target_row(nav))
                ctrl.set_nav(hold, t, nav_run)
                status.nav_state = "GLANCE"
                continue
            c0 = time.perf_counter()
            floor = camera.segment(frame)
            c1 = time.perf_counter()
            scan = fs.scan(floor, up_c, cam_h)
            c2 = time.perf_counter()
            nav_t = t - paused  # t itself unless a [survey] stopped the robot
            dt = 0.1 if nav_t_prev is None else nav_t - nav_t_prev
            nav_t_prev = nav_t
            # the measured motion matters to a balancing base only (it pitches when it accelerates)
            a, v, w = motion.update(odom, dt) if base is not None and base.balancing else (0.0, 0.0, 0.0)
            v_prev = ctrl.sent[0]
            req = joystick.get() if mode == "teleop" else None
            if req is not None:  # teleop: the operator's last request, aged by the navigator
                nav.set_request(*req)
            # the goal in this navigator's frame, from its first step: while STARTING too (robot 1, 2026-11-28:
            # given only once DRIVING, the navigator explored meanwhile, found the run's exploration over and
            # began its last look, then finished: "exploration finished" in goto)
            if goto is not None and ctrl.state in (ctl.STARTING, ctl.DRIVING):
                relocalising = reloc_look is not None and (not reloc_look.done or slam.relocalising)
                why = goto.update(nav, relocalising, pose)
                status.goal_state, status.goal_path = goto.state, goto.path_map(nav)
                if why:
                    log(why)
                    ctrl.stop(why)
            # a step the base cannot climb (runtime.pitch_check): the strip ahead costly before this step
            if pitch_check.update(t, pitch_down_deg(up_c), ctrl.state == ctl.DRIVING):
                grid = nav.grid  # (a test double may have none)
                n = grid.forbid(zone_ahead(x, y, th, cfg.footprint.radius)) if grid is not None else 0
                log(f"pitch {pitch_check.excess:+.1f} deg above normal while driving (a step the base cannot "
                    f"climb?): {n} cells ahead costly")
                # the bump may have turned the heading by several degrees (robot 1, 2026-11-29: the loop
                # closures after each doorstep asked +5-6 deg): a full look once off the step, whose views fix
                # the placement and whose submap closes loops (exploring only: a goto does not stop on its way)
                if hasattr(nav, "request_look"):
                    nav.request_look()
            # wheels turning, view still (runtime.stuck_check): stop, warn, and end the SLAM chunk here
            driving = odometry and ctrl.state == ctl.DRIVING
            spin = stuck_check.update(t, odom.v if odom is not None else 0.0, small_gray(frame.image), driving)
            turn = not spin and stuck_check.update_turn(t, ctrl.sent[1], odom.w if odom is not None else 0.0,
                                                        driving)
            if spin or turn:
                why = ("STUCK: the wheels turn but the robot does not move (an obstacle the camera missed?)" if spin
                       else "STUCK: the robot cannot turn (pressed against an obstacle or a step?)")
                log(why + (f": image change {stuck_check.change:.1f}" if spin else ""))
                ctrl.stop(why)
                ctrl.notice = why
                if slam is not None:
                    slam.mark_stuck(t)
            out = nav.step(nav_t, dt, pose, scan, cam_h, a, v, w, v_prev)
            if survey is not None and mode != "teleop" and ctrl.state == ctl.DRIVING and not survey.active \
                    and survey.due((x, y, th)):
                survey.begin(t)  # driven every_m or turned every_deg: stop and look around
            if live is not None:
                live.poll(nav)  # between navigator calls: a corrected map swapped in, or its rebuild started
            c3 = time.perf_counter()
            # age measured from the frame's capture; outputs of a navigator from before a START that happened
            # during this step are dropped by the controller (run id)
            ctrl.set_nav(out, t, nav_run)
            lat_ms = (time.monotonic() - t) * 1e3
            if glance is not None and out.blind_stop and ctrl.state in (ctl.STARTING, ctl.DRIVING):
                glance.begin(t, pose)  # stopped by a never-seen blind zone: look at it (cooldown inside)
            t0 = t if t0 is None else t0
            pitch = pitch_down_deg(up_c)
            steps_w.writerow(step_row(t - t0, frame.index, pose, cam_h, pitch, out,
                                      ((c1 - c0) * 1e3, (c2 - c1) * 1e3, (c3 - c2) * 1e3))
                             + [ctrl.state, nav_run, f"{v_prev:.4f}", imu.name, f"{lat_ms:.1f}"] + ms_tail
                             + [f"{preview_ms:.1f}"] + attitude_row(up_c) + [mode] + target_row(nav))
            if slam is not None:  # with the camera's attitude: up, and its offset from the base (forward, left)
                slam.step(t, loc.pose(), scan, cam_h, cam_heading, _gray(frame.image),
                          ctrl.state == ctl.DRIVING and out.state != "RELOC", up_c=up_c,
                          cam_offset=(float(frame.T_base_cam[0, 3]), float(frame.T_base_cam[1, 3])),
                          full_look=out.state == "LOOK")  # the explorer's full look: a placement fix
            # keyframes only while the base drives: before START, after a STOP or a fault the robot may be
            # carried (odometry moves, the camera looks anywhere)
            if keyframes is not None and ctrl.state == ctl.DRIVING and keyframes.want(t, pose):
                camera.save(frame)
            n_steps += 1
            if t_prev is not None and t > t_prev:
                status.hz = 0.9 * status.hz + 0.1 / (t - t_prev)
            t_prev = t
            status.nav_state = out.state
            status.v_req, status.w_req, status.v_ok, status.w_ok = out.v_req, out.w_req, out.v, out.w
            status.cam_h, status.pitch = round(cam_h, 3), round(pitch, 1)
            status.message = ("DRY RUN " if dry_run else "") + (slam.status if slam is not None else "") \
                + (f" | {live.status}" if live is not None else "")
            if slam is not None:
                status.slam_map = slam.view_jpg  # drawn by the shadow's worker (a reference: no copy)
                status.slam_frame = slam.view_frame
                if slam.goal != status.goal:  # the page's goal: drawn on the picture
                    slam.set_goal(status.goal)
            preview_ms = 0.0
            if preview is not None and t - t_preview > cfg.page.preview_s:
                t_preview = t
                p0 = time.perf_counter()
                snap = ctrl.snapshot()
                status.preview = preview.jpeg(preview.view(
                    frame.image, floor, frame.under, out, cam_h, pitch, nav, pose, scan,
                    f"{snap['state']} sent v {snap['v']:.2f} w {snap['w']:+.2f} {status.hz:.1f} Hz"
                    + (" DRY" if dry_run else ""))) or status.preview
                preview_ms = (time.perf_counter() - p0) * 1e3  # logged with the next step
    finally:
        log("exit: stopping")
        if ctrl is not None:
            ctrl.stop("exit")
            t_end = time.monotonic() + STOP_WAIT_S  # the command thread parks the base once it has stopped
            while ctrl.state != ctl.IDLE and time.monotonic() < t_end:
                time.sleep(0.05)
        threads_stop.set()
        for f in files:
            f.close()
        if slam is not None:
            try:
                slam.save()
            except Exception as e:  # never lose the run's other files over the map
                log(f"slam: map not saved: {e!r}")
        meta.update(frames=status.frames, steps=n_steps, robot=robot.meta())
        if keyframes is not None:
            meta["keyframes"] = keyframes.n
        write_meta(out_dir, meta)
        log(f"run folder {out_dir}: {status.frames} frames, {n_steps} steps, IMU {imu.name}")


def _gray(image):
    """Grayscale of a BGR frame image for the place features, or None."""
    if image is None:
        return None
    import cv2

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _preview_or_none(log):
    """The preview module if OpenCV is there (optional dependency), else None: no preview on the page."""
    try:
        from navette.runtime import preview
    except ImportError as e:
        log(f"no preview on the page: {e}")
        return None
    return preview
