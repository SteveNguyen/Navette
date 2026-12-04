# The loop is the Rust runtime's (crates/navette-runtime src/nav_loop.rs, bound in navette._core._rt); this
# module re-exports it. IDLE_SAVE_S is read from this module at each run() (a test shortens it).
from navette import interfaces as itf  # noqa: F401
from navette._core._rt import (ATT_COLS, FRONTIER_GAIN_K, GIVE_UP_BANS, LIVE_COLS, LIVE_MAX_KEYFRAMES,  # noqa: F401
                               MODE_COLS, MODES, MOVING_V, NEAR_M, NEAR_TIMEOUT_S, SLAM_MODES, STEP_COLS,
                               STOP_WAIT_S, TARGET_COLS, BaseMotion, Goto, Joystick, NavOut, Status,
                               attitude_row, camera_mount_warning, camera_pose, default_navigator,
                               default_up_filter, finite_odometry, free_space, keep_live_map, keep_map,
                               nav_behaviour, navigator_params, new_navigator, pitch_down_deg, roll_deg,
                               run_modes, step_row, target_row, usable_camera_pose, write_meta)
from navette._core._rt import run as _run
from navette.runtime import controller as ctl  # noqa: F401
from navette.runtime.glance import Glance  # noqa: F401
from navette.runtime.localization import OdometryLocalization  # noqa: F401
from navette.runtime.pitch_check import PitchCheck, zone_ahead  # noqa: F401
from navette.runtime.stuck_check import StuckCheck, small_gray  # noqa: F401
from navette.runtime.up import LiveUp  # noqa: F401

IDLE_SAVE_S = 30.0  # IDLE for longer than this: a camera with pause_saving stops saving frames until START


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
    likewise for the teleop Joystick (other request sources, tests). keyframes: a KeyframeSelector (only the
    frames it keeps are saved, through Camera.save) or None. slam: a SlamShadow or None.
    Runs in Rust (the GIL released); a Python exception from the robot, a navigator or a callback ends the
    run (the base stopped) and is raised here."""
    _run(robot, cfg, out_dir, stop_event, make_navigator, make_up_filter, behaviour, forward_v, dry_run, web_app,
         on_controller, log, session, on_joystick, keyframes, slam)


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
