"""Command line of the runtime.

    python -m navette.runtime --robot robots/reachy_poussah.toml --out RUNS            the loop on the robot
    python -m navette.runtime --robot robots/reachy_poussah.toml --out OUT --replay RUN  a recorded run again
    python -m navette.runtime --robot robots/reachy_poussah.toml --out RUNS --behaviour teleop --session NAME
                                                                         driven by hand from the phone page

On the robot: a run folder RUNS/<YYYYmmdd-HHMMSS>/ (navette.runtime.loop + the adapter's recordings), the status
page on page.port. Nothing moves before START on the page. --dry-run: everything runs, nothing moves the base
(the adapter's base only reads); --no-base: no base at all, the commands are only logged. --behaviour teleop:
the page shows a joystick, whose requests go through the collision monitor; --session: a name for the
recording session, kept in the run's meta.json; --record keyframes: keep only frames for a floor dataset
(navette.runtime.keyframes), the run then cannot be replayed. --slam: SLAM shadow mode for this run (config
[slam]; docs/SLAM.md version 2): the run builds and saves the map of --home (default "home") and relocalises in
it at a START with an unsure pose (a turn in place first); navigation is unchanged. --slam-live: --slam, and the
navigator's pose and map follow the SLAM's loop closures (navette.runtime.slam_live).
--replay also takes a folder of runs (each replayed in its own output folder).
The other options override the robot config for this run.
"""
import argparse
import glob
import importlib
import json
import os
import re
import signal
import threading
import time
from datetime import datetime

from navette_legacy import config
from navette_legacy.runtime import loop
from navette_legacy.runtime.keyframes import KeyframeSelector


def _interrupt(signum, frame):
    raise KeyboardInterrupt(signal.Signals(signum).name)


def stop_on_signals():
    """SIGTERM and SIGHUP (kill, ssh session lost) raise KeyboardInterrupt like Ctrl-C, so the finally blocks
    run (the base is stopped and parked, meta.json written). Main thread only."""
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _interrupt)


SESSION_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")


def session_name(text):
    """--session's type: a name the dataset import can use as is (lower case, digits, '_' and '-', at most 32,
    not starting with a separator)."""
    if not SESSION_RE.fullmatch(text):
        raise argparse.ArgumentTypeError(f"{text!r}: expected [a-z0-9][a-z0-9_-]{{0,31}}")
    return text


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m navette.runtime", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", required=True, help="robot config (TOML)")
    ap.add_argument("--out", required=True, help="robot: parent of the run folders; replay: output folder")
    ap.add_argument("--replay", help="replay this recorded run (or folder of runs) instead of running the robot")
    ap.add_argument("--behaviour", choices=list(config.BEHAVIOURS),
                    help="explore: frontier exploration; forward: straight at --forward-v through the collision "
                         "monitor; teleop: driven from the page's joystick, through the collision monitor. A "
                         "replay uses the run's own")
    ap.add_argument("--forward-v", type=float, help="forward behaviour's request (m/s); still capped by --v-max")
    rob = ap.add_argument_group("robot")
    rob.add_argument("--session", type=session_name,
                     help="recording session name ([a-z0-9][a-z0-9_-]{0,31}), stored in the run's meta.json")
    rob.add_argument("--record", choices=["all", "keyframes"], default="all",
                     help="all: every frame saved (~1.4 GB/h, the run replays); keyframes: only frames 0.5 m / 20 deg "
                          "apart, none while turning (navette.runtime.keyframes; ~0.1 GB/h, no replay), for a "
                          "floor dataset")
    rob.add_argument("--slam", action="store_true", help="SLAM shadow mode for this run (config [slam])")
    rob.add_argument("--slam-live", action="store_true",
                     help="--slam, and the navigator's pose and map follow its loop closures ([slam] live)")
    rob.add_argument("--home", type=session_name, default="home",
                     help="the map's name (with --slam or [slam] enabled): <maps_dir>/<home>.npz")
    rob.add_argument("--dry-run", action="store_true", help="nothing moves the base: commands are logged, not sent")
    rob.add_argument("--no-base", action="store_true", help="do not connect to the base")
    rob.add_argument("--v-max", type=float, help="speed cap (m/s), after the collision monitor")
    rob.add_argument("--w-max", type=float, help="turn rate cap (rad/s)")
    rob.add_argument("--stale-s", type=float,
                     help="halt if the newest navigator output's frame was captured longer ago than this (s); the "
                          "collision monitor's latency follows it")
    rob.add_argument("--port", type=int, help="status page port")
    rob.add_argument("--page-timeout-s", type=float,
                     help="halt a run if the status page has not polled for this long; 0 = off (API-only runs)")
    return ap


def load_config(args):
    """The robot config with the command line's overrides."""
    cfg = config.load(args.robot)
    for section, key, value in (("controller", "v_max", args.v_max), ("controller", "w_max", args.w_max),
                                ("perception", "stale_s", args.stale_s), ("page", "port", args.port),
                                ("page", "timeout_s", args.page_timeout_s)):
        if value is not None:
            cfg = cfg.replace(section, **{key: value})
    live = getattr(args, "slam_live", False)
    if getattr(args, "slam", False) or live:
        if not cfg.slam.vocab:
            raise SystemExit(f"--slam: {args.robot} has no [slam] table (vocab)")
        cfg = cfg.replace("slam", enabled=True)
    if live:
        cfg = cfg.replace("slam", live=True)
    return cfg


def run_robot(args, stop_event, web_app=None, log=print, **adapter_kw):
    """Open the config's robot and run the loop until stop_event. adapter_kw: passed to the adapter's open."""
    cfg = load_config(args)
    behaviour = args.behaviour or cfg.behaviour.default
    forward_v = cfg.behaviour.forward_v if args.forward_v is None else args.forward_v
    make_navigator = loop.default_navigator(cfg, behaviour, forward_v)  # before anything is opened
    out_dir = os.path.join(args.out, datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir)
    log(f"run folder {out_dir}")
    adapter = importlib.import_module(cfg.robot.adapter)
    record = args.record
    slam = None
    if cfg.slam.enabled:
        from navette_legacy.runtime.slam_shadow import SlamShadow

        slam = SlamShadow(cfg, args.home, os.path.basename(out_dir), log, threaded=True, out_dir=out_dir,
                          reloc_process=True)
    robot = adapter.open(cfg, out_dir, dry_run=args.dry_run, use_base=not args.no_base, log=log, record=record,
                         **adapter_kw)
    try:
        loop.run(robot, cfg, out_dir, stop_event, make_navigator, behaviour=behaviour, forward_v=forward_v,
                 dry_run=args.dry_run, web_app=web_app, log=log, session=args.session,
                 keyframes=KeyframeSelector() if record == "keyframes" else None, slam=slam)
    finally:
        close_robot(robot, log)


CLOSE_DEADLINE_S = 30.0  # the robot's shutdown (sidecars, Bluetooth, camera, SDK) must end within this


def close_robot(robot, log, deadline_s=None):
    """robot.close() under a deadline: past it, every thread's stack goes to stderr (the run's log) and the
    process exits (code 1). Robot 1, 2026-11-27: with the base rebooted during the exit, the shutdown hung after
    the IMU sidecar stopped and the process had to be killed; where it waited was not in the log."""
    import faulthandler
    import sys

    deadline_s = CLOSE_DEADLINE_S if deadline_s is None else deadline_s
    faulthandler.dump_traceback_later(deadline_s, exit=True, file=sys.stderr)
    try:
        robot.close()
    finally:
        faulthandler.cancel_dump_traceback_later()


def main_robot(args):
    """The page on page.port (uvicorn thread), the loop in this thread."""
    import uvicorn

    from navette_legacy.runtime.page import new_app

    t_start = time.monotonic()

    def log(msg):
        try:
            print(f"[{time.monotonic() - t_start:7.2f}] {msg}", flush=True)
        except OSError:  # the terminal is gone (ssh dropped): keep running the shutdown
            pass

    stop_on_signals()  # SIGTERM / SIGHUP -> KeyboardInterrupt: the loop's finally stops the base
    port = load_config(args).page.port
    app = new_app()
    server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning"))
    web = threading.Thread(target=server.run, daemon=True)
    web.start()
    log(f"page: http://<robot>:{port}/")
    try:
        run_robot(args, threading.Event(), app, log)
    except KeyboardInterrupt:
        pass  # the loop's finally has stopped the base
    finally:
        server.should_exit = True
        web.join(3.0)


def recorded_keyframes_only(run_dir):
    """The run kept only its keyframes (meta.json "record"; runs from before have none: every frame)."""
    try:
        with open(os.path.join(run_dir, "meta.json")) as f:
            return json.load(f).get("record") == "keyframes"
    except (OSError, ValueError):
        return False


def main_replay(args):
    from navette_legacy.runtime.replay import replay

    cfg = load_config(args)
    if args.behaviour:
        cfg = cfg.replace("behaviour", default=args.behaviour)
    if args.forward_v is not None:
        cfg = cfg.replace("behaviour", forward_v=args.forward_v)

    def make_navigator(behaviour, forward_v, odometry):
        return loop.new_navigator(cfg, behaviour, forward_v, odometry)

    adapter = importlib.import_module(cfg.robot.adapter)
    runs = [args.replay] if os.path.exists(os.path.join(args.replay, "frames.csv")) else \
        sorted(d for d in glob.glob(os.path.join(args.replay, "*")) if os.path.exists(os.path.join(d, "frames.csv")))
    for run_dir in runs:
        if recorded_keyframes_only(run_dir):
            print(f"{run_dir}: recorded with --record keyframes (not every frame): cannot be replayed, skipped")
            continue
        out = args.out if len(runs) == 1 else os.path.join(args.out, os.path.basename(run_dir))
        robot = adapter.open_replay(cfg, run_dir)
        try:
            replay(robot, cfg, run_dir, out, make_navigator, loop.default_up_filter)
        finally:
            robot.close()


def main(argv=None):
    args = build_parser().parse_args(argv)
    return main_replay(args) if args.replay else main_robot(args)
