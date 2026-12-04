"""Replay a recorded robot run through the SLAM shadow mode (navette.runtime.slam_shadow) on a laptop: the same
perception as navette.slam.extract (the adapter's open_replay camera / IMU / base, LiveUp, camera_pose,
FreeSpace, OdometryLocalization), fed to a SlamShadow as navette.runtime.loop feeds it: every IMU sample, the
base up / sitting (the controller state), each stepped frame with its image, and the relocalisation look of a
START (as RelocLook: from the first DRIVING frame, until look_deg turned). The robot's own turn is replayed: the
look is the recorded one, the decisions are the shadow's (a look the robot did not do is not invented; a look
the replayed shadow does not want is skipped).

    uv run --project NAVETTE --extra reachy-poussah python -m navette.slam.shadow_replay
        --robot NAVETTE/robots/reachy_poussah.toml --maps MAPS_DIR --home flat [--out DIR] [--until-run K] RUN_DIR

MAPS_DIR: the home maps to start from (written to on save: use a copy). Runs are private (CLAUDE.md): keep
MAPS_DIR and DIR outside the repository.
"""
import argparse
import csv
import importlib
import math
import os

from navette_legacy.interfaces import Odometry
from navette_legacy.runtime.localization import OdometryLocalization
from navette_legacy.runtime.loop import _gray, camera_pose, default_up_filter, finite_odometry, free_space, usable_camera_pose
from navette_legacy.runtime.up import LiveUp
from navette_legacy.slam.metrics import wrap


def steps_of(run_dir):
    """steps.csv -> {frame: (navigator run id, controller state, navigator state)}."""
    with open(os.path.join(run_dir, "steps.csv")) as f:
        return {int(r["frame"]): (int(r["run"]), r["ctrl"], r["state"]) for r in csv.DictReader(f)}


def replay(robot, cfg, run_dir, shadow, until_run=None, log=print):
    """Feed the recorded run to shadow (a SlamShadow, threaded=False); stops after navigator run until_run."""
    camera, imu, base = robot.camera, robot.imu, robot.base
    steps = steps_of(run_dir)
    fs = free_space(camera)
    up = LiveUp(default_up_filter, cfg.perception.up_g_s, cfg.perception.imu_max_age_s, g=getattr(imu, "g", None))
    loc = OdometryLocalization()
    nav_run, look = 0, None   # look: {"turned", "last_h"} while a START's relocalisation turn is replayed
    while True:
        try:
            frame = camera.read()
        except EOFError:
            break
        t, idx = frame.t, frame.index
        samples = imu.read()
        up.add(samples)
        shadow.add_imu(samples)
        odom = finite_odometry(base.odometry()) if base is not None else Odometry(t, 0.0, 0.0, 0.0, 0.0, 0.0)
        loc.update(odom)
        if idx not in steps:
            continue
        run, ctrl, state = steps[idx]
        if until_run is not None and run > until_run:
            break
        shadow.set_moving(ctrl != "IDLE", t)
        up_c = up.up_at(t)
        if up_c is None or loc.pose() is None or state == "GLANCE":
            continue
        cam_h, cam_heading = camera_pose(frame.T_base_cam, up_c, cfg.camera.body_z)
        if not usable_camera_pose(cam_h, cam_heading):
            continue
        x, y, th = loc.pose()
        pose = (x, y, th + cam_heading)
        if run != nav_run:  # START
            nav_run = run
            look = {"turned": 0.0, "last_h": None} if shadow.needs_reloc() else None
            if look is not None:
                log(f"replay: run {run} (t {t:.1f}): relocalisation look")
        if look is not None and ctrl == "DRIVING":
            if look["last_h"] is None:
                look["last_h"] = pose[2]
                shadow.begin_look(pose)
            look["turned"] += abs(wrap(pose[2] - look["last_h"]))
            look["last_h"] = pose[2]
            if look["turned"] >= math.radians(shadow.cfg.look_deg) or state != "RELOC":
                if state != "RELOC":
                    log(f"replay: run {run}: the recorded robot did not turn the whole look "
                        f"({math.degrees(look['turned']):.0f} deg)")
                look = None
                shadow.end_look()
        scan = fs.scan(camera.segment(frame), up_c, cam_h)
        shadow.step(t, loc.pose(), scan, cam_h, cam_heading, _gray(frame.image),
                    ctrl == "DRIVING" and state != "RELOC", up_c=up_c,
                    cam_offset=(float(frame.T_base_cam[0, 3]), float(frame.T_base_cam[1, 3])))


def main(argv=None):
    from navette_legacy import config
    from navette_legacy.runtime.slam_shadow import SlamShadow

    ap = argparse.ArgumentParser(prog="python -m navette.slam.shadow_replay", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", required=True, help="robot config (TOML, with a [slam] table)")
    ap.add_argument("--maps", required=True, help="home maps folder (written to on save)")
    ap.add_argument("--home", required=True)
    ap.add_argument("--out", help="inspection folder (look views, votes, chunk maps)")
    ap.add_argument("--until-run", type=int, help="stop after this navigator run (START) of the recording")
    ap.add_argument("--vocab", help="place vocabulary (default: the config's [slam] vocab)")
    ap.add_argument("run", help="recorded run folder")
    a = ap.parse_args(argv)
    cfg = config.load(a.robot)
    cfg = cfg.replace("slam", enabled=True, maps_dir=os.path.abspath(a.maps),
                      vocab=os.path.abspath(a.vocab) if a.vocab else cfg.slam.vocab)
    robot = importlib.import_module(cfg.robot.adapter).open_replay(cfg, a.run)
    shadow = SlamShadow(cfg, a.home, os.path.basename(os.path.normpath(a.run)), out_dir=a.out)
    try:
        replay(robot, cfg, a.run, shadow, a.until_run)
    finally:
        robot.close()
    shadow.save()


if __name__ == "__main__":
    main()
