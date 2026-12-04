"""Extract a SLAM Sequence (navette.slam.data) from a recorded robot run, on a laptop, by replaying it through
the same perception as navette.runtime.replay (adapter's open_replay camera / IMU / base, LiveUp, camera_pose,
FreeSpace, OdometryLocalization) but without any navigator: what is kept per frame does not depend on a
navigator's decisions.

    uv run --project NAVETTE --extra reachy-poussah python -m navette.slam.extract
        --robot NAVETTE/robots/reachy_poussah.toml RUN_DIR OUT.npz          (one command line)

Frames kept: as the replay, a robot run's steps.csv decides (only the frames the robot stepped, plus its head
glance frames, flagged `glance`); without one, every frame with a pose and an 'up'. No ground truth.
Runs are private (CLAUDE.md): write OUT outside the repository.

The implementation is navette-runtime's (crates/navette-runtime/src/slam/extract.rs), bound in
crates/navette-py/src/slamrt/extract.rs.
"""
import argparse
import importlib

import numpy as np

from navette._core._slam import (  # noqa: F401
    extract,
)


def main(argv=None):
    from navette import config

    ap = argparse.ArgumentParser(prog="python -m navette.slam.extract", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", required=True, help="robot config (TOML)")
    ap.add_argument("run", help="recorded run folder (with frames.csv)")
    ap.add_argument("out", help="output .npz")
    args = ap.parse_args(argv)
    cfg = config.load(args.robot)
    adapter = importlib.import_module(cfg.robot.adapter)
    robot = adapter.open_replay(cfg, args.run)
    try:
        seq = extract(robot, cfg, args.run)
    finally:
        robot.close()
    seq.save(args.out)
    d = np.diff(seq.odom[:, :2], axis=0)
    print(f"{args.out}: {len(seq)} frames, {seq.t[-1] - seq.t[0]:.0f} s, odometry path "
          f"{np.hypot(d[:, 0], d[:, 1]).sum():.1f} m")


if __name__ == "__main__":
    main()
