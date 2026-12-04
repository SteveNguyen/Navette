"""Offline SLAM data: a sequence of frames (time, odometry pose, scan, camera height, optional ground truth), as
plain numpy arrays saved to one .npz. It is what a SLAM front end gets at run time, minus the pictures: a
simulated scenario (tests/sim_slam.py) and a replayed robot run (navette.slam.extract) both produce one, so the
same evaluation runs on both.

Frames (docs/PLAN.md, REP 105): `odom` is the base's odometry pose (x, y, theta of the base frame in the odom
frame); the scan is in the camera's horizontal frame, whose heading in the base frame is `cam_heading` (0 when
the camera looks straight ahead, a few hundredths of a rad on the robot). The pose the navigator's grid uses
for a scan is therefore (x, y, theta + cam_heading): `scan_pose()`. Ground truth `gt`, when there is one, is the
same base pose in the world frame (whose origin differs from odom's: compare after navette.slam.metrics.anchor
or align).

A scan is the six per-sector arrays of navette.Scan (crates/navette-py/src/scan.rs): bearing_deg (one copy for
the whole sequence: the sectors are fixed by the camera's FreeSpace), seen, obstacle, near, floor, closest.

The implementation is navette-runtime's (crates/navette-runtime/src/slam/data.rs), bound in
crates/navette-py/src/slamrt/data.rs.
"""
from navette._core._slam import (  # noqa: F401
    SCAN_KEYS, Keyframe, Sequence, scan_dict, to_scan,
)
