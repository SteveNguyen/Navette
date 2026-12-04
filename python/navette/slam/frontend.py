"""SLAM front end (docs/SLAM.md, section 3): odometry-primary, spin submaps, SE(2) pose graph.

Fed one frame at a time (time, odometry base pose, scan, camera height, camera heading), it cuts the frame
stream into submaps, adds one pose-graph node per submap, chains the nodes with odometry edges, and when a
spin submap closes, matches it against the earlier submaps around it; an accepted match is a robust loop edge,
and the graph is re-optimised. Outputs, at any time: the corrected pose of the latest frame, the map -> odom
correction (REP 105), the corrected poses of every frame fed (for OccupancyGrid.set_keyframe_poses + replay),
and diagnostics (submaps, edges, matches accepted / rejected with the reason).

Submaps (`Submap`):
  - "spin": a turn in place (frames within spin_max_trans_m of the turn's first position) whose heading span
    reached spin_deg: a wide local view (span + the camera's ~70 deg), the only kind dense enough to match
    reliably (docs/SLAM.md, family A). It closes when the robot leaves the spot, or at 360 deg; the frames
    before the turn close as a travel submap.
  - "travel": closed after travel_m of driving (or travel_max_s): a node of the odometry chain, also used
    as a matching reference (it holds the walls seen while driving), matched itself only if
    match_travel (off by default, see SlamParams).
  Each submap has an anchor = the odometry pose of its first frame; its frames are kept relative to the anchor
  (they move rigidly with it: a loop correction moves whole submaps), a local OccupancyGrid is built from its
  frames in the anchor frame, and its obstacle points (cells over points_logodds) are what matching uses; the
  centres of its known cells (free or obstacle) are what it has observed.

Pose graph: node k = anchor of submap k in the map frame, node 0 fixed (map = odom at the start). Odometry
edge k-1 -> k: the odometry motion between the two anchors, information from the noise model in SlamParams
(see `odometry_sigmas`). Loop edge r -> j: the match of submap j's points against a reference built from the
earlier submaps near it (at their corrected poses); r is the reference submap whose anchor is nearest; robust
(DCS, dcs_phi ~10: at 1, true loops with a few sigma of drift are dropped). The match is scored only over the
query points that land where the reference submaps observed something (observed_score): a spin sees 360 deg,
its references usually less, and points the reference never looked at say nothing about the alignment.

Frames: odom and the returned poses are base poses (x, y, theta); a scan is in the camera's horizontal frame,
heading cam_heading in the base frame: its pose is (x, y, theta + cam_heading), as runtime/replay.py.

The implementation is navette-runtime's (crates/navette-runtime/src/slam/frontend.rs), bound in
crates/navette-py/src/slamrt/frontend.rs.
"""
from navette._core._slam import (  # noqa: F401
    Match, SlamFrontEnd, SlamParams, Submap, heading_span, odometry_sigmas,
)
