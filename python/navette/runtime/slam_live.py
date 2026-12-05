"""SLAM live ([slam] live, off by default; docs/SLAM.md step 2b): the navigator works in the SLAM-corrected frame
instead of the raw odometry. In shadow mode alone the navigator's map keeps the odometry's drift: office run
2026-11-24 (33 min of exploration), the shadow's loop closures moved the end of the path by 1.6 m / 33 deg, the
navigator's map stayed bent.

The shadow's worker publishes a Correction each time a loop closure re-optimised the current chunk's pose graph:
the map <- odom correction at each of the chunk's frames (SlamFrontEnd.corrections; a loop bends the path, so it
varies along it). SlamLive, in the perception loop:
  - pose(): the pose given to the navigator is T o odometry, T the correction in use (constant between swaps);
  - poll(), after each navigator step: on a new correction, the navigator's grid is copied and rebuilt in a
    thread (every keyframe moved to its corrected pose, then OccupancyGrid.replay: ~0.3 s on a laptop for 4000
    keyframes, several times that on the CM4: never in the perception loop, whose outputs the stale-perception
    watchdog needs). Once the rebuild is done, the keyframes the navigator took meanwhile are added to the copy
    (moved likewise), the copy replaces the navigator's grid (OccupancyGrid.swap), and the new T is used from
    the next frame on: the pose and the map change together, never one without the other.

Every keyframe of the navigator's grid holds the pose H(t_k) o q_k (q_k: its odometry pose), H = `held`, the last
correction applied (before the first: one constant T): a rebuild with H moved the keyframes then in the grid to
H(t_k), and the later ones were taken with H's newest value, which is also H(t) for any t after its last frame.
A new correction C moves each one to C(t_k) o q_k = C(t_k) o H(t_k)^-1 o pose_k. C(t), H(t): the correction of the
chunk's frame nearest t (head-glance keyframes are not chunk frames: the robot stands still then, the nearest
frame's correction is theirs).

Frames: the correction is in the frame of the current chunk (its odometry at its start), not the saved map's
(joining it is step 2a). A navigator lives within one chunk: a handling needs the robot sitting, then a START
makes a new navigator. Taken: corrections of the chunk current at START, or of a chunk that began after it (the
worker sees a handling only at its next frame, after the START).

The implementation is navette-runtime's (crates/navette-runtime/src/slam/live.rs), bound in
crates/navette-py/src/slamrt/live.rs.
"""
from navette._core._slam import Correction, SlamLive, moved  # noqa: F401
