"""Trajectory metrics for SE(2) poses (N, 3) arrays of (x, y, theta). `est` is an estimate
(odometry or SLAM output), `ref` the ground truth at the same frames (same N, frame i <-> frame i).

Conventions (as evo / the TUM and KITTI benchmarks, in 2-D):
  - ATE (absolute trajectory error): position error after the rigid SE(2) alignment of est onto ref that
    minimises it (`align`: Horn / Umeyama without scale: the scale is metric here, from the wheels and the
    camera height, and a scale error is one of the things measured);
  - RPE (relative pose error) over a travelled distance delta: for each frame i, the frame j at which the
    *reference* path has gone delta metres further; error of est's motion i -> j against ref's. Independent
    of any global alignment: it measures local drift;
  - drift: end-point error with est anchored on ref's first pose (`anchor`: as odometry starts from the
    true start), in % of ref's path length;
  - return to start: for a run that ends where it started (no ground truth needed), the end pose relative to
    the start pose.

The implementation is navette-runtime's (crates/navette-runtime/src/slam/metrics.rs), bound in
crates/navette-py/src/slamrt/metrics.rs.
"""
from navette._core._slam import (  # noqa: F401
    align, anchor, ate, compose, drift, inverse, path_length, relative, return_to_start, rpe, rpe_pairs,
    summary, transform, wrap,
)
