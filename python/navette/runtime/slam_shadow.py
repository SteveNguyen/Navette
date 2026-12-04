"""SLAM in shadow mode (docs/SLAM.md, version 2; config [slam], off by default): the run builds a map, saves it
per home, and relocalises in it on START when its pose is unsure. Nothing here changes what the robot does,
except the relocalisation turn in place at such a START (RelocLook). The result is logged and shown on the
page; the navigator keeps its own map, rebuilt at every START as before. With [slam] live (off by default), the
navigator's pose and map follow the current chunk's loop closures (runtime.slam_live; published by _publish).

Chunks: the frames between two handlings (navette.runtime.handling: lifted / carried while sitting) form one
chunk with its own SLAM front end and keyframe image database, in the odometry frame. A chunk's place in the
map (T: map <- odom) is known when a relocalisation succeeded in it, or for the first chunk of a home that has
no map yet (its odometry frame becomes the map frame).

The reference to relocalise against: the saved map of the home and every chunk of this run whose place is known
(moved by its T), built when a look ends (robot test 2026-11-22: with only the first chunk, places explored after
a relocalisation could not be found again). At every STOP (request_checkpoint) and on exit (save): CONFIRMED
chunks are merged into the home map (their
submaps and keyframe images moved by T); the others are saved apart (<home>.unmerged-<date>.npz, T in the meta)
for later analysis, never forced in. Confirmed: the first chunk of a new home, or a chunk whose image vote the
floor scan refined (refine_agree). Robot test 2026-11-22: two chunks placed by their image votes alone (0.3-0.6 m,
up to ~18 deg off) were merged; the map then had doubled walls, later scan fits slid on them and a look in the
doubled room found 1 agreeing view. The floor-scan reference (refinement) holds confirmed chunks only; the image
reference keeps every placed chunk (within the run, a vote's error is tolerable for finding a place again).

Refinement (refine_agree): an accepted image vote (~0.3 m, up to ~18 deg off) gives the chunk its T at once; once
the robot has driven REFINE_M after the look, the floor scan of the look alone and of the look + that drive are
fitted in the reference's submaps around the vote, and when the two fits agree the driven one replaces the vote.

Placement updates (_update_placement): each full look of the explorer (state LOOK, every look360_m driven) of a
placed chunk is relocalised too (its keyframes as the views); a placement that agrees with the chunk's joins its
fixes and the chunk's T becomes their mean: one START relocalisation is ~0.3 m / 3 deg off, the mean of a few
looks ~0.1 m / 1 deg (robot 1, 2026-11-28, offline).

Retry while driving (_retry): a chunk without a place (its START's look failed) retries every RETRY_M driven with
its last RETRY_VIEWS place keyframes, placed relative to the newest by odometry (robot test 2026-11-22: a look one
view short of the threshold left the whole drive unplaced). Accepted: as a look (refined, confirmed).

Keyframe images (place_keyframe): one every KF_MOVE_M driven or every view_deg turned (>= KF_GAP_S apart),
turns in place included, while the base drives; ORB features only (~60 ms each on the CM4). Turns included:
robot test 2026-11-22, with the dataset rule (no image while turning faster than 10 deg/s) a map of 100 s had
18 images, all facing the driving direction, and a relocalisation look of 12 views around matched 1; the
explorer's 360 deg looks (every 2.5 m) are the views a relocalisation look needs (blur at 0.4-0.6 rad/s:
< 1 deg over a normal exposure).

Inspection (out_dir: the run folder): <out_dir>/slam/look_<n>/ holds each look's views (jpg) and votes.json
(every vote: the view, the map image's entry and tag = its capture time, the inliers, the pose it votes for;
the result), and <out_dir>/slam/chunk_<k>.npz each chunk's map in its own frame with its T in the meta.

threaded=True (the runtime): the work runs in a worker thread fed by a queue; the perception loop only hands
over. Robot test 2026-11-22: inline, a spin submap's closing (match + graph optimisation, ~0.8 s on the CM4)
stopped the navigator outputs and the stale-perception watchdog halted the run. A backlog over MAX_QUEUE drops
the oldest frames (logged). The handling detector stays in the caller's thread (cheap).

The implementation is navette-runtime's (crates/navette-runtime/src/slam/{shadow,maptools}.rs and RelocLook in
slam/mod.rs), bound in crates/navette-py/src/slamrt/shadow.rs; the bound loop drives the Rust shadow directly.
Test hooks replace the old tests' monkeypatching (SlamShadow.set_votes, set_geo, set_build_landmarks,
set_refine_agree, set_refine, set_locate, set_trim; the reloc_worker= factory): crates/navette-py/DIFFERENCES.md.
"""
from navette._core._slam import (  # noqa: F401
    CELL_M, CONSIST_FREE_MAX, CONSIST_RES, CONSIST_TOL_M, CONSIST_WALL_FRAC, FIX_GATE_DEG, FIX_GATE_M,
    FIX_MIN_VIEWS, KF_GAP_S, KF_MOVE_M, MAX_QUEUE, PRIOR_WALL_FRAC, REFINE_AGREE_DEG, REFINE_AGREE_M, REFINE_M,
    REFINE_MAX_JUMP_M, REFINE_MAX_M, REFINE_TH_DEG, REFINE_XY_M, RETRY_M, RETRY_VIEWS, TRIM, TRIM_DRES, TRIM_FRAC,
    TRIM_WALL_M, VIEW_S, Chunk, MapCheck, RelocLook, SlamShadow, _lm_moved, merge, place_keyframe, prior_layers,
    refine_agree, trim)
