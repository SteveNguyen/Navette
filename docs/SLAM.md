# SLAM for Navette: state of the art and proposal

Status (2026-11-20): approach decided (section 3) and version 1 built on the `slam` branch, offline only (not
in the robot runtime); see "Status and roadmap" at the end. "Measured" numbers are ours (robot
runs); "[src]" items are from the cited sources; the rest is inference, marked as such where it matters.

Where the code is (2026-12-04): the SLAM is Rust, `crates/navette-runtime/src/slam/` (one file per Python module
named below); `python/navette/slam/*.py` and `runtime/slam_*.py`, `reloc_worker.py` re-export its bindings
(`navette._core._slam`). The module names in this document are those modules.

## 1. Problem and constraints

Goal: a pose in a `map` frame that does not drift over a home-sized run, so that the occupancy grid stays
consistent (no ghost walls when the robot comes back to a room), and later, a map that can be saved and reused.

What we have (Reachy Mini on the Poussah base):

| Input | Quality |
|---|---|
| Wheel odometry + base gyro heading | good short-term; heading drift measured ~30 deg per 2 m without the gyro, much less with it |
| Head IMU, 400 Hz | gravity 'up' for the camera; gyro usable for rotation prediction |
| One camera, 1280x720 @30 fps (processed ~8 Hz), ~70 deg useful HFOV, 0.27 m high, pitched 15-19 deg down | a large part of the image is floor; known height and pitch give metric scale on the floor plane |
| Virtual laser scan (floor segmentation, ~70 deg, ~0.34-2.5 m) | noisy: doorsteps, shiny tiles, furniture feet |
| Behaviour | 0.15 m/s max, frequent spins in place (it turns to look) |

Compute (measured, CM4, two explore runs): loop 7.5 Hz; per step: floor model 95 ms (2 threads), scan 10 ms,
navigator < 1 ms (p95 3 ms), IMU 9 ms, frame save 6 ms; load average ~3.5 of 4 cores. **A SLAM gets well under
one core**, so it has to work at keyframe rate (~1 Hz or per spin), not per frame.

What Navette already provides (docs/PLAN.md, "Localization and SLAM"):
- one pose source behind an interface (`runtime/localization.py`); REP 105 frames `odom` and `map`, today
  `map = odom`. A SLAM outputs the `map -> odom` correction; the collision monitor works in the robot frame and
  does not care about pose jumps;
- the occupancy grid keeps its keyframes (pose, scan, weights) and rebuilds from corrected poses (`replay()`):
  a loop closure is "here are the corrected keyframe poses";
- runs record frames, IMU, odometry and steps: everything can be developed and evaluated **offline**.

## 2. State of the art, by family

### A. 2D lidar-style SLAM on the virtual scan (scan matching + pose graph)
- Systems: Cartographer 2D, slam_toolbox (Karto/SPA), GMapping, Hector, CSM/PL-ICP; light non-ROS: iris_lama
  (C++, Eigen only, runs on a Pi 3B+ [src]), BreezySLAM (no loop closure). slam_toolbox peaks ~450 % CPU vs
  ~15 % for LaMa on the same bag [src].
- Closest evidence for our sensor: Kinect-as-laser (57 deg, 0.6-6 m): GMapping and Hector **failed in a
  featureless room**, misaligned scans even with good odometry, shrank long walls; "not a direct replacement" for
  a laser [src, Sensors 2014]. Camera floor-segmentation SLAM papers mostly use **360 deg** cameras [src].
- Sparse-sensing work: pool several scans with odometry into a "multiscan" (Beevers), match those; with line
  features + pose graph + Manhattan prior, SoMaSLAM reaches 0.13 m / 2.7 deg ATE on Intel Lab with 4 beams [src].
- Assessment: **per-scan matching on our 70 deg, noisy scan would likely make things worse than odometry**.
  Matching only accumulated 360 deg views (our spins) is the viable form.

### B. Monocular visual / visual-inertial (-wheel) odometry and SLAM
- Measured on ARM [src]: VINS-Mono on a CM4 ~20 FPS VGA, ~150 ms image-to-pose, uses ~1-2 cores; HybVIO on a
  Pi 4 33 ms/frame (no SLAM); ORB-SLAM2 on a Pi 3B+ ~10x slower than a laptop; OpenVINS on a Pi 4: user report
  of divergence. Learned features: SuperPoint/LightGlue ~1 s per pair on ARM CPUs; XFeat ~2 FPS on an A53.
- Ground-robot issues [src]: scale and roll/pitch unobservable for VIO on planar motion without wheels ("VINS
  on Wheels"); ORB-SLAM3 failed to initialise on ground-robot sequences; pure rotation breaks monocular
  triangulation (our spins); rolling shutter modelled only by VINS-Mono.
- Licences: ORB-SLAM3, OpenVINS, VINS, DSO, SVO Pro, HybVIO are **GPL-3**; permissive: RTAB-Map, stella_vslam
  (mono only, no IMU/wheel), Basalt/Granite (no IMU/wheel in mono). Navette is Apache-2.0.
- Assessment: off-the-shelf mono VIO/SLAM is CPU-marginal on our budget, fragile on spins and a floor-dominated
  view, and the systems that fit the problem best are GPL. Not a good backbone here.

### C. Consumer precedent: odometry first, vision corrects
- iRobot vSLAM (Karlsson 2005) / Roomba 980: one cheap camera, landmarks = corners/edges, particle filter +
  per-landmark Kalman; iRobot added an optical floor-tracking sensor because the camera alone was not reliable;
  custom DSPs [src]. Dyson 360 Eye: panoramic camera on top, MonoSLAM lineage [src]. Ceiling-camera SLAM [src].
- All use landmarks **above** the floor and lean on odometry. Our low, pitched-down camera sees mostly floor:
  appearance-based place recognition will be weak (inference).

### Loop closure, back end, robustness
- Place recognition on CPU: DBoW2/fbow (ORB bag of words, OpenCV, an offline vocabulary), iBoW-LCD (online
  vocabulary, 19-432 ms/image on a laptop core), HBST; CNN global descriptors (NetVLAD, MixVPR, CosPlace) cost
  0.3-2 s+/frame on a busy CM4 (inference from Pi 3 / embedded numbers).
- Recommended pattern: gate loop-closure candidates by **pose uncertainty** (only keyframes within a few metres),
  verify geometrically by matching scans/submaps (metric SE(2), no new dependency); appearance retrieval only if
  "kidnapped" relocalisation becomes a requirement.
- Back end: g2o / GTSAM / Ceres are heavy; Rust crates (factrs, apex-solver) pull faer/nalgebra. A custom SE(2)
  Gauss-Newton / Levenberg-Marquardt pose graph (Grisetti et al. 2010 tutorial; Konolige SPA 2010) is ~200-300
  lines and milliseconds for < 1000 keyframes (inference). Robustness to false loops: Dynamic Covariance Scaling
  (closed-form reweighting), switchable constraints, max-mixtures [src].

## 3. Proposal

**Odometry-primary SLAM with spin submaps** (family A done the robust way, in the spirit of C):

1. **Backbone:** wheel odometry + base gyro, as today (the `odom` frame).
2. **Submaps:** each spin in place (already in the behaviour) yields a 360 deg local grid around a keyframe
   pose; between spins, odometry chains the keyframes. Optionally also a keyframe every N m of driving
   (multiscan over the last metres).
3. **Constraints:** correlative grid matching of a new submap against the map / earlier submaps **within the
   pose uncertainty**; accepted only with a high score and a well-conditioned match (rejects corridors, which
   stay odometry-only along their axis).
4. **Back end:** custom SE(2) pose graph in the Rust core (no dependencies, like the rest), Levenberg-Marquardt
   with Dynamic Covariance Scaling; runs at keyframe rate; outputs corrected keyframe poses -> `map -> odom`
   correction and grid `replay()`.
5. **Later, optional:** visual corrections (floor-plane homography with gyro-predicted KLT for short-term
   odometry; keyframe appearance for relocalisation), map save / load.

Why: fits the CPU (work only at keyframes), keeps Apache-2.0 and the no-dependency core, uses the spins the
robot does anyway to get around the narrow field of view, and plugs into the seams already in place.

Risks: noisy segmentation edges in the submaps (doorsteps, shiny floors) bias matching; featureless or
symmetric rooms give ambiguous matches (gating and robust kernels mitigate, but some loops will be missed);
corridors remain odometry-only.

## 4. Evaluation (before the robot ever uses it)

- **Offline first**: run the SLAM on recorded runs (and in simulation with ground truth) and compare odometry
  only vs odometry + pose graph.
- **Ground truth in a home without motion capture**: 4-8 AprilTags lying on the floor at tape-measured positions
  (+-1 cm; the pitched-down camera sees floor tags well), one at the start for return-to-start error; ATE / RPE
  with `evo` at tag sightings; tags kept out of the SLAM front end. Also wall-to-wall distances vs tape, and
  grid agreement across repeated runs of the same loop.
- Measure drift **with loop closure disabled** too, so the gain is attributable.

## 5. Decisions to make

1. Approach: the proposal above (custom, odometry-primary, spin submaps), vs trying an existing system first
   (iris_lama, Cartographer core, RTAB-Map with our odometry) as a baseline.
2. Where it runs at first: offline / laptop only until it is shown to help, then on the CM4.
3. Ground truth: AprilTags on the floor (print, tape-measure positions) for the evaluation runs.
4. Scope of version 1: drift correction within one run; map save / relocalisation later.

## 6. Future: 360 deg looks with the Mini's body yaw (not started)

Idea: for a full look (the SLAM's submaps, the explorer's final look), turn the Mini's body on its yaw joint
instead of spinning the base: the camera's heading then comes from a motor encoder instead of wheel odometry
during a spin (wheels slip in place), and the base only balances, so the frames of one look share almost the
same base position.

Facts (sources: the Reachy Mini SDK, local clone at commit 25756e7042, 2026-11-04; Navette main):
- Body yaw range: +-160 deg (`kinematics/analytical_kinematics.py`, `max_body_yaw`; the placo kinematics use
  +-2.8 rad), and the head can yaw +-65 deg relative to the body (`max_relative_yaw`; 55 deg in the placo
  kinematics). Commanded with `goto_target(..., body_yaw=...)` or `set_target_body_yaw`; the body motor is a
  Feetech servo in position mode (`body_rotation`, id 10, P = 200).
- The head pose the SDK reports is the forward kinematics of all head joints, body yaw included (joint 0), in
  the robot's root frame. Navette's camera pose is that head pose times the hand-eye transform
  (`T_base_cam`, `robots/reachy_poussah/robot.py`), so **a yawed body is already measured per frame**.
- The runtime already folds the camera's heading into the frame pose (`runtime/loop.py`: pose heading = base
  heading + camera heading from `T_base_cam`) and already has a map-only path for frames taken while the head is
  away from the driving pose: the head glance (`runtime/glance.py`, `Navigator.observe`: into the map only, no
  behaviour step, base holding still).
- Navette today always commands body yaw 0 (`set_nav_head`, `ReachyHead`); the explorer's final look and the
  `slam` branch's `look360_m` turn the base (the final look on main integrates the commanded spin rate).

Coverage (inference): with a ~70 deg useful horizontal field of view, body yaw alone covers headings within
+-195 deg of forward, i.e. the full circle with ~30 deg of overlap behind; adding the head's +-65 deg gives
margin. Not measured: the body's speed (Feetech, position mode; the move duration is ours to set), so the time
of a full look (estimate: 6-10 views of ~0.5-1 s each, settle included).

Expected gain vs a base spin (inference, to measure): heading of each view from an encoder (0.088 deg steps)
instead of integrated wheel odometry during a turn in place; no base translation during the turn except the
balance reaction; no stop-start of a spin. Possible cost: with the head pitched 15 deg down, the head's centre
of mass sits off the yaw axis, so turning the body shifts it and the balancing base rolls to compensate (the
25 deg pitch glance rolled it 5 cm). The odometry measures that motion, and each frame keeps its own pose.

Integration sketch:
- A "look" sequence like the glance: hold still, body to a list of yaw stops (e.g. -150, -90, -30, +30, +90,
  +150 deg, head yaw relative 0), settle, n frames into the map with `observe`, body back to 0, check it is
  back. Frames during the moves are not used.
- The explorer's look (`look360_m` on the `slam` branch, the final look on main) and the SLAM front end's
  submap trigger use it instead of a base spin, behind a config flag (default: base spin, so goldens stay the
  same).
- Navigator steps (driving) only with the body back at 0: the navigator takes straight ahead in the image for
  the driving direction (`camera_mount_warning`, 10 deg limit).
- The SLAM front end gets a submap per body look directly (same base pose for all views).

Robot test protocol (each step needs a go):
1. Base off, Mini on the base: body yaw sweep -160..+160 deg at a few speeds; log the commanded vs measured yaw,
   settle time, and whether the base or a cable limits the range.
2. Base balancing, standing still: the same sweep with the head at the navigation pitch; log base odometry
   (translation, heading) and the tilt during the sweep; check the floor model sees no part of the robot.
3. One look sequence at a few spots, recorded; offline: build the submap from the body look and from a base
   spin at the same spot, compare their sharpness and their match scores against each other.

## Sources

Main references (full lists in the research notes): Sensors 2014 Kinect-as-laser (PMC4299068); iris_lama
(github.com/iris-ua/iris_lama); SoMaSLAM (arXiv 2409.15736); EG-SLAM (arXiv 2312.02353); Beevers multiscan
(RPI thesis); Karlsson et al. ICRA 2005 (vSLAM); IEEE Spectrum on Roomba 980 and Dyson 360 Eye; VINS-Mono on CM4
(arXiv 2406.13345); HybVIO (arXiv 2106.11857); "VINS on Wheels" (Wu et al. ICRA 2017); ground-robot VIO
initialisation (arXiv 2406.05969); XFeat (arXiv 2404.19174); iBoW-LCD (arXiv 1802.05909); HBST (arXiv
1802.09261); Grisetti et al. graph-SLAM tutorial (2010); Konolige et al. SPA (IROS 2010); Agarwal et al. DCS
(ICRA 2013); Sünderhauf switchable constraints (IROS 2012); Kümmerle et al. SLAM accuracy (AuRo 2009); evo
(github.com/MichaelGrupp/evo).

## Status and roadmap

Decisions (2026-11-20): the proposal of section 3; offline first; version 1 = drift correction within one run.

Built (version 1, offline):
- core `slam::scan_matcher`: correlative matcher (Olson 2009), two-level search with an exact best, covariance
  from the score distribution; ~3 ms for 500 points in a +-0.5 m, +-20 deg window (laptop);
- core `slam::pose_graph`: SE(2) Levenberg-Marquardt, block sparse Cholesky on a minimum-degree order, Dynamic
  Covariance Scaling on loop edges (phi ~10: phi = 1 drops true loops once drift is a few sigma); 1000 nodes and
  100 loops in ~4 ms;
- `navette.slam`: front end (submap per turn in place of >= 180 deg, or per metre driven; matches gated by the
  accumulated odometry uncertainty; robust loop edges), offline runner, metrics, a simulated two-room loop with
  ground truth and odometry drift, extraction of sequences from recorded runs.

Results: simulation (10 seeds): end error 0.40 -> 0.02 m (one loop, 11.6 m) and 0.78 -> 0.02 m (two loops),
no false loop closure. Recorded runs (9-17 m): almost no correction, for three reasons: little drift to correct
(the base gyro heading), the explorer never turns a full circle in place (its looks span 60-260 deg), and the
match score counted the parts of a view the reference never saw.

Roadmap:
1. Explorer: an occasional full 360 deg look (`[explore] look360_m`, 0 = off in the core; the robot config: a
   380 deg turn in place every 2.5 m driven). Done; to check on the robot that its submaps match.
2. Matcher: score only what the reference has observed. Done: an optional observed layer in the likelihood
   grid (the reference submaps' free and obstacle cells); the score is the mean over the query points in
   observed cells, floored at the count observed at the odometry guess (a plain mean over a subset rewards
   poses that move misfits out of the observed area: with a fixed floor, 9-18 false loops in simulation);
   the two-level search stays exact. Simulation (10 seeds, 1 / 2 loops): accepted loops 10 -> 14 / 61 -> 70,
   no false loop; recorded runs: views that line up score 0.6-0.7 instead of 0.4-0.5, but no more matches
   accepted (the others are ill-conditioned, or overlap the reference by under half).
3. Ground truth on the robot: AprilTags lying on the floor at tape-measured positions, one longer multi-room run
   (needs the floor model to cross doorsteps); calibrate the odometry noise model; measure SLAM vs odometry.
4. Map save / load and relocalisation: save the submaps with their corrected poses; at start or when lost, a
   full look matched against the whole map (coarse-to-fine search over all positions and headings), accepted
   only when clearly better than the second-best candidate (similar rooms, symmetric corridors).
5. Runtime integration behind a config flag (default off): the front end fed by the loop, `map -> odom` into
   `runtime/localization.py`, grid `replay()` on corrections; CPU measured on the CM4.
Later, optional: corridor constraints (use a match's well-constrained directions only), marginal covariances
from the pose graph for the search windows, visual corrections.

## Version 2: persistent maps and relocalisation, including a lifted robot

Requirements (2026-11-22): (1) never less precise than today (odometry with the base gyro heading: little drift);
(2) persistent maps, one per home; (3) relocalisation at start, when lost, and after the robot was lifted and put
down elsewhere by hand (a very common case: users carry it between rooms).

Facts (2026-11-22, offline):
- Precision baseline: run A (explore, 593 s, 17.1 m, v10a floor model, no 360 deg looks): the occupancy grid
  from odometry poses is clean (single walls, no visible drift); the version 1 front end tried 6 matches, accepted
  none (scores 0.14-0.64, ill-conditioned or < 50 % overlap), correction 0. Within a run, SLAM has little to fix.
- Lifted robot, run navette-20261119-191004 (the robot handled while the base sat idle, three times: ~372-385 s,
  ~515-520 s, ~598 s): every time, at once, the base yaw rate |gz| 2-3 rad/s and the head gyro 1.5-3 rad/s
  (both ~0 at rest), the head accelerometer norm std 0.6-1.1 m/s2 (~0.02 at rest), base tilt wobble; the base
  state stays Stopped, the wheels barely turn, the base's ax / az fields read ~0 (not usable). So "handled while
  sitting" is easy to detect; whether it moved, and where to, is not (a nudge and a carry look alike over a few
  seconds): that is relocalisation's job. Runs A and C had no handling inside their recordings (the carries
  happened between runs, with no program running).
- Lift test run navette-20261122-115336 (program running, never started, base sitting; the operator did 3
  nudges on the floor, 10 lifts: 3 put back in place, 3 within the room, 2 room changes and back, then knocks).
  Per event, head |accel| - g (0.25 s mean) / base tilt change from its rest / duration: lifts 1.26-2.82 m/s2 /
  5-27 deg / 4.2-6 s; nudges 0.11-0.17 / 0.5-1.6 deg / < 1 s; knocks 0.19, 1.44, 0.49 / 1.2, 6.2, 7.7 deg;
  rest (99.9th percentile) 0.05 / 0.6 deg. "|a| - g > ~0.8 m/s2 or tilt change > 4 deg" takes all 10 lifts and
  no nudge or rest; one knock (wheels spun to 12 rad/s) takes it too: accepted, a false alarm only costs the
  relocalisation check at the next START. Nudges move the robot a few cm and turn it (gyro up to 1.9 rad/s):
  the base's odometry follows them (wheels and gyro), no detection needed.

Design:
1. Lift / handling detection (adapter side, any state): head gyro norm or base |gz| above ~0.5 rad/s, or head
   accel norm std above ~0.3 m/s2, over 0.5 s, while the base is not balancing; while balancing, a lift ends the
   session anyway (the base's own events). On detection: freeze the pose (the odometry integrates nonsense while
   carried) and mark the localisation unsure. Thresholds from more recordings (robot test below).
2. Persistent map: the submaps (their keyframe scans in the submap frame), their corrected poses and the pose
   graph's edges, saved at the end of each run and on every accepted correction (crash-safe), one map per home
   in the robot's data folder (a few MB). Loaded at start.
3. Relocalisation, on START when the pose is unsure (first start with a saved map, after a handling, after a
   failed match): a full 360 deg look in place (the explorer's look360 spin); its submap is matched first near
   the last pose (fast: the nudge case), else globally (all positions of the map's free space, all headings,
   coarse-to-fine like the correlative matcher); accepted only if the best score is high and clearly above the
   second-best distinct candidate (ratio test: similar rooms, symmetric corridors). Accepted: the run continues
   in the saved map's frame.
4. Not relocalised: a new submap chain in its own frame (the run explores as today, on odometry); every new
   submap is also tried against the saved map; on a confident match the two chains are joined by one edge and
   the graph optimised (multi-session mapping, as RTAB-Map / Cartographer). Unjoined chains are kept, never
   forced together.
5. Precision guard: corrections only from accepted matches, through the robust pose graph; every recorded run
   is a regression test (map consistency numbers not worse than odometry's); simulated kidnaps (a run's spin
   submap matched globally against the map of the rest of the run, truth = its odometry pose) measure the
   relocalisation success and false-match rates offline.

Offline kidnap tests (2026-11-22; 4 recorded runs, 11 spin submaps as looks, truth = their odometry pose, the map
= the rest of the run more than 20 s away; negatives: the same with everything within 1.5 m of the truth removed):
- Global search on the floor scan only (tiles of +-0.5 m x +-180 deg over the map, the loop-closure checks and a
  second-best ratio test): 0 of 11 relocalised, 0 of 8 false; the true pose often scored below a wrong one
  (run A spin 5: 0.47 vs 0.78 at 1.2 m), negative evidence (free cells on map walls) did not change that. A
  2 m floor-scan view does not tell a home's places apart. Dropped.
- Local scan match from a guess 0.3 m / 15-25 deg off the truth: about a third converge to it, nearly all
  rejected as ill-conditioned (a flat score); 0 false from 2 m away.
- Images, ORB bag of words (DBoW-like, TF-IDF) + RANSAC verification, single frames (313 queries of 6 runs, one
  every 3 s, against keyframes 0.3 m / 15 deg apart, > 20 s away): right place (1 m, 30 deg) first in 60-80 %,
  in the top 10 in 85-100 %; with >= 30 inliers: 70 % found, 3.8 % false (some "false" are the same wall from
  1.5 m). Laptop: ORB 3.6 ms per frame, retrieval 2 ms, verification of 10 candidates 29 ms.
- Images, multi-view voting (navette.slam.places, 12 views per look): min_votes 3: 5 of 11 right (median 0.19 m,
  3.8 deg), 1 of 8 false (3 views agreeing on keyframes 1.6 m from the truth: the same scene from elsewhere);
  min_votes 4 (the default): 4 of 11 right (median 0.18 m, 3.6 deg, max 0.26 m), 0 of 8 false; 0.25 s per
  relocalisation on the laptop (~2-3 s on the CM4). The scan refinement never passed its checks (ill-conditioned):
  the image vote decides. The vocabulary from synthetic renders (robots/places) does as well as one from the
  runs' own images. The looks not found are at spots the run never came back to (no keyframe to match) or
  with 1-2 votes; real 380 deg looks (look360) should give more votes than these 180-260 deg spins.

Implemented (offline, not in the runtime): navette.slam.places (vocabulary, PlaceDB, verification, voting),
navette.slam.reloc (images then local scan refinement), navette.slam.mapstore (map file: submaps, poses,
keyframe images; atomic write), navette.slam.reloc_eval (the test above on any recorded runs), tests.
(2026-11-28: the ORB-vote relocalisation and this test were removed: superseded by navette.slam.georeloc;
navette.slam.reloc keeps the scan refinement, navette.slam.reloc_eval is now georeloc's benchmark.)

Relative pose of a vote (instead of "the robot is at the keyframe"), offline on 562 revisit pairs of 5 runs
(query and its best verified keyframe; truth = odometry):
- Floor homography (matches below the horizon; decomposed with the floor's known normal, pitch 15 deg, and the
  camera height: metric; places.floor_relpose): solved with >= 30 inliers only when the cameras are < 0.3 m
  apart (222 pairs; farther, a low camera sees too little common floor); there, heading error median 1.3 deg
  (9.3 "same heading"), position median 0.05 m / p90 0.12 m. Used in the votes (FloorCamera): 4 of 11 looks,
  error median 0.18 -> 0.13 m, 3.6 -> 3.0 deg, max 0.26 -> 0.18 m; the 1.6 m false case (min_votes 3) is a far
  pair: not fixed.
- Essential matrix (all matches) on the far pairs (0.3-2.5 m, 56 with >= 30 inliers): heading error median 3.2
  deg (10.0 "same heading"), but the bearing from the keyframe to the query camera median 9 deg, p90 45 deg
  (includes the odometry's own error between the visits). Intersecting the bearings of several votes would give
  the far position, with outlier rejection: to retry with the look360 runs (many more looks). Not used yet.

Lift detection (navette.runtime.handling.HandlingDetector; head accel norm mean over 0.25 s vs learned g > 0.8
m/s2, or base tilt vs its learned rest > 4 deg; paused while the base is not sitting still and 3 s after it sat):
on the recorded runs, the lift test run gives its 10 lifts and 2 of its knocks, no nudge; run 191004 its 3
handlings; run C 2 (placing the robot before START, moving it between doorways); explore runs A, 172522,
192915 (~17 min of stand-ups, drives and sit-downs): none.

Runtime, shadow mode (navette.runtime.slam_shadow; config [slam], off by default; `--slam --home NAME` for a
run): the run feeds a SLAM front end and a keyframe image database (KeyframeSelector's rule, ORB only) per chunk
(frames between two handlings; HandlingDetector fed with the head IMU samples, paused while the controller is
not IDLE); at a START with an unsure pose (a saved map and the first START, or after a handling) RelocLook
turns in place look_deg (380) at look_w (0.4 rad/s), views every view_deg (30), then relocalises in a thread
(the robot holds still: the perception outputs keep coming for the watchdog), and the navigator takes over;
the result is logged and shown in the page's message. At exit, chunks with a known place merge into
<maps_dir>/<home>.npz, the others are saved apart (<home>.unmerged-...). The navigator is unchanged (its own map,
rebuilt at every START). Tests: tests/test_slam_shadow.py (sim scenario, fake robot loop).

Robot test 2026-11-22 (run 20261122-133756, one program, 4 STARTs; fixes found on the way: map only drive /
look frames, the worker thread, place keyframes during turns): exploration ~10 min (corridor, living room; 148
keyframe images, 7 look360 looks, no perception stall), then 3 carries (lift detected each time):
- living room, operator's guess "~2 m ahead, ~1 m right, turned right": relocalised (1.50, -2.04, -75 deg),
  7 of 13 views. Overlay of the chunk's map with this T on the first chunk's: walls within ~0.2-0.4 m: about
  right. But fragile: recomputed offline from the recorded frames (views picked a little differently), a 4 vs 2
  vote gave -95 deg (20 deg off: the room visibly rotated in the overlay);
- near the start (truth ~(0, 0, 0)): relocalised (-0.37, 0.07, -10 deg), 7 of 13 (8 vs 1 offline): corridor
  walls within ~0.2 m: right;
- kitchen, not mapped: not relocalised (1 view): right.
Scan check of the looks (local match, +-1 m): ill-conditioned (sigma 0.3-0.5 m): no help.
Also: the base's ready-to-stand bit flickers several times a second with the robot still (START refused about
every other press): the controller now retries a transient refusal for 2 s (START_RETRY_S).

Done after it (9cbc38d): vote margin (best cluster > 2x the next: the 4 vs 2 case is rejected), median pose, the
reference = saved map + every located chunk, inspection files (look views, votes.json, chunk maps with T).

Offline on that run, CHUNK 1 ONLY (the frames before the first carry: one consistent odometry frame. A first
analysis over the whole run reported 8 wrong and 7 false relocalisations at 1.2-2.8 m: an artefact, the odometry
keeps integrating while the robot is carried, so spins of one chunk were judged against map parts of others in
shifted frames; corrected 2026-11-22): image vote, 6 of 9 looks relocalised, all right (median 0.30 m, max
0.65 m, heading up to 18 deg), 0 of 9 false with the truth's surroundings removed.
Fine-tune (reloc.local around the vote, +-2 m / +-30 deg, observed-score floor at the vote's count as the loop
closures): the look alone median 0.11 m (5 of 6 within 0.3 m), with the next 1 m driven 0.07 m and ~1 deg; but
its sigma check accepts only 1 of the 6 good fits, and 2 fits jumped away (2.2 m with +1 m driven, 1.0 m with the
look alone). Next: an acceptance rule for the fine-tune (consistency of the look-only and +1 m fits, distance to
the vote, score gain over the vote's pose), calibrated on consistent chunks of all recorded runs.

Acceptance rule, calibrated offline on every consistent chunk (between STARTs) of 5 recorded runs (19th and 22nd):
12 looks relocalised by the images, all right (vote median 0.27 m, max 0.65 m). Fits right / wrong:
| Rule (else: keep the vote) | refined | wrong | final median / max |
|---|---|---|---|
| fit's sigma check | 2 | 0 | 0.27 / 0.65 m |
| score gain over the vote >= 0.05, or score >= 0.6 | 10-11 | 2 (1.7, 2.2 m) | 0.07-0.10 / 2.2 m |
| look-only and +1 m fits agree (0.2 m, 5 deg), +1 m fit within 1 m of the vote | 7 | 0 | 0.12 / 0.65 m |
Scores do not separate right from wrong fits (wrong 0.60-0.79, right 0.57-0.87). Fits after +1 and +2 m share
their points and agree even when wrong (one case: both 1.7 m / 29 deg off): the check needs the look-only fit,
so it runs once (no "refine until it converges"; continuous correction is step 2's loop closures in the map).
Implemented in the shadow mode (runtime/slam_shadow.py, refine_agree): the vote gives T at once, the agreeing
fit replaces it after 1 m driven; refine.json in the look's inspection folder. Caveat: 12 cases, one home.

The fit itself, 2026-11-26 (robot run 2026-11-25: 3 chunks placed by XFeat images 0.5-1.6 m / 6-9 deg off, their
fits slid ~2 m and none was confirmed). Two flaws of reloc.local: (1) the search turned the points about their
anchor, for a chunk its odometry origin (10+ m away): a few degrees swung them out of the xy window; it now turns
them about their centre. (2) Likelihood sigma 5 cm for floor-scan walls 10-20 cm thick: right placements scored
0.52-0.64; with 10 cm, 0.75-0.88. The 3 chunks then land on the map's walls (overlays), one passing its own
checks. Same 12 looks, window +-2.5 m / 15 deg, fit after +1 m:
| Rule | refined / wrong, old fit | new fit | final median, new |
|---|---|---|---|
| fit's sigma check | 2 / 0 | 1 / 0 | 0.27 m |
| look-only and +1 m fits agree (refine_agree) | 8 / 0 | 9 / 0 | 0.10 m |
| score >= 0.6 | 10 / 2 | 11 / 2 (2.8 m, 2.3 m off) | 0.07 m |
Wrong fits still score high: the agreement rule stays.

Relocalisation across lighting ([slam] reloc = "geo", slam/georeloc.py, 2026-11-25/26). ORB words find a morning
map's images in the afternoon, but ORB matches do not survive the light: XFeat (arXiv 2404.19174) matches them.
Placing the view: tried in order, offline on 52 afternoon looks against a morning map:
| Method | right / wrong (1 m, 20 deg) | median error |
|---|---|---|
| ORB votes (the view at its matched image) | 8 / 0 | |
| XFeat, a relative pose per matched image, rays meeting | 27 / 2 | 0.55 m, but mostly the snap below in disguise |
| XFeat snap (the view at its matched image, heading from the relative yaw) | 26 / 2 | 0.54 m |
| XFeat + the map's 3D landmarks, planar PnP | 27 / 0 (0 false with the near images removed) | 0.31 m, 4.8 deg |
A relative pose between two images has no scale, and its direction came out as noise. Found on same-run pairs
(exact relative poses): the images were levelled with a fixed 15 deg pitch and 0.273 m height, while the camera
is ~22.5 deg down, rolled 1-3 deg, at 0.257 m (each frame's IMU 'up' and height are in steps.csv); and XFeat at
320 px matched mostly the carpet's texture wrong (21% of the matches consistent; 45% at 640 px). Fixed, the
direction is still 16-30 deg off: the scale and position come from the map instead, as structure-based
relocalisation does (hloc): its images' poses are metric, their matches triangulate into 3D points, and one view
matching them has a metric pose (x, y, heading: the camera's height and attitude are known). Each image keeps its
camera attitude (PlaceDB.atts: up, height, the camera's offset from the base, ~6 cm ahead); the landmarks are built
when the map is saved (CM4 ~1 min for 1000 images) or by python -m navette.slam.xfeat --cam-forward for an older
map. Per view on the CM4: XFeat 640 px ~0.19 s (4 threads), matching 30 candidates ~0.19 s, PnP ~0.15 s. The
remaining error has a common +3.4 deg heading part, the offline truth's own (estimated with the old geometry).

Robot test 2026-11-22 evening (run 174531, 5 STARTs, 3 lifts; frames stopped at 535 s: < 1 GB free on the disk):
the refinement was used once (0.11 m / 4 deg correction, room walls on the map's) and rejected twice, both
rightly (overlays: one fit or both slid ~2 m on doubled walls; the vote kept, roughly right). A look one view
short (3 vs 4) left the whole drive unplaced, and the living room failed (1 view). Cause found: the saved map
had two chunks merged on their image votes alone (0.3-0.6 m, ~10-18 deg off): doubled walls and images whose
poses disagree. Changes: only confirmed chunks are merged (first of a home, or scan-refined); the map rebuilt
from the first exploration alone (slam.shadow_replay, --until-run 1; the old one kept as flat.old-20261122.npz);
retry while driving (every 2 m, the last 12 keyframes placed by odometry; offline on 9 consistent chunks: 11 of
29 right, 0 wrong, 0 false of 24 unmapped). Replayed against the rebuilt map, START 2 (live: 5 views with the
polluted map) finds 1 view: its live success leaned on the misplaced chunks' images.

Robot tests 2026-11-22 night (runs 183912, 195110, 210211; map rebuilt, page map picture):
- corridor STARTs: placed by the images (5-6 views, up to 12 deg off), refined to the true start every time
  (whole-chunk check: share of its points within 5 cm of the map's, 46 % at the vote -> 83 % refined).
- living room (map from a daylight run, tests in the evening): the looks fail (1-3 views); retries while driving
  placed it twice. Run 195110: the refinement rotated it 7 deg the wrong way (whole-chunk check: best ~50 deg,
  vote 52, refined 45): a retry's look-only and +1 m fits shared ~85 % of their points and agreed anyway; the
  stacked submaps also over-weighted the walls seen most. Fixed (85ae1c3): one point per 5 cm cell per fit; a
  retry's two fits are the two halves of its stretch (replayed: the 7 deg case is rejected, the vote kept). Run
  210211 with the fix: retry -145 deg, refined -133 (best ~-137; 66 % -> 72 % within 5 cm): merged.
- tried and set aside: a denser map (0.3 m / 15 deg) with floor-free features: offline within noise (15 / 29 looks,
  13 / 29 retries vs 14, 11), end to end one look gained, one lost; the living room still not found.
- open: both half-fits under-rotate in the living room (38-45 deg vs ~50); map load 20-55 s at startup; image
  recall from new viewpoints / other light; base "event deadman" stops (twice).

Order: offline kidnap tests on recorded runs (global matcher + ratio test), map save / load, lift detection
(adapter), runtime integration behind a flag (default off); then robot tests, each with a go: deliberate lifts
at known spots (signatures, thresholds), runs with 360 deg looks, relocalisation after a carry between rooms,
AprilTag ground truth for precision.
