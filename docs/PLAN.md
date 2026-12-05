# Navette: plan

Navette is a small navigation stack for robots with one camera: a Rust core with Python bindings, light
enough for a Raspberry Pi CM4, generic enough to move from one robot to another. First robot: Reachy Mini on
the Poussah self-balancing base. It is the rewrite of a Python prototype, which is the behaviour reference
for the regression tests.

## Goals

1. **Light.** One navigation step (floor mask -> command) under 10 ms on the CM4 (the prototype: 83 ms median).
   On a laptop: 1.4 ms median against the prototype's 2.9 to 3.8 (README, Bench); the CM4 is phase 6.
2. **Generic.** Nothing robot-specific in the core. One config file per robot; camera, IMU and base behind
   small interfaces with a written contract and a conformance test suite.
3. **No behaviour regression.** Same outputs as the prototype on the same inputs, checked by tests.
4. **Ready for SLAM.** See "Localization and SLAM" below.

## Layout

```
navette/
  Cargo.toml                 workspace
  crates/navette-core/       pure Rust, no Python, no heavy dependency
    src/geometry.rs            gravity frame, poses, angles
    src/scan.rs                floor mask -> per-bearing scan (a virtual laser scan)
    src/occupancy_grid.rs      log-odds grid, keyframes, blind-zone query
    src/collision_monitor.rs   safe command, free arc lengths
    src/velocity_smoother.rs   resume gate (stop at once, restart after n clear steps)
    src/state_estimation/      attitude ('up' from the IMU), tilt_trust (range trust of a balancing base)
    src/exploration/frontier.rs  frontier planner (Dijkstra, distance transform, labelling)
    src/exploration/frontier_explore.rs  exploration behaviour: the arc controller along the planner's path,
                               look-around, recovery when blocked
    src/controller/dwa.rs      arc sampling and scoring
    src/navigator.rs           one step: grid -> behaviour -> collision monitor -> smoother
  crates/navette-runtime/    runtime and SLAM in Rust (the Python modules below re-export its bindings)
  crates/navette-vision/     image functions for the runtime and SLAM (pure Rust ports of the OpenCV calls)
  crates/navette-py/         PyO3 bindings (abi3 wheel), module navette._core (+ _core._rt, _core._slam)
  python/navette/            Python package
    __init__.py                re-exports the core classes
    config.py                  robot config (TOML) -> parameter objects
    interfaces.py              Camera, Imu, Base protocols (the contract); optional Head
    runtime/                   generic loop, START/STOP controller, watchdogs, logging, replay, phone page
    robots/reachy_poussah/     camera + floor model + head IMU (Reachy Mini SDK), Poussah BLE base driver
    testing/                   fake robot, conformance tests any adapter can be run against
  robots/reachy_poussah.toml robot config (footprint, speeds, latency, decel, camera height, calibration)
  tests/                     pytest: unit tests, golden tests, closed-loop tests, end to end on the fake robot
  benches/                   timing of each module and of the whole step
```

Names follow Nav2 where it has an equivalent (scan, occupancy grid, collision monitor, velocity smoother,
controller, navigator, base driver). `attitude` and `tilt_trust` have none.

Out of scope: simulation, calibration, data collection and model training tools.

## Decisions

- **Rust core, Python shell.** Camera, robot SDK, BLE and the floor model stay in Python; everything between
  the mask and the command is Rust. Later the loop itself can move to Rust without changing the core.
- **Two binding levels.** Per-module classes (numpy in / out) for tests and tools, and `Navigator.step(...)`,
  one call per frame, for the robot loop. The loop calls `FreeSpace.scan` then `Navigator.step`:
  `Navigator.step_mask` (both in one call) measured no faster, and two calls keep their times apart in the
  run log.
- **Lens model outside the core.** The core takes per-pixel viewing rays (N x 3), computed once by the
  adapter. Any lens works, and the core needs no OpenCV.
- **The floor model sits behind `Camera`** (the adapter returns a mask): a robot with a depth camera or a
  lidar can feed a mask or a scan without touching the core.
- **abi3 wheel**, cross-built for aarch64 (the Mini has no room for a toolchain).
- **Robot parameters come from the config file**, not from constants in code: the collision monitor's, and
  what the grid, the planner and the arc controller need of the robot's geometry and speeds (footprint,
  clearance, blind distance, candidate speeds), derived in one place (`runtime/loop.py`, `navigator_params`).
  The rest of their parameters is tuning and keeps the core's defaults.
- **Parameters are validated** where an object is built (`validate()` in the core, ValueError in Python, the
  key named when it comes from the config): a bad value is an error, not a hang or a check that never fires.
- **One thread per navigator.** The long calls of the bindings release the GIL (the command thread and the
  page keep running during a slow plan); an object used from another thread during a call raises.
- **Apache-2.0.**

## Robot contract (python/navette/interfaces.py)

| Interface | Methods | Contract |
|---|---|---|
| `Camera` | `read() -> Frame` (`t`, `index`, `T_base_cam`), `segment(frame) -> floor mask`, `rays`, `rays_low`, `mask_shape` | C-contiguous bool mask; per-pixel rays; `t` = capture time, monotonic clock; mounted looking along the base's +x (yaw within 10 deg), close to the vertical through the base centre |
| `Imu` | `read() -> [(t, gyro, acc)]` | camera frame, rad/s, m/s^2, all samples since the last call, every one a finite measurement |
| `Base` | `odometry() -> (t, x, y, theta, v, w)`, `command(v, w)`, `start()`, `stop()`, `park()`, `status()`, `balancing` | x forward, theta counter-clockwise, m, rad; the base stops by itself when commands stop (dead-man; afterwards it resumes on the next command or reports a fault); `stop()` brakes and latches; faults are reported |
| `Head` (optional) | `look_down()`, `look_back()`, `is_back()` | only for robots with a movable camera |

A new robot = these classes + a config file, validated by `navette.testing`'s conformance checks (README,
Adding a robot).

Camera mounting: the navigator's robot frame is the camera's heading frame at the base centre; of
`T_base_cam` it uses the heading and the height. A camera looking sideways, or far from the base centre, is
not supported yet (the conformance check fails, the loop warns): a general camera-to-base transform of the
scan is future work.

## Localization and SLAM

Today the pose is the base's odometry and the map is an occupancy grid in the odometry frame. The final goal
is SLAM and localization on top; whether it fits on the CM4 is open. What the design keeps ready for it:

- **The pose has one source, behind an interface** (`runtime/localization.py`): odometry now, gyro-fused heading next,
  a SLAM pose later. Nothing else in the stack reads the wheels directly.
- **Frames as REP 105**: `odom` (continuous, drifts) and `map` (corrected, may jump). The grid lives in `map`;
  with no SLAM, `map` = `odom`. The collision monitor only uses the robot frame, so a pose jump cannot make
  it unsafe.
- **The grid keeps its keyframes** (pose, scan, weights) and can be rebuilt from them after a pose-graph
  correction (`replay()`), so a SLAM back end only has to return corrected keyframe poses.
- **The runtime can log everything a SLAM front end needs** (frames, IMU, odometry, keyframes), so SLAM can
  first be developed offline on recorded runs, and the CM4 question answered by measurement (on board, or
  off board on a laptop over WiFi, or on a companion computer).

Not built now: no SLAM code, no map persistence.

## Regression tests

1. **Unit tests** of each module through the Python API (the prototype's own tests, same assertions).
2. **Golden tests, per module.** Reference outputs of the prototype on seeded synthetic inputs (.npz in
   tests/golden/). Exact for booleans, indices and states; 1e-6 for f64; 1e-4 for values that go through f32.
3. **Golden sequences, end to end.** A synthetic 2-D room (ray-cast scans, seeded) driven closed-loop by the
   prototype; the recorded per-step inputs are replayed through the Navigator and every output compared.
   Exact on every step, the planner's ties included (Dijkstra predecessors and the cheapest frontier follow
   the prototype's order): command, request, state, target, path length, frontier size, and the final grid
   bit for bit. No step is exempted.
4. **Closed-loop properties** in the 2-D room with Navette driving: no collision, exploration finishes,
   coverage within a few percent of the reference.
5. **End to end, no hardware** (`tests/test_end_to_end.py`): the runtime's loop and controller with the real
   Navigator and UpFilter on the fake robot, whose camera renders the floor mask of a simulated room: START
   explores without collision, to its end; STOP, stale perception and a silent page stop it; the forward
   behaviour stops before a box.
6. **Real runs (local only)** (`tests/test_real_runs.py`). If `NAVETTE_RUNS` points at recorded robot runs:
   the core on the prototype's replay inputs, the runtime's replay against the prototype's replay step by
   step, and against what the robot logged. Skipped otherwise. Recorded frames are private and never
   committed. On the 4 runs recorded with their frames (8559 steps): every output, plan and final grid
   identical to the prototype's replay; 4 scans differ in one sector by 1 to 7 mm (a pixel within one float32
   ulp of a sector boundary: numpy's float32 arctan2 is not correctly rounded, libm's is).
7. **Rust unit tests** (`cargo test`) for the core's own invariants.
8. **Adapter conformance tests** against the fake robot (units, signs, timestamps, dead-man).

## Deliberate differences from the prototype

The core gives the prototype's outputs on the prototype's inputs (the goldens). Where it departs, it is on
inputs the prototype handled unsafely, and on purpose:

- **Attitude filter** (`state_estimation/attitude.rs`): a sample with a non-finite value is ignored, and the
  filter does not start from an accelerometer reading of zero norm (it waits for the next sample). In the
  prototype one such sample made 'up' NaN for good. `update` returns None until the filter has an 'up'.
- **Navigator** (`navigator.rs`): a step whose scan has no seen sector returns v = 0 (w, the request and the
  state as computed; not a `blind_stop`). The collision monitor, unchanged, puts the boundary of unseen
  sectors at `unseen_m` all round, which lets a robot that sees no floor at all creep forward for ever.
- **Restart hysteresis** (`navigator.rs`, `resume_margin`; active only when > 0, 0 by default so the goldens
  are unchanged): after a stop, a step counts toward resuming only if the request also fits with the collision
  monitor's margin + `resume_margin` (same scan and map), `resume_n` steps in a row; stops stay immediate at
  the normal margin. A self-balancing base still travels the lag it built after any stop, most after a short
  burst, and the stop-and-go at the edge of a blocked zone produces such bursts (the reference robot: 0.10 m,
  `resume_n` 4). Stops decided by the `near` rule (an obstacle off the image bottom that the map does not
  explain) do not depend on the margin, so the hysteresis does not change them.
- **Near persistence** (`navigator.rs`, `NearFilter`, `near_k` of `near_n`; 1 of 1 by default so the goldens are
  unchanged; the reference robot: 2 of 3, `[perception]`): a scan sector counts as `near` only if that bearing
  was near in at least `near_k` of the last `near_n` scans, bearings compared in the fixed (odometry) frame
  (+-1 sector). Applied where the navigator receives the scan, so the map's blind check, the behaviour and the
  collision monitor see the same flags. An unconfirmed near sector keeps its obstacle distance as a normal one.
  On the robot the floor model is bi-stable on a doormat and makes single-frame false patches near an open
  door, which stopped or blocked the robot. Cost: k - 1 frames of delay on a real obstacle filling the image
  bottom (one frame, ~0.12 s, <= 2 cm at 0.15 m/s with 2 of 3), inside the margin.
- **Pose at the capture time** (`runtime/localization.py`, `OdometryLocalization(at_capture)`,
  `[perception] pose_at_capture`; false keeps the prototype's pose, the latest odometry when the frame arrives;
  the reference robot: true). The odometry is read once per frame, at its arrival, one camera latency after the
  capture (38 ms, `adapter.camera_latency_s`): ~1 deg of heading at the base's turn rate on every scan. The pose
  is the linear interpolation of the last two reads (receive-stamped) at `Frame.t`, never extrapolated.
  Measured on recorded runs: consecutive frames align best on the floor with the poses ~40 ms earlier; replay
  of 4 runs (`tools/flicker/compare_replay.py`, branch `flicker`): better aligned on 59-70 % of frame pairs.
- **Teleop behaviour** (`navigator.rs`, `Behaviour::Teleop`; new, the prototype had none): the request is the
  operator's (`Navigator::set_request`, the phone page's joystick through the runtime), and goes through the
  collision monitor, the resume gate, the controller's caps and every watchdog like a planner's; (0, 0) once
  older than `teleop_timeout_s` (operator dead-man; the reference robot: 0.5 s, `[teleop]`). The map is kept
  as with `forward` (with odometry). The other behaviours are unchanged.
- **Exploration behaviour switches** (`ExploreParams`, `[explore]` in the robot config; each off by default so
  the goldens are unchanged, the reference robot turns them on). Measured on a 4-minute exploration of the
  reference robot: 54 % of the time turning in place, ~16 turn reversals, 15 blocks of which 14 came from the
  current scan's `near` sectors.
  - `near_known` (`controller/dwa.rs`): the arcs put a `near` obstacle at the clearance radius only where the
    map does not explain it (`blind_known`, asked before the frame goes in), the collision monitor's own rule.
    On 512 of the 1405 steps without an admissible arc, that rule allowed some. The collision monitor is
    unchanged and stays the safety layer.
  - Latched turns in place (`controller/dwa.rs`, `frontier_explore.rs`): `spin_flip_deg` > 0 keeps the
    direction a turn in place (SPIN, rotate-in-place, recovery) started with until it ends, reversing only if
    the goal heading moved more than that since (or on an overshoot); the prototype took sign(goal - heading)
    at every step, so a goal near 180 deg or a replan reversed turns half-way. `spin_lead_s` > 0 tests the end
    of a turn on heading + measured yaw rate x `spin_lead_s` (the command takes effect ~0.4-0.9 s after the
    frame). `spin_accel` > 0 slows the turn near its end, |w| = min(w_spin, max(`spin_w_min`,
    sqrt(2 `spin_accel` angle))), as Nav2's rotation shim.
  - `blocked_progress` (`controller/dwa.rs`): blocked only after `blocked_s` without progress (moved
    `progress_m` or turned `progress_deg` since the last progress mark, a rotation counting: Nav2's pose
    progress checker), instead of `blocked_s` without an admissible arc or below `moving_v`. With 1 s of the
    latter, every short hesitation of the arcs started a recovery turn (reference robot: `blocked_s` 3 s).
  - `recover_replan`, `recover_hold_s` (`exploration/frontier_explore.rs`): on a block, replan first (this
    scan's near sectors), then turn toward the new path's heading; if there is none or it is within 20 deg of
    the blocked direction, 90 deg the way of the previous turn in place (none yet: toward the freer side).
    For `recover_hold_s` after that turn, a path heading nearer the blocked direction than the recovery
    heading is replaced by the recovery heading. The prototype turned 90 deg toward the freer side, then the
    replan pointed back to the blocked way and the robot turned back. The second block on a target still
    bans it.
  - Full look, `look360_m` (`exploration/frontier_explore.rs`): once `look360_m` has been driven since the last
    one (or the start), the robot stops and turns 380 deg in place in one direction (toward its goal), state
    LOOK, at the turns' rates (`w_spin`, slowed by `spin_accel`); the angle is measured on the pose, with a
    time limit of 380 deg / `spin_w_min` if the base does not follow. It waits while the robot turns toward a
    goal (SPIN) or recovers, and never replaces the no-frontier look-around. Why: the SLAM front end makes a
    submap from each turn in place, and the robot's turns spanned 60-260 deg, never a full circle
    (docs/SLAM.md); a full turn sees all around (camera ~70 deg). Reference robot: every 2.5 m at first (in
    the 2-D corridor with latency, 4-5 looks per exploration, ~+21 s of ~165 s, same coverage), 5.0 m since
    2026-11-27: at home the looks took 217 of 531 s; offline, a map without every second look's images
    relocalised 27 of the 52 afternoon office looks (28 with all, 24 with none).
  - Look again, `look_again_m` (`exploration/frontier.rs`, `frontier_explore.rs`): with no reachable frontier
    left, the planner's target is a viewpoint instead of "done": a reachable cell between `blind` and
    `look_again_m` from an unreachable frontier cell, the nearest to that cell (ties: the cheapest path; the
    cheapest alone chose ~1.2 m away and reopened the 2-D doorway below in 1 of 3 seeds, the nearest in 5 of
    5, look360_m 5.0); there the robot does a full look (as above, turning
    first toward that frontier). A used viewpoint (looked from, banned, or not reached within
    `target_timeout_s`) covers the frontier cells within `look_again_m + blind`: each is looked at once, and
    exploration still ends. Why: robot 1 at home (run 20261127-153019), a few frames past the kitchen
    doorstep segmented the corridor floor as not floor, the doorway's far side became obstacle, the log-odds
    map only clears cells seen free again, and the robot finished in the kitchen without looking back.
    Reference robot: 1.2 m. 2-D test (tests/test_closed_loop.py): a doorway closed by a phantom seen from
    afar; off, the robot finishes without going through; on, it goes back, looks and explores beyond.
    Later (not done): the grid itself could make a few far, one-off obstacle observations need confirming.
    Open: at the end of a home run (20261127-191044) the unreachable frontiers were mostly slivers along walls
    (0.18-0.32 m, unknown pockets behind wall edges), and look again toured them; their length does not tell
    them from the kitchen doorway's (0.32 m). A cap on viewpoints per run is the candidate.
- **Runtime** (`runtime/up.py`, `runtime/loop.py`): no navigation step without a finite 'up', a finite
  odometry and a finite camera height above the floor; the stale-perception watchdog then halts a drive.
- **Parameters**: invalid values are refused (the prototype looped for ever on an arc step of 0).
- **Occupancy grid**: only the last `max_keyframes` keyframes (4000) are kept. The grid is the same; a
  `replay()` rebuilds it from the keyframes kept.
- **Bindings**: a floor mask is read by its values whatever its memory layout.

Unchanged on purpose: the controller's speed cap (`controller.v_max`) scales the command after the collision
monitor and does not limit the arc controller's candidate speeds (`explore.v_set`), as in the prototype's
live loop. The planner's search stops once every frontier cell is settled: same plans.

## Rust runtime only (for now)

`crates/navette-runtime` is the runtime the Python package binds (`navette._core._rt`); these options are for
robots that run it without Python. Each is off unless a robot's config asks for it.

- **Survey** (`survey.rs`, optional table `[survey]`): a legged robot (the Pollen microduck) shakes ±7° at
  ~1.5 Hz while it walks, and a frame taken mid-step puts the floor at the wrong distance. With `[survey]
  enabled`, a navigator step adds its frame to the map only when the base has been still for `still_s` (no
  command sent, odometry under `still_v` / `still_w`; core: `Navigator::set_mapping`, on by default so the
  goldens are unchanged); while it drives it plans on that map and checks its commands against it and its
  scan. `map_moving = true` maps while it drives too (a gait that steadies the head); the surveys still
  happen. Every `every_m` driven or `every_deg` turned, and at each START (never in teleop; a STOP cancels a
  survey and sends the head back), it holds still and looks around,
  every look's frame into the map only (`Navigator::observe`):
  - `yaw_rate_dps = 0` (default): ahead, then `yaw_deg` to each side with the head (`Head::look_yaw`),
    `n_frames` frames each;
  - `yaw_rate_dps > 0` (the microduck's, ported from its Python runtime): ahead for `settle_s`, then a
    continuous sweep ahead -> left -> right -> ahead at `yaw_rate_dps`, every still frame mapped, the head
    back (checked, one retry);
  - `turn_deg > 0` (default 0): then a turn in place, left, through the controller (up to `turn_w`, slower
    over the last 30°, done within 5°, a timeout with a note), its frames on the page but not in the map,
    and a second look once still.

  The navigator's clock leaves the surveys out, so an explorer is not "blocked" by one. A head that is there
  for the survey alone says so (`Head::glances` false) and no glance runs. `n_frames`, `yaw_rate_dps`,
  `turn_deg`, `turn_w` and `map_moving` may be left out (their defaults are the survey of before).
- **Goto without SLAM**: offered without a SLAM shadow, the goal in the navigator's odometry frame
  (`Goto::update_odometry`); Python offers goto with a SLAM shadow only.
- **`config::parse`**: a config's text, for a daemon that carries its robot config in its binary.

## Phases

| # | Work | Verified by | Status |
|---|------|-------------|--------|
| 0 | Repo, workspace, bindings build, geometry + scan | cargo test, pytest, scan goldens | done |
| 1 | occupancy_grid; collision_monitor + velocity_smoother; state_estimation (in parallel) | unit tests + goldens | done |
| 2 | exploration/frontier, controller/dwa, navigator | goldens, golden sequences, closed loop | done |
| 3 | Python runtime: config, interfaces, loop + controller, replay, phone page, Poussah driver, Reachy adapter, conformance tests | runtime tests with the fake robot | done |
| 4 | Integration: the runtime on the real core, end to end without hardware, replay of real runs against the prototype; benchmarks; aarch64 wheel | end-to-end tests, real-run comparison, bench table (README) | done; the wheel is built and inspected, not run on an aarch64 machine yet |
| 5 | Independent review, fixes | review findings closed, each with a test (bad IMU sample, mask layout, parameter validation, keyframe bound, contract and conformance gaps, geometry from the config, GIL) | done |
| 6 | On the robot: conformance checks, timing, then the staged live tests again | needs a go | not started |

Phases 1 and 3 ran in parallel after phase 0.

## Future work (not started)

### Antennas as bumper sensors

Idea: the antennas are touched first when the robot drives under something low (low table, sofa or bed edge,
chair rail): the floor model only sees where things touch the floor, and its "under" output is weak. A
deflected antenna would stop the robot, back it off and mark the overhang in the map.

Facts (sources: the Reachy Mini SDK, local clone at commit 25756e7042, 2026-11-04; Navette's adapter; our runs):
- The antennas are Feetech servos in position mode (`assets/config/hardware_config.yaml`: `right_antenna` id 17,
  `left_antenna` id 18, operating mode 3, P = 200). The daemon has no torque or current control for them
  ("Antenna torque control is not supported with feetech motors", `daemon/backend/robot/backend.py`) and
  exposes no load / current reading: **the only signal is the measured position**.
- The daemon reads all motor positions at 50 Hz (`control_loop_frequency`). Navette already records them
  (`state.jsonl`, kind `joints`, ~39 Hz in practice) and already uses them: `antenna_loop` in
  `robots/reachy_poussah/robot.py` polls at 20 Hz and sends a STOP when an antenna is pushed more than 0.4 rad
  (~23 deg) from rest (the operator's stop button).
- Measured in three recorded explore runs (antennas held at rest, base driving and turning): the reading stays
  within 0.44 deg of its median in two runs (encoder step 0.088 deg) and within 2.7 deg in the third (cause
  unknown: a touch or a commanded move); within any 1 s window, p99 of the deviation <= 0.35 deg. **The base's
  wobble and accelerations do not move the antennas measurably at P = 200**, so a threshold of a few degrees
  would not false-trigger from driving.
- `shutdown_error: 52` (bits overheating, electrical shock, overload): a sustained push against a position-held
  antenna can trip the overload error and shut the motor down (it then needs a reboot of the motor).

Assumptions (to measure):
- Whether a light contact deflects a P = 200 antenna by more than a few degrees. If not, lower the antennas' P
  gain (the controller writes PID gains: `async_write_pid_gains`), at the cost of more wobble noise.
- That the antenna tips are the highest point of the robot on its base, and their height (the robot on its
  base was taken as <= 0.40 m tall for the synthetic "under" labels): a chair seat (~0.45 m) or a dining table
  is above it; low tables, sofa and bed edges, cabinet overhangs and chair rails are the cases it would catch.
  The head is pitched 15 deg down while driving, so the tips lean forward.

Design sketch:
- Signal: |position - commanded rest| > ~2-3 deg on either antenna (to set from the noise measured with the
  final P gain), debounced over 2 readings; reuse the existing poll (raise it to the daemon's 50 Hz) and keep
  the 23 deg operator STOP as it is.
- Reaction: STOP at once (as the operator STOP), then back off ~0.10 m straight, then mark an "overhang"
  obstacle in the map at the antenna's position ahead of the robot so the planner routes around it (needs a
  small new Navigator call to inject obstacle cells; today the map only takes scans). Never keep pushing: the
  overload shutdown above.
- Latency budget: 20-50 ms poll + one loop step to the base (BLE gaps normally < 0.14 s) + the balancing
  base's stopping distance: ~0.1-0.25 s, i.e. 1.5-4 cm at 0.15 m/s, plus a few cm while the base leans back to
  brake (inference from the glance test, where a 25 deg head pitch rolled the base 5 cm). The antenna must take
  that deflection without overload: to check.

Robot test protocol (each step needs a go):
1. Robot on the floor, base off: push each antenna tip by hand (or with a spring gauge) in the four directions,
   log deflection vs force at P = 200 and at lower gains.
2. Base balancing, standing still, then teleop at 0.05 then 0.15 m/s, no contact: log the antenna noise for the
   threshold.
3. A light bar (broom handle on two chairs) at antenna height: teleop slowly under it with the detection
   logging only (no reaction), then with the reaction on.

### WiFi roaming: pause instead of halt

Problem: in a home with a mesh WiFi (several access points, one network name), the robot is moved to another
access point when it changes rooms. The phone page then misses its polls for a moment and the page watchdog
(`[page] timeout_s`, 2 s) halts the run, which ends a dataset or explore session for a normal event.

Facts (robot run 2026-11-22 10:27:45, keyframes test; `journalctl` on the robot, wpa_supplicant + NetworkManager;
a Livebox with two repeaters, 6 BSSIDs on channels 1 / 6 / 11 / 100):
- 10:31:00 `wlan0: WNM: Disassociation Imminent - Disassociation Timer 15` and `WNM: Preferred List Available`
  (the access point's 802.11v BSS transition request: it announces it will drop the robot);
- 10:31:03 `CTRL-EVENT-DISCONNECTED bssid=... reason=12`; 10:31:04 associated with another BSSID, `CTRL-EVENT-
  CONNECTED`, DHCP restarted, new lease within the same second (IPv6 lease at 10:31:05);
- 10:31:06 (run time 201.15 s) the page watchdog halted the run: page silent for 2 s;
- the same sequence at 10:29:35 / 10:29:36 while the robot was idle before START. The operator was looking at
  the page: the WiFi, not the phone, went silent.
So there is ~3 s of warning before the drop, and the switch itself took ~1-2 s here.

Design sketch:
- Detect: follow wpa_supplicant's events on the robot (its D-Bus interface, or `wpa_cli -a` / the journal,
  without root if possible: to check). "Disassociation Imminent" or a BSS transition request = roam announced;
  DISCONNECTED -> CONNECTED + DHCP lease = roam done.
- React: a new controller state (e.g. PAUSED_WIFI): on the announcement (or on a disconnect without warning),
  stop the base and keep it standing (no sit), the page watchdog suspended for up to N s (~10 s); when the page
  polls again, resume the behaviour where it was (no START needed: the operator's link is back). If the page is
  still silent after N s, the halt as today (stop, sit). The page shows "WiFi roaming, paused" during it.
- Safety: while paused the base does not move, so the missing page is not a risk; the antenna STOP and the base's
  own dead-man keep working. A silence with no WiFi event (phone locked, browser in background) keeps the
  current 2 s halt.
- Workaround meanwhile: test sessions on the phone's hotspot (one access point, no roaming).

### 360 deg looks with the Mini's body yaw

See docs/SLAM.md, section 6: turning the Mini's body instead of the base for the explorer's and the SLAM's
full looks.
