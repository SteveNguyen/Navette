# Bringing Navette to another robot (guide for agents and people)

Two cases: **another unit of a supported robot** (a second Reachy Mini on a Poussah base: a config, a few
measurements) and **a new kind of robot** (an adapter, a config, conformance, then the same measurements). The
safety rules of `CLAUDE.md` hold throughout: every step that moves the robot needs a human "go", and the first
drives happen with the robot in an open space, a human next to it.

## What Navette needs from a robot

One forward-looking camera, a floor mask per frame, an IMU fixed to the camera, a base that takes (v, w) and gives
odometry. The contract is `python/navette/interfaces.py` (read it whole: frames, units, clock, threads):

- `Camera.read()` / `segment()`: frames with their capture time on `time.monotonic`, the camera pose in the base
  frame (`Frame.T_base_cam`), a boolean floor mask. Limits: optical axis within 10 deg of the base's +x, camera
  close to the vertical through the base centre (`interfaces.camera_mount`).
- `Imu.read()`: accelerometer (and gyro) samples, timed, in the camera's IMU frame; the runtime gets "up" from it.
- `Base`: `start` / `command(v, w)` / `stop` / `park` / `status` / `odometry`, with the state machine STOPPED,
  STARTING, DRIVING, FAULT; `StartRefused` when it cannot start; its own dead-man (it stops without commands).
- Optional `Head` (a camera that can look down and back), `Robot.on_stop` (a hardware stop button).

The runtime, the navigator and the SLAM never import a robot SDK. `navette.testing.fakes` is a complete fake robot
that passes the contract: the reference to copy from.

## Another unit of a supported robot (Reachy Mini + Poussah)

Copy `robots/reachy_poussah.toml` and change, with a measurement behind each value:

| What | Key | How |
|---|---|---|
| Which base to talk to | `[adapter] ble_name` / `base_link` / `usb_port` | the base's `[hello] name=` (a prefix: the strongest base whose name starts with it) |
| Seat height | `[camera] body_z` | 0.177 m + the seat height (reference: 4 cm); every camera distance scales with it |
| Camera calibration | `[adapter] calib`, `r_cam_imu`, `handeye` | the reference unit's files fit a unit of the same hardware closely enough to start |
| Base firmware | (INSTALL.md) | the `hoverboard-nav` firmware, calibrated (`[hello] setup=7`) |
| Maps | `run_nav.sh <home>` | one map per home **and per robot**: a map is not shared between robots yet |

Then the checks of `docs/INSTALL.md` (import, config load) and a first run in a known place with `--dry-run`
(everything but the base), then a normal run.

## A new kind of robot

1. **Adapter**: a package `python/navette/robots/<robot>/` with `open(cfg, out_dir, dry_run, use_base, log, **kw)`
   returning a `Robot`, and `open_replay(cfg, run_dir)` returning a recorded run as a `Robot` (for offline
   replays; see `reachy_poussah/recording.py`). Import the SDK inside `open` only. Robot-specific settings go in
   the config's `[adapter]` table; file paths there are relative to the config (`paths = [...]`).
2. **Floor mask**: a model or any method giving the drivable floor. The Reachy Mini uses an ONNX segmentation
   model (`floor_seg` project, input 1x3x192x320); another camera height or lens needs its own data or a check of
   that model on the new robot's images first.
3. **Config**: start from `robots/reachy_poussah.toml`; its comments say why each value is what it is. Set
   `[robot] adapter`, `[footprint] radius` and `margin` (the robot's circle and a margin), `[camera] body_z`,
   `blind_m` (closest floor the camera sees), and the base's dynamics (below).
4. **Conformance** (`navette.testing.conformance`), on the robot:
   - `check_camera(camera)` and `check_imu(imu, up_c=...)`: no motion;
   - `check_base(base)`: **ROBOT MOTION** (drives ~0.1 m, turns ~0.3 rad, tests the dead-man): a go, open space.
   Add the adapter's own unit tests with synthetic data (never recorded runs) and keep `uv run pytest -q tests`
   green.
5. **Bring-up order**, each step with a go: `--no-base` (camera and head only; check the page's floor mask),
   `--dry-run` (the whole loop, nothing sent to the base), `--behaviour forward` (straight ahead through the
   collision monitor: does it stop before a wall?), `--behaviour teleop`, then `--behaviour explore` without SLAM,
   then with `--slam` and a new home name.

## Measure, then set (the base's dynamics)

The collision monitor and the controller rely on measured values; guessing them is how a robot hits things.
Measure from recorded runs (`steps.csv`, the base's own log), put the value in the config with a comment giving the
measurement and the date:

- `[safety] decel` (m/s^2 the base really brakes at), `base_lag_s` (command to motion), `v_max`;
- `[controller] v_max`, `w_max` (caps sent to the base), `cmd_hz` (faster than the base's dead-man);
- `[explore] spin_w_min`, `spin_accel` (the slowest turn the base still follows), `look360_m`;
- odometry: heading from a gyro if the base has one (wheel-only heading drifts ~30 deg per 2 m on a balancing
  base); check a 360 deg turn in place against the camera before trusting it;
- a balancing base sways and pitches: `PitchCheck` / `StuckCheck` thresholds (runtime) were set on the Poussah
  and may need the same measurement on another base.

## Changing shared code for a new robot

A behaviour change goes behind a parameter whose core default keeps the old behaviour (the golden tests in
`tests/golden/` must not change); the new robot's config turns it on with its measured reason, and `docs/PLAN.md`
lists it. Do not weaken a safety layer to make a robot drive (`CLAUDE.md`).
