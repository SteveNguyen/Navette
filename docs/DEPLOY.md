# Deploying Navette to a robot (runbook for agents and people)

`docs/INSTALL.md` is the first install of a robot. This file is the routine afterwards: update a robot that already
runs Navette, launch and stop it, collect its runs, manage its maps, roll back. Commands assume the reference
setup (Reachy Mini Wireless on the Poussah base, user `pollen`, everything under `~/navette/`); replace
`<robot>` by its address (`reachy-mini.local`, or its IP: Android and some networks do not resolve `.local`).

## Rules

- **A human "go" before anything that moves the robot or touches it**: launching the runtime (the head moves at
  once), START, a conformance check, a base restart, flashing the base. Copying files, installing a wheel and
  reading logs need no go as long as Navette is stopped; say what you did.
- **Never install while Navette runs** (`pgrep -af "navette.runtime --robo[t]"` must print nothing).
- **Back up before you replace**: the installed package, the robot's config, a map. Never delete a map, a backup
  or a run on the robot unless the human asked; check a run's copy on the laptop before deleting it.
- **Runs and maps show the inside of a home**: copy them to a private folder outside the repository; never commit,
  upload or paste them anywhere.
- **Report faithfully**: what was installed (commit, wheel md5), what was verified, what was not.

## Layout on the robot

```
~/navette/pylib/                 the installed package (pip --target; also bleak, maybe cv2)
~/navette/wheel/                 wheels copied over (keep the previous one, renamed with its commit)
~/navette/robot/reachy_poussah.toml + models/ calib/ places/    the robot's config and its files
~/navette/maps/<home>.npz        saved home maps (SLAM); <home>.before-*.npz backups
~/navette/runs/<date-time>/      one folder per run
~/navette/run.log                the last run's console output
~/navette/run_nav.sh stop_nav.sh base.sh base_restart.py base_status.py README.txt   (tools/reachy_poussah/)
```

The helper scripts are in this repository, `tools/reachy_poussah/`; copy them to `~/navette/` (they assume that
path). `run_nav.sh <home>` runs the exploration with SLAM in the map `<home>` (default `home`; a new name starts a
new map). It checks the base first and restarts it once if its IMU reads a wrong tilt (a known base fault).

## Update a robot

1. On the laptop, at the commit to deploy: tests green (`CLAUDE.md`), then the wheel:
   ```bash
   uv tool run --with ziglang maturin build --release --target aarch64-unknown-linux-gnu --zig \
       -m crates/navette-py/Cargo.toml -o <out folder>
   md5sum <out folder>/navette-0.1.0-*.whl
   ```
2. Navette stopped on the robot (`pgrep` above). Back up the installed package and the config:
   ```bash
   ssh pollen@<robot> 'cd ~/navette && mkdir -p backup/<commit> && cp -a pylib/navette backup/<commit>/ \
       && cp robot/reachy_poussah.toml backup/<commit>/ \
       && cp wheel/navette-0.1.0-*.whl wheel/navette-<previous commit>.whl'
   ```
3. Copy the wheel, check its md5 on the robot, install it (no dependencies: the robot's app environment owns
   numpy, OpenCV, onnxruntime, FastAPI):
   ```bash
   scp <out folder>/navette-0.1.0-*.whl pollen@<robot>:navette/wheel/
   ssh pollen@<robot> 'md5sum ~/navette/wheel/navette-0.1.0-*.whl && /venvs/apps_venv/bin/python -m pip install \
       -q --no-deps --upgrade --force-reinstall --target ~/navette/pylib ~/navette/wheel/navette-0.1.0-*.whl'
   ```
4. **Config**: the robot keeps its own copy, which may carry local test settings. Diff it against
   `robots/reachy_poussah.toml` (`scp` it back, `git diff --no-index`), and bring over only the keys the change
   needs (a new key the code reads, a value the commit changed); list the remaining differences to the human
   rather than overwriting them. A missing key falls back to the code's default, which is the old behaviour.
5. Verify, still without motion:
   ```bash
   ssh pollen@<robot> 'PYTHONPATH=~/navette/pylib /venvs/apps_venv/bin/python -c "
   import navette; from navette.config import load
   cfg = load(\"/home/pollen/navette/robot/reachy_poussah.toml\")
   print(navette.__file__, cfg.slam.live, cfg.slam.reloc)"; df -h /'
   ```
   Check also something specific to the change (a new function, a constant). Below ~1.5 GB free, copy runs off
   first: under 1 GB a run stops saving camera frames, and those are what an analysis needs.

## Launch and stop (needs a go)

```bash
ssh pollen@<robot> '~/navette/run_nav.sh <home>'      # keep this ssh in the background; it ends with the run
ssh pollen@<robot> '~/navette/stop_nav.sh'            # stops cleanly (the map is saved); always allowed
```

The human then uses the page `http://<robot>:8090` (START, STOP, modes Explore / Relocalise / Goto / Teleop).
While it runs, read `~/navette/run.log` (do not filter it with tools that need the file to end). Lines worth
watching: `slam: relocalised`, `slam live: loop ... map rebuilt`, `pitch ... cells ahead costly`, `STUCK`,
`watchdog`, `base: SAFETY CUT`, `slam: N of the M submaps ... disagree` (at each save: a few is normal; half
means the map or the placement is wrong), `goto: arrived / unreachable`.

## After a run

```bash
rsync -a pollen@<robot>:navette/runs/<date-time>/ <private folder>/<robot>-<date-time>/
scp pollen@<robot>:navette/run.log <private folder>/<robot>-<date-time>/console.log
```

Before deleting runs on the robot (only when asked): `rsync -an --size-only` from the robot to the copy must list
no file. A run folder holds `steps.csv` (one row per navigation step), `base.jsonl`, `imu_fifo.jsonl`, `frames/`,
`slam/` (`chunk_*.npz`, `matches.csv`, `look_*/`), `meta.json`. `docs/INSTALL.md` explains the replay.

## Maps

- A home map grows at each save of a run in it: the run's submaps that agree with it are merged
  (`slam_shadow.MapCheck`); the others are kept out with their images. Nothing removes old submaps (the trimmer is
  off: it removed good walls twice).
- Replacing a map (e.g. by one built from a single clean run): copy the current one to `<home>.before-<what>.npz`
  first, write the new one under a temporary name, then `mv` it over `<home>.npz`. A map for `reloc = "geo"` needs
  its images' landmarks (`navette.slam.georeloc.build_landmarks`, as a save does); check with
  `mapstore.load(path, Vocabulary.load(cfg.slam.vocab)).places.has_landmarks`.
- The map frame is the first run's: keep it when rebuilding (place the new submaps with their run's `T`), so that
  goals and relocalisation keep their coordinates.

## Roll back

Copy `backup/<commit>/navette` back over `pylib/navette` (or reinstall the previous wheel from `wheel/`), the
config from the same backup, the map from its `.before-*` copy. Then step 5.

## The base (Poussah)

`~/navette/base.sh check` prints its state (tilt on the back rest ~14 deg); `base.sh restart` reboots it over
Bluetooth (sitting only, Navette stopped; a go: the base reboots). `base_status.py <toml> [ps|pg|pG]` prints its
board and charger status. Its firmware is a separate repository (`docs/INSTALL.md`): flashing is a human's call.
