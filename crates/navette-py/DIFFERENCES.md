# The Python runtime on the Rust one: differences and fixes

`python/navette/{config,interfaces,rays}.py`, `runtime/*` (but the SLAM files, `page.py`, `cli.py` and
`preview.py`) and `testing/*` re-export `navette._core._rt`, the bindings of `crates/navette-runtime`
(`crates/navette-py/src/rt/`). The Python code they replaced is kept, untouched but for its imports, in
`tests/equivalence/legacy/navette_legacy` and compared with the bindings by
`tests/equivalence/test_runtime_equivalence.py` (synthetic inputs only).

Still Python, on purpose: `runtime/page.py` (FastAPI routes), `runtime/cli.py` (argument parsing, adapter
loading, uvicorn), `runtime/preview.py` (OpenCV drawing: called by the Rust loop for the page's picture and by
the replay for live.mp4), and the SLAM (`slam/*`, `runtime/slam_shadow.py`, `slam_live.py`, `reloc_worker.py`,
`slam_view.py`), which the Rust loop drives through a wrapper (`rt/wrappers.rs` `PySlam`, `PySlamLive`).

## Fixes in navette-runtime (Python is the reference)

| What | Rust before | Now (as Python) |
|---|---|---|
| `clock::monotonic` on macOS | `CLOCK_MONOTONIC` (6) | `CLOCK_UPTIME_RAW` (8): Python's `time.monotonic`, so stamps from Python adapters and the Rust clock agree |
| `Config::as_dict` | always had `"survey"` | left out while `[survey]` is off: meta.json's config is Python's |
| `Goto` unreachable goal | no file | writes `goto_unreachable_<n>.npz` (obst, free, forbidden, log_odds, x0, y0, res, pose, goal) as Python |
| `Controller.page_timeout_s` | fixed at construction | `set_page_timeout_s` / `page_timeout()` (additive): Python sets the attribute on a running controller (test_poussah_base) |

Additive API only (navd builds on this crate): `Nav::{with_grid, with_grid_mut, frontier_vec, path_vec}` (the loop
reads the map through them, so a navigator behind a lock can lend it), `nav_loop::{grid_map, grid_map_mut,
run_modes_with}`, `RunArgs::{on_view, keyframes_shared, goto_without_slam}` (default true: the Rust behaviour),
`replay::replay_with` (a per-step hook), `Controller::{set_page_timeout_s, page_timeout}`, accessors on the
fakes (`FakeBase::{refuse, low_battery, session, t_start, fault_text}` and setters, `FakeCamera::{set_rays,
index, t_next}` and setters).

## Behaviour differences of the bindings

Config (`navette.config`)
- The sections and `Config` are frozen value classes, not dataclasses: `dataclasses.fields / asdict / replace`
  do not take them. They have `_fields`, equality, repr, pickling; `Config.replace(section, **values)` and
  `Config.as_dict()` as before. Sections are not hashable.
- A `[survey]` table (the Rust runtime's head survey) is accepted; Python refused it as an unknown table.
- The messages are Python's, syntax errors included (the file is read with `tomllib` first); the suite's 70+
  broken configs give the same text (equivalence test).

Interfaces, fakes
- `BaseStatus`, `Frame` are bound classes (same fields, `Frame` takes attributes: `frame.truth`); `Odometry`,
  `BaseError`, `StartRefused` are still the Python classes.
- A base `status()` with a state that is none of the four: FAULT, "unknown base state 'X'" (Python compared
  strings and treated it as "not DRIVING").
- The fakes are Python subclasses of the bound ones (subclassing and monkeypatching work as before); their
  attributes are properties reading the Rust state, `FakeCamera.read` returns the bound `Frame`.

The loop (`loop.run`)
- Runs in Rust without the GIL; the command thread is a Rust thread (not in `threading.enumerate()`). Python
  callbacks (adapter, navigator, up filter, on_controller, log...) run on those threads with the GIL taken.
- An exception from Python code ends the run as before (the base stopped, meta.json written) and is raised
  from `run`, but the step under way completes first with a hold output ("ERROR", v = w = 0): steps.csv may
  get one more row.
- Only `loop.IDLE_SAVE_S` is read from the Python module at run time (the tests patch it); patching other
  module functions (`loop.free_space`, `replay.free_space`, ...) does not reach the Rust loop. The one test
  doing so, `test_real_runs`, needs recorded runs and is skipped here.
- `preview_ms` is measured even when the frame has no picture (Python: 0.0).
- `free_space(camera)` checks the rays in Rust first: a ValueError with the Rust runtime's message rather than
  the core's.

Controller
- An exception from a Python base that is not a `BaseError`, in `start()` or `stop()`: the controller halts
  (as Python's `tick()` does) and the exception is raised again; Python raised it without halting.
- An exception in `on_command` is reported as unraisable; Python's propagated into `tick()` (a halt).
- A failed tick is logged as the Rust runtime's halt message; Python logged a traceback.

Helpers
- `small_gray` is Rust's INTER_AREA: equal to OpenCV's for whole shrink factors, a grey level off on a few
  pixels otherwise (no OpenCV needed). The stuck check's image change is a float32 mean, as numpy's on
  float32 images.
- `rays.mask_rays` / `pixel_rays`: Rust's port of `cv2.undistortPoints`, equal to 1e-12 on the reference
  robot's lens; where the iteration diverges (corners of an extreme made-up lens) the garbage differs.

Replay
- `replay.replay` returns the same rows (frame index an int, the rest strings) and writes the same steps.csv;
  live.mp4 is still drawn by Python (OpenCV) from the Rust replay's per-step callback.

Conformance (`navette.testing.conformance`)
- The checks are Rust's; Python's type checks (float stamps, a C-contiguous bool mask, `Imu.name` a str,
  `Base.balancing` a bool, odometry of 6 finite floats, a known state) are done by thin Python proxies with
  Python's messages. A `BaseError` raised by the base during `check_base` becomes an AssertionError naming the
  call (Python let it through); any other exception goes through as before.

New
- `navette._core._rt.Runtime` (spawn / control / poll / snapshot / shutdown): the Rust embedding API
  (`navette_runtime::runtime`), no Python counterpart.

## Plugging in the Rust SLAM (for the integrator)

Today the loop's `slam` argument is the Python `SlamShadow`, wrapped as a Rust `Slam` by `rt/wrappers.rs`
`PySlam` (its `make_live` wraps the Python `SlamLive` as `PySlamLive`; the goto mode's `Goto` makes a `PySlam`
per call in `rt/nav_loop.rs` `PyGoto::slam`). `navette_runtime::slam::shadow` is still a stub. Once it
implements `Slam` (and `SlamLive` through `make_live`):

1. Bind it in `crates/navette-py/src/slamrt/` (`navette._core._slam`), e.g. a `SlamShadow` pyclass owning
   `Option<Box<dyn Slam>>` (taken once by a run).
2. In `rt/nav_loop.rs` `run`, where `slam_shared` is built: if `slam` casts to that pyclass, take its Rust
   `Slam` and pass it as `RunArgs.slam` (`Arc<Mutex<Box<dyn Slam>>>`) instead of `PySlam::new(...)`. The loop
   then hands it the grey picture itself (`Slam::step`'s `gray`, from `Frame.image`), and `make_live` gives
   the Rust live SLAM: nothing else changes.
3. Same for `PyGoto` (`Goto(goal, slam, log)`), or construct the goto from Rust only.
4. Point `runtime/slam_shadow.py` / `slam_live.py` at the binding (they are left Python here), keep the
   `goto_without_slam: false` of the binding's `RunArgs` (Python offers goto only with a SLAM), and run
   tests/test_slam_*.py and tests/equivalence.
