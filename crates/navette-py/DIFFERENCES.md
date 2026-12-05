# The Python runtime on the Rust one: differences and fixes

`python/navette/{config,interfaces,rays}.py`, `runtime/*` (but the SLAM files, `page.py`, `cli.py` and
`preview.py`) and `testing/*` re-export `navette._core._rt`, the bindings of `crates/navette-runtime`
(`crates/navette-py/src/rt/`). The Python code they replaced is kept, untouched but for its imports, in
`tests/equivalence/legacy/navette_legacy` and compared with the bindings by
`tests/equivalence/test_runtime_equivalence.py` (synthetic inputs only).

Still Python, on purpose: `runtime/page.py` (FastAPI routes), `runtime/cli.py` (argument parsing, adapter
loading, uvicorn) and `runtime/preview.py` (OpenCV drawing of the page's camera | map picture: called by the
Rust loop and by the replay for live.mp4; display only, no Rust port, its JPEG would not be byte-equal). The
SLAM is bound: `slam/*` and the shadow (`runtime/slam_shadow.py`, `slam_live.py`, `reloc_worker.py`,
`slam_view.py`) re-export `navette._core._slam`, see "The SLAM bindings". `runtime.loop._gray` is
`navette._core._rt._gray` (the Rust loop's `bgr_to_gray`, cv2's BGR2GRAY).

## Fixes in navette-runtime (Python is the reference)

| What | Rust before | Now (as Python) |
|---|---|---|
| `clock::monotonic` on macOS | `CLOCK_MONOTONIC` (6) | `CLOCK_UPTIME_RAW` (8): Python's `time.monotonic`, so stamps from Python adapters and the Rust clock agree |
| `Config::as_dict` | always had `"survey"` | left out while `[survey]` is off: meta.json's config is Python's |
| `Goto` unreachable goal | no file | writes `goto_unreachable_<n>.npz` (obst, free, forbidden, log_odds, x0, y0, res, pose, goal) as Python |
| `Controller.page_timeout_s` | fixed at construction | `set_page_timeout_s` / `page_timeout()` (additive): Python sets the attribute on a running controller (test_poussah_base) |
| `PlaceDB::arrays` / `from_arrays`, landmarks of another length than the image's XFeat keypoints | panicked (`NpyArray::new`) / indexed past the end | `place_xlms` is the rows as they are (numpy's vstack), read back with numpy's slice semantics |
| `slam::live::Live::poll` | read the map with `nav.grid()`: a navigator lending its map through `with_grid` (a Python navigator in the bound loop) was never rebuilt after a loop closure, only its pose moved | `grid_map` / `grid_map_mut`: the map is rebuilt as Python's `SlamLive.poll` |

Additive API only (navd builds on this crate): `Nav::{with_grid, with_grid_mut, frontier_vec, path_vec}` (the loop
reads the map through them, so a navigator behind a lock can lend it), `nav_loop::{grid_map, grid_map_mut,
run_modes_with}`, `RunArgs::{on_view, keyframes_shared, goto_without_slam}` (default true: the Rust behaviour),
`replay::replay_with` (a per-step hook), `slam::shadow::{Chunk::as_map_with, Chunk::places_with,
ShadowCore::placement_with, SlamShadow::clear_relocalising}`, `slam::live::Live::{job_serial, rebuild_running}`,
`slam::view::SlamView::px` made public, `Controller::{set_page_timeout_s, page_timeout}`, accessors on the
fakes (`FakeBase::{refuse, low_battery, session, t_start, fault_text}` and setters, `FakeCamera::{set_rays,
index, t_next}` and setters).

## Behaviour differences of the bindings

Config (`navette.config`)
- The sections and `Config` are frozen value classes, not dataclasses: `dataclasses.fields / asdict / replace`
  do not take them. They have `_fields`, equality, repr, pickling; `Config.replace(section, **values)` and
  `Config.as_dict()` as before. Sections are not hashable.
- A `[survey]` table (the Rust runtime's head survey, with its optional `yaw_rate_dps`, `turn_deg`, `turn_w`,
  `map_moving`) is accepted and kept; Python refused it as an unknown table. It is not shown as an attribute.
- `Head.look_yaw` returning None counts as done (the microduck's `DuckHead`); only an explicit False, or no
  `look_yaw` at all, says the head cannot turn.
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

## The SLAM in the bound loop

`loop.run(..., slam=...)` and `Goto(goal, slam, log)` (`rt/nav_loop.rs`, `slamrt/shadow.rs` `slam_of`): a bound
`SlamShadow` is passed to the Rust loop as its own `Slam` (`ShadowSlam`, over the shadow shared with Python as
`Arc<RwLock<..>>`: the loop steps it while Python reads it); the loop hands it the grey picture and its
`make_live` gives the Rust `Live`. Any other object (a duck-typed slam: tests' SimpleNamespace, fake shadows) is
wrapped as before by `rt/wrappers.rs` `PySlam`, which now passes the loop's grey picture (Python's `_gray` is
gone) and whose `make_live` builds the bound `SlamLive` over the Python shadow (`slamrt/live.rs` `SyncedLive`:
`correction` and `len(chunks)` read before each start / poll). `PySlamLive` (the wrapper of the Python
`SlamLive`) is removed. `goto_without_slam` stays false (Python offers goto only with a SLAM).

## The SLAM bindings

`python/navette/slam/{data,metrics,frontend,mapstore,reloc,places,xfeat,georeloc,extract}.py` re-export
`navette._core._slam` (`crates/navette-py/src/slamrt/`, one file per module, over
`navette_runtime::slam`). Still Python: the CLIs `places.main` (globbing, image reading with OpenCV; the
training itself is `train_from_images`), `xfeat.main` and `extract.main` (argument parsing, file I/O,
orchestration over the bindings); `slam/run.py`, `shadow_replay.py`, `reloc_eval.py` (unchanged, they use the
bindings). `runtime/{slam_shadow,slam_live,reloc_worker,slam_view}.py` re-export the shadow's bindings
(`slamrt/{shadow,live,reloc_worker,view}.rs`, over `navette_runtime::slam::{shadow,live,reloc_worker,view}`).

General
- The dataclasses (Keyframe, Sequence, SlamParams, Submap, Match, RelocParams, RelocResult, SavedMap,
  PlaceParams, PlaceResult, FloorCamera, GeoParams) are bound classes with a dataclass's surface (fields as
  attributes, positional / keyword constructor with the defaults, `__eq__` field by field with numpy arrays
  compared exactly, `__repr__`, `__dict__`, copy / deepcopy / pickle); `dataclasses.fields / replace / asdict`
  do not take them.
- A parameter argument (`p=`) takes the bound class or any object with its fields as attributes; a database
  argument takes a PlaceDB or any object with the Python's duck-typed surface (read once per call: changes the
  callbacks make to it during the call are not seen).
- The algorithms run without the GIL; patching module functions (`georeloc.mutual_matches`,
  `places.relocalise_views`, ...) does not reach them.

Metrics
- Computed in float64: a float32 argument gives float64 results (numpy kept float32 for `wrap`; values differ
  by float32 rounding, ~1e-7 rad). `wrap` of a scalar returns a numpy float64 (a float subclass).

Frontend
- `fe.p`, `fe.submaps`, `fe.matches`, `fe.odom_edges`, `fe.graph` are snapshots taken at each access: changing
  the returned objects does not change the front end (Python returned its live objects). `fe.graph` has
  `poses()`, `edge_scales()`, `pose(k)` only.

Places
- `PlaceDB.poses / kps / descs / hists / tags / xfs / atts / lms` are column proxies writing through to the
  Rust entries (len, indexing with negatives and slices, item assignment, iteration, `==` against lists); an
  item read is a new array each time, so `db.hists[i] is db.hists[i]` is False (Python: the stored object).
  `append` on a column raises TypeError (entries are added with `PlaceDB.add`). `PlaceDB.vocab` is a new
  Vocabulary object each access (same words).
- `relocalise_views` over a duck-typed database: its `query` inlier counts are truncated to int.
- `cluster_votes` returns new tuples (5 or 6 items, as given), not the input objects.
- New: `train_from_images(files, read_gray, k=1000, max_images=2000)` -> (Vocabulary, descriptors, images): the
  training `main` did.

Mapstore
- `save` of a duck-typed places object: its `arrays()` must be float64 / float32 / int64 / uint8 / int8 arrays.

XFeat
- The network runs on onnxruntime (Python: OpenCV's dnn), loaded once per process before the first XFeat:
  `ORT_DYLIB_PATH` if set, else the `onnxruntime` package's `capi/libonnxruntime*` (found with
  `importlib.util.find_spec`, not imported). XFeat has no `net`; `model` is the file path.
- `sample` takes integral pixel coordinates only (a ValueError otherwise; the keypoints are integral): the Rust
  port indexes with i64.
- `frame_attitudes` of a run without steps.csv raises OSError (Python: FileNotFoundError, a subclass).
- `add_to_map` takes a PlaceDB (not a duck-typed object); the features are computed on a copy and every
  entry's `xfs` / `atts` written back after.

Georeloc
- `level_points` / `level_points_att` take the pixels as float32 (Python: float64): ~6e-5 px at 640 px wide.
- `build_landmarks` on a duck-typed database writes back only the images it built (`db.lms[i] = array`; the
  others keep their objects, as Python).
- `planar_pnp` computes in X's precision: float32 (landmarks) or float64 (anything else is taken as float64).
- New: `landmark_pairs(db, p=None, only=None)`, the image pairs build_landmarks matches (its test counted the
  matcher's calls by patching `georeloc.mutual_matches`).

Extract
- `extract(robot, cfg, run_dir, make_up_filter=None, log=None)`: None is `default_up_filter` / `print`.

Shadow (`runtime.slam_shadow`)
- `SlamShadow(cfg, home, run="", log=print, threaded=False, out_dir=None, reloc_process=False,
  reloc_worker=None)`: `reloc_worker` (new) is a factory called as `RelocWorker(map_path, vocab_path,
  calib_path, log)` giving an object with `relocalise(views, extras, use_geo)` and `close()` (tests: what they
  patched `reloc_worker.RelocWorker` for).
- `chunks` / `chunk` are proxies on the shadow's chunks (read and write through: `fe`, `db`, `T`, `fixes`,
  `kf_frames.append`, ...), a new object each access (`==` and `hash` by chunk). `refine` can only be set to None.
  `saved.places` writes through to the shadow's saved map.
- Test hooks replace patching module functions and private methods (patching does not reach the Rust):
  `set_votes(f(db, views, p, camera=...))`, `set_geo(f(db, views, camera))`, `set_build_landmarks(f(db, camera,
  ...))` (db: a PlaceDB copy whose `lms` are written back), `set_refine_agree(f)`, `set_refine(f(c, f,
  look_subs, driven_subs))` (c: a dict {id, T, frames, confirmed}, not the chunk), `set_locate(f(look))`,
  `set_trim(bool)` (the module's `TRIM`). An exception in the build_landmarks or refine hook, or in a
  `reloc_worker` factory or its `close`, is reported through `sys.unraisablehook` (none built / no worker),
  not raised in the step.
- `xfeat` / `reloc` read the Python object set on them, True for the shadow's own (Rust) one, or None. The
  `xfeat` setter takes any object with `features(gray)`; `camera` must be a FloorCamera (or None).
- `correction` returns a new Correction object each read: `sh.correction = C; sh.correction is C` is False
  (same values). With a duck-typed shadow, `SlamLive.held` keeps the Python object's identity.
- `Chunk.as_map(T=None, corrections=None)`: `corrections` (new) places the chunk with given per-frame
  corrections (the test patched `c.fe.corrections`).
- `RelocLook.step` with `scan=None` gives the navigator an empty scan.

Live (`runtime.slam_live`)
- `SlamLive.job` is None or `{"thread": t}`: `t.join(timeout)` waits for the rebuild (10 s at most, the timeout
  is not used), `t.is_alive()`; the same object while the same rebuild runs.
- `poll(nav)` rebuilds a map lent through `with_grid` too (a fix: see the table above).

Relocalisation worker (`runtime.reloc_worker`)
- The worker is a thread (navette-runtime's DIFFERENCES.md): no `proc`; `has_proc()`, `alive()`, `nice()` (its
  priority once set) and, for tests, `kill_for_test()` (the thread ends, as a killed process) and
  `stall_for_test(s)` (it stops answering for s, as SIGSTOP).

View (`runtime.slam_view`)
- `SlamView.frame()` is a method returning a dict {x_max, y_max, k, top} or None; `_px(pts)` returns
  (col, row, inside) arrays. The colour constants are tuples.

Test changes
- `test_slam_places.py::test_extend_moves_entries_and_keeps_histograms`: `a is b` on the histograms ->
  `np.array_equal` (column items are new arrays).
- `test_slam_georeloc.py::test_landmarks_match_each_pair_once_and_only_build_the_new_images`: the patched
  `mutual_matches` call counter -> `georeloc.landmark_pairs` (same assertions on the pairs).
- `test_slam_shadow.py`: the monkeypatches of `places.relocalise_views` (9 tests), `slam_shadow.TRIM`,
  `slam_shadow.refine_agree`, `georeloc.build_landmarks`, `georeloc.relocalise_geo` (2 tests),
  `reloc_worker.RelocWorker`, `SlamShadow._refine` and `b._locate = f` -> the shadow's hooks / `reloc_worker=`
  keyword (patching does not reach the Rust); `a.camera = object()` -> a FloorCamera (the shadow holds a
  FloorCamera); `c.fe.corrections = lambda: corr` -> `c.as_map(..., corrections=corr)`.
- `test_reloc_worker.py`: `w.proc.kill(); w.proc.join(5)` -> `w.kill_for_test()`; SIGSTOP of `w.proc.pid` ->
  `w.stall_for_test(3.0)`; `w.proc is None` -> `not w.has_proc()`; `os.getpriority(.., w.proc.pid)` ->
  `w.nice()` (the worker is a thread, not a process).
