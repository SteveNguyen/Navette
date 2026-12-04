# The Python runtime on the Rust one: differences and fixes

`python/navette/{config,interfaces,rays}.py`, `runtime/*` (but the SLAM files, `page.py`, `cli.py` and
`preview.py`) and `testing/*` re-export `navette._core._rt`, the bindings of `crates/navette-runtime`
(`crates/navette-py/src/rt/`). The Python code they replaced is kept, untouched but for its imports, in
`tests/equivalence/legacy/navette_legacy` and compared with the bindings by
`tests/equivalence/test_runtime_equivalence.py` (synthetic inputs only).

Still Python, on purpose: `runtime/page.py` (FastAPI routes), `runtime/cli.py` (argument parsing, adapter
loading, uvicorn), `runtime/preview.py` (OpenCV drawing: called by the Rust loop for the page's picture and by
the replay for live.mp4), and the SLAM shadow (`runtime/slam_shadow.py`, `slam_live.py`, `reloc_worker.py`,
`slam_view.py`), which the Rust loop drives through a wrapper (`rt/wrappers.rs` `PySlam`, `PySlamLive`). The
SLAM's algorithms (`slam/*`) are bound: see "The SLAM bindings".

## Fixes in navette-runtime (Python is the reference)

| What | Rust before | Now (as Python) |
|---|---|---|
| `clock::monotonic` on macOS | `CLOCK_MONOTONIC` (6) | `CLOCK_UPTIME_RAW` (8): Python's `time.monotonic`, so stamps from Python adapters and the Rust clock agree |
| `Config::as_dict` | always had `"survey"` | left out while `[survey]` is off: meta.json's config is Python's |
| `Goto` unreachable goal | no file | writes `goto_unreachable_<n>.npz` (obst, free, forbidden, log_odds, x0, y0, res, pose, goal) as Python |
| `Controller.page_timeout_s` | fixed at construction | `set_page_timeout_s` / `page_timeout()` (additive): Python sets the attribute on a running controller (test_poussah_base) |
| `PlaceDB::arrays` / `from_arrays`, landmarks of another length than the image's XFeat keypoints | panicked (`NpyArray::new`) / indexed past the end | `place_xlms` is the rows as they are (numpy's vstack), read back with numpy's slice semantics |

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

## The SLAM bindings

`python/navette/slam/{data,metrics,frontend,mapstore,reloc,places,xfeat,georeloc,extract}.py` re-export
`navette._core._slam` (`crates/navette-py/src/slamrt/`, one file per module, over
`navette_runtime::slam`). Still Python: the CLIs `places.main` (globbing, image reading with OpenCV; the
training itself is `train_from_images`), `xfeat.main` and `extract.main` (argument parsing, file I/O,
orchestration over the bindings); `slam/run.py`, `shadow_replay.py`, `reloc_eval.py` (unchanged, they use the
bindings).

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

Test changes
- `test_slam_places.py::test_extend_moves_entries_and_keeps_histograms`: `a is b` on the histograms ->
  `np.array_equal` (column items are new arrays).
- `test_slam_georeloc.py::test_landmarks_match_each_pair_once_and_only_build_the_new_images`: the patched
  `mutual_matches` call counter -> `georeloc.landmark_pairs` (same assertions on the pairs).
