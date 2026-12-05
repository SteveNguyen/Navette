# Differences from the Python

What the Rust port computes differently from the Python it replaces, and why. Anything not listed here is
meant to be equal; `tests/equivalence/` checks it.

## Floor-scan SLAM (`src/slam/{metrics,data,frontend,reloc,npz,mapstore,maptools}.rs`)

Ports of `navette/slam/{metrics,data,frontend,reloc,mapstore}.py` and the map helpers of
`navette/runtime/slam_shadow.py` (`prior_layers`, `merge`, `MapCheck`, `trim`, `_lm_moved`).

**Measured difference: 0.** `tests/equivalence/test_scan_slam.py` runs both on the synthetic loop of
`tests/sim_slam.py` (seeds 0, 2, 5, 6; one and two loops) and compares every output: submaps (points, observed
cells), every matching attempt (guess, pose, window, score, counts, sigmas, reason string, edge, z, DCS scale),
odometry edges, graph poses, frame poses, corrections, stats, the metrics, `local` fits, `prior_layers`,
`MapCheck` (distance field, free fractions) and `trim`. Every value is bit-equal. Files are byte-identical
both ways (sequences and maps: `.npy` headers and data, `meta` JSON).

Exactness depends on reproducing these, which a later change must keep:

- **`math.hypot` is not libm's.** CPython 3.12 computes it with its own `vector_norm` (fma, double-length
  sum); `numpy::py_hypot` is that. `np.hypot` is libm's: Rust's `f64::hypot`.
- **cos and sin of the same angle.** LLVM merges them into `__sincos_stret` on macOS, which differs from
  separate calls in the last bit for ~0.4 % of angles. `numpy::cos_sin` keeps them separate
  (`black_box`); `slam::compose` / `inverse` use it.
- **numpy's 3x3 BLAS / LAPACK order** (`frontend::matmul3`, `matmul3_bt`, `inv3`, used by
  `loop_information`): `A @ B` is an fma chain per element; `A @ B.T` uses that chain on rows 0-1 and plain
  multiply-adds on row 2; `np.linalg.inv` is LU with partial pivoting and solves in Accelerate's order. A
  rejected match's covariance is sensitive to the last bit after loop closures (up to 1.7e-4 apart before
  this was matched).
- numpy's reductions: pairwise sums for 1-D sums and means, sequential `mean(0)` over rows.

**Platform.** The BLAS / LAPACK order above is that of numpy 2.x on Accelerate (macOS arm64), where it was
measured. numpy on OpenBLAS (Linux, the robot) may order these operations differently, and then the
Python's info matrices, and so the loop decisions downstream, can differ from the Rust's in the last bits.
The Rust result does not depend on the platform.

**Behaviour.**

- Errors are `Result::Err(String)` where the Python raises (bad sequence files, map format, a scan matcher
  error inside `local`).
- `maptools::merge` with no place database on either map returns a map with `places: None`; Python's
  `merge` fails there (`None.vocab`).
- `mapstore::load` takes no vocabulary: it returns the place arrays raw (`RawPlaces`, with `vocab_k`), and
  the places port checks `vocab_k` and builds its database (`SavedMap::map_places`). Python's
  `mapstore.load(path)` without a vocabulary drops the places (`places is None`); with one, it raises on a
  `vocab_k` mismatch.
- `MapCheck::consistent_part` takes the map by value and returns it when nothing disagrees (Python returns
  the same object).

## Image relocalisation (`src/slam/{places,xfeat,georeloc}.rs`)

Ports of `navette/slam/{places,xfeat,georeloc}.py`. `tests/equivalence/test_image_reloc.py` runs both on
synthetic data (random BRIEF / XFeat descriptors, a synthetic textured room seen by a pinhole camera, a tiny
synthetic ONNX network) and compares them; the sizes below were measured there (macOS arm64, numpy 2.x on
Accelerate, CPython 3.12).

**Exact (bit-equal):** numpy's random streams (`numpy::Pcg64`, `SeedSequence`, `Generator::integers`,
`choice_without_replacement`: Floyd's set and the tail shuffle), `argsort` (numpy's introsort, cutoff 15,
median of 3, heapsort fallback; the stable sort), `verify`, `cluster_votes`, `query` / `relocalise_views`
decisions, the map arrays (names, dtypes, order: the map file is numpy's bytes) both ways and moved by
`extend` (float32 arithmetic, NEP 50), XFeat's `preprocess` (navette-vision's INTER_AREA then INTER_LINEAR),
`keypoints`, `sample`, `quantise`, `mutual_matches` (the int8 dot products are integers in float32), the
landmarks (`build_landmarks`), `planar_pnp`.

**Not bit-equal, and why:**

- **BLAS reductions.** numpy hands 1-D norms, `A @ v` and `A @ B` of float32 to BLAS (Accelerate), whose
  blocking is not reproducible. `PlaceDB::similarities` (the TF-IDF cosines) sums them in float64 and rounds:
  at most 3-4 float32 ulps from numpy's; the rankings and decisions were identical in every test. Row norms
  and `sum(axis=1)` (numpy's own pairwise sums) are exact.
- **SVD sign.** `planar_pose`'s null vector (`np.linalg.svd(A)[2][-1]`) is nalgebra's SVD here; the sign of a
  singular vector is arbitrary and LAPACK's is not predictable from A (measured: ~50 % positive by any rule
  for 4+ rows). Everything downstream fixes the sign (the depth vote) except when that vote ties: then the
  Python's bearing follows LAPACK's sign and the two differ by pi. Measured in 1 of 20 random synthetic
  pairs (15 / 15 votes). Samples of 3 points (rank deficient) are padded to 4 x 4 for nalgebra, which
  returns only min(m, n) right vectors (LAPACK returns all n).
- **RANSAC ties.** `planar_ransac` draws the same hypotheses (same numpy stream), but two hypotheses with the
  same inlier count can be ordered differently by their float noise: the winning sample can differ (a
  0.037 rad apart before refinement), the refined pose then agrees to 4e-9. phi flips by pi in 6 of 20
  cases before refinement (the SVD sign above).
- **`lstsq`** (`refine_planar`) is nalgebra's SVD with numpy's rcond (eps * max(m, n) * s_max), not LAPACK's
  gelsd: refined poses agree to 1e-9.
- **`level_points`**: the rows times the levelling rotation in another order than numpy's BLAS: 2.6e-14
  relative.
- **`floor_relpose`**: navette-vision's homography (a port of OpenCV's RANSAC + Levenberg-Marquardt) agrees
  with cv2's to 5.9e-9 in the relative pose.
- **`relocalise_pnp`**: poses agree to 1.1e-11, no decision differed.
- **The XFeat network** runs through onnxruntime (`ort`) where the Python uses OpenCV's dnn: outputs agree
  to 6e-8 relative; the keypoints then differ only where two scores tie to float32 noise (overlap >= 0.994
  of the keypoints; the test asserts >= 0.98). Given the same network outputs, the post-processing is exact.
- **Essential matrix** (`tilt_deg`, the snap's tilt check): navette-vision's `find_essential_usac` /
  `recover_pose` (see crates/navette-vision/DIFFERENCES.md); the equivalence tests run the tilt check through
  both.

**Test data.** The Rust tests (`tests/image_reloc/mod.rs`) draw their synthetic rooms, map images and looks
with `numpy::Generator` in the Python tests' order (uniform and normal fused as numpy's arm64 build computes
them, the ziggurat normal with numpy's tables), so the same seeds give the Python tests' scenarios: the room's
points and descriptors and every keypoint were checked bit-equal. These scenarios depend on the room's layout:
on another random room (the tests' earlier, non-numpy draws) the snap test fails for 5 of 20 seeds in the
Python as in the Rust.

**Platform.** numpy on x86-64 sorts with x86-simd-sort (AVX2 / AVX-512) and computes float32 `exp` with its
own SIMD code (AVX2 / AVX-512F); the ties of `argsort(kind="quicksort")` and the last bit of XFeat's softmax may then differ
from this port, which reproduces numpy's scalar arm64 path. The robot (arm64, numpy on OpenBLAS) uses the
scalar sort and libm's `expf`; its BLAS order differs from Accelerate's (see above), which only moves the
float32 cosines by ulps.

**Behaviour.**

- `PlaceDB::arrays` returns a `Vec` in places.py's dict order; `from_arrays` takes any map of arrays
  (`mapstore::RawPlaces::arrays`). PlaceDB implements `mapstore::MapPlaces` and `PlaceEdit`.
- `xfeat::add_to_map` takes the feature extractor as a `FeatureExtractor` (the XFeat network or a fake);
  errors are `Result::Err(String)` where the Python raises.
- The ORT library is loaded at run time (`ort` load-dynamic): `xfeat::init_onnxruntime(path)` /
  `XFeat::with_dylib`, else `ORT_DYLIB_PATH`, else the system's `libonnxruntime`.

## SLAM shadow (`src/slam/{shadow,reloc_worker,view}.rs`)

Compared side by side with the Python (`tests/equivalence/test_shadow.py`, synthetic sim_slam runs): two runs
on one home (map made, checkpoint, loop corrections, relocalised by a look, refined by the floor scan, merged), a
handling, a failed look retried while driving, a misplaced run held out, an unplaced run saved apart, the
threaded worker. Statuses, log lines (durations masked), look results, chunk placements / fixes / keyframe
frames, published corrections, votes.json / refine.json, matches.csv (byte-equal) and every array of every
.npz written (bit-equal) agree. Measured difference on those runs: none.

- **The relocalisation worker is a thread, not a process** (`reloc_worker.rs`): same requests, timeout (180 s),
  restart and error messages. Its priority is set on the thread (Linux: `setpriority(PRIO_PROCESS, gettid(),
  19)`; macOS: `PRIO_DARWIN_THREAD` background, reported as 19). A thread cannot be killed: `close` waits 2 s
  then abandons it (it ends after its request). A worker that ended is known at once (`Disconnected`), where
  the Python waits for its timeout; the message is the same ("relocalisation worker silent for N s").
- **Failures are logged with the error's text**, not Python's `repr(e)`: `slam: _step failed: <message>`
  where the Python writes `slam: _step failed: ValueError('<message>')`. Never fatal on either side. A panic
  in the map view is caught and logged the same way (once).
- **The loop never waits for the worker**: what the loop reads (status, last, looks, view_jpg/frame, goal,
  chunk count, saved flag) is a snapshot the worker publishes after each job, where the Python reads the
  worker's attributes directly. Identical once the worker is idle; between jobs a reader may see the
  previous job's values one frame longer.
- **Chunk identity**: chunks have a counter id (u64) where the Python compares objects (`id(c)`, `is`); the
  merged-map key is (id, frames, T).
- **MAX_QUEUE**: a backlog over 300 drops the new frame (as the Python code does; its comment says "the
  oldest"). How many frames are dropped depends on timing on both sides.
- **The page picture**: drawn with navette-vision's primitives (cv2-exact text and shapes); its JPEG bytes are
  navette-vision's encoder's, not libjpeg-turbo's (see navette-vision DIFFERENCES.md).
- **XFeat**: needs the ONNX Runtime library (`xfeat::init_onnxruntime(path)` / `ORT_DYLIB_PATH`); without it,
  ORB votes, logged as the Python's missing-model line plus the reason. `Runtime::spawn` initialises it from
  `Options::ort_dylib`.
- **Test hooks** replace the Python tests' monkeypatching: `ShadowCore::hooks` (relocalisers.votes / geo,
  build_landmarks, refine_agree, refine, locate, reloc_worker factory) and `ShadowCore::trim` (TRIM). A test
  helper's PlaceDB landmarks must have one row per XFeat keypoint (the Python saves a mismatched array as is;
  the npz writer refuses it).

## Status page (`src/page.rs`, `src/preview.rs`)

Ports of `navette/runtime/page.py` (its routes, `add_routes`) and `navette/runtime/preview.py`.

- **The page itself is shared**, not ported: `assets/page.html` is the one source, and page.py serves it from the
  bindings (`_rt.page_html`). `tests/test_runtime_page.py` checks its sha256 against the page.py of before the
  move for several configs (byte-identical).
- **Routes** (`PageServer::handle`): the same codes and JSON bodies, with these differences on bodies the two
  JSON parsers read differently: Python's json takes NaN / Infinity literals (then "must be finite numbers",
  400), serde_json refuses them (then the "expected {...}" 400); a "mode" that is neither a string nor null is
  refused as not offered with a Python-like repr of the JSON value. The 503 bodies say `text/plain` (Starlette
  sends none). A NaN in the status is `null` (Starlette's JSON refuses NaN: a 500).
- **The preview picture**: drawn from the `View` (scan, frontier, path and the frame's picture added to it) on
  demand, once per View, in the thread that serves GET /api/preview.jpg, where the Python loop draws it in the
  perception thread every page.preview_s. A frame without a picture gets the floor mask on grey 60, as the
  microduck branch's preview.py (this branch's Python skips the preview then). On a synthetic View (picture
  with both masks, and no picture) the picture was pixel-identical to preview.py under OpenCV 5.1, caption
  included; the JPEG bytes are navette-vision's encoder's (see navette-vision DIFFERENCES.md).
