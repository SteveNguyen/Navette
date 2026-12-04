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
