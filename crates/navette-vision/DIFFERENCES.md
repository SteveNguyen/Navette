# navette-vision: where the ports differ from OpenCV

One line per difference: what, why, measured size. The measurements are on synthetic data only; the comparison
tests print them (`uv run pytest -s tests/equivalence/test_vision_b.py`). Reference: opencv-python 5.1.0 on
macOS arm64.

## Geometry (vision-b)

How the ports get bit-exact: the macOS arm64 wheel is built with clang's default `-ffp-contract=on`, so every
`a * b + c` inside one C++ expression is a fused multiply-add. The ports write those as `mul_add`, expression by
expression and in clang's order. Explicit NEON kernels are reproduced lane by lane: simdDotProduct,
NormL2_SIMD, MulTransposedR, addWeighted, the Jacobi Givens rotation and k-means' normL2Sqr.
The LAPACK HAL (Accelerate) does not run at these sizes: LU needs 100 or more rows, SVD 25 or more, gemm needs
large operands. OpenCV's own Jacobi SVD, Jacobi eigen and LU therefore run, and they are ported. Eigen is off in
the wheel. Mat products (`gemm`, 3 x 3 fast path) and Matx products sum in different orders; each port uses the
one OpenCV's code uses.

These results depend on that build. A build with FMA contraction off, x86 SSE lanes, or Eigen on would differ
at rounding level, and the rounding is chaotic where noted below.

- **decomposeHomographyMat**: bit-exact. 300/300 cases have 0 difference (K = I and pixel K) and the same
  solution order.
- **kmeans (KMEANS_PP_CENTERS after setRNGSeed)**: bit-exact. 10/10 identical centres. This assumes NEON
  `normL2Sqr` (4 x 4 FMA accumulators, pairwise reduce).
- **findFundamentalMat(FM_RANSAC, 2, 0.99), 15 or more points (RANSAC)**:
  - Masks identical 300/300.
  - F within 9.5e-12 relative.
  - The 7-point solver (Jacobi SVD with its RNG-completed null space, then solveCubic) still differs by
    rounding somewhere not found. That does not affect any inlier decision.
- **findFundamentalMat, 8 to 14 points (LMeDS)**:
  - In about 7 of the 8 such cases per 300 the mask and F differ: F up to 4 % relative, the inlier count the same.
  - Why: every 7-point sample fits its 7 points exactly, so the median error is a rounding-level number, and the
    1e-12 rounding difference above decides which sample "wins".
  - Inlier counts are identical 300/300 overall, and places.py `verify` uses only the count.
- **findFundamentalMat, exactly 7 points**: OpenCV returns all 1 to 3 solutions stacked (9 x 3). The port
  returns the first one.
- **findHomography(RANSAC)**:
  - Masks identical 300/300.
  - The DLT is bit-exact: 200/200 for 4-point inputs.
  - After the LevMarq refinement (10 iterations, geodesic), H differs by up to 3.4e-7 absolute (typically 1e-8)
    on inputs with 5 or more inliers.
  - The LevMarq kernels listed above are ported, but a small difference remains. Neither LM's energy is
    systematically lower. Not found.
- **findEssentialMat(USAC_FAST) + recoverPose**, all 300/300:
  - Masks identical.
  - E within 2.1e-14 of cv2's (up to sign).
  - R within 4e-15.
  - recoverPose on cv2's own E and mask gives a bit-identical R.
  - The remaining 1e-14 is the Larsson refinement's last bits. Its 5 x 5 LU and float Sampson costs decide LM
    acceptance on float-noise-level cost changes, so any rounding difference stays at that level.
  - Fewer than 5 points: OpenCV raises (sampler assert); the port returns `Err`.
  - The inner + iterative local optimisation is left out, because for an essential matrix it is a no-op in
    OpenCV 5.1: LarssonOptimizer without a model returns 0 solutions.
