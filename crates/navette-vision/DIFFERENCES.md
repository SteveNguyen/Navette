# navette-vision against OpenCV

Reference: cv2 5.1 (opencv-python 5.1.0.95), aarch64 wheels on macOS (clang, libc++) and Linux (GCC 14, libstdc++), whose HAL chain is KleidiCV 26.09, then carotene, then OpenCV's own code. All measurements use synthetic images (`tests/equivalence/test_vision_a.py`). Anything not listed here is bit-exact on both platforms: resize (area, linear, nearest, linear_exact; 1, 3 and 4 channels), ORB detectAndCompute (keypoints, order, response, angle, octave, size, descriptors), FAST, the ORB blur, BFMatcher match/knnMatch (ties included), dilate 5x5 f32, distanceTransform L2/5, circle, line, polylines (LINE_8 and LINE_AA), putText/getTextSize (ASCII and Latin-1), addWeighted, copyTo with a mask.

The platform-dependent choices are compile-time, following the target the code is built for. `orb::stl::Stl::native()` picks libc++'s or libstdc++'s `nth_element`, which changes which keypoints ORB keeps. FMA contraction in ORB, area resize and carotene's linear resize follows clang on macOS and GCC on Linux. A build for another OS/compiler pair takes the Linux choices.

Other OpenCV versions (measured 2026-12-04 on the Reachy Mini's CM4, whose robot environment has cv2 5.0.0):
linear resize differs by up to 4 grey levels (another HAL chain), putText draws another font (getTextSize
228 vs 210 px on the same string), decomposeHomographyMat moves by up to 1.1e-8 with a pixel K, and
findEssentialMat(USAC_FAST) keeps other inliers in 3 of 300 cases (recoverPose on the same E: exact). The rest
of the list above is the same. x86-64 OpenCV: the vision tests are skipped (another HAL), the geometry
tests compare within bounds (`tests/equivalence/test_vision_b.py`).

One line per behaviour that is not bit-exact, or is exact only under a stated condition:

- **JPEG encode bytes**: `jpeg-encoder` is not libjpeg-turbo, because its Huffman tables, header and DCT rounding differ. Files are 0 to +18% larger (median +1.5%). The decoded error against the source is the same as cv2's: median -0.001 and worst +0.06 mean grey levels. Grey images have identical decoded error.
- **JPEG decode**: `zune-jpeg`'s IDCT and upsampling round differently from libjpeg-turbo's. Every image tested has some pixels off by at most 1 grey level, and never more.
- **resize INTER_LINEAR with `cv2.setNumThreads(1)`**: the KleidiCV adapter then declines single-channel upsizes above 1.4x (except exactly 2x and 4x) and four-channel upsizes above 1.5x. The port assumes OpenCV's default thread count, so in that mode it takes KleidiCV's result while cv2 takes carotene's. Expect differences of up to 1 grey level. This was not measured, because the app resizes with the default thread count.
- **resize INTER_LINEAR, carotene `downsample_bilinear_8uc1`**: not ported. It is reachable only in the single-thread case above (one channel, ratio in (1, 2]). In that case the port falls back to OpenCV's generic bilinear, with an expected difference of up to 1 grey level (not measured).
- **ORB parameters**: only WTA_K = 2, patch size 31, first level 0 and the Harris score are implemented, and they are asserted. Other values panic rather than differ.
- **putText with combining marks** (for example U+0301 after a letter): mark positioning and `ccmp` are not ported. 10 to 90 pixels differ per string. ASCII and Latin-1 are not affected.
- **putText with Hebrew or Arabic**: RTL reordering and Arabic joining are not ported. Hundreds of pixels differ per string, and getTextSize differs for Arabic.
- **putText with scripts other than Latin, Greek and Cyrillic**: the Unicode category table is approximate, so OpenCV's run segmentation may differ. Untested.
- **putText outline arithmetic**: two multiply-adds are fused as clang fuses them. Text is pixel-identical on both macOS and Linux (1,500 random strings each). A non-FMA build (x86-64) may differ by one float ulp at 2 to 4 outline points per size at weight 600, which would change one coverage level now and then.
- **addWeighted on fewer than 16 elements**: OpenCV's scalar tail computes `a*alpha + b*beta + gamma` and the compiler chooses the contraction. The port uses `fma(a, alpha, b*beta) + gamma`, which is identical on both test platforms. Arrays of 16 elements or more use the SIMD kernel's `fma(a, alpha, fma(b, beta, gamma))` everywhere.

## Geometry (vision-b)

One line per difference: what, why, measured size. The measurements are on synthetic data only; the comparison
tests print them (`uv run pytest -s tests/equivalence/test_vision_b.py`). Reference: opencv-python 5.1.0 on
macOS arm64.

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
