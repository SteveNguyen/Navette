"""Where the equivalence tests can ask for bit-exactness.

The ports reproduce numpy and OpenCV as built on the reference setup they were measured on: macOS arm64
(numpy on Accelerate, clang's FMA contraction) with opencv-python 5.1. Linux numpy (OpenBLAS, GCC; x86-64 and
the robots' aarch64 alike) and other OpenCV versions round some operations differently, so elsewhere the tests
compare within the tolerances below instead: same decisions and counts, values within a few ulps or the stated
bound. The Rust result itself does not depend on the platform; only the Python reference does.
"""
import math
import platform
import sys

import pytest

try:
    import cv2

    _CV2 = cv2.__version__
except ImportError:  # the tests that need cv2 skip themselves
    _CV2 = ""

REFERENCE = sys.platform == "darwin" and platform.machine() == "arm64" and _CV2.startswith("5.1")

WHY = ("bit-exact only against numpy / OpenCV as built on the reference setup (macOS arm64, opencv-python 5.1); "
       f"here: {sys.platform} {platform.machine()}, cv2 {_CV2 or 'none'}")

reference_only = pytest.mark.skipif(not REFERENCE, reason=WHY)

# poses, corrections and scores after loop closures, off the reference setup: Linux numpy's BLAS order moved them
# by up to 4.8e-5 in these tests (crates/navette-runtime/DIFFERENCES.md, "Platform"), decisions unchanged
POSE_TOL = 0.0 if REFERENCE else 1e-4


def same(a, b, tol=POSE_TOL):
    """a == b for nested tuples / lists / dicts of numbers, strings and arrays, floats within tol (exact when tol
    is 0). Integers, booleans, strings, None, keys and lengths must be equal."""
    import numpy as np

    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and \
            all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        x, y = np.asarray(a), np.asarray(b)
        if x.shape != y.shape:
            return False
        if x.dtype.kind in "fc" or y.dtype.kind in "fc":
            return bool(np.array_equal(x, y, equal_nan=True) or
                        (tol > 0 and np.allclose(x, y, rtol=0, atol=tol, equal_nan=True)))
        return bool(np.array_equal(x, y))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(u, v, tol) for u, v in zip(a, b))
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
            return a == b
        return a == b or (math.isnan(a) and math.isnan(b)) or (tol > 0 and abs(a - b) <= tol)
    return a == b
