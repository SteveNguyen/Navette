"""Viewing rays of the mask pixels from the intrinsics mediad sends with each mask (already in the mask's pixels:
a pixel's centre is at integer (u, v)), Brown-Conrady `k1 k2 p1 p2 k3` as OpenCV calibrates it.

Not navette.rays (cv2.undistortPoints): the duck's wide lens (k1 = -0.37) folds back on itself at ~58 deg off
the axis, inside the picture's corners, and past the fold the inversion converges to a ray pointing somewhere
else entirely. On the duck that put a ray of the top corners onto the floor half a metre away, and every look
then had phantom obstacles all around (microduck's navd, which met this first). Here the radial model is inverted
monotonically and continued straight on past the fold: a pixel there keeps its direction from the centre, at an
angle that keeps growing with its distance from the centre. Those
corner pixels are outside what the calibration describes anyway; what matters is that they look outward and
up (top corners: no floor) or outward and down (a small error at the image's far sides), never folded back.
"""
import numpy as np

ITERATIONS = 5


def _radial(r, k1, k2, k3):
    r2 = r * r
    return r * (1 + r2 * (k1 + r2 * (k2 + r2 * k3)))


def fold_radius(d):
    """Undistorted radius (tan of the angle off the axis) where the radial polynomial stops growing; inf if it
    grows up to 80 deg."""
    k1, k2, _, _, k3 = d
    r = np.arange(1e-3, np.tan(np.radians(80)), 1e-3)
    f = _radial(r, k1, k2, k3)
    back = np.nonzero(np.diff(f) <= 0)[0]
    return float(r[back[0]]) if len(back) else float("inf")


def distort(x, y, d):
    k1, k2, p1, p2, k3 = d
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)


def _invert_radial(x0, y0, k1, k2, k3, rf):
    """Undistorted (x, y) of distorted (x0, y0) under the radial model alone: bisection on the radius up to the
    fold rf, continued linearly past it. Strictly increasing in the distorted radius, so a row's x and a
    column's y keep their order."""
    rd = np.hypot(x0, y0)
    fd = _radial(rf, k1, k2, k3)
    lo, hi = np.zeros_like(rd), np.full_like(rd, rf)
    for _ in range(60):
        mid = (lo + hi) / 2
        below = _radial(mid, k1, k2, k3) < rd
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    ru = np.where(rd <= fd, (lo + hi) / 2, rf * rd / fd)
    scale = np.where(rd > 0, ru / np.maximum(rd, 1e-300), 1.0)
    return x0 * scale, y0 * scale


def mask_rays(intrinsics, w, h, dv=0.0):
    """(h*w, 3) rays (z = 1), row-major, through each pixel's centre moved down by dv pixels.

    The radial model is inverted exactly (bisection, monotonic, continued past the fold); the tangential
    terms (p1, p2: ~1e-3 on the duck, a tenth of a pixel) by fixed-point corrections on top, as OpenCV's
    iteration does. Within the fold this is cv2.undistortPoints to 5e-5 (the DVT's intrinsics; tests)."""
    fx, fy, cx, cy = (float(intrinsics[k]) for k in ("fx", "fy", "cx", "cy"))
    d = (list(intrinsics.get("distortion") or []) + [0.0] * 5)[:5]
    k1, k2, p1, p2, k3 = d
    fold = fold_radius(d)
    rf = fold if np.isfinite(fold) else np.tan(np.radians(80))
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float) + dv)
    x0, y0 = (u - cx) / fx, (v - cy) / fy
    x, y = _invert_radial(x0, y0, k1, k2, k3, rf)
    for _ in range(ITERATIONS):
        r2 = x * x + y * y
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = _invert_radial(x0 - dx, y0 - dy, k1, k2, k3, rf)
    return np.stack([x.ravel(), y.ravel(), np.ones(h * w)], axis=1)
