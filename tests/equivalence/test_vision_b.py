"""navette-vision's multi-view geometry ports (fundamental, homography, essential, kmeans) side by side with cv2
(OpenCV 5.1, the reference), on SYNTHETIC data only: random 3D points seen by two cameras, a plane for the
homographies, random bit descriptors for k-means.

The Rust side is the hidden module navette._core._vision_b. Each test prints what it measured (run with -s); the
bounds are the measured sizes recorded in crates/navette-vision/DIFFERENCES.md ("Geometry (vision-b)"), with a
little room. Exact where the port is exact.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from navette._core import _vision_b as vb  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "legacy"))
from reference import REFERENCE  # noqa: E402

F_PX = 500.0  # the synthetic focal length, pixels


def rot(rng, deg):
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    a = np.radians(deg)
    k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def two_views(rng, n, outliers, noise_px, planar=False):
    """n correspondences (normalised coordinates) of a random scene (or a floor plane), a fraction of outliers."""
    if planar:
        x = np.c_[rng.uniform(-2, 2, n), np.full(n, 1.0), rng.uniform(2, 6, n)]
    else:
        x = np.c_[rng.uniform(-2, 2, n), rng.uniform(-1.5, 1.5, n), rng.uniform(3, 8, n)]
    r = rot(rng, rng.uniform(2, 15))
    t = rng.normal(size=3) * 0.3
    x2 = x @ r.T + t
    n1 = x[:, :2] / x[:, 2:] + rng.normal(size=(n, 2)) * noise_px / F_PX
    n2 = x2[:, :2] / x2[:, 2:] + rng.normal(size=(n, 2)) * noise_px / F_PX
    k = int(outliers * n)
    idx = rng.choice(n, k, replace=False)
    n2[idx] = rng.uniform(-0.6, 0.6, (k, 2))
    return n1, n2, r


def report(name, **kv):
    print(f"\n{name}: " + ", ".join(f"{k} {v}" for k, v in kv.items()))


# --- findFundamentalMat(FM_RANSAC, 2, 0.99): places.py verify uses the inlier count


def test_fundamental_ransac():
    cases, same_mask, same_count, none_mismatch, rel = 300, 0, 0, 0, 0.0
    lmeds_diff = 0
    for s in range(cases):
        rng = np.random.default_rng(s)
        n = int(rng.integers(5, 200))
        n1, n2, _ = two_views(rng, n, rng.uniform(0, 0.5), 0.7)
        a = np.float32(n1 * F_PX + 320)
        b = np.float32(n2 * F_PX + 240)
        f, m = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 2.0, 0.99)
        r = vb.find_fundamental_ransac(a, b, 2.0, 0.99)
        if f is None or r is None:
            none_mismatch += (f is None) != (r is None)
            same_mask += (f is None) == (r is None)
            same_count += (f is None) == (r is None)
            continue
        f = f[:3]
        eq = bool(np.array_equal(m.ravel(), r[1]))
        same_mask += eq
        same_count += int(m.sum()) == int(r[1].sum())
        if not eq:
            lmeds_diff += 8 <= n < 15
        else:
            rel = max(rel, float(np.abs(f - r[0]).max() / np.abs(f).max()))
    report("F", masks=f"{same_mask}/{cases}", counts=f"{same_count}/{cases}", none_mismatch=none_mismatch,
           max_rel_diff_same_mask=f"{rel:.3g}", mask_diffs_in_lmeds_range=lmeds_diff)
    assert none_mismatch == 0
    assert same_count == cases
    assert same_mask + lmeds_diff == cases  # every mask difference is LMeDS (8 to 14 points)
    assert lmeds_diff <= 10
    assert rel < 1e-10


# --- findHomography(RANSAC, thr): places.py floor_relpose, georeloc.py homography_share


def test_homography_ransac():
    cases, same_mask, none_mismatch, dmax = 300, 0, 0, 0.0
    for s in range(cases):
        rng = np.random.default_rng(1000 + s)
        n = int(rng.integers(4, 200))
        n1, n2, _ = two_views(rng, n, rng.uniform(0, 0.5), 0.7, planar=True)
        thr = 2.0 / F_PX
        h, m = cv2.findHomography(n1, n2, cv2.RANSAC, thr)
        r = vb.find_homography_ransac(n1, n2, thr)
        if h is None or r is None:
            none_mismatch += (h is None) != (r is None)
            same_mask += (h is None) == (r is None)
            continue
        same_mask += bool(np.array_equal(m.ravel(), r[1]))
        dmax = max(dmax, float(np.abs(h - r[0]).max()))
    report("H", masks=f"{same_mask}/{cases}", none_mismatch=none_mismatch, max_abs_diff=f"{dmax:.3g}")
    assert none_mismatch == 0
    assert same_mask == cases
    assert dmax < 2e-6


# --- decomposeHomographyMat(H, K): the solutions in OpenCV's order


def test_decompose_homography():
    cases, count_mismatch, order, dmax_eye, dmax_k = 300, 0, 0, 0.0, 0.0
    for s in range(cases):
        rng = np.random.default_rng(2000 + s)
        r = rot(rng, rng.uniform(1, 30))
        t = rng.normal(size=3) * 0.3
        nn = rng.normal(size=3)
        nn /= np.linalg.norm(nn)
        h = (r + np.outer(t, nn) / rng.uniform(0.5, 3)) * rng.uniform(0.5, 2)
        k = np.eye(3) if s % 2 else np.array([[500.0, 0, 320], [0, 510, 240], [0, 0, 1]])
        _, rs, ts, ns = cv2.decomposeHomographyMat(h, k)
        got = vb.decompose_homography(h, k)
        if len(got) != len(rs):
            count_mismatch += 1
            continue
        d = max(max(np.abs(rs[i] - got[i][0]).max(), np.abs(ts[i].ravel() - got[i][1]).max(),
                    np.abs(ns[i].ravel() - got[i][2]).max()) for i in range(len(got)))
        # the order: each Rust solution is nearest to the cv2 solution at the same index
        order += all(np.argmin([np.abs(rs[j] - got[i][0]).max() + np.abs(ns[j].ravel() - got[i][2]).max()
                                for j in range(len(rs))]) == i for i in range(len(got)))
        if s % 2:
            dmax_eye = max(dmax_eye, float(d))
        else:
            dmax_k = max(dmax_k, float(d))
    report("decompose", same_count=f"{cases - count_mismatch}/{cases}", same_order=f"{order}/{cases}",
           max_abs_diff_K_eye=f"{dmax_eye:.3g}", max_abs_diff_K_pixels=f"{dmax_k:.3g}")
    assert count_mismatch == 0
    assert order == cases
    # bit-exact against cv2 5.1 on the reference setup; elsewhere the SVD's last bits move, amplified by a pixel
    # K (measured: K = I 2.2e-16 on the CM4 / 1.4e-13 x86-64; pixel K 1.1e-8 / 1.1e-5)
    assert dmax_eye <= (0.0 if REFERENCE else 1e-12)
    assert dmax_k <= (0.0 if REFERENCE else 1e-4)


def test_decompose_homography_pure_rotation():
    r = rot(np.random.default_rng(5), 10)
    _, rs, ts, ns = cv2.decomposeHomographyMat(r, np.eye(3))
    got = vb.decompose_homography(r, np.eye(3))
    assert len(got) == len(rs)
    for i in range(len(rs)):
        np.testing.assert_allclose(got[i][0], rs[i], atol=1e-12)


# --- findEssentialMat(USAC_FAST) + recoverPose: georeloc.py tilt_deg uses R


def test_essential_usac_and_recover_pose():
    cases, same_mask, same_count, none_mismatch = 300, 0, 0, 0
    e_diffs, r_diffs = [], []
    rp_same = 0
    for s in range(cases):
        rng = np.random.default_rng(4000 + s)
        n = int(rng.integers(5, 200))
        n1, n2, _ = two_views(rng, n, rng.uniform(0, 0.5), 0.7)
        thr = 2.0 / F_PX
        e, m = cv2.findEssentialMat(n1, n2, np.eye(3), cv2.USAC_FAST, 0.999, thr)
        r = vb.find_essential_usac(n1, n2, 0.999, thr)
        if e is None or r is None or e.shape != (3, 3):
            none_mismatch += (e is None or e.shape != (3, 3)) != (r is None)
            continue
        mm = m.ravel()
        same_mask += bool(np.array_equal(mm, r[1]))
        same_count += int(mm.sum()) == int(r[1].sum())
        e_diffs.append(min(np.abs(e - r[0]).max(), np.abs(e + r[0]).max()))
        _, rc, _, _ = cv2.recoverPose(e, n1, n2, np.eye(3), mask=m.copy())
        rr = vb.recover_pose(r[0], n1, n2, [bool(x) for x in r[1]])
        r_diffs.append(float(np.abs(rc - rr).max()))
        # recoverPose alone, on cv2's own E and mask
        rp_same += bool(np.abs(rc - vb.recover_pose(e, n1, n2, [bool(x) for x in mm])).max() < 1e-12)
    e_diffs, r_diffs = np.array(e_diffs), np.array(r_diffs)
    k = len(e_diffs)
    report("E", masks=f"{same_mask}/{k}", counts=f"{same_count}/{k}", none_mismatch=none_mismatch,
           E_within_1e_12=f"{(e_diffs < 1e-12).sum()}/{k}", E_within_1e_6=f"{(e_diffs < 1e-6).sum()}/{k}",
           max_E_diff=f"{e_diffs.max():.3g}", R_within_1e_6=f"{(r_diffs < 1e-6).sum()}/{k}",
           R_within_1e_3=f"{(r_diffs < 1e-3).sum()}/{k}", max_R_diff=f"{r_diffs.max():.3g}",
           recoverPose_on_cv2_E=f"{rp_same}/{k}")
    assert none_mismatch == 0
    assert rp_same == k
    if REFERENCE:
        assert same_mask == k
        assert e_diffs.max() < 1e-12
        assert r_diffs.max() < 1e-12
    else:
        # Linux / cv2 5.0 / x86 OpenCV: recoverPose on cv2's E is exact (above), but USAC's float noise lets
        # another sample or local optimisation win now and then. Measured: same inliers 297/300 on the CM4
        # (293 x86-64), R within 1e-3 in 297/300 (292), worst R 0.015 (0.023): the tilt check's R, to a degree
        assert same_mask >= 0.95 * k
        assert (r_diffs < 1e-3).sum() >= 0.95 * k
        assert r_diffs.max() < 0.05


def test_essential_too_few_points_raises_like_cv2():
    n1 = np.random.default_rng(0).normal(0, 0.3, (4, 2))
    with pytest.raises(cv2.error):
        cv2.findEssentialMat(n1, n1 + 0.01, np.eye(3), cv2.USAC_FAST, 0.999, 0.004)
    with pytest.raises(ValueError):
        vb.find_essential_usac(n1, n1 + 0.01, 0.999, 0.004)


# --- kmeans(KMEANS_PP_CENTERS) after setRNGSeed: the place vocabulary


@pytest.mark.parametrize("seed", range(10))
def test_kmeans_pp(seed):
    rng = np.random.default_rng(3000 + seed)
    d = rng.integers(0, 256, (int(rng.integers(300, 2000)), 32), dtype=np.uint8)
    x = np.unpackbits(d, axis=1).astype(np.float32)
    k = int(rng.integers(5, 60))
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 10, 1e-3)
    _, _, c = cv2.kmeans(x, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    np.testing.assert_array_equal(vb.kmeans_pp(x, k, 10, 1e-3, 2, seed), c)
