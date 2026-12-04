"""The image relocalisation's Rust port (navette-runtime slam::places, xfeat, georeloc; numpy's PCG64 in
numpy.rs) side by side with the Python (the old navette.slam.places, xfeat, georeloc, kept unchanged as the
reference in tests/equivalence/legacy/navette_legacy), on SYNTHETIC data only: random descriptors and keypoints,
projected synthetic rooms (tests/test_slam_georeloc.py's generators, loaded on the legacy classes), rendered
textures, a tiny synthetic ONNX model with XFeat's input / output names and shapes.

The Rust side is the hidden module navette._core._slam_image. The tolerances below are the measured sizes
recorded in crates/navette-runtime/DIFFERENCES.md ("Image relocalisation"); exact where the port is exact.
"""
import glob
import math
import os
import platform
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from navette._core import _slam_image as R  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "legacy"))  # navette_legacy, as_legacy
import as_legacy  # noqa: E402
from navette_legacy.slam import georeloc, places, xfeat  # noqa: E402
from reference import REFERENCE  # noqa: E402

# x86-64 numpy sorts with x86-simd-sort (ties in another order than the port's scalar introsort) and OpenCV
# resizes with its x86 SIMD code (+-1 grey level): there, rankings are compared by their values.
X86 = platform.machine().lower() in ("x86_64", "amd64")

# the georeloc tests' synthetic room, camera and map generators, built on the legacy classes (FloorCamera, PlaceDB)
G = as_legacy.legacy_module(os.path.join(os.path.dirname(HERE), "test_slam_georeloc.py"), "_legacy_test_slam_georeloc")

PanicException = BaseException  # a Rust panic (an unported OpenCV call) surfaces as pyo3's PanicException


def essential_ported():
    """navette-vision's findEssentialMat / recoverPose (tilt_deg) are ported (re-vision-b)."""
    try:
        n = np.random.default_rng(0).normal(0, 0.3, (30, 2))
        R.planar_pose(n, n + 0.01, 0.005, {"h_max": 2.0})
        return True
    except PanicException as e:  # noqa: B036
        if "not yet implemented" in str(e) or "todo" in str(e).lower():
            return False
        raise


ESSENTIAL = essential_ported()
needs_essential = pytest.mark.skipif(not ESSENTIAL, reason="navette-vision essential matrix not ported yet")
NO_TILT = {} if ESSENTIAL else {"tilt_max": 0.0}


# --- numpy's generator and sorts: bit for bit


@pytest.mark.parametrize("seed", [0, 3, 10, 2**40 + 3])
def test_uniform_and_normal_streams(seed):
    """uniform, standard_normal (the ziggurat, its tail included: ~0.1 % of 400k draws) and integers in turn."""
    rng = np.random.default_rng(seed)
    n = 400_000
    want = rng.uniform(-0.3, 0.3, n), rng.standard_normal(n), rng.integers(0, 20, n)
    got = R.rng_mixed(seed, n, -0.3, 0.3, 20)
    np.testing.assert_array_equal(np.array(got[2]), want[2])  # integers: the same draws everywhere
    for g, w in zip(got[:2], want[:2]):
        if REFERENCE:
            np.testing.assert_array_equal(np.array(g), w)
        else:  # uniform's low + (high - low) * u: fused as the reference numpy build fuses it, not as Linux's
            np.testing.assert_allclose(np.array(g), w, rtol=1e-15, atol=1e-16)
    assert (np.abs(want[1]) > 3.6541528853610088).sum() > 50  # the tail was drawn


@pytest.mark.parametrize("seed", [0, 1, 7, 12345, 2**40 + 3])
def test_pcg64_streams(seed):
    assert R.rng_raw(seed, 50) == np.random.default_rng(seed).bit_generator.random_raw(50).tolist()
    for lo, hi, n in [(0, 10, 100), (0, 7, 33), (0, 300, 600), (5, 2**33, 20), (0, 2**32, 10), (0, 1, 3)]:
        assert R.rng_integers(seed, lo, hi, n) == np.random.default_rng(seed).integers(lo, hi, n).tolist()


@pytest.mark.parametrize("n,k", [(10, 10), (100, 80), (5000, 80), (20000, 1000), (20000, 100), (70000, 60000),
                                 (12000, 300), (1, 1), (0, 0)])
def test_choice_without_replacement(n, k):
    for seed in (0, 3):
        want = np.random.default_rng(seed).choice(n, k, replace=False).tolist()
        assert R.rng_choice(seed, n, k) == want


def test_argsort_quicksort_ties_as_numpy():
    """Exact tie order: numpy's scalar introsort (arm64). x86-64 numpy sorts with x86-simd-sort, whose ties
    come out in another order: there, the same sorted values only."""
    rng = np.random.default_rng(0)
    for n in [0, 1, 2, 5, 16, 17, 18, 40, 100, 1000, 5000]:
        for dt in (np.float32, np.float64):
            for v in (rng.integers(0, 4, n).astype(dt), rng.random(n).astype(dt), np.zeros(n, dt),
                      np.r_[rng.integers(0, 3, n // 2), np.full(n - n // 2, np.inf)].astype(dt)):
                v = -v
                got, want = R.argsort(v), np.argsort(v)
                if X86:
                    assert sorted(got) == list(range(n)) and np.array_equal(v[got], v[want]), (n, dt)
                else:
                    assert got == want.tolist(), (n, dt)


# --- places: TF-IDF retrieval, verify, votes, the map arrays


def place_data(seed=0, n_entries=40, k=64, n_desc=200):
    """A vocabulary of k random words, n_entries entries whose descriptors are words with a few flipped bits
    (each entry drawing on its own subset of words: distinct but overlapping places), and queries made of one
    entry's descriptors flipped again."""
    rng = np.random.default_rng(seed)
    words = rng.integers(0, 256, (k, 32), dtype=np.uint8)

    def noisy(d, bits):
        d = d.copy()
        for _ in range(bits):  # one random bit flipped per descriptor, bits times
            b = rng.integers(0, 256, len(d))
            d[np.arange(len(d)), b // 8] ^= (1 << (b % 8)).astype(np.uint8)
        return d

    entries = []
    for e in range(n_entries):
        sub = rng.choice(k, 12, replace=False)
        d = noisy(words[sub[rng.integers(0, len(sub), n_desc)]], 3)
        kp = rng.uniform(0, 640, (n_desc, 2)).astype(np.float32)
        entries.append(((float(e % 7), float(e // 7), 0.3 * e), kp, d))
    return words, entries, noisy


def both_dbs(words, entries):
    py = places.PlaceDB(places.Vocabulary(words))
    rs = R.PlaceDB(words)
    for pose, kp, d in entries:
        py.add(pose, kp, d)
        rs.add(pose, kp, d)
    return py, rs


def ulps32(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ia, ib = a.view(np.int32).astype(np.int64), b.view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, -(ia & 0x7FFFFFFF), ia)
    ib = np.where(ib < 0, -(ib & 0x7FFFFFFF), ib)
    return int(np.max(np.abs(ia - ib))) if len(a) else 0


def test_tfidf_retrieval_matches():
    words, entries, noisy = place_data()
    py, rs = both_dbs(words, entries)
    for i in range(len(entries)):
        np.testing.assert_array_equal(rs.histogram(i), py.hists[i])  # BFMatcher's nearest words: exact
    m, idf = py._tfidf()
    worst, rank_diff = 0, 0
    rng = np.random.default_rng(1)
    for q in range(60):
        e = q % len(entries)
        d = noisy(entries[e][2][rng.choice(len(entries[e][2]), 120, replace=False)], 2)
        v = py.vocab.histogram(d) * idf
        v /= max(float(np.linalg.norm(v)), 1e-9)
        sim = m @ v
        worst = max(worst, ulps32(rs.similarities(d), sim))
        for top in (5, 10, 40):
            mask = None if q % 3 else rng.random(len(entries)) > 0.3
            want = py.retrieve(d, top, mask)
            got = rs.retrieve(d, top, mask)
            if X86:  # equal similarities may come out in another order: the same ranked values
                rank_diff += len(got) != len(want) or not np.array_equal(sim[list(got)], sim[list(want)])
            else:
                rank_diff += got != want
    assert worst <= 4, f"similarities {worst} float32 ulps from numpy's"
    assert rank_diff == 0


def scene_pair(seed, n=400, outliers=150, motion=(0.15, 0.02, 0.05)):
    """Keypoints and descriptors of two views of random 3D points (a small motion), with flipped bits and
    unmatched outliers: what verify's matcher and fundamental matrix see."""
    rng = np.random.default_rng(seed)
    X = np.c_[rng.uniform(-2, 2, n), rng.uniform(-1, 1, n), rng.uniform(2, 6, n)]
    K = np.array([[400.0, 0, 320], [0, 400, 180], [0, 0, 1]])
    a = math.radians(5)
    Rm = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])

    def proj(P):
        p = (K @ (P / P[:, 2:]).T).T[:, :2]
        return (p + rng.normal(0, 0.4, p.shape)).astype(np.float32)

    k1, k2 = proj(X), proj((X - motion) @ Rm.T)
    d1 = rng.integers(0, 256, (n, 32), dtype=np.uint8)
    d2 = d1.copy()
    flips = rng.integers(0, 256, (n, 6))
    for j in range(6):
        d2[np.arange(n), flips[:, j] // 8] ^= (1 << (flips[:, j] % 8)).astype(np.uint8)
    o1 = rng.integers(0, 256, (outliers, 32), dtype=np.uint8)
    o2 = rng.integers(0, 256, (outliers, 32), dtype=np.uint8)
    ko = rng.uniform(0, 640, (outliers, 2)).astype(np.float32)
    return (np.r_[k1, ko], np.r_[d1, o1]), (np.r_[k2, ko[::-1]], np.r_[d2, o2])


@pytest.mark.parametrize("seed", range(8))
def test_verify_counts(seed):
    (k1, d1), (k2, d2) = scene_pair(seed)
    assert R.verify(k1, d1, k2, d2) == places.verify(k1, d1, k2, d2)
    (k3, d3), _ = scene_pair(seed + 100)
    assert R.verify(k1, d1, k3, d3) == places.verify(k1, d1, k3, d3)


def test_query_and_relocalise_views_match():
    """A database of synthetic image pairs' first views; looks made of their second views."""
    words = np.random.default_rng(5).integers(0, 256, (64, 32), dtype=np.uint8)
    pairs = [scene_pair(s, motion=(0.1 * (s % 3), 0.0, 0.05)) for s in range(12)]
    entries = [((float(s % 4) * 0.4, float(s // 4) * 0.3, 0.1 * s), *pairs[s][0]) for s in range(12)]
    py, rs = both_dbs(words, entries)
    for s in range(12):
        k, d = pairs[s][1]
        got, want = rs.query(k, d), py.query(k, d)
        if X86:  # entries with equal votes may come out in another order: the same votes, the same entries
            assert [v for _, v in got] == [v for _, v in want] and sorted(got) == sorted(want)
        else:
            assert got == want
    views = [(*pairs[s][1], 0.2 * s) for s in range(12)]
    for p in ({}, {"cluster_m": 5.0, "cluster_deg": 180.0}, {"min_votes": 2, "cluster_m": 0.5}):
        want = places.relocalise_views(py, views, places.PlaceParams(**p))
        got = rs.relocalise_views(views, p)
        assert (got["accepted"], got["reason"], got["votes"], got["cluster"], got["second"], got["entries"]) == \
               (want.accepted, want.reason, want.votes, want.cluster, want.second, want.entries)
        assert got["all_votes"] == [tuple(v) for v in want.all_votes]
        assert got["pose"] == want.pose


def test_cluster_votes_match():
    rng = np.random.default_rng(2)
    for _ in range(50):
        n = int(rng.integers(0, 15))
        votes = [(float(x), float(y), float(t), 50.0, i) for i, (x, y, t) in
                 enumerate(np.c_[rng.normal(0, 1, (n, 2)), rng.uniform(-3, 3, n)])]
        best, second = places.cluster_votes(votes)
        got = R.cluster_votes(votes)
        assert got == (best, second)


def test_floor_relpose_matches():
    rng = np.random.default_rng(3)
    K = np.array([[400.0, 0, 320], [0, 400.0, 180], [0, 0, 1]])
    cam = places.FloorCamera(K, np.zeros(5), 640, pitch_deg=15.0, height_m=0.27, min_inliers=30)
    for motion in [(0.22, 0.08, 9.0), (0.1, -0.05, -4.0), (0.3, 0.0, 15.0)]:
        pts = np.column_stack([rng.uniform(0.4, 2.5, 300), rng.uniform(-1.0, 1.0, 300), np.zeros(300)])
        from test_slam_places import project
        a, za = project(pts, (0.0, 0.0, 0.0), 0.27, math.radians(15), K)
        b, zb = project(pts, (motion[0], motion[1], math.radians(motion[2])), 0.27, math.radians(15), K)
        ok = (za > 0) & (zb > 0) & np.all((a > 0) & (a < [640, 360]), 1) & np.all((b > 0) & (b < [640, 360]), 1)
        a = (a + rng.normal(0, 0.3, a.shape)).astype(np.float32)
        desc = rng.integers(0, 256, (len(pts), 32), dtype=np.uint8)
        want = places.floor_relpose(a[ok], desc[ok], b[ok].astype(np.float32), desc[ok], cam)
        got = R.floor_relpose(a[ok], desc[ok], b[ok].astype(np.float32), desc[ok], cam)
        assert got[3] == want[3]
        np.testing.assert_allclose(got[:3], want[:3], rtol=0, atol=1e-7)  # navette-vision's homography


def test_place_arrays_match_both_ways():
    words, entries, _ = place_data(n_entries=6)
    py, rs = both_dbs(words, entries)
    rng = np.random.default_rng(4)
    for k in (0, 2, 3):  # XFeat features on some, attitudes / landmarks on fewer
        xf = (rng.uniform(0, 300, (5 + k, 2)).astype(np.float32), rng.integers(-127, 128, (5 + k, 64)).astype(np.int8))
        att = G.ATT if k != 3 else None
        lm = rng.normal(0, 2, (5 + k, 3)).astype(np.float32) if k == 0 else None
        if lm is not None:
            lm[1] = np.nan
        for db in (py, rs):
            db.add((1.0, 2.0, 0.5), entries[k][1], entries[k][2], tag=10.0 + k, xf=xf, att=att, lm=lm)
    a, b = py.arrays(), rs.arrays()
    assert list(a) == list(b)  # the same order: the map file (np.savez of them) is the same bytes
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, name
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    back = R.PlaceDB.from_arrays(words, a).arrays()
    for name in a:
        np.testing.assert_array_equal(back[name], a[name], err_msg=name)
    moved_py = places.PlaceDB(py.vocab)
    moved_py.extend(py, (1.0, 2.0, 0.7))
    moved_rs = R.PlaceDB(words)
    moved_rs.extend(rs, (1.0, 2.0, 0.7))
    a, b = moved_py.arrays(), moved_rs.arrays()
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)


# --- xfeat: the keypoints from the network's outputs, the matching, the network


def random_outputs(seed, h=20, w=40):
    rng = np.random.default_rng(seed)
    kp = rng.normal(0, 3, (65, h, w)).astype(np.float32)
    kp[64] += 2.0
    feats = rng.standard_normal((64, h, w)).astype(np.float32)
    rel = rng.uniform(0, 1, (h, w)).astype(np.float32)
    return feats, kp, rel


@pytest.mark.parametrize("seed", range(5))
def test_xfeat_keypoints_exact(seed):
    feats, kp, rel = random_outputs(seed)
    for top_k, thr in [(500, 0.05), (50, 0.05), (2000, 0.01)]:
        k1, d1 = xfeat.keypoints(feats, kp, rel, top_k, thr)
        k2, d2 = R.xfeat_keypoints(feats, kp, rel, top_k, thr)
        np.testing.assert_array_equal(k2, k1)
        np.testing.assert_array_equal(d2, d1)
        np.testing.assert_array_equal(R.quantise(d1), xfeat.quantise(d1))


def test_xfeat_sample_exact():
    rng = np.random.default_rng(0)
    m = rng.standard_normal((5, 20, 40)).astype(np.float32)
    xs, ys = rng.integers(0, 320, 200), rng.integers(0, 160, 200)
    np.testing.assert_array_equal(R.xfeat_sample(m, xs.tolist(), ys.tolist(), 160, 320),
                                  xfeat.sample(m, xs, ys, 160, 320))


def test_mutual_matches_exact():
    rng = np.random.default_rng(1)
    for n1, n2, cos in [(300, 280, 0.82), (50, 500, 0.5), (1, 1, 0.0), (0, 10, 0.8)]:
        d = rng.standard_normal((max(n1, n2) + 50, 64)).astype(np.float32)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        q = xfeat.quantise(d)
        a = q[:n1]
        b = np.r_[q[30:30 + n2 // 2], xfeat.quantise(rng.standard_normal((n2 - n2 // 2, 64)).astype(np.float32) / 8)]
        i1, i2 = xfeat.mutual_matches(a, b, cos)
        g1, g2 = R.mutual_matches(a, b, cos)
        assert g1 == i1.tolist() and g2 == i2.tolist()


def tiny_xfeat_onnx(path, seed=0):
    """An ONNX model with XFeat's names and shapes: 8x8 stride-8 convolutions of the image (feats: 64 channels,
    keypoints: 65, heatmap: 1 then a sigmoid). Random weights; the image width / height free (multiples of 32)."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    w_f = rng.normal(0, 0.3, (64, 1, 8, 8)).astype(np.float32)
    w_k = rng.normal(0, 0.5, (65, 1, 8, 8)).astype(np.float32)
    b_k = np.zeros(65, np.float32)
    b_k[64] = 3.0
    w_h = rng.normal(0, 0.2, (1, 1, 8, 8)).astype(np.float32)
    inits = [numpy_helper.from_array(w_f, "wf"), numpy_helper.from_array(w_k, "wk"),
             numpy_helper.from_array(b_k, "bk"), numpy_helper.from_array(w_h, "wh")]
    conv = dict(kernel_shape=[8, 8], strides=[8, 8])
    nodes = [helper.make_node("Conv", ["image", "wf"], ["feats"], **conv),
             helper.make_node("Conv", ["image", "wk", "bk"], ["keypoints"], **conv),
             helper.make_node("Conv", ["image", "wh"], ["hpre"], **conv),
             helper.make_node("Sigmoid", ["hpre"], ["heatmap"])]
    g = helper.make_graph(nodes, "xfeat_synthetic",
                          [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 160, 320])],
                          [helper.make_tensor_value_info(n, TensorProto.FLOAT, None)
                           for n in ("feats", "keypoints", "heatmap")], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(path))
    return str(path)


def ort_dylib():
    # found, not imported: importing the package loads its own copy of the library next to ort's (objc warnings)
    import importlib.util

    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("onnxruntime is not installed")
    # "libonnxruntime.": not libonnxruntime_providers_shared.so, which Linux wheels ship beside it
    libs = sorted(glob.glob(os.path.join(spec.submodule_search_locations[0], "capi", "libonnxruntime.*")))
    if not libs:
        pytest.skip("no libonnxruntime in the onnxruntime package")
    return libs[0]


def texture(seed, w=640, h=360):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), 2.0)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def test_xfeat_network_onnxruntime_vs_opencv_dnn(tmp_path):
    model = tiny_xfeat_onnx(tmp_path / "xfeat.onnx")
    py = xfeat.XFeat(model)
    rs = R.XFeat(model, dylib=ort_dylib())
    for seed in range(3):
        gray = texture(seed)
        # the preprocessing (navette-vision's resizes): exact against OpenCV's aarch64 resize; x86 OpenCV's
        # SIMD resize rounds some pixels one grey level apart
        x_py = cv2.resize(cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA), (320, 160),
                          interpolation=cv2.INTER_LINEAR).astype(np.float32)[None, None] / 255.0
        x_rs, W, H = R.xfeat_preprocess(gray, 320)
        assert (W, H) == (320, 160)
        if X86:
            np.testing.assert_allclose(x_rs, x_py, rtol=0, atol=1.01 / 255)
        else:
            np.testing.assert_array_equal(x_rs, x_py)
        # the network: onnxruntime vs OpenCV's dnn (float32 convolutions, other summation orders)
        py.net.setInput(x_py)
        o_py = py.net.forward(["feats", "keypoints", "heatmap"])
        o_rs = rs.run(x_py)
        for a, b in zip(o_rs, o_py):
            assert a.shape == b.shape
            np.testing.assert_allclose(a, b, rtol=0, atol=2e-5 * max(1.0, float(np.abs(b).max())))
        # the features end to end: the same keypoints but where two scores tie to the float32 noise
        k_py, d_py = py.features(gray)
        k_rs, d_rs = rs.features(gray)
        same = {tuple(p) for p in k_py.tolist()} & {tuple(p) for p in k_rs.tolist()}
        assert len(same) >= 0.98 * max(len(k_py), len(k_rs))
        # the same outputs through the numpy / Rust post-processing: exact
        k1, d1 = xfeat.keypoints(o_rs[0][0], o_rs[1][0], o_rs[2][0, 0], 500)
        k2, d2 = R.xfeat_keypoints(o_rs[0][0], o_rs[1][0], o_rs[2][0, 0], 500)
        np.testing.assert_array_equal(k1, k2)
        np.testing.assert_array_equal(d1, d2)
        assert len(d_rs) == len(k_rs) and len(d_py) == len(k_py)


# --- georeloc


def test_level_points_match():
    rng = np.random.default_rng(0)
    px = rng.uniform(0, 640, (300, 2)).astype(np.float32)
    cam = places.FloorCamera(G.CAM.K, np.array([0.1, -0.05, 0.001, -0.002, 0.01]), 1280, pitch_deg=12.0)
    # BLAS's (n, 3) @ (3, 3) and undistortPoints' FMAs: a few ulps
    np.testing.assert_allclose(R.level_points(px, cam, 640), georeloc.level_points(px, cam, 640), rtol=1e-14,
                               atol=1e-15)
    att = np.array([0.05, -0.97, -0.24, 0.3, 0.06, 0.01])  # a camera rolled and pitched
    np.testing.assert_allclose(R.level_points_att(px, cam, 640, att), georeloc.level_points_att(px, cam, 640, att),
                               rtol=1e-14, atol=1e-15)


def matched_pair(seed, a=(4.0, 3.0, 0.3), b=(4.8, 3.5, 0.6), tilt=0.0):
    rng = np.random.default_rng(seed)
    pts, desc = G.room()
    ka, da = G.features_at(pts, desc, a, rng)
    kb, db_ = G.features_at(pts, desc, b, rng, tilt_deg=tilt)
    i1, i2 = xfeat.mutual_matches(da, db_, 0.82)
    return georeloc.level_points(ka[i1], G.CAM, 640), georeloc.level_points(kb[i2], G.CAM, 640)


@pytest.mark.parametrize("seed", range(4))
def test_planar_ransac_fit_refine_match(seed):
    n1, n2 = matched_pair(seed, b=(4.0 + 0.3 * seed, 3.5, 0.6 - 0.2 * seed))
    x1, x2 = np.c_[n1, np.ones(len(n1))], np.c_[n2, np.ones(len(n2))]
    thr = 2.0 / 400
    want = georeloc.planar_ransac(x1, x2, thr, 200)
    got = R.planar_ransac(x1, x2, thr, 200)
    # the SVD null vector's sign is free: phi may come back pi apart (the same E up to sign)
    assert abs(got[0] - want[0]) < 1e-9
    assert abs(georeloc.wrap(got[1] - want[1])) < 1e-9 or abs(abs(georeloc.wrap(got[1] - want[1])) - math.pi) < 1e-9
    inl = georeloc.sampson(x1, x2, georeloc.planar_e(*want)) < thr ** 2
    fa, ft = georeloc.planar_fit(x1[inl], x2[inl])
    ga, gt = R.planar_fit(x1[inl], x2[inl])
    assert abs(fa - ga) < 1e-12 and (np.allclose(ft, gt, atol=1e-12) or np.allclose(ft, -np.array(gt), atol=1e-12))
    phi = math.atan2(ft[0], ft[2])
    # Gauss-Newton with a numeric Jacobian (steps of 1e-6): ulp differences of the residuals grow to ~1e-11
    np.testing.assert_allclose(R.refine_planar(x1[inl], x2[inl], fa, phi),
                               georeloc.refine_planar(x1[inl], x2[inl], fa, phi), rtol=0, atol=1e-9)


@pytest.mark.parametrize("seed,tilt", [(0, 0.0), (1, 0.0), (2, 0.0), (3, 12.0)])
def test_planar_pose_match(seed, tilt):
    if tilt and not ESSENTIAL:
        pytest.skip("navette-vision essential matrix not ported yet")
    n1, n2 = matched_pair(seed, tilt=tilt)
    p = georeloc.GeoParams(**NO_TILT)
    want = georeloc.planar_pose(n1, n2, 2.0 / 400, p)
    got = R.planar_pose(n1, n2, 2.0 / 400, NO_TILT)
    assert (want is None) == (got is None)
    if want is not None:
        assert got[2] == want[2]
        np.testing.assert_allclose(got[:2], want[:2], rtol=0, atol=1e-10)


def lm_maps(seed=10):
    """The georeloc tests' landmark map (Python LmRef) and the same map images in Rust (GeoRef), both built."""
    pts, desc = G.room()
    ref = G.lm_map(pts, desc, np.random.default_rng(seed))
    rs = R.GeoRef(ref.poses, ref.xfs, ref.atts)
    rs.build_landmarks(G.CAM, {"lm_max_b": 2.2})
    return pts, desc, ref, rs


@pytest.fixture(scope="module")
def maps():
    # the legacy build_landmarks undistorts each image's points, some of which have none: cv2 5.0's
    # undistortPoints returns None on 0 points (5.1: an empty array) and the legacy code then fails
    if tuple(int(x) for x in cv2.__version__.split(".")[:2]) < (5, 1):
        pytest.skip(f"legacy georeloc needs cv2 >= 5.1 (undistortPoints of 0 points), here {cv2.__version__}")
    return lm_maps()


def test_landmarks_match(maps):
    _, _, ref, rs = maps
    worst, n = 0.0, 0
    for i, lm in enumerate(ref.lms):
        got = rs.lm(i)
        np.testing.assert_array_equal(np.isfinite(got[:, 0]), np.isfinite(lm[:, 0]))
        ok = np.isfinite(lm[:, 0])
        n += ok.sum()
        if ok.any():
            worst = max(worst, float(np.abs(got[ok] - lm[ok]).max()))
    assert n > 1000 and worst <= 1e-6, worst  # float32 landmarks: within an ulp or two of a few metres


@pytest.mark.parametrize("coarse,dtype", [(0.0, np.float64), (4.0, np.float64), (4.0, np.float32)])
def test_planar_pnp_match(coarse, dtype):
    rng = np.random.default_rng(11)
    pts, _ = G.room()
    truth = (4.3, 3.1, 0.7)
    px, ok = G.project(pts, truth)
    i = rng.choice(np.flatnonzero(ok), 200, replace=False)
    n = georeloc.level_points_att(px[i], G.CAM, 640, G.ATT)
    n[100:] += rng.uniform(-0.3, 0.3, (100, 2))
    X = pts[i].astype(dtype)
    p = georeloc.GeoParams(pnp_coarse_deg=coarse)
    want = georeloc.planar_pnp(n, X, G.CAM_H, p, 400.0)
    got = R.planar_pnp(n, X, G.CAM_H, 400.0, {"pnp_coarse_deg": coarse})
    np.testing.assert_array_equal(got[1], want[1])
    np.testing.assert_allclose(got[0], want[0], rtol=0, atol=1e-9)


def same_result(got, want, atol):
    assert (got["accepted"], got["votes"], got["cluster"], got["second"], got["entries"]) == \
           (want.accepted, want.votes, want.cluster, want.second, want.entries), (got, want)
    assert got["reason"] == want.reason
    assert [v[4:] for v in got["all_votes"]] == [tuple(v[4:]) for v in want.all_votes]
    np.testing.assert_allclose([v[:4] for v in got["all_votes"]], [v[:4] for v in want.all_votes] or
                               np.zeros((0, 4)), rtol=0, atol=atol)
    if want.pose is not None:
        np.testing.assert_allclose(got["pose"], want.pose, rtol=0, atol=atol)


@pytest.mark.parametrize("anchor,seed", [((3.7, 3.6, 0.4), 12), ((6.1, 2.2, -1.2), 13), ((2.0, 5.5, 2.5), 14)])
def test_relocalise_pnp_match(maps, anchor, seed):
    pts, desc, ref, rs = maps
    rng = np.random.default_rng(seed)
    views = [(*v, G.ATT) for v in G.look(pts, desc, anchor, rng)]
    for p in ({}, {"pnp_stop_views": 0}, {"view_kp": 200}):
        same_result(rs.relocalise_geo(views, G.CAM, p), georeloc.relocalise_geo(ref, views, G.CAM,
                                                                                georeloc.GeoParams(**p)), 1e-9)
    for v in views[:4]:
        want = georeloc.view_pnp(ref, v, G.CAM, georeloc.GeoParams())
        got = rs.view_pnp(v, G.CAM)
        assert (want is None) == (got is None)
        if want:
            assert got[1:] == want[1:]
            np.testing.assert_allclose(got[0], want[0], rtol=0, atol=1e-9)


def test_relocalise_pnp_while_driving_match(maps):
    pts, desc, ref, rs = maps
    views = [(*v, G.ATT) for v in G.drive_views(pts, desc, np.array([5.2, 4.1, 2.0]), np.random.default_rng(6))]
    same_result(rs.relocalise_geo(views, G.CAM), georeloc.relocalise_geo(ref, views, G.CAM), 1e-9)


@pytest.mark.parametrize("anchor,seed", [((4.6, 3.1, 0.4), 5), ((5.0, 4.0, 0.0), 7)])
def test_relocalise_snap_match(anchor, seed):
    rng = np.random.default_rng(seed)
    pts, desc = G.room()
    ref = G.map_ref(pts, desc, rng, spots=[(4.5, 3.0), (1.5, 1.5), (7.5, 6.0)])
    rs = R.GeoRef(ref.poses, ref.xfs)
    views = G.look(pts, desc, anchor, rng)
    p = dict(NO_TILT)
    want = georeloc.relocalise_geo(ref, views, G.CAM, georeloc.GeoParams(**p))
    same_result(rs.relocalise_geo(views, G.CAM, p), want, 1e-9)
    for vi, v in enumerate(views[:4]):
        w = georeloc.view_rays(ref, v, vi, G.CAM, georeloc.GeoParams(**p))
        g = rs.view_rays(v, vi, G.CAM, p)
        assert [r[5:] for r in g] == [r[5:] for r in w]
        np.testing.assert_allclose([r[:5] for r in g], [r[:5] for r in w] or np.zeros((0, 5)), rtol=0, atol=1e-9)


def test_solve_snap_match():
    rng = np.random.default_rng(3)
    p = georeloc.GeoParams()
    for _ in range(40):
        n = int(rng.integers(0, 14))
        rays = [(float(h), float(x), float(y), 1.0, 0.0, int(v), int(v), 50) for h, x, y, v in
                zip(rng.uniform(-0.4, 0.4, n), rng.normal(1, 0.8, n), rng.normal(1, 0.8, n), rng.integers(0, 6, n))]
        pose, sup, second = georeloc.solve_snap(rays, p)
        g = R.solve_snap(rays)
        assert g[1] == sup and g[2] == second
        assert (g[0] is None) == (pose is None)
        if pose is not None:
            np.testing.assert_allclose(g[0], pose, rtol=0, atol=1e-15)
