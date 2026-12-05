"""Equivalence of the Rust port of the floor-scan SLAM (crates/navette-runtime/src/slam/{metrics, data, npz,
frontend, reloc, mapstore, maptools}.rs) with the Python reference (the old python/navette/slam/{metrics,
data, frontend, reloc, mapstore}.py and the map helpers of runtime/slam_shadow.py, kept as
tests/equivalence/legacy/navette_legacy): both run on the same synthetic inputs (tests/sim_slam.py loops, several
seeds, turned into the legacy Sequence) and are compared. Synthetic data only.

The Rust side is reached through the hidden test bindings `navette._core._slam_scan`. Measured (numpy 2.5 with
Accelerate, macOS arm64, CPython 3.12): everything is bit-exact, poses after loop closures included. The loop
edge's information goes through numpy's BLAS / LAPACK (3x3 products and inverse), whose order of operations the
port reproduces as measured on this platform (crates/navette-runtime/DIFFERENCES.md); with another BLAS the last
bits of those may differ, so the poses and scores are compared to TOL (the difference is printed: run with -s),
everything else (segmentation, points, decisions, reasons, files, cells) exactly.
"""
import io
import json
import math
import os
import sys
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # sim2d, sim_slam
sys.path.insert(0, str(Path(__file__).resolve().parent / "legacy"))  # navette_legacy, as_legacy

from sim_slam import scenario  # noqa: E402

import as_legacy  # noqa: E402
from navette_legacy.runtime import slam_shadow  # noqa: E402
from navette_legacy.slam import mapstore, metrics, reloc  # noqa: E402
from navette_legacy.slam.data import Sequence  # noqa: E402
from navette_legacy.slam.frontend import SlamFrontEnd, SlamParams, Submap  # noqa: E402

R = pytest.importorskip("navette._core")._slam_scan

from reference import REFERENCE  # noqa: E402

# poses / scores after loop closures (see the module docstring); measured values are printed. Linux numpy
# (OpenBLAS; x86-64 and the robots' aarch64 alike) moved them by up to 4.8e-5, with the same decisions.
TOL = 1e-9 if REFERENCE else 1e-4
RUNS = [(0, 1), (6, 1), (2, 2), (5, 2)]  # (seed, loops around the scenario's loop)
ROBOT_TOML = Path(__file__).resolve().parents[2] / "robots" / "reachy_poussah.toml"


@lru_cache(maxsize=None)
def seq_of(seed, loops):
    return as_legacy.sequence(scenario(seed=seed, loops=loops))


def feed(fe, seq):
    for i in range(len(seq)):
        fe.add(seq.t[i], seq.odom[i], seq.scan(i), seq.cam_h[i], seq.cam_heading[i], bool(seq.glance[i]))
    fe.finish()
    return fe


@lru_cache(maxsize=None)
def run_both(seed, loops, params=(), use_loops=True):
    seq = seq_of(seed, loops)
    py = feed(SlamFrontEnd(SlamParams(**dict(params)), loops=use_loops), seq)
    rs = feed(R.FrontEnd(dict(params), use_loops), seq)
    return seq, py, rs


def maxdiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def report(what, d):
    print(f"[scan-slam equivalence] {what}: max |py - rust| = {d:.3g}")


# ---------------------------------------------------------------------------------------------------- front end

@pytest.mark.parametrize("seed, loops", RUNS)
def test_front_end_runs_are_the_same(seed, loops):
    seq, py, rs = run_both(seed, loops)
    # segmentation and submaps: exact
    subs = rs.submaps()
    assert len(subs) == len(py.submaps)
    for a, b in zip(py.submaps, subs):
        assert (a.index, a.kind, a.first, a.last) == (b["index"], b["kind"], b["first"], b["last"])
        assert tuple(a.anchor_odom) == b["anchor_odom"]
        np.testing.assert_array_equal(a.points, b["points"])
        np.testing.assert_array_equal(a.observed, b["observed"])
    assert list(py.frame_submaps()) == rs.frame_submaps()
    assert [(i, j, tuple(z), sx, st) for i, j, z, sx, st in py.odom_edges] == \
        [(i, j, tuple(z), sx, st) for i, j, z, sx, st in rs.odom_edges()]
    # matches: the same attempts, decisions and reasons; numbers to TOL
    ms = rs.matches()
    assert len(ms) == len(py.matches) and any(m.accepted for m in py.matches)
    d = 0.0
    for a, b in zip(py.matches, ms):
        assert (a.query, a.kind, a.ref, a.base, a.accepted, a.reason, a.edge, a.n, a.n_obs, a.n_ref) == \
            (b["query"], b["kind"], b["ref"], b["base"], b["accepted"], b["reason"], b["edge"], b["n"], b["n_obs"],
             b["n_ref"]), (a, b)
        for k in ("guess", "pose", "window", "odom_sigma", "z"):
            va, vb = getattr(a, k), b[k]
            assert (va is None) == (vb is None), k
            if va is not None:
                d = max(d, maxdiff(va, vb))
        for k in ("score", "sigma_xy", "sigma_th", "dcs_scale"):
            va, vb = getattr(a, k), b[k]
            assert math.isnan(va) == math.isnan(vb), k
            if not math.isnan(va):
                d = max(d, abs(va - vb))
    report(f"seed {seed} x{loops} matches (guess, pose, window, z, score, sigmas, DCS)", d)
    assert d < TOL
    # outputs
    dp = max(maxdiff(py.poses(), rs.poses()), maxdiff(py.scan_poses(), rs.scan_poses()),
             maxdiff(py.corrections(), rs.corrections()), maxdiff(py.graph.poses(), rs.graph_poses()),
             maxdiff(py.map_to_odom(), rs.map_to_odom()))
    report(f"seed {seed} x{loops} poses, scan poses, corrections, nodes", dp)
    assert dp < TOL
    assert py.loop_scales() == pytest.approx(rs.loop_scales(), abs=TOL)
    sp, sr = py.stats(), rs.stats()
    assert {k: v for k, v in sp.items() if not k.startswith("correction")} == \
        {k: v for k, v in sr.items() if not k.startswith("correction")}
    assert sp["correction_m"] == pytest.approx(sr["correction_m"], abs=TOL)


def test_plain_score_and_no_loops_are_the_same():
    """frontend options: the plain score (seed 6's partial overlap, rejected on its score) and no loops."""
    seq, py, rs = run_both(6, 1, (("observed_score", False), ("min_score", 0.5)))
    assert [(m.query, m.ref, m.reason) for m in py.matches] == [(m["query"], m["ref"], m["reason"])
                                                                 for m in rs.matches()]
    assert maxdiff(py.poses(), rs.poses()) < TOL
    seq, py, rs = run_both(0, 1, (), False)
    assert not rs.matches() and np.array_equal(py.poses(), rs.poses())


def test_helpers_are_the_same():
    from navette_legacy.slam.frontend import heading_span, odometry_sigmas

    rng = np.random.default_rng(0)
    xy = rng.standard_normal((20000, 2)) * 10.0 ** rng.integers(-300, 300, (20000, 2))
    xy[:5000] = rng.uniform(-3, 3, (5000, 2))
    assert all(math.hypot(x, y) == R.py_hypot(x, y) for x, y in xy)  # CPython's, not libm's hypot
    assert sum(math.hypot(x, y) != np.hypot(x, y) for x, y in xy[:5000]) > 0  # (they differ)
    for _ in range(20):
        h = rng.standard_normal(rng.integers(0, 30))
        assert heading_span(h) == R.heading_span(h)
        dist, turn, dt = rng.uniform(0, 5, 3)
        assert odometry_sigmas(SlamParams(), dist, turn, dt) == R.odometry_sigmas(dist, turn, dt)


# ---------------------------------------------------------------------------------------------------- metrics

@pytest.mark.parametrize("seed, loops", RUNS[:2])
def test_metrics_are_the_same(seed, loops):
    seq, py, rs = run_both(seed, loops)
    rng = np.random.default_rng(seed)
    a, b = rng.standard_normal((50, 3)) * 3, rng.standard_normal((50, 3)) * 3
    assert np.array_equal(metrics.compose(a, b), R.compose(a, b))
    assert np.array_equal(metrics.inverse(a), R.inverse(a))
    assert np.array_equal(metrics.relative(a, b), R.relative(a, b))
    assert np.array_equal(metrics.wrap(a[:, 2] * 10), R.wrap(a[:, 2] * 10))
    for est in (seq.odom, py.poses()):
        assert tuple(metrics.align(est, seq.gt)) == R.align(est, seq.gt)
        assert np.array_equal(metrics.anchor(est, seq.gt), R.anchor(est, seq.gt))
        assert metrics.path_length(est) == R.path_length(est)
        for aligned in (True, False):
            x, y = metrics.ate(est, seq.gt, aligned), R.ate(est, seq.gt, aligned)
            assert {k: x[k] for k in ("rmse", "mean", "max", "rot_rmse")} == \
                {k: y[k] for k in ("rmse", "mean", "max", "rot_rmse")}
            assert tuple(x["T"]) == y["T"] and np.array_equal(x["est_aligned"], y["est_aligned"])
        for delta in (0.25, 1.0, 3.0, 1000.0):
            i, j = metrics.rpe_pairs(seq.gt, delta)
            ri, rj = R.rpe_pairs(seq.gt, delta)
            assert list(i) == ri and list(j) == rj
            x, y = metrics.rpe(est, seq.gt, delta), R.rpe(est, seq.gt, delta)
            assert json.dumps(x) == json.dumps(y)  # NaNs included
            assert json.dumps(metrics.summary(est, seq.gt, delta)) == json.dumps(R.summary(est, seq.gt, delta))
        assert metrics.drift(est, seq.gt) == R.drift(est, seq.gt)
        assert metrics.return_to_start(est) == R.return_to_start(est)
        assert metrics.return_to_start(est, seq.gt) == R.return_to_start(est, seq.gt)


# ---------------------------------------------------------------------------------------------------- files

def npy_members(path):
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist()}


def test_npz_files_cross_load(tmp_path):
    arrays = dict(f8=np.arange(6.0).reshape(2, 3), f4=np.array([[1.5, -2.0]], np.float32),
                  i8=np.array([[3, 4], [5, -6]], np.int64), i1=np.array([-1, 0, 7], np.int8),
                  u1=np.zeros((2, 32), np.uint8) + 200, b=np.array([True, False, True]),
                  s=np.array(["spin", "travel", ""]), s0=np.array([], dtype=str), e=np.zeros((0, 2)),
                  empty_kind=np.array([]), fmt=np.array(1), meta=np.array(json.dumps({"home": "flat", "é": 1.5})),
                  big=np.random.default_rng(0).standard_normal((300, 3)))
    for compressed in (False, True):
        src = str(tmp_path / f"np_{compressed}.npz")
        (np.savez_compressed if compressed else np.savez)(src, **arrays)
        desc = {k: (d, tuple(s)) for k, d, s in R.npz_describe(src)}
        assert desc == {k: (v.dtype.str, v.shape) for k, v in arrays.items()}
        for out_compressed in (False, True):
            dst = str(tmp_path / f"rs_{compressed}_{out_compressed}.npz")
            R.npz_copy(src, dst, out_compressed)
            with np.load(dst, allow_pickle=False) as z:
                assert set(z.files) == set(arrays)
                for k, v in arrays.items():
                    assert z[k].dtype == v.dtype and z[k].shape == v.shape and np.array_equal(z[k], v), k
            if not out_compressed:  # the same .npy bytes as numpy's
                ours, theirs = npy_members(dst), npy_members(str(tmp_path / "np_False.npz"))
                assert ours == theirs


def test_sequence_files_cross_load(tmp_path):
    seq = seq_of(0, 1)
    seq.save(tmp_path / "py.npz")
    assert R.sequence_copy(str(tmp_path / "py.npz"), str(tmp_path / "rs.npz")) == len(seq)
    back = Sequence.load(tmp_path / "rs.npz")
    assert back.meta == seq.meta
    for k in ("t", "odom", "cam_h", "cam_heading", "glance", "bearing_deg", "gt"):
        assert np.array_equal(getattr(back, k), getattr(seq, k)) and getattr(back, k).dtype == getattr(seq, k).dtype
    for k in seq.scans:
        assert np.array_equal(back.scans[k], seq.scans[k]) and back.scans[k].dtype == seq.scans[k].dtype
    with np.load(tmp_path / "py.npz") as a, np.load(tmp_path / "rs.npz") as b:
        assert str(a["meta"]) == str(b["meta"])  # json.dumps' text, byte for byte
    for meta in (seq.meta, {"a": [1, 2.5, None, True, "é\n"], "b": {"x": 1e-7, "y": 1e22, "z": -0.0}}):
        assert R.json_dumps(json.dumps(meta)) == json.dumps(meta)


def as_dicts(subs):
    return [dict(index=s.index, kind=s.kind, first=s.first, last=s.last, anchor_odom=s.anchor_odom,
                 points=s.points, observed=s.observed) for s in subs]


def same_map(a, b_dict):
    """A Python SavedMap and the Rust loader's dict."""
    assert len(a.submaps) == len(b_dict["submaps"])
    for s, t in zip(a.submaps, b_dict["submaps"]):
        assert (s.index, s.kind, s.first, s.last) == (t["index"], t["kind"], t["first"], t["last"])
        assert tuple(s.anchor_odom) == t["anchor_odom"]
        assert np.array_equal(s.points, t["points"]) and np.array_equal(s.observed, t["observed"])
    assert np.array_equal(a.poses, b_dict["poses"]) and a.meta == json.loads(b_dict["meta"])
    assert a.sub_runs == b_dict["sub_runs"]


@pytest.mark.parametrize("seed, loops", RUNS[:2])
def test_map_files_cross_load(tmp_path, seed, loops):
    seq, py, rs = run_both(seed, loops)
    meta = {"home": "flat", "runs": ["r1"], "T": [0.1, -0.2, 0.3]}
    # the same front end's map, saved by each: the same arrays, byte for byte
    pm = mapstore.from_frontend(py, meta=meta)
    mapstore.save(str(tmp_path / "py.npz"), pm)
    rs.save_map(str(tmp_path / "rs.npz"), json.dumps(meta))
    a, b = npy_members(str(tmp_path / "py.npz")), npy_members(str(tmp_path / "rs.npz"))
    assert a.keys() == b.keys()
    # the submaps' poses come out of each front end's loop closures: bit-equal only where the front ends are
    # (the reference setup, see TOL); the rest of the file byte for byte everywhere
    loose = set() if REFERENCE else {"sub_pose.npy"}
    assert all(a[k] == b[k] for k in a if k not in loose), [k for k in a if k not in loose and a[k] != b[k]]
    for k in loose:
        assert maxdiff(np.load(io.BytesIO(a[k])), np.load(io.BytesIO(b[k]))) < TOL, k
    # Python's file in Rust, Rust's in Python
    same_map(mapstore.load(str(tmp_path / "py.npz")), R.map_load(str(tmp_path / "py.npz")))
    back = mapstore.load(str(tmp_path / "rs.npz"))
    assert [s.kind for s in back.submaps] == [s.kind for s in pm.submaps] and back.meta == meta
    # with runs, written by Rust from Python's submaps: the same file
    pm.sub_runs = [f"run{k % 3}" for k in range(len(pm.submaps))]
    mapstore.save(str(tmp_path / "py2.npz"), pm)
    R.map_save(str(tmp_path / "rs2.npz"), as_dicts(pm.submaps), pm.poses, json.dumps(meta), pm.sub_runs)
    assert npy_members(str(tmp_path / "py2.npz")) == npy_members(str(tmp_path / "rs2.npz"))
    same_map(mapstore.load(str(tmp_path / "rs2.npz")), R.map_load(str(tmp_path / "py2.npz")))
    # an empty map
    mapstore.save(str(tmp_path / "e.npz"), mapstore.SavedMap([], np.zeros((0, 3)), None, {}))
    R.map_save(str(tmp_path / "e_rs.npz"), [], np.zeros((0, 3)), "{}", None)
    assert npy_members(str(tmp_path / "e.npz")) == npy_members(str(tmp_path / "e_rs.npz"))
    assert R.map_load(str(tmp_path / "e.npz"))["submaps"] == []


def test_place_arrays_pass_through_and_compressed_maps_load(tmp_path):
    """A map with a place database (the places port's part): Rust loads it raw and saves it back; Python then
    loads the same database. A compressed map (before 2026-11-28) loads the same."""
    from navette_legacy import config
    from navette_legacy.slam import places

    vocab = places.Vocabulary.load(config.load(ROBOT_TOML).slam.vocab)
    rng = np.random.default_rng(1)
    db = places.PlaceDB(vocab)
    for j in range(5):
        n = 10 + j
        db.add((0.1 * j, -0.2, 0.3 * j), rng.random((n, 2)) * 300, rng.integers(0, 256, (n, 32), dtype=np.uint8),
               tag=float(j), xf=(rng.random((n, 2)).astype(np.float32), rng.integers(-128, 128, (n, 64), np.int8)),
               att=rng.standard_normal(6), lm=rng.standard_normal((n, 3)).astype(np.float32))
    subs = [Submap(index=k, kind="spin" if k % 2 else "travel", first=0, last=1, anchor_odom=(0.0, 0.0, 0.0),
                   points=rng.random((20 + k, 2)), observed=rng.random((50 + k, 2))) for k in range(3)]
    m = mapstore.SavedMap(subs, rng.standard_normal((3, 3)), db, {"home": "test"}, ["a", "b", "a"])
    mapstore.save(str(tmp_path / "py.npz"), m)
    info = R.map_load(str(tmp_path / "py.npz"))
    assert info["n_places"] == 5 and info["vocab_k"] == vocab.k and "place_xlms" in info["place_keys"]
    R.map_copy(str(tmp_path / "py.npz"), str(tmp_path / "rs.npz"))
    a, b = npy_members(str(tmp_path / "py.npz")), npy_members(str(tmp_path / "rs.npz"))
    assert a == b  # every array, place ones included, byte for byte
    back = mapstore.load(str(tmp_path / "rs.npz"), vocab)
    assert back.places.poses == db.poses and back.sub_runs == ["a", "b", "a"]
    with np.load(str(tmp_path / "py.npz")) as z:
        np.savez_compressed(str(tmp_path / "old.npz"), **{k: z[k] for k in z.files})
    R.map_copy(str(tmp_path / "old.npz"), str(tmp_path / "old_rs.npz"))
    assert npy_members(str(tmp_path / "old_rs.npz")) == a


# ---------------------------------------------------------------------------------------------------- reloc

@pytest.mark.parametrize("seed, loops", RUNS[:3])
def test_map_layers_and_local_fits_are_the_same(seed, loops):
    seq, py, rs = run_both(seed, loops)
    m = mapstore.from_frontend(py)
    look = next(s for s in reversed(m.submaps) if s.kind == "spin")
    others = [s for s in m.submaps if s is not look]
    poses = [p for s, p in zip(m.submaps, m.poses) if s is not look]
    pts, obs = reloc.map_layers(others, poses)
    rp, ro = R.map_layers(as_dicts(others), np.asarray(poses))
    assert np.array_equal(pts, rp) and np.array_equal(obs, ro)
    truth = m.poses[look.index]
    rng = np.random.default_rng(seed)
    d = 0.0
    for k in range(6):
        guess = tuple(truth + [rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), math.radians(rng.uniform(-15, 15))])
        for floor in (False, True):
            for params, rparams in ((None, None), (reloc.RelocParams(match_sigma=0.05), {"match_sigma": 0.05})):
                a = reloc.local(pts, obs if k % 3 else np.zeros((0, 2)), look.points, guess, params, floor)
                b = R.local(pts, obs if k % 3 else np.zeros((0, 2)), look.points, guess, rparams, floor)
                assert (a.accepted, a.reason, a.n, a.n_obs) == (b["accepted"], b["reason"], b["n"], b["n_obs"])
                d = max(d, maxdiff(a.pose, b["pose"]), abs(a.score - b["score"]), abs(a.sigma_xy - b["sigma_xy"]),
                        abs(a.sigma_th - b["sigma_th"]))
    report(f"seed {seed} x{loops} local fits", d)
    assert d == 0.0  # the same inputs: the same core calls, the same numbers
    few = reloc.local(pts, obs, look.points[:10], tuple(truth))
    assert few.reason == R.local(pts, obs, look.points[:10], tuple(truth))["reason"]


# ---------------------------------------------------------------------------------------------------- map tools

@pytest.mark.parametrize("seed, loops", RUNS[:3])
def test_prior_layers_are_the_same(seed, loops):
    seq, py, rs = run_both(seed, loops)
    m = mapstore.from_frontend(py)
    for res, frac in ((0.05, 0.5), (0.05, 0.2), (0.1, 0.5)):
        w, s = slam_shadow.prior_layers(m.submaps, m.poses, res, frac)
        rw, rsn = R.prior_layers(as_dicts(m.submaps), m.poses, res, frac)
        assert np.array_equal(w, rw) and np.array_equal(s, rsn)
    assert all(len(x) == 0 for x in R.prior_layers([], np.zeros((0, 3))))


def test_landmarks_move_the_same():
    rng = np.random.default_rng(0)
    lm = (rng.standard_normal((40, 3)) * 5).astype(np.float32)
    lm[3] = np.nan
    for T in [(1.3, -0.4, 0.7), (0.0, 0.0, 0.0), (-12.25, 7.5, -3.0)]:
        for back in (False, True):
            a, b = slam_shadow._lm_moved(lm, T, back), R.lm_moved(lm, T, back)
            assert a.dtype == b.dtype == np.float32
            np.testing.assert_array_equal(a, b)
    assert R.lm_moved(None, (0.0, 0.0, 0.0)) is None


needs_dt = pytest.mark.skipif(not R.has_distance_transform(),
                              reason="navette-vision distance_transform_l2_5 not implemented yet (re-vision-a)")


@needs_dt
def test_map_check_and_trim_are_the_same():
    """MapCheck of every submap of one run (and of a copy shifted 0.4 m) against another run's map; trim of the
    first map by the second's submaps."""
    _, p0, _ = run_both(0, 1)
    _, p1, _ = run_both(6, 1)
    saved, new = mapstore.from_frontend(p0), mapstore.from_frontend(p1)
    check, rcheck = slam_shadow.MapCheck(saved), R.MapCheck(as_dicts(saved.submaps), saved.poses)
    assert check.empty == rcheck.empty and tuple(check.lo) == rcheck.lo and tuple(check.n) == rcheck.n
    if REFERENCE:
        np.testing.assert_array_equal(check.dist, rcheck.dist)
    else:  # the submaps' poses (TOL) and x86 OpenCV's distanceTransform: float32 noise
        np.testing.assert_allclose(check.dist, rcheck.dist, rtol=0, atol=1e-4)
    for s, p in zip(new.submaps, new.poses):
        for off in ([0, 0, 0], [0.4, 0, 0], [0, 0, 0.3]):
            q = np.asarray(p) + off
            assert check.free_fraction(s, q) == rcheck.free_fraction(as_dicts([s])[0], q)
    runs = [f"r{k % 2}" for k in range(len(saved.submaps))]
    saved.sub_runs = runs
    for protect in ((), {"r1"}):
        for shift in (0.0, 0.25):
            poses = new.poses + [shift, 0, 0]
            assert slam_shadow.trim(saved, new.submaps, poses, protect) == \
                R.trim(as_dicts(saved.submaps), saved.poses, runs, as_dicts(new.submaps), poses, list(protect))
