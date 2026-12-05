"""The SLAM shadow (the old python/navette/runtime/slam_shadow.py, kept as the reference in
tests/equivalence/legacy/navette_legacy with the old navette.slam it uses) against its Rust port (navette-runtime
slam::shadow, bound hidden as navette._core._slam_shadow), side by side on synthetic data only: the sim_slam
scenario, two runs on one home (the map made, relocalised in, merged), a handling, a failed look retried while
driving, the floor-scan refinement, live corrections, the saved files.

Compared: statuses and log lines after every call (time-dependent numbers -- durations -- masked), the looks'
results, the chunks' placements (T, confirmed, refinement, fixes) and keyframe frames, the published loop
corrections, and every array of every .npz written (bit-equal), the map's meta. The image voting is replaced by
its result on both sides (a monkeypatch of the legacy places.relocalise_views; the Rust shadow's hook), as
in tests/test_slam_shadow.py. Known differences: crates/navette-runtime/DIFFERENCES.md, "SLAM shadow".
"""
import json
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # sim2d, sim_slam, test_runtime_loop
sys.path.insert(0, str(Path(__file__).resolve().parent / "legacy"))  # navette_legacy

pytest.importorskip("cv2")

from sim_slam import scenario  # noqa: E402
from test_runtime_loop import ROBOT_TOML  # noqa: E402

import navette_legacy.config as lconfig  # noqa: E402
from navette import config  # noqa: E402
from navette._core import _slam_shadow  # noqa: E402
from navette_legacy.runtime import slam_shadow  # noqa: E402
from navette_legacy.slam import places  # noqa: E402
from navette_legacy.slam.metrics import compose, inverse  # noqa: E402
from reference import POSE_TOL, same  # noqa: E402

_TIME = re.compile(r"\b\d+(\.\d+)? (s|ms)\b")


def norm(msg, root):
    """A log line without what may differ between two runs of the same code: durations and the run's directory."""
    return _TIME.sub("<t>", msg.replace(str(root), "<dir>"))


class Pair:
    """A Python (legacy, with the legacy config) and a Rust SlamShadow (with navette.config) on the same home, each
    in its own directory (py/, rs/)."""

    def __init__(self, tmp, run, votes=None, out=False, **kw):
        self.tmp, self.logs = tmp, {"py": [], "rs": []}
        self.sh = {}
        for side, cls, cf in (("py", slam_shadow.SlamShadow, lconfig), ("rs", _slam_shadow.SlamShadow, config)):
            cfg = cf.load(ROBOT_TOML).replace("slam", enabled=True, maps_dir=str(tmp / side / "maps"))
            out_dir = str(tmp / side / run) if out else None
            self.sh[side] = cls(cfg, "flat", run, log=self.logs[side].append, out_dir=out_dir, **kw)
        self.n_seen = 0

    def call(self, name, *a, **k):
        """The same call on both; returns both results."""
        return {side: getattr(sh, name)(*a, **k) for side, sh in self.sh.items()}

    def check(self, where=""):
        """Statuses and the new log lines equal."""
        py, rs = self.sh["py"], self.sh["rs"]
        assert py.status == rs.status, where
        lp = [norm(m, self.tmp / "py") for m in self.logs["py"]]
        lr = [norm(m, self.tmp / "rs") for m in self.logs["rs"]]
        assert lp == lr, (where, lp[self.n_seen:], lr[self.n_seen:])
        self.n_seen = len(lp)
        assert py.needs_reloc() == rs.needs_reloc(), where
        assert py.looks == rs.looks, where

    def chunks(self):
        """Each chunk's placement, refinement, fixes, loops and keyframe frames: equal on both sides."""
        out = []
        for c in self.sh["py"].chunks:
            out.append({"T": None if c.T is None else tuple(float(x) for x in c.T), "frames": c.frames,
                        "confirmed": c.confirmed, "refine": c.refine is not None,
                        "fixes": [tuple(float(x) for x in f) for f in c.fixes], "kf_frames": list(c.kf_frames),
                        "n_images": len(c.db)})
        rs = [{k: v for k, v in d.items() if k != "loops"} for d in self.sh["rs"].chunks()]
        for d in rs:
            d["kf_frames"] = list(d["kf_frames"])
        assert same(out, rs)
        return out

    def correction(self):
        c = self.sh["py"].correction
        r = self.sh["rs"].correction
        if c is None:
            assert r is None
            return None
        assert (c.chunk, c.version) == (r[0], r[1])
        assert np.array_equal(np.asarray(c.t, float), np.asarray(r[2], float))
        assert same(np.asarray(c.T, float).reshape(-1, 3), np.asarray(r[3], float).reshape(-1, 3))
        return c

    def set_votes(self, f, monkeypatch):
        """places.relocalise_views replaced on both sides by f(n_views) -> PlaceResult."""
        monkeypatch.setattr(places, "relocalise_views", lambda ref, views, *a, **k: f(len(views)))
        self.sh["rs"].set_votes(f)


def same_npz(a, b):
    """Every array of two .npz files equal (dtype, shape, bytes), the meta as JSON equal."""
    za, zb = zipfile.ZipFile(a), zipfile.ZipFile(b)
    assert sorted(za.namelist()) == sorted(zb.namelist()), (a, b)
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        for k in x.files:
            u, v = x[k], y[k]
            assert u.dtype == v.dtype and u.shape == v.shape, (a, k, u.dtype, v.dtype, u.shape, v.shape)
            if k == "meta" or u.dtype.kind == "U":
                if k == "meta":
                    assert json.loads(str(u)) == json.loads(str(v)), (a, k)
                else:
                    assert (u == v).all(), (a, k)
            elif u.dtype.kind == "f" and POSE_TOL:  # poses after loop closures: see reference.POSE_TOL
                assert same(u, v), (a, k, float(np.abs(u - v).max()))
            else:
                assert u.tobytes() == v.tobytes(), (a, k)


def same_files(tmp, names):
    """The files written on both sides (paths relative to py/ and rs/) and their contents."""
    py = sorted(str(Path(p).relative_to(tmp / "py")) for p in names["py"])
    rs = sorted(str(Path(p).relative_to(tmp / "rs")) for p in names["rs"])
    assert py == rs
    for rel in py:
        if rel.endswith(".npz"):
            same_npz(tmp / "py" / rel, tmp / "rs" / rel)
    return py


def feed(pair, seq, lo, hi, offset=(0.0, 0.0, 0.0), driving=True, gray=None, every=25):
    off = np.asarray(offset, float)
    for i in range(lo, hi):
        odom = tuple(compose(off[None], np.asarray(seq.odom[i], float)[None])[0])
        pair.call("step", seq.t[i], odom, seq.scan(i), seq.cam_h[i], 0.0, gray, driving)
        if (i - lo) % every == 0:
            pair.check(f"frame {i}")
    pair.check(f"frames {lo}..{hi}")


def lift_samples(t0, dur=4.0, g=9.742, hz=100.0):
    return [(float(t), (0.0, 0.0, 0.0), (0.0, 0.0, g + 2.0 * math.sin(2 * math.pi * (t - t0) / dur * 2)))
            for t in np.arange(t0, t0 + dur, 1 / hz)]


def rest(t0, t1):
    return [(float(t), (0.0, 0.0, 0.0), (0.0, 0.0, 9.742)) for t in np.arange(t0, t1, 0.01)]


@pytest.fixture(scope="module")
def seq():
    return scenario(seed=0, loops=1)   # drifting odometry: the front end closes loops (corrections)


def test_two_runs_on_one_home(tmp_path, seq, monkeypatch):
    # --- run 1: a new home; the chunk is the map. A stop's checkpoint, loop corrections, the save.
    a = Pair(tmp_path, "run1", out=True)
    a.check("new")
    feed(a, seq, 0, 150)
    a.call("request_checkpoint")
    a.check("checkpoint")
    a.call("request_checkpoint")              # nothing new: not written again
    a.check("checkpoint again")
    feed(a, seq, 150, len(seq))
    a.chunks()
    assert a.correction() is not None          # loops closed
    files = same_files(tmp_path, a.call("save"))
    a.check("saved")
    assert "maps/flat.npz" in files
    for rel in ("run1/slam/matches.csv",):
        assert (tmp_path / "py" / rel).read_bytes() == (tmp_path / "rs" / rel).read_bytes()

    # --- run 2: another odometry frame (started elsewhere): relocalised by a look, refined by the floor scan
    T = np.array([1.5, -0.4, math.radians(30)])
    odom2 = tuple(inverse(T))
    b = Pair(tmp_path, "run2", out=True)
    b.check("loaded")
    spins = seq.meta["spins"][0]
    s0, s1 = spins[0], spins[1]
    anchor = tuple(compose(np.asarray(odom2)[None], np.asarray(seq.odom[s0], float)[None])[0])
    truth = compose(T[None], np.asarray(anchor)[None])[0]
    vote = (float(truth[0] + 0.3), float(truth[1] - 0.18), float(truth[2] + math.radians(12)))
    b.set_votes(lambda n: places.PlaceResult(True, "ok", vote, votes=6, cluster=6, entries=[], all_votes=[]),
                monkeypatch)
    b.call("begin_look", anchor)
    feed(b, seq, s0, s1, offset=odom2)
    r = b.call("end_look")
    rp, rr = r["py"], r["rs"]
    assert (rp.accepted, rp.reason, rp.pose, rp.votes, rp.cluster) == (
        rr["accepted"], rr["reason"], rr["pose"], rr["votes"], rr["cluster"])
    b.check("look")
    b.chunks()
    feed(b, seq, s1, min(s1 + 200, len(seq)), offset=odom2)   # the refinement after a metre
    ch = b.chunks()
    assert ch[0]["confirmed"] and not ch[0]["refine"]
    b.call("request_checkpoint")                # merged
    b.check("merged")
    files = same_files(tmp_path, {s: [tmp_path / s / "maps" / "flat.npz"] for s in ("py", "rs")})
    for rel in ("run2/slam/look_1/votes.json", "run2/slam/look_1/refine.json"):
        assert json.loads((tmp_path / "py" / rel).read_text()) == json.loads((tmp_path / "rs" / rel).read_text())

    # --- a handling: a new chunk to relocalise; its look fails, a retry while driving (with images) succeeds
    b.call("add_imu", rest(1000.0, 1010.0))
    b.call("add_imu", lift_samples(1010.0))
    b.call("add_imu", rest(1014.0, 1020.0))
    b.check("handling")
    n = {"py": 0, "rs": 0}

    def votes_for(side):
        def f(n_views):
            n[side] += 1
            if n[side] < 3:
                return places.PlaceResult(False, "1 agreeing views < 4", None, votes=6, cluster=1)
            return places.PlaceResult(True, "ok", (1.0, 2.0, 0.5), votes=6, cluster=6, entries=[], all_votes=[])
        return f

    monkeypatch.setattr(places, "relocalise_views", lambda ref, views, *a, **k: votes_for("py")(len(views)))
    b.sh["rs"].set_votes(votes_for("rs"))
    lo = min(s1 + 200, len(seq) - 300)
    b.call("begin_look", tuple(seq.odom[lo]))
    feed(b, seq, lo, lo + 20, offset=odom2)
    b.call("end_look")
    b.check("failed look")
    gray = np.full((36, 64), 128, np.uint8)
    feed(b, seq, lo + 20, len(seq), offset=odom2, gray=gray)
    assert n["py"] == n["rs"] >= 2
    b.chunks()
    b.correction()
    files = same_files(tmp_path, b.call("save"))
    b.check("saved")
    assert files


def test_a_misplaced_and_an_unplaced_run(tmp_path, seq, monkeypatch):
    """A run placed off (confirmed all the same): its disagreeing submaps held out, nothing trimmed; a run never
    relocalised: saved apart."""
    a = Pair(tmp_path, "run1")
    feed(a, seq, 0, len(seq))
    same_files(tmp_path, a.call("save"))
    b = Pair(tmp_path, "run2")
    b.sh["py"].chunk.T, b.sh["py"].chunk.confirmed = (1.0, 0.0, math.radians(20)), True
    b.sh["rs"].set_chunk((1.0, 0.0, math.radians(20)), True)
    feed(b, seq, 0, len(seq))
    b.call("request_checkpoint")
    b.check("checkpoint")
    same_files(tmp_path, {s: [tmp_path / s / "maps" / "flat.npz"] for s in ("py", "rs")})
    c = Pair(tmp_path, "run3")
    c.set_votes(lambda n: places.PlaceResult(False, "1 agreeing views < 4", None, votes=1, cluster=1), monkeypatch)
    c.call("begin_look", (0.0, 0.0, 0.0))
    c.call("end_look")
    c.check("not relocalised")
    feed(c, seq, 0, 200)
    files = same_files(tmp_path, c.call("save"))
    assert any(".unmerged-" in f for f in files)
    c.check("saved apart")


def test_threaded_shadows_agree_at_rest(tmp_path, seq):
    """threaded=True: the worker's results, once it is idle (save waits for its queue), are the same."""
    import time

    a = Pair(tmp_path, "run1", threaded=True)
    for i in range(len(seq)):
        a.call("step", seq.t[i], tuple(seq.odom[i]), seq.scan(i), seq.cam_h[i], 0.0, None, True)
        if i % 100 == 99:  # the queues drained: no frame dropped on either side (a backlog is timing, not code)
            t_end = time.monotonic() + 60
            while a.sh["py"]._q.qsize() or a.sh["rs"].pending:
                assert time.monotonic() < t_end
                time.sleep(0.005)
    assert a.sh["py"].dropped == a.sh["rs"].dropped == 0
    files = same_files(tmp_path, a.call("save"))
    assert files
    a.check("saved")
    a.correction()
