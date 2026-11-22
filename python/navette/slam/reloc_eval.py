"""Offline relocalisation test on recorded runs (docs/SLAM.md, version 2): every spin submap of a run plays a 360
deg look and is relocalised (navette.slam.reloc.relocalise) in the map of the rest of the run (submaps and
keyframe images more than --gap s away in time); truth = the spin anchor's odometry pose (the map is built from
odometry poses too). Negative case: the same with everything within --neg m of the truth removed (any
acceptance is a false relocalisation). Each run's map is also saved and loaded back (navette.slam.mapstore).

    uv run --project NAVETTE --extra reachy-poussah python -m navette.slam.reloc_eval
        --vocab NAVETTE/robots/places/orb_vocab_k1000.npz --maps OUT_DIR RUN_DIR=SEQUENCE.npz ...

SEQUENCE.npz: navette.slam.extract of RUN_DIR. Runs are private (CLAUDE.md): OUT_DIR outside the repository.
"""
import argparse
import csv
import math
import os
import time

import numpy as np

from navette.slam import mapstore
from navette.slam.data import Sequence
from navette.slam.frontend import SlamFrontEnd
from navette.slam.metrics import wrap
from navette.slam.places import FloorCamera, PlaceDB, PlaceParams, Vocabulary, orb_features
from navette.slam.reloc import map_layers, relocalise

DB_MOVE_M, DB_TURN_DEG = 0.3, 15.0  # keyframe images: as --record keyframes, a little denser


def frame_paths(run_dir, seq):
    """Image of each sequence frame: frames.csv arrival times matched to the sequence's capture times, nearest
    after removing their median offset (the camera latency)."""
    rows = [(int(r["idx"]), float(r["t"])) for r in csv.DictReader(open(os.path.join(run_dir, "frames.csv")))]
    ft = np.array([t for _, t in rows])

    def nearest(t):
        j = np.clip(np.searchsorted(ft, t), 1, len(ft) - 1)
        return np.where(np.abs(ft[j - 1] - t) < np.abs(ft[j] - t), j - 1, j)

    off = np.median(ft[nearest(seq.t)] - seq.t)
    return [os.path.join(run_dir, "frames", f"{rows[k][0]:06d}.jpg") for k in nearest(seq.t + off)]


def gray(path):
    import cv2

    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def evaluate(run_dir, seq, vocab, pp, gap_s, neg_m, n_views, maps_dir=None, log=print, camera=None):
    """Counts {pos, pos_ok, pos_wrong, neg, neg_false}, errors [(m, deg)] and timings of one run."""
    paths = frame_paths(run_dir, seq)
    fe = SlamFrontEnd(loops=False)
    for i in range(len(seq)):
        fe.add(seq.t[i], seq.odom[i], seq.scan(i), seq.cam_h[i], seq.cam_heading[i], bool(seq.glance[i]))
    fe.finish()
    subs = [s for s in fe.submaps if s.points is not None]
    anc = {s.index: np.asarray(s.anchor_odom, float) for s in subs}
    db, db_frames, last = PlaceDB(vocab), [], None
    for i in range(len(seq)):
        if seq.glance[i]:
            continue
        x, y, th = seq.odom[i]
        cam = th + seq.cam_heading[i]
        if last is None or math.hypot(x - last[0], y - last[1]) >= DB_MOVE_M or \
                abs(math.degrees(wrap(cam - last[2]))) >= DB_TURN_DEG:
            db.add((x, y, cam), *orb_features(gray(paths[i])))
            db_frames.append(i)
            last = (x, y, cam)
    name = os.path.basename(os.path.normpath(run_dir))
    if maps_dir:
        path = os.path.join(maps_dir, name + ".npz")
        mapstore.save(path, mapstore.from_frontend(fe, db, {"run": name}))
        m = mapstore.load(path, vocab)
        assert len(m.submaps) == len(subs) and len(m.places) == len(db)
    log(f"{name}: {len(seq)} frames, {len(db)} keyframe images, {sum(s.kind == 'spin' for s in subs)} spins")
    dbt = np.array([seq.t[i] for i in db_frames])
    dbxy = np.array([seq.odom[i][:2] for i in db_frames]).reshape(-1, 2)
    out = {"pos": 0, "pos_ok": 0, "pos_wrong": 0, "neg": 0, "neg_false": 0}
    errs, times = [], []
    for q in [s for s in subs if s.kind == "spin"]:
        truth = anc[q.index]
        lo, hi = seq.t[q.first], seq.t[q.last]
        fr = np.arange(q.first, q.last + 1)
        order = np.argsort(np.unwrap([seq.odom[i][2] + seq.cam_heading[i] for i in fr]))
        a0 = seq.odom[q.first][2]
        views = [(*orb_features(gray(paths[i])), wrap(seq.odom[i][2] + seq.cam_heading[i] - a0))
                 for i in fr[order[np.linspace(0, len(order) - 1, n_views).astype(int)]]]
        for case in ("pos", "neg"):
            mask = (dbt < lo - gap_s) | (dbt > hi + gap_s)
            refs = [s for s in subs if s.index != q.index and (seq.t[s.first] > hi + gap_s or seq.t[s.last] < lo - gap_s)]
            if case == "neg":
                mask &= np.hypot(dbxy[:, 0] - truth[0], dbxy[:, 1] - truth[1]) > neg_m
                refs = [s for s in refs if math.hypot(*(anc[s.index][:2] - truth[:2])) > neg_m]
            if mask.sum() < 5 or not refs:
                continue
            pts, obs = map_layers(refs, [anc[s.index] for s in refs])
            t0 = time.perf_counter()
            r = relocalise(db, views, pts, obs, q.points, pp, mask=mask, camera=camera)
            times.append(time.perf_counter() - t0)
            out[case] += 1
            pl = r.places
            head = f"  spin {q.index:3d} {case}: votes {pl.votes}/{n_views}, cluster {pl.cluster} vs {pl.second}: "
            if not r.accepted:
                log(head + f"not relocalised ({r.reason})")
                continue
            e = (math.hypot(r.pose[0] - truth[0], r.pose[1] - truth[1]), abs(math.degrees(wrap(r.pose[2] - truth[2]))))
            if case == "neg":
                out["neg_false"] += 1
                log(head + f"FALSE relocalisation, {e[0]:.2f} m {e[1]:.0f} deg from the truth")
                continue
            ok = e[0] <= 1.0 and e[1] <= pp.cluster_deg
            out["pos_ok" if ok else "pos_wrong"] += 1
            errs.append(e)
            log(head + f"error {e[0]:.2f} m {e[1]:.1f} deg ({r.source}; {r.reason})")
    return out, errs, times


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m navette.slam.reloc_eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--maps", help="folder for each run's map file (save / load round trip)")
    ap.add_argument("--views", type=int, default=12, help="views per look")
    ap.add_argument("--min-votes", type=int, default=PlaceParams.min_votes)
    ap.add_argument("--gap", type=float, default=20.0, help="s: map parts this close in time to the look are left out")
    ap.add_argument("--neg", type=float, default=1.5, help="m: radius removed for the negative case")
    ap.add_argument("--calib", help="camera calibration (robots/calib/calib.json): votes use the floor relative pose")
    ap.add_argument("runs", nargs="+", help="RUN_DIR=SEQUENCE.npz")
    a = ap.parse_args(argv)
    if a.maps:
        os.makedirs(a.maps, exist_ok=True)
    vocab, pp = Vocabulary.load(a.vocab), PlaceParams(min_votes=a.min_votes)
    tot, errs, times = {}, [], []
    for pair in a.runs:
        run_dir, npz = pair.split("=", 1)
        o, e, t = evaluate(run_dir, Sequence.load(npz), vocab, pp, a.gap, a.neg, a.views, a.maps,
                           camera=FloorCamera.from_calib(a.calib) if a.calib else None)
        tot = {k: tot.get(k, 0) + v for k, v in o.items()}
        errs += e
        times += t
    print(f"\nlooks in the map: {tot.get('pos', 0)}, relocalised right {tot.get('pos_ok', 0)}, wrong "
          f"{tot.get('pos_wrong', 0)}; looks not in the map: {tot.get('neg', 0)}, false {tot.get('neg_false', 0)}")
    if errs:
        e = np.array(errs)
        print(f"error median {np.median(e[:, 0]):.2f} m {np.median(e[:, 1]):.1f} deg, max {e[:, 0].max():.2f} m "
              f"{e[:, 1].max():.1f} deg; {np.median(times):.2f} s per relocalisation (this machine)")


if __name__ == "__main__":
    main()
