"""Offline relocalisation benchmark (docs/SLAM.md): recorded looks relocalised in a saved map with the robot's
method (navette.slam.georeloc.relocalise_geo: PnP, the snap as its fallback), the views made as the robot makes
them (ORB, rel, XFeat at the config's width, the camera attitude from the run's steps.csv).

    uv run --project NAVETTE --extra reachy-poussah python -m navette.slam.reloc_eval ROBOT.toml MAP.npz LOOKS.json
        [--cam-forward 0.057] [--params '{"pnp_top": 5}' ...]

MAP.npz: a saved map with XFeat features, attitudes and landmarks (python -m navette.slam.xfeat --redo
--cam-forward). LOOKS.json: {"looks": [{"truth": [x, y, heading], "views": [{"path": RUN/frames/IDX.jpg,
"rel": [x, y, heading]}, ...]}, ...]}: each look's views (rel: the camera pose in the look anchor's frame) and
the anchor's true pose in the map's frame. Runs and maps are private (CLAUDE.md): keep them outside the repo.

Per look: right (within RIGHT_M and RIGHT_DEG of the truth), wrong, or not placed; then the same look with every
map image within NEG_M of the truth removed: any placement more than RIGHT_M off is a false relocalisation. One
line per --params variant (GeoParams overrides; none: the defaults): counts, median error, median time per look.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import time

import numpy as np

RIGHT_M, RIGHT_DEG, NEG_M = 1.0, 20.0, 1.5

_S = {}  # per worker process: the loaded map, camera, XFeat, looks, variants, attitudes


def _init(toml, map_npz, looks, cam_forward, variants):
    import cv2

    from navette_legacy import config
    from navette_legacy.slam import mapstore
    from navette_legacy.slam.places import FloorCamera, Vocabulary
    from navette_legacy.slam.xfeat import XFeat

    cv2.setNumThreads(1)  # one look per process
    cfg = config.load(toml)
    db = mapstore.load(map_npz, Vocabulary.load(cfg.slam.vocab)).places
    _S.update(db=db, cam=FloorCamera.from_calib(cfg.adapter["calib"]), looks=looks, cam_forward=cam_forward,
              xf=XFeat(cfg.slam.xfeat_model, width=cfg.slam.xfeat_width), variants=variants, atts={},
              xy=np.array(db.poses, float)[:, :2])


def _attitude(path):
    """The view's attitude as PlaceDB.atts: (up (3), camera height, camera forward, left) from its run's steps.csv."""
    from navette_legacy.slam.xfeat import frame_attitudes

    run, name = path.split(f"{os.sep}frames{os.sep}")
    if run not in _S["atts"]:
        _S["atts"][run] = frame_attitudes(run)
    up, h = _S["atts"][run][int(os.path.splitext(name)[0])]
    return np.r_[up, h, _S["cam_forward"], 0.0]


def _look(li):
    """Per variant: [(error (m, deg) or None, time s) as is, and with the near map images removed]."""
    import cv2

    from navette_legacy.slam import georeloc
    from navette_legacy.slam.places import orb_features

    lk = _S["looks"][li]
    views = []
    for v in lk["views"]:
        g = cv2.imread(v["path"], cv2.IMREAD_GRAYSCALE)
        views.append((*orb_features(g), tuple(v["rel"]), _S["xf"].features(g), _attitude(v["path"])))
    truth = np.asarray(lk["truth"], float)
    per = []
    for var in _S["variants"]:
        p = georeloc.GeoParams(**var)
        out = []
        for mask in (None, np.hypot(*(_S["xy"] - truth[:2]).T) > NEG_M):
            t0 = time.perf_counter()
            r = georeloc.relocalise_geo(_S["db"], views, _S["cam"], p, mask=mask)
            dt = time.perf_counter() - t0
            err = None if not r.accepted else (math.hypot(r.pose[0] - truth[0], r.pose[1] - truth[1]),
                                               abs(math.degrees(georeloc.wrap(r.pose[2] - truth[2]))))
            out.append((err, dt))
        per.append(out)
    return per


def summary(results):
    """One variant's counts from its per-look [(err, t) as is, (err, t) near images removed]."""
    placed = [r[0][0] for r in results if r[0][0] is not None]
    right = [e for e in placed if e[0] <= RIGHT_M and e[1] <= RIGHT_DEG]
    false = [r[1][0] for r in results if r[1][0] is not None and r[1][0][0] > RIGHT_M]
    return {"looks": len(results), "right": len(right), "wrong": len(placed) - len(right),
            "none": len(results) - len(placed), "false": len(false),
            "median_m": float(np.median([e[0] for e in right])) if right else float("nan"),
            "median_deg": float(np.median([e[1] for e in right])) if right else float("nan"),
            "time_s": float(np.median([r[0][1] for r in results])) if results else float("nan")}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m navette.slam.reloc_eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("toml", help="robot config (vocabulary, XFeat model and width, calibration)")
    ap.add_argument("map", help="saved map with XFeat features, attitudes and landmarks")
    ap.add_argument("looks", help="LOOKS.json (see above)")
    ap.add_argument("--cam-forward", type=float, default=0.057, help="m: the camera's offset ahead of the base")
    ap.add_argument("--params", action="append", default=[], help="GeoParams overrides as JSON (repeatable)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="looks relocalised in parallel")
    a = ap.parse_args(argv)
    from navette_legacy import config

    config.load(a.toml)  # here first: in the pool, an initializer's error only restarts the workers forever
    with open(a.looks) as f:
        looks = json.load(f)["looks"]
    variants = [json.loads(v) for v in a.params] or [{}]
    # one BLAS thread per worker, set before the workers import numpy: spawned (fresh) processes, since forked
    # ones inherit this process's numpy with its thread pool already started (58 s per look instead of 0.4)
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.jobs, _init, (a.toml, a.map, looks, a.cam_forward, variants)) as pool:
        res = pool.map(_look, range(len(looks)))
    for k, var in enumerate(variants):
        s = summary([r[k] for r in res])
        print(f"{json.dumps(var)}: {s['looks']} looks, right {s['right']}, wrong {s['wrong']}, none {s['none']}"
              f" | false {s['false']} | median {s['median_m']:.2f} m {s['median_deg']:.1f} deg"
              f" | {s['time_s']:.2f} s per look (this machine, 1 thread)")


if __name__ == "__main__":
    main()
