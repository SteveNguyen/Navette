"""Relocalisation in a saved map (docs/SLAM.md, version 2, item 3): where is this 360 deg look in the map?

Two stages:
1. Images (navette.slam.places): the look's views vote for an anchor pose; this decides accept / reject.
2. Floor scan, local (local()): the look's spin submap matched around the voted pose, in the map's obstacle
   points; its result replaces the vote when it passes the loop-closure checks (it mostly sharpens the heading:
   offline, median 6.5 -> 3.2 deg, position unchanged ~0.2 m).

A global search over the floor-scan map alone was tried and dropped: offline (4 recorded runs, 11 looks) the true
place often scored lower than a wrong one (2 m scan views do not tell a home's places apart); it never accepted a
wrong place only because the checks rejected everything.

local() is also the "nudged, not carried" check: after a handling, the last pose first.
"""
import math
from dataclasses import dataclass

import numpy as np

from navette.slam.metrics import compose


@dataclass
class RelocParams:
    min_score: float = 0.6       # the loop-closure checks (SlamParams' values)
    min_observed_frac: float = 0.5
    min_observed_points: int = 60
    max_cond_m: float = 0.1      # sqrt(lambda_max) of the xy covariance (m)
    max_cond_deg: float = 5.0    # heading sigma (deg)
    local_xy_m: float = 0.8      # local(): window half-widths around the given pose (the vote's error is
    local_th_deg: float = 30.0   # < 0.6 m / 13 deg offline)
    match_res: float = 0.05      # likelihood grid, as SlamParams
    match_sigma: float = 0.10    # walls of a floor-scan map are 10-20 cm thick (robot run 2026-11-25: right
    #                              placements of 3 chunks scored 0.52-0.64 with 0.05, 0.75-0.88 with 0.10)


@dataclass
class RelocResult:
    accepted: bool
    reason: str
    pose: tuple | None = None    # anchor pose of the look in the map frame
    source: str = ""             # "scan" (refined) or "images" (the vote) for an accepted result
    score: float = 0.0           # local(): the match's score
    n: int = 0
    n_obs: int = 0
    sigma_xy: float = float("nan")
    sigma_th: float = float("nan")
    places: object = None        # the places.PlaceResult (relocalise())


def map_layers(submaps, poses):
    """(obstacle points (N, 2), observed cell centres (M, 2)) of closed submaps in the map frame; poses[k]: the
    map pose of submaps[k]'s anchor."""
    pts, obs = [], []
    for sm, p in zip(submaps, poses):
        for src, dst in ((sm.points, pts), (sm.observed, obs)):
            if src is not None and len(src):
                q = compose(np.broadcast_to(np.asarray(p, float), (len(src), 3)),
                            np.column_stack([src, np.zeros(len(src))]))
                dst.append(q[:, :2])
    empty = np.zeros((0, 2))
    return (np.vstack(pts) if pts else empty), (np.vstack(obs) if obs else empty)


def _check(res, p):
    """The loop-closure checks on one match result: None if it passes, else the reason."""
    n, n_obs = int(res["n"]), int(res["observed"])
    if n_obs < max(p.min_observed_points, math.ceil(p.min_observed_frac * n)):
        return f"observed query points {n_obs} of {n}"
    if res["score"] < p.min_score:
        return f"score {res['score']:.2f} < {p.min_score}"
    if math.sqrt(res["xy_eigenvalues"][1]) > p.max_cond_m:
        return f"ill-conditioned xy {math.sqrt(res['xy_eigenvalues'][1]):.2f} m"
    if math.degrees(math.sqrt(res["covariance"][2][2])) > p.max_cond_deg:
        return f"ill-conditioned theta {math.degrees(math.sqrt(res['covariance'][2][2])):.1f} deg"
    return None


def local(map_points, map_observed, query, guess, params=None, floor_at_guess=False):
    """The query points (anchor frame) matched in one window (local_xy_m, local_th_deg) around guess (map pose),
    with the loop-closure checks. floor_at_guess: the observed-score floor is also the fraction observed at the
    guess (as the loop closures, frontend._match_run): a pose that moves points out of the mapped area then no
    longer scores higher for it.

    The search runs in the query's centre frame (its points relative to their centroid): a heading turns the
    points in place. About the anchor, a heading change also moves points far from it (a chunk's anchor, its
    odometry origin, is often 10+ m away: 5 deg swings them 1 m, out of the xy window; robot run 2026-11-25:
    fits slid 2 m). The xy conditioning (sigma_xy) is the centre's."""
    from navette import LikelihoodGrid, match_points

    p = params or RelocParams()
    if len(query) < p.min_observed_points or len(map_points) < p.min_observed_points:
        return RelocResult(False, f"points: query {len(query)}, map {len(map_points)}")
    lg = LikelihoodGrid(map_points, res=p.match_res, sigma=p.match_sigma, margin=3 * p.match_sigma,
                        observed=map_observed if len(map_observed) else None)
    query = np.asarray(query, float)
    c = query.mean(0)
    q = query - c                                                   # in the centre frame
    g = tuple(float(v) for v in compose(np.asarray(guess, float)[None], np.array([[c[0], c[1], 0.0]]))[0])
    frac = p.min_observed_frac
    if floor_at_guess and map_observed is not None and len(map_observed):
        at = match_points(lg, q, g, dx=0.0, dy=0.0, dtheta=0.0, min_observed_frac=0.0)
        frac = max(frac, at["observed"] / max(at["n"], 1))
    r = match_points(lg, q, g, dx=p.local_xy_m, dy=p.local_xy_m, dtheta=math.radians(p.local_th_deg),
                     min_observed_frac=frac)
    why = _check(r, p)
    cov = np.asarray(r["covariance"], float)
    pose = compose(np.asarray(r["pose"], float)[None], np.array([[-c[0], -c[1], 0.0]]))[0]  # back to the anchor
    return RelocResult(why is None, why or "ok", tuple(float(v) for v in pose), "scan", float(r["score"]),
                       int(r["n"]), int(r["observed"]), math.sqrt(r["xy_eigenvalues"][1]), math.sqrt(cov[2, 2]))


def relocalise(db, views, map_points, map_observed, query, place_params=None, params=None, mask=None, camera=None):
    """The look (views: places.relocalise_views; query: its spin submap's obstacle points, anchor frame) in the
    map: accepted from the images, refined by local() when that passes its checks."""
    from navette.slam.places import relocalise_views

    pl = relocalise_views(db, views, place_params, mask, camera)
    if not pl.accepted:
        return RelocResult(False, f"images: {pl.reason}", places=pl)
    out = RelocResult(True, "ok", pl.pose, "images", places=pl)
    if query is not None and len(query):
        r = local(map_points, map_observed, query, pl.pose, params)
        if r.accepted:
            r.places = pl
            return r
        out.reason = f"ok (scan refinement not used: {r.reason})"
    return out
