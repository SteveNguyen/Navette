"""Relocalisation with a relative pose per matched image (docs/SLAM.md): XFeat matches (navette.slam.xfeat) of a
look's views against the map's keyframe images, each giving the turn and the direction between the two cameras;
the look's place is where those directions meet.

Why (office runs 2026-11-24, a morning map queried with 52 afternoon looks): places.relocalise_views puts the
robot AT the matched image's pose, while 20 of the 52 looks had no map image within 1 m and 30 deg: even a right
match was 1-2 m off. And its check (a fundamental matrix) accepts almost anything when the matches lie in one
thin band of the image, as here (the camera looks down; the carpet has no features, the walls' foot all of
them). Here, with the same retrieval (this module and navette.slam.xfeat, 2026-11-25): 27 looks placed, 2
wrong (both pinned by the same few consecutive map images: their poses, or the truth there, may be off), 1
falsely placed with the near images removed (ORB votes: 8 placed, none wrong); position error median 0.55 m
against a truth itself ~0.3-0.5 m uncertain (the scan refinement follows).

Per view: the map images most similar by ORB words (top orb_top: PlaceDB.retrieve), ranked by their XFeat mutual
nearest-neighbour count; the best top_c (>= min_matches) get a relative pose (planar_pose):
  - the matches in LEVEL camera coordinates (the camera's nav pitch undone, FloorCamera);
  - the base moves on the floor: the planar essential matrix (a yaw, a horizontal direction) by RANSAC, refitted
    on its inliers; its inliers >= min_inliers;
  - rejected when its inliers lie on one plane (h_max), or when the matches' free essential matrix is not a floor
    motion (tilt_max: an alias, a camera not level);
  -> the yaw between the cameras (the anchor's heading) and the direction from the view to the map image: a ray
     the anchor lies on (no scale from one image).
A look: its rays clustered by anchor heading (cluster_deg); in the best cluster, the point the rays of the most
distinct views pass near (within ray_deg seen from the map image, ray_near_m..ray_m; candidates: the rays'
pairwise intersections and their own origins) and triangulated (among its rays, two from map images spot_m
apart crossing at cross_deg: rays from one map spot all meet there whatever the distance), then least squares
over those rays; accepted with >= min_views views.

CM4 cost (2026-11-25, 12 views, orb_top 30): ~2.2 s of matching, ~1.5 s of relative poses, plus the 12 views'
XFeat features (0.1 s each, during the turn).
"""
import math
from dataclasses import dataclass

import numpy as np

from navette.slam.places import PlaceResult
from navette.slam.xfeat import mutual_matches


@dataclass
class GeoParams:
    orb_top: int = 30           # map images retrieved by ORB words per view
    top_c: int = 1              # of those, the best by XFeat matches get a relative pose (snap, 52 looks offline:
    #                             3 -> 29 right 4 wrong 2 false; 1 -> 26, 2, 0; median error 0.54 m both)
    min_cos: float = 0.82       # XFeat match: mutual nearest neighbours above this cosine
    min_matches: int = 15       # a candidate needs this many matches
    ransac_px: float = 2.0      # planar model inliers threshold (Sampson error), image pixels
    ransac_iters: int = 200     # 3-match samples
    h_max: float = 0.8          # no ray when a homography explains more than this share of the inliers (one plane;
    #                             synthetic walls: a right and a 50 deg wrong motion explained all; never seen offline)
    tilt_max: float = 6.0       # no ray when the matches' free rotation is this far from a yaw, deg (spin pairs
    #                             offline: median 3.5). Offline: off -> 3 false; on -> 1
    min_inliers: int = 20       # planar inliers of a ray (offline: 15 -> 27 right, 4 wrong, 3 false; 20 -> 27, 2, 1)
    cluster_deg: float = 15.0   # rays of one place: anchor headings within this
    ray_m: float = 0.3          # a ray supports a point passing within this ...
    ray_deg: float = 5.0        # ... and, when > 0, within this angle seen from the map image (s tan(ray_deg),
    ray_near_m: float = 0.1     # at least ray_near_m): a point near the image is not "on" every ray from it.
    #                             Offline (52 looks, an earlier version): 0 -> 24 right 1 wrong; 5 -> 24, 0; 10 -> 22, 2
    min_views: int = 3          # distinct views supporting the place (a margin over the best other place, as the
    #                             ORB votes': offline, 1.5x lost 8 right looks and no false one)
    other_m: float = 1.0        # another place: this far (or another heading); reported as PlaceResult.second
    spot_m: float = 0.3         # a place must be triangulated: supported by rays from two map images this far apart
    cross_deg: float = 10.0     # ... crossing at this angle at least. Rays from one spot (a map look: its images
    #                             all at one pose) all "meet" at that spot whatever the distance: robot run
    #                             2026-11-25, placements put exactly on such spots, 1-2 m off
    ray_min_m: float = 0.3      # a ray supports only points this far along it: near its map image every ray from
    #                             that image passes (same run: a spot's 7 rays of random directions + 1 crossing)
    solver: str = "snap"        # "snap": each view AT its matched map image (solve_snap); "rays": where the rays meet
    #                             (solve_rays). Offline (644 pairs vs truth): the direction to the map image is noise
    #                             (median error 65-112 deg at any distance), the yaw is not (7-12 deg within 1.5 m)
    snap_m: float = 1.0         # snap: votes of one place lie within this (map images up to ~1 m apart share views)


def level_points(px, camera, image_width):
    """Image pixels (n, 2) -> level normalised coordinates (x right, y down, z forward with the camera's nav pitch
    undone): undistorted with the calibration (scaled to image_width), rotated by the pitch."""
    import cv2

    sc = camera.calib_width / image_width
    n = cv2.undistortPoints((np.asarray(px, np.float64) * sc).reshape(-1, 1, 2), camera.K, camera.D).reshape(-1, 2)
    p = math.radians(camera.pitch_deg)
    level = np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)], [0, -math.sin(p), math.cos(p)]])
    r = np.c_[n, np.ones(len(n))] @ level.T
    return r[:, :2] / r[:, 2:]


def planar_pose(n1, n2, thr, p):
    """Relative pose of camera 2 (a map image) to camera 1 (a view) from matched level coordinates n1, n2.
    Returns (yaw: camera 2 heading - camera 1 heading, bearing: direction from camera 1 to camera 2 in camera 1's
    level frame, both rad, left +; planar inliers) or None (too few matches, no solution).

    The base moves on the floor: E = [t]x Ry(a), t = (sin phi, 0, cos phi), 2 unknowns. A RANSAC of 3-match linear
    fits (planar_fit), vectorised: OpenCV's 5-point essential matrix took 0.74 s per pair on the CM4 (12 views x 3
    pairs: 25 s), this ~10 ms; and its best sample came back unrefined (2-8 deg off). Then the inliers' linear fit,
    Gauss-Newton on their Sampson error (the linear fit is biased by noise: 0.5 px moved the direction up to 15 deg),
    and t's sign from the points' depths (in front of both cameras)."""
    if len(n1) < 8:
        return None
    x1, x2 = np.c_[n1, np.ones(len(n1))], np.c_[n2, np.ones(len(n2))]
    best = planar_ransac(x1, x2, thr, p.ransac_iters)
    if best is None:
        return None
    inl = sampson(x1, x2, planar_e(*best)) < thr ** 2
    fit = planar_fit(x1[inl], x2[inl])
    a, phi = (fit[0], math.atan2(fit[1][0], fit[1][2])) if fit is not None else best
    a, phi = refine_planar(x1[inl], x2[inl], a, phi)
    inl = sampson(x1, x2, planar_e(a, phi)) < thr ** 2
    if inl.sum() < 8 or homography_share(n1[inl], n2[inl], thr) > p.h_max:
        return None  # the matches on one plane (a wall): several motions explain them (synthetic: right and 50 deg off)
    if p.tilt_max > 0 and tilt_deg(n1, n2, thr) > p.tilt_max:
        return None  # the matches' best free motion is not a floor motion: an alias, or a camera not level
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    t = np.array([math.sin(phi), 0.0, math.cos(phi)])
    # depth of each inlier in camera 1 for x2 ~ Ry x1 l1 + t: l1 = -(x2 x t).(x2 x Ry x1) / |x2 x Ry x1|^2; the sign
    # of t is the one putting most points in front (E's sign is free)
    u = np.cross(x2[inl], x1[inl] @ Ry.T)
    depth = -np.sum(np.cross(x2[inl], t) * u, 1) / np.maximum(np.sum(u * u, 1), 1e-18)
    if np.sum(depth > 0) < np.sum(depth < 0):
        t = -t
    c = -Ry.T @ t                        # camera 2's centre in camera 1's frame (forward z, left -x)
    # yaw (left +): camera 2's forward axis Ry^T z = (-sin a, 0, cos a) in camera 1's frame, i.e. a
    return a, math.atan2(-c[0], c[2]), int(inl.sum())


def tilt_deg(n1, n2, thr):
    """How far the free rotation between the cameras (OpenCV's essential matrix of all the matches) is from a pure
    yaw, deg; 180 when none is found. cv2.USAC_FAST: CM4 ~10 ms (cv2.RANSAC ~80, 740 on a plane; offline no better).
    plane)."""
    import cv2

    try:
        E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), cv2.USAC_FAST, 0.999, thr)
    except cv2.error:  # degenerate sample
        return 180.0
    if E is None or E.shape != (3, 3):
        return 180.0
    _, R, _, _ = cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask)
    a = math.atan2(R[0, 2], R[2, 2])
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    return math.degrees(math.acos(np.clip((np.trace(Ry.T @ R) - 1) / 2, -1, 1)))


def homography_share(n1, n2, thr):
    """Share of the matches a RANSAC homography explains (1: all on one plane, or a pure rotation)."""
    import cv2

    H, mask = cv2.findHomography(n1, n2, cv2.RANSAC, thr)
    return float(mask.sum()) / len(n1) if H is not None else 0.0


def planar_ransac(x1, x2, thr, iters, seed=0):
    """(a, phi) of the planar model with the most Sampson inliers among iters 3-match linear fits (vectorised), or
    None."""
    rng = np.random.default_rng(seed)  # deterministic: the same look gives the same answer
    A = np.c_[x2[:, 0] * x1[:, 1], x2[:, 1] * x1[:, 0], x2[:, 1] * x1[:, 2], x2[:, 2] * x1[:, 1]]
    idx = rng.integers(0, len(x1), (iters, 3))
    e = np.linalg.svd(A[idx])[2][:, -1, :]          # (iters, 4): each sample's null vector
    tx, tz = e[:, 3], -e[:, 0]
    n2 = tx * tx + tz * tz
    ok = n2 > 1e-12
    if not ok.any():
        return None
    tx, tz, e, n2 = tx[ok], tz[ok], e[ok], n2[ok]
    c, s = (tz * e[:, 1] - tx * e[:, 2]) / n2, (tx * e[:, 1] + tz * e[:, 2]) / n2
    a, phi = np.arctan2(s, c), np.arctan2(tx, tz)
    # Sampson errors of every match under every hypothesis
    ca, sa, sp, cp = np.cos(a), np.sin(a), np.sin(phi), np.cos(phi)
    E = np.zeros((len(a), 3, 3))
    E[:, 0, 1], E[:, 1, 0], E[:, 1, 2], E[:, 2, 1] = -cp, cp * ca + sp * sa, cp * sa - sp * ca, sp
    Ex1 = np.einsum("kij,nj->kni", E, x1)
    Etx2 = np.einsum("kji,nj->kni", E, x2)
    num = np.einsum("ni,kni->kn", x2, Ex1) ** 2
    den = Ex1[..., 0] ** 2 + Ex1[..., 1] ** 2 + Etx2[..., 0] ** 2 + Etx2[..., 1] ** 2
    k = int(np.argmax(np.sum(num / np.maximum(den, 1e-18) < thr ** 2, 1)))
    return float(a[k]), float(phi[k])


def planar_fit(x1, x2):
    """Least-squares planar essential matrix E = [t]x Ry(a), t = (tx, 0, tz), of matched homogeneous level points:
    x2^T E x1 = 0 is linear in (e01, e10, e12, e21) = (-tz, tz c + tx s, tz s - tx c, tx), c, s = cos a, sin a.
    -> (a, unit t) up to t's sign, or None (fewer than 4 points)."""
    if len(x1) < 4:
        return None
    A = np.c_[x2[:, 0] * x1[:, 1], x2[:, 1] * x1[:, 0], x2[:, 1] * x1[:, 2], x2[:, 2] * x1[:, 1]]
    e01, e10, e12, e21 = np.linalg.svd(A)[2][-1]
    tx, tz = e21, -e01
    n2 = tx * tx + tz * tz
    if n2 < 1e-12:
        return None
    c, s = (tz * e10 - tx * e12) / n2, (tx * e10 + tz * e12) / n2
    t = np.array([tx, 0.0, tz]) / math.sqrt(n2)
    return math.atan2(s, c), t


def planar_e(a, phi):
    """E = [t]x Ry(a), t = (sin phi, 0, cos phi)."""
    tx, tz, c, s = math.sin(phi), math.cos(phi), math.cos(a), math.sin(a)
    return np.array([[0, -tz, 0], [tz * c + tx * s, 0, tz * s - tx * c], [0, tx, 0]])


def refine_planar(x1, x2, a, phi, iters=10):
    """Gauss-Newton on the Sampson errors of the matches over (a, phi) (numeric Jacobian; robust to nothing: the
    matches are the RANSAC inliers). -> (a, phi)."""
    if len(x1) < 4:
        return a, phi

    def res(q):
        E = planar_e(*q)
        Ex1, Etx2 = x1 @ E.T, x2 @ E
        return np.sum(x2 * Ex1, 1) / np.sqrt(np.maximum(Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2
                                                        + Etx2[:, 1] ** 2, 1e-18))

    q = np.array([a, phi], float)
    for _ in range(iters):
        r = res(q)
        J = np.stack([(res(q + d) - r) / 1e-6 for d in np.eye(2) * 1e-6], 1)
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        if np.sum(res(q + step) ** 2) >= np.sum(r ** 2):
            break
        q += step
        if np.max(np.abs(step)) < 1e-7:
            break
    return float(q[0]), float(q[1])


def sampson(x1, x2, E):
    """Squared Sampson error of each match under E."""
    Ex1, Etx2 = x1 @ E.T, x2 @ E
    num = np.sum(x2 * Ex1, 1) ** 2
    return num / np.maximum(Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2, 1e-18)


def view_rays(db, view, vi, camera, p, mask=None, image_width=640):
    """The rays of one view: [(anchor heading, qx, qy, ux, uy, view index, entry, inliers)]; the anchor lies at
    q - s u, s >= 0 (u: the direction from the view to the map image, map frame). view: (ORB keypoints, ORB
    descriptors, rel, (XFeat keypoints, descriptors)); rel as places.relocalise_views."""
    _, desc, rel, (xk, xd) = view
    dx, dy, dth = (0.0, 0.0, float(rel)) if np.ndim(rel) == 0 else (float(v) for v in rel)
    scored = []
    for e in db.retrieve(desc, p.orb_top, mask):
        i1, i2 = mutual_matches(xd, db.xfs[e][1], p.min_cos)
        if len(i1) >= p.min_matches:
            scored.append((len(i1), e, i1, i2))
    rays = []
    f = camera.K[0, 0] * image_width / camera.calib_width
    for _, e, i1, i2 in sorted(scored, key=lambda s: -s[0])[:p.top_c]:
        r = planar_pose(level_points(xk[i1], camera, image_width),
                        level_points(db.xfs[e][0][i2], camera, image_width), p.ransac_px / f, p)
        if r is None or r[2] < p.min_inliers:
            continue
        yaw, bearing, inliers = r
        xm, ym, hm = db.poses[e]
        hv = hm - yaw                    # the view camera's heading in the map
        h = hv - dth                     # the anchor's
        qx = xm - (math.cos(h) * dx - math.sin(h) * dy)
        qy = ym - (math.sin(h) * dx + math.cos(h) * dy)
        rays.append((wrap(h), qx, qy, math.cos(hv + bearing), math.sin(hv + bearing), vi, e, inliers))
    return rays


def solve_snap(rays, p):
    """(anchor pose, supporting rays, distinct views of the best other place) as solve_rays, each ray taken at its
    origin: the anchor as if the view's camera stood at the matched map image (heading from the relative pose's
    yaw). The place: the ray origins within snap_m and cluster_deg of one origin with the most distinct views;
    pose = their median (heading: median offset from the circular mean). Precision: the views' distance to the
    map images (the map's spots), ~1 m."""
    def around(r0):
        return [r for r in rays if math.hypot(r[1] - r0[1], r[2] - r0[2]) <= p.snap_m
                and abs(math.degrees(wrap(r[0] - r0[0]))) <= p.cluster_deg]

    def nviews(rs):
        return len({r[5] for r in rs})

    sup = max((around(r) for r in rays), key=nviews, default=[])
    if not sup:
        return None, [], 0
    x, y = float(np.median([r[1] for r in sup])), float(np.median([r[2] for r in sup]))
    h0 = math.atan2(sum(math.sin(r[0]) for r in sup), sum(math.cos(r[0]) for r in sup))
    h = float(wrap(h0 + np.median([wrap(r[0] - h0) for r in sup])))
    # the best other place: a cluster around a ray other_m away, or of another heading
    second = max((nviews(around(r)) for r in rays if math.hypot(r[1] - x, r[2] - y) > p.other_m
                  or abs(math.degrees(wrap(r[0] - h))) > p.cluster_deg), default=0)
    return (x, y, h), sup, second


def solve_rays(rays, p):
    """(anchor pose (x, y, heading), supporting rays, distinct views supporting the best other place) of the place
    the rays of the most distinct views meet, or (None, [], 0)."""
    best = (0, [])
    seen, cands = set(), []  # cands: (views, point, cluster heading) of every candidate point
    for r0 in rays:
        sel = [r for r in rays if abs(math.degrees(wrap(r[0] - r0[0]))) <= p.cluster_deg]
        key = tuple(id(r) for r in sel)
        if key in seen:
            continue
        seen.add(key)
        pts = [(r[1], r[2]) for r in sel]  # a ray's origin: the view at the map image (s = 0)
        for i in range(len(sel)):
            for j in range(i + 1, len(sel)):
                a, b = sel[i], sel[j]
                M = np.array([[-a[3], b[3]], [-a[4], b[4]]])
                if abs(np.linalg.det(M)) < 0.2:  # near parallel
                    continue
                s = np.linalg.solve(M, np.array([b[1] - a[1], b[2] - a[2]]))
                if s[0] >= -p.ray_m and s[1] >= -p.ray_m:
                    pts.append((a[1] - s[0] * a[3], a[2] - s[0] * a[4]))
        S = np.array([r[1:5] for r in sel])
        D = np.array(pts)[:, None, :] - S[None, :, :2]
        s = -(D[..., 0] * S[:, 2] + D[..., 1] * S[:, 3])  # how far along -u
        dist = np.where(s < 0, np.hypot(D[..., 0], D[..., 1]), np.abs(D[..., 0] * S[:, 3] - D[..., 1] * S[:, 2]))
        tol = p.ray_m if p.ray_deg <= 0 else np.clip(np.maximum(s, 0) * math.tan(math.radians(p.ray_deg)),
                                                     p.ray_near_m, p.ray_m)
        # a ray supports only points ray_min_m along it: nearer, a point is "on" every ray from that map image
        # (and a short baseline's direction is noise)
        ok = (dist <= tol) & (s >= p.ray_min_m)
        # triangulated: among a point's supporting rays, two from map images spot_m apart crossing at cross_deg
        far = np.hypot(S[:, None, 0] - S[None, :, 0], S[:, None, 1] - S[None, :, 1]) >= p.spot_m
        crossing = np.abs(S[:, None, 2] * S[None, :, 3] - S[:, None, 3] * S[None, :, 2]) \
            >= math.sin(math.radians(p.cross_deg))
        okf = ok.astype(float)
        tri = np.einsum("ki,ij,kj->k", okf, (far & crossing).astype(float), okf) > 0
        views = np.array([r[5] for r in sel])
        for k in range(len(pts)):
            if not tri[k]:
                continue
            n = len(set(views[ok[k]]))
            cands.append((n, pts[k], r0[0]))
            if n > best[0]:
                best = (n, [r for r, o in zip(sel, ok[k]) if o])
    sup = best[1]
    if not sup:
        return None, [], 0
    A, b = np.zeros((2, 2)), np.zeros(2)
    for r in sup:  # least squares: the point nearest to the supporting rays' lines
        nrm = np.array([-r[4], r[3]])
        A += np.outer(nrm, nrm)
        b += np.outer(nrm, nrm) @ np.array([r[1], r[2]])
    x, y = np.linalg.lstsq(A + 1e-6 * np.eye(2), b, rcond=None)[0]
    h = math.atan2(sum(math.sin(r[0]) for r in sup), sum(math.cos(r[0]) for r in sup))
    # the best other place: a candidate point other_m away, or of another heading
    second = max((n for n, pt, hc in cands if math.hypot(pt[0] - x, pt[1] - y) > p.other_m
                  or abs(math.degrees(wrap(hc - h))) > p.cluster_deg), default=0)
    return (float(x), float(y), h), sup, second


def relocalise_geo(db, views, camera, p=None, mask=None, image_width=640):
    """views: [(ORB keypoints, ORB descriptors, rel, (XFeat keypoints, descriptors))], rel as
    places.relocalise_views; db: a PlaceDB with XFeat features (has_xfeat). The anchor pose in the map frame, or
    not accepted (a places.PlaceResult: votes = rays, cluster = supporting views, entries = their map images)."""
    p = p or GeoParams()
    rays = [r for vi, v in enumerate(views) for r in view_rays(db, v, vi, camera, p, mask, image_width)]
    pose, sup, second = (solve_snap if p.solver == "snap" else solve_rays)(rays, p)
    n = len({r[5] for r in sup})
    res = PlaceResult(False, "", votes=len(rays), cluster=n, second=second, entries=[r[6] for r in sup],
                      all_votes=[(r[1], r[2], r[0], float(r[7]), r[6], r[5]) for r in rays])
    if pose is None and rays:
        res.reason = f"no place where rays from distinct map images cross ({len(rays)} matched images)"
        return res
    if n < p.min_views:
        res.reason = f"{n} agreeing views < {p.min_views} ({len(rays)} matched images)"
        return res
    res.pose, res.accepted, res.reason = pose, True, "ok"
    return res


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi
