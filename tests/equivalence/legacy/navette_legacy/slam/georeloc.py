"""Relocalisation by XFeat matches (navette.slam.xfeat) of a look's views against the map's keyframe images
(docs/SLAM.md). Two solvers (GeoParams.solver):

- "pnp" (default; relocalise_pnp): the map images' XFeat points triangulated into 3D landmarks at map save
  (build_landmarks, from the images' metric poses); each view's pose by planar PnP against the landmarks of its
  best matched map images; the look's anchor where >= pnp_min_views views agree. Needs a map with landmarks and
  views with their camera attitude. Offline (52 afternoon looks, a morning map, 2026-11-27): 28 right / 0 wrong /
  0 false, median 0.30 m.
- "snap" (the fallback for a map without landmarks or views without attitude): per view, the relative pose to
  its best matched map image (planar_pose: the planar essential matrix in LEVEL camera coordinates, by RANSAC,
  refined; rejected on one plane (h_max) or a free rotation not a yaw (tilt_max)) gives the anchor's heading; the
  anchor is put AT that map image (solve_snap), where >= min_views views agree. Offline: 26 right / 2 wrong,
  median 0.54 m (the views' distance to the map images).

Why not the ORB votes (places.relocalise_views): they put the robot at the matched image's pose too, and their
check (a fundamental matrix) accepts almost anything when the matches lie in one thin band of the image, as here
(the camera looks down): offline 8 placed. A "rays" solver (the anchor where the relative poses' directions
meet) was dropped: those directions are noise on real images (8 right / 4 wrong).

Candidates of a view, both solvers: the map images most similar by ORB words (top orb_top: PlaceDB.retrieve),
ranked by their XFeat mutual nearest-neighbour count (>= min_matches).
"""
import math
from dataclasses import dataclass, replace

import numpy as np

from navette_legacy.slam.places import PlaceResult
from navette_legacy.slam.xfeat import mutual_matches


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
    min_inliers: int = 20       # planar inliers of a relative pose (offline, an earlier solver: 15 -> 27 right,
    #                             4 wrong, 3 false; 20 -> 27, 2, 1)
    cluster_deg: float = 15.0   # snap: votes of one place have anchor headings within this
    min_views: int = 3          # snap: distinct views supporting the place (a margin over the best other place,
    #                             as the ORB votes': offline, 1.5x lost 8 right looks and no false one)
    other_m: float = 1.0        # another place: this far (or another heading); reported as PlaceResult.second
    solver: str = "pnp"         # "pnp": each view's pose from the map's 3D landmarks (relocalise_pnp; needs a map
    #                             with landmarks and views with their camera attitude, else "snap"); "snap": each
    #                             view AT its matched map image (solve_snap)
    snap_m: float = 1.0         # snap: votes of one place lie within this (map images up to ~1 m apart share views)
    # --- landmarks (build_landmarks): each map image's points triangulated with nearby map images (known poses)
    lm_partners: int = 8        # the nearest map images ...
    lm_min_b: float = 0.25      # ... this far at least (baseline, m) ...
    lm_max_b: float = 2.0
    lm_max_dh: float = 40.0     # ... and turned less than this (deg)
    lm_min_par: float = 2.0     # parallax of the two rays, deg
    lm_max_d: float = 8.0       # depth in both cameras, m
    lm_max_z: float = 2.5       # height above the floor, m
    lm_px: float = 2.0          # reprojection in both images, px
    # a landmark: this many triangulations ... 1 since each pair is matched once (2026-11-28): 2 counted a pair
    # matched from both images twice; with 2 and each pair once, 8047 landmarks instead of 70822 on the
    # benchmark map and 14 right of 52 looks instead of 28; with 1, 79105 and 28 / 0 wrong / 0 false, 0.29 m
    lm_min_obs: int = 1
    lm_agree: float = 0.05      # ... agreeing within this share of its depth
    # --- PnP (relocalise_pnp). Offline 2026-11-26 (52 afternoon looks, morning map, 640 px XFeat top_k 500): 27
    # right / 0 wrong / 0 false, median 0.31 m 4.8 deg (a common +3.4 deg: the truth's own); snap: 26 / 2 / 0, 0.54 m
    pnp_top: int = 3            # a view's map images with the most XFeat matches whose landmarks it matches
    pnp_step_deg: float = 1.0   # heading hypotheses
    # CM4 cost of a view: XFeat matching of its orb_top candidates (~10 ms each). Offline (52 looks, 2026-11-27):
    view_kp: int = 0            # > 0: a view's best this many XFeat keypoints only: 300 -> 26 right instead of 28,
    #                             a third faster; 200 -> 21
    view_min_orb: int = 100     # a view with fewer ORB keypoints is skipped (featureless: a blank wall, the floor;
    #                             100 or 200: the same 28 right; a home look's only solved view had 238)
    pnp_coarse_deg: float = 4.0  # > 0: first every pnp_coarse_deg with a threshold pnp_coarse_factor x looser, then
    pnp_coarse_factor: float = 6.0  # pnp_step_deg around the pnp_coarse_keep best (fewer headings: CM4 cost)
    pnp_coarse_keep: int = 3
    pnp_stop_views: int = 3     # > 0: stop at the first view after which this many views agree on a place (a look's
    #                             views in their order; the rest are not matched: CM4 cost). Offline (52 looks,
    #                             2026-11-27): neither speed-up 26 right; coarse 4 + stop 3: 28 right, 0 wrong,
    #                             0 false, time 0.87 -> 0.43 s per look (laptop); orb_top 15 lost 2-4 looks
    pnp_hyp: int = 80           # ... times this many points (sampled: bounds the cost, CM4 ~0.15 s for 50 pairs)
    pnp_px: float = 3.0         # inlier reprojection, px
    pnp_min_v: float = 0.02     # a point this close to the horizon gives no distance (level y)
    pnp_min_inliers: int = 8    # a view's pose
    pnp_cluster_m: float = 0.3  # views of one place: anchors within this ...
    pnp_cluster_deg: float = 5.0
    pnp_min_views: int = 2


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
    """The relative poses of one view to its best matched map images, as rays: [(anchor heading, qx, qy, ux, uy,
    view index, entry, inliers)]; the anchor lies at q - s u, s >= 0 (u: the direction from the view to the map
    image, map frame; solve_snap takes s = 0). view: (ORB keypoints, ORB descriptors, rel, (XFeat keypoints,
    descriptors)); rel as places.relocalise_views."""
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
    """(anchor pose (x, y, heading), supporting rays, distinct views of the best other place), or (None, [], 0)
    without rays. Each ray taken at its origin: the anchor as if the view's camera stood at the matched map image
    (heading from the relative pose's yaw). The place: the ray origins within snap_m and cluster_deg of one origin
    with the most distinct views; pose = their median (heading: median offset from the circular mean). Precision:
    the views' distance to the map images (the map's spots), ~1 m."""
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


def relocalise_geo(db, views, camera, p=None, mask=None, image_width=640):
    """views: [(ORB keypoints, ORB descriptors, rel, (XFeat keypoints, descriptors))], rel as
    places.relocalise_views; db: a PlaceDB with XFeat features (has_xfeat). The anchor pose in the map frame, or
    not accepted (a places.PlaceResult: votes = rays, cluster = supporting views, entries = their map images)."""
    p = p or GeoParams()
    if p.solver == "pnp" and getattr(db, "has_landmarks", False) and \
            all(len(v) > 4 and v[4] is not None for v in views):
        return relocalise_pnp(db, views, camera, p, mask, image_width)
    # the snap: asked for, or a map without landmarks, or views without their camera attitude
    rays = [r for vi, v in enumerate(views) for r in view_rays(db, v, vi, camera, p, mask, image_width)]
    pose, sup, second = solve_snap(rays, p)
    n = len({r[5] for r in sup})
    res = PlaceResult(False, "", votes=len(rays), cluster=n, second=second, entries=[r[6] for r in sup],
                      all_votes=[(r[1], r[2], r[0], float(r[7]), r[6], r[5]) for r in rays])
    if n < p.min_views:
        res.reason = f"{n} agreeing views < {p.min_views} ({len(rays)} matched images)"
        return res
    res.pose, res.accepted, res.reason = pose, True, "ok"
    return res


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# --- structure-based relocalisation: the map images' 3D points (landmarks), each view's pose from them (planar PnP)
#
# Why (2026-11-26): a relative pose between two images gives no scale, and here not even its direction (~16-30 deg
# off). As hloc, the scale comes from the map instead: its images' poses are metric (the floor-scan SLAM), so their
# matches triangulate into 3D points; a view matching them has one metric pose. Each image is levelled with its own
# camera attitude (PlaceDB.atts: the IMU's 'up', the height; FloorCamera's fixed pitch was 7 deg off) and its camera
# centre is offset from the base pose (head + hand-eye: ~6 cm ahead).


def level_rotation(up):
    """(3, 3): camera coordinates (x right, y down, z forward) -> level ones: y along -up, z the optical axis made
    horizontal, x = y cross z."""
    d = -np.asarray(up, float) / np.linalg.norm(up)
    z = np.array([0.0, 0.0, 1.0]) - d[2] * d
    z /= np.linalg.norm(z)
    return np.stack([np.cross(d, z), d, z])


def level_points_att(px, camera, image_width, att):
    """Image pixels (n, 2) -> level normalised coordinates, levelled with the image's own attitude att (PlaceDB.atts)."""
    import cv2

    sc = camera.calib_width / image_width
    n = cv2.undistortPoints((np.asarray(px, np.float64) * sc).reshape(-1, 1, 2), camera.K, camera.D).reshape(-1, 2)
    r = np.c_[n, np.ones(len(n))] @ level_rotation(att[:3]).T
    return r[:, :2] / r[:, 2:]


def camera_centre(pose, att):
    """The camera centre (x, y, z) in the map of an image at pose (x, y, camera heading) with attitude att: the base
    pose moved by the camera's offset (forward, left), at the camera height. (The offset is turned by the camera's
    heading, not the base's: a few degrees apart, < 1 cm here.)"""
    x, y, h = pose
    c, s = math.cos(h), math.sin(h)
    return np.array([x + c * att[4] - s * att[5], y + s * att[4] + c * att[5], att[3]])


def _rays(h, n):
    """World unit rays (k, 3) of level coordinates n (x right, y down, z forward) of a camera heading h."""
    d = np.c_[math.cos(h) + n[:, 0] * math.sin(h), math.sin(h) - n[:, 0] * math.cos(h), -n[:, 1]]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _project(centre, h, X):
    """Level coordinates (k, 2) and forward depth (k,) of world points X seen from centre with heading h."""
    d = X - centre
    f = math.cos(h) * d[:, 0] + math.sin(h) * d[:, 1]
    lf = -math.sin(h) * d[:, 0] + math.cos(h) * d[:, 1]
    f = np.where(np.abs(f) < 1e-6, 1e-6, f)
    return np.c_[-lf / f, -d[:, 2] / f], f


def build_landmarks(db, camera, p=None, image_width=640, only=None):
    """db.lms of the images with XFeat features and an attitude (only: of these db indices, the others' kept as
    they are; None: all): each keypoint's 3D point, triangulated with the lm_partners nearest such images
    (baseline lm_min_b-lm_max_b, turned < lm_max_dh; among all of them): midpoint of the two rays, kept with
    parallax >= lm_min_par, depths in (0.2, lm_max_d), height in [-0.05, lm_max_z], reprojection <= lm_px in
    both; a landmark: >= lm_min_obs such points agreeing within lm_agree of the depth (their median). Each image
    pair is matched once (two images each among the other's partners counted twice before 2026-11-28).
    Offline (999 map images, 640 px, top_k 1000): ~110 per image. Returns the number of landmarks built."""
    p = p or GeoParams()
    use = [i for i in range(len(db)) if db.xfs[i] is not None and db.atts[i] is not None]
    todo = set(use) if only is None else set(use) & set(only)
    f_px = camera.K[0, 0] * image_width / camera.calib_width
    poses = np.array([db.poses[i] for i in use], float).reshape(-1, 3)
    lev = {i: level_points_att(db.xfs[i][0], camera, image_width, db.atts[i]) for i in use}
    ctr = {i: camera_centre(db.poses[i], db.atts[i]) for i in use}
    tri = {i: [[] for _ in range(len(db.xfs[i][0]))] for i in todo}
    pairs = set()  # (i, j), i < j: an image to build and one of its partners
    for a, i in enumerate(use):
        if i not in todo:
            continue
        b = np.hypot(*(poses[:, :2] - poses[a, :2]).T)
        dh = np.degrees(np.abs(wrap(poses[:, 2] - poses[a, 2])))
        near = np.flatnonzero((b >= p.lm_min_b) & (b <= p.lm_max_b) & (dh < p.lm_max_dh))
        pairs.update((min(i, use[bj]), max(i, use[bj])) for bj in near[np.argsort(b[near])][:p.lm_partners])
    for i, j in sorted(pairs):
        i1, i2 = mutual_matches(db.xfs[i][1], db.xfs[j][1], p.min_cos)
        if len(i1) < 8:
            continue
        d1, d2 = _rays(db.poses[i][2], lev[i][i1]), _rays(db.poses[j][2], lev[j][i2])
        w = ctr[i] - ctr[j]
        bb = np.sum(d1 * d2, 1)
        d, e = np.sum(d1 * w, 1), np.sum(d2 * w, 1)
        den = np.maximum(1 - bb * bb, 1e-12)  # closest points of the two rays (unit directions)
        s, t = (bb * e - d) / den, (e - bb * d) / den
        X = 0.5 * ((ctr[i] + s[:, None] * d1) + (ctr[j] + t[:, None] * d2))
        p1, f1 = _project(ctr[i], db.poses[i][2], X)
        p2, f2 = _project(ctr[j], db.poses[j][2], X)
        err = np.maximum(np.hypot(*(p1 - lev[i][i1]).T), np.hypot(*(p2 - lev[j][i2]).T)) * f_px
        ok = ((np.degrees(np.arccos(np.clip(bb, -1, 1))) >= p.lm_min_par) & (f1 > 0.2) & (f2 > 0.2)
              & (f1 < p.lm_max_d) & (f2 < p.lm_max_d) & (X[:, 2] >= -0.05) & (X[:, 2] <= p.lm_max_z)
              & (err <= p.lm_px))
        for k1, k2, x in zip(i1[ok], i2[ok], X[ok]):
            if i in tri:
                tri[i][k1].append(x)
            if j in tri:
                tri[j][k2].append(x)
    total = 0
    for i in tri:
        lm = np.full((len(db.xfs[i][0]), 3), np.nan, np.float32)
        for k, xs in enumerate(tri[i]):
            if len(xs) < p.lm_min_obs:
                continue
            xs = np.array(xs)
            med = np.median(xs, 0)
            if np.median(np.linalg.norm(xs - med, axis=1)) <= p.lm_agree * np.hypot(*(med[:2] - ctr[i][:2])):
                lm[k] = med
                total += 1
        db.lms[i] = lm
    return total


def planar_pnp(n, X, h, p, f_px):
    """(camera pose (x, y, heading), inlier mask) of a level camera at height h seeing world points X at level
    coordinates n, or None (f_px: the focal length in the image's pixels). For a heading, one point gives the
    camera position in closed form (its v: the forward distance f = -dz / v; its u: the lateral -u f): hypotheses
    = headings every pnp_step_deg x up to pnp_hyp points, scored by the points reprojecting within pnp_px; then
    Gauss-Newton on the inliers (twice)."""
    thr = p.pnp_px / f_px
    use = np.flatnonzero(np.abs(n[:, 1]) >= p.pnp_min_v)
    if len(use) < 3:
        return None
    if len(use) > p.pnp_hyp:  # deterministic sample (the same look gives the same answer)
        use = np.sort(np.random.default_rng(0).choice(use, p.pnp_hyp, replace=False))

    def score(t, th):
        """(inliers, camera x, y) of the best hypothesis at heading t, inliers within th."""
        c, s = math.cos(t), math.sin(t)
        f = -(X[use, 2] - h) / n[use, 1]
        lf = -n[use, 0] * f
        cx, cy = X[use, 0] - (f * c - lf * s), X[use, 1] - (f * s + lf * c)
        dX, dY = X[None, :, 0] - cx[:, None], X[None, :, 1] - cy[:, None]
        ff = c * dX + s * dY
        ll = -s * dX + c * dY
        ff = np.where(np.abs(ff) < 1e-6, 1e-6, ff)
        e = np.hypot(-ll / ff - n[None, :, 0], -(X[None, :, 2] - h) / ff - n[None, :, 1])
        cnt = np.sum((e < th) & (ff > 0.1), 1) * (f > 0.1)
        k = int(np.argmax(cnt))
        return int(cnt[k]), float(cx[k]), float(cy[k])

    if p.pnp_coarse_deg > 0:  # coarse headings with a loose threshold, then the fine grid around the best few
        coarse = [(score(t, thr * p.pnp_coarse_factor)[0], t)
                  for t in np.radians(np.arange(-180.0, 180.0, p.pnp_coarse_deg))]
        tops = sorted(coarse, reverse=True)[:p.pnp_coarse_keep]
        step = math.radians(p.pnp_step_deg)
        half = math.radians(p.pnp_coarse_deg)
        headings = np.unique(np.concatenate([np.arange(t - half, t + half + 1e-9, step) for _, t in tops]))
    else:
        headings = np.radians(np.arange(-180.0, 180.0, p.pnp_step_deg))
    best = (0, None)
    for t in headings:
        cnt, cx, cy = score(t, thr)
        if cnt > best[0]:
            best = (cnt, np.array([cx, cy, t]))
    if best[1] is None:
        return None
    q = best[1]

    def res(q, sel):
        return (_project(np.array([q[0], q[1], h]), q[2], X[sel])[0] - n[sel]).ravel()

    for _ in range(2):
        pr, f = _project(np.array([q[0], q[1], h]), q[2], X)
        inl = (np.hypot(*(pr - n).T) < thr) & (f > 0.1)
        if inl.sum() < 3:
            return None
        for _ in range(10):
            r = res(q, inl)
            J = np.stack([(res(q + dq, inl) - r) / 1e-6 for dq in np.eye(3) * 1e-6], 1)
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
            q = q + step
            if np.max(np.abs(step)) < 1e-7:
                break
    pr, f = _project(np.array([q[0], q[1], h]), q[2], X)
    return (float(q[0]), float(q[1]), float(wrap(q[2]))), (np.hypot(*(pr - n).T) < thr) & (f > 0.1)


def view_pnp(db, view, camera, p, mask=None, image_width=640):
    """(base pose (x, y, camera heading) of one view, its inliers, its best map image) or None. view: (ORB
    keypoints, descriptors, rel, (XFeat keypoints, descriptors), att)."""
    kp, desc, _, (xk, xd), att = view[:5]
    if p.view_min_orb and kp is not None and len(kp) < p.view_min_orb:
        return None  # a featureless view (a blank wall, the floor): nothing to match
    if p.view_kp:  # the view's best keypoints only (XFeat's are sorted best first)
        xk, xd = xk[:p.view_kp], xd[:p.view_kp]
    scored = []
    for e in db.retrieve(desc, p.orb_top, mask):
        if db.xfs[e] is None or db.lms[e] is None:
            continue
        i1, i2 = mutual_matches(xd, db.xfs[e][1], p.min_cos)
        if len(i1) >= p.min_matches:
            scored.append((len(i1), e, i1, i2))
    if not scored:
        return None
    scored.sort(key=lambda s: -s[0])
    lev = level_points_att(xk, camera, image_width, att)
    n, X = [], []
    for _, e, i1, i2 in scored[:p.pnp_top]:
        lm = db.lms[e][i2]
        ok = np.isfinite(lm[:, 0])
        n.append(lev[i1[ok]])
        X.append(lm[ok])
    n, X = np.vstack(n), np.vstack(X)
    f_px = camera.K[0, 0] * image_width / camera.calib_width
    r = planar_pnp(n, X, float(att[3]), p, f_px) if len(n) >= 3 else None
    if r is None or r[1].sum() < p.pnp_min_inliers:
        return None
    (cx, cy, t), inl = r
    c, s = math.cos(t), math.sin(t)  # the base pose: the camera centre minus its offset
    return (cx - c * att[4] + s * att[5], cy - s * att[4] - c * att[5], t), int(inl.sum()), scored[0][1]


def relocalise_pnp(db, views, camera, p=None, mask=None, image_width=640):
    """The look's anchor from each view's PnP pose (view_pnp) moved back by its rel (views as relocalise_geo, with
    their attitude as a 5th item); the anchors of one place: within pnp_cluster_m / pnp_cluster_deg (solve_snap's
    clustering), >= pnp_min_views views -> their median. A places.PlaceResult (votes: views solved, cluster:
    agreeing views, entries: their best map images)."""
    p = p or GeoParams()
    q = replace(p, snap_m=p.pnp_cluster_m, cluster_deg=p.pnp_cluster_deg)
    anchors = []  # as solve_snap's rays: (heading, x, y, -, -, view, entry, inliers)
    for vi, v in enumerate(views):
        r = view_pnp(db, v, camera, p, mask, image_width)
        if r is None:
            continue
        pose, inl, e = r
        rel = v[2]
        rel = np.array([0.0, 0.0, float(rel)]) if np.ndim(rel) == 0 else np.asarray(rel, float)
        # anchor = view o rel^-1
        c, s = math.cos(pose[2] - rel[2]), math.sin(pose[2] - rel[2])
        ax, ay = pose[0] - (c * rel[0] - s * rel[1]), pose[1] - (s * rel[0] + c * rel[1])
        anchors.append((float(wrap(pose[2] - rel[2])), ax, ay, 0.0, 0.0, vi, e, inl))
        if p.pnp_stop_views and len({a[5] for a in solve_snap(anchors, q)[1]}) >= p.pnp_stop_views:
            break  # enough views agree: the rest would not change the place (CM4: each view ~0.4 s)
    pose, sup, second = solve_snap(anchors, q)
    n = len({a[5] for a in sup})
    res = PlaceResult(False, "", votes=len(anchors), cluster=n, second=second, entries=[a[6] for a in sup],
                      all_votes=[(a[1], a[2], a[0], float(a[7]), a[6], a[5]) for a in anchors])
    if n < p.pnp_min_views:
        res.reason = f"{n} agreeing views < {p.pnp_min_views} (PnP: {len(anchors)} of {len(views)} views solved)"
        return res
    res.pose, res.accepted, res.reason = pose, True, "ok"
    return res
