"""XFeat features (navette.slam.xfeat: the numpy keypoint extraction, int8 matching, the map's storage) and the
relocalisation with a relative pose per matched image (navette.slam.georeloc), on synthetic data: the network
itself (an ONNX file, not in the repository) is not run here."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from navette.slam import georeloc, mapstore, xfeat  # noqa: E402
from navette.slam.places import FloorCamera, PlaceDB, Vocabulary, orb_features, relocalise_views  # noqa: E402

# --- XFeat keypoints from the network's outputs


def outputs(peaks, h=20, w=40, seed=0):
    """Network outputs of a 160 x 320 input with a keypoint at each pixel of peaks (x, y): its cell's logit for it
    high, the dustbin elsewhere; a constant reliability; random descriptors."""
    kp = np.zeros((65, h, w), np.float32)
    kp[64] = 5.0  # dustbin: no keypoint
    for x, y in peaks:
        kp[8 * (y % 8) + (x % 8), y // 8, x // 8] = 12.0
    feats = np.random.default_rng(seed).standard_normal((64, h, w)).astype(np.float32)
    return feats, kp, np.full((h, w), 0.8, np.float32)


def test_keypoints_are_the_peaks_of_the_cells_best_first():
    peaks = [(13, 21), (100, 50), (250, 140)]
    feats, kp, rel = outputs(peaks)
    kp[8 * (50 % 8) + (100 % 8), 50 // 8, 100 // 8] = 14.0  # the strongest
    k, d = xfeat.keypoints(feats, kp, rel, top_k=10)
    assert {tuple(map(int, p)) for p in k} == set(peaks)
    assert tuple(k[0]) == (100, 50)
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-5)
    assert len(xfeat.keypoints(feats, kp, rel, top_k=2)[0]) == 2


def test_nms_keeps_one_of_two_close_peaks():
    feats, kp, rel = outputs([(16, 16), (18, 17)])  # 2 px apart, two cells? no: one cell (16..23): one peak only
    kp[8 * 1 + 2, 2, 2] = 11.0  # (18, 17), weaker, same cell: suppressed (5 x 5 max)
    k, _ = xfeat.keypoints(feats, kp, rel, top_k=10)
    assert [tuple(map(int, p)) for p in k] == [(16, 16)]


def test_sample_is_bilinear_in_xfeats_coordinates():
    """XFeat's grid: map coordinate u = x w / (W - 1) - 0.5."""
    m = np.arange(2 * 4 * 6, dtype=np.float32).reshape(2, 4, 6)
    H, W = 32, 48
    xs, ys = np.array([10.0, 30.0]), np.array([5.0, 20.0])
    got = xfeat.sample(m, xs, ys, H, W)
    for k, (x, y) in enumerate(zip(xs, ys)):
        u, v = x * 6 / (W - 1) - 0.5, y * 4 / (H - 1) - 0.5
        x0, y0 = int(math.floor(u)), int(math.floor(v))
        ax, ay = u - x0, v - y0
        want = (m[:, y0, x0] * (1 - ax) * (1 - ay) + m[:, y0, x0 + 1] * ax * (1 - ay)
                + m[:, y0 + 1, x0] * (1 - ax) * ay + m[:, y0 + 1, x0 + 1] * ax * ay)
        np.testing.assert_allclose(got[k], want, rtol=1e-5)


def test_int8_mutual_matches():
    rng = np.random.default_rng(1)
    d = rng.standard_normal((50, 64)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    perm = rng.permutation(50)
    i1, i2 = xfeat.mutual_matches(xfeat.quantise(d), xfeat.quantise(d[perm]), 0.82)
    assert len(i1) == 50 and np.all(perm[i2] == i1)
    assert len(xfeat.mutual_matches(xfeat.quantise(d), xfeat.quantise(-d), 0.82)[0]) == 0


# --- the map's XFeat storage


@pytest.fixture(scope="module")
def vocab():
    rng = np.random.default_rng(0)
    return Vocabulary(rng.integers(0, 256, (16, 32), dtype=np.uint8))


def xf_of(n, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 300, (n, 2)).astype(np.float32), rng.integers(-127, 128, (n, 64)).astype(np.int8)


def test_map_keeps_the_xfeat_features(tmp_path, vocab):
    db = PlaceDB(vocab)
    kp, d = np.zeros((3, 2), np.float32), np.zeros((3, 32), np.uint8)
    db.add((0, 0, 0), kp, d, tag=1.0, xf=xf_of(5, 0))
    db.add((1, 0, 0), kp, d, tag=2.0)            # no features (an old image)
    db.add((2, 0, 0), kp, d, tag=3.0, xf=xf_of(7, 1))
    assert not db.has_xfeat
    m = mapstore.SavedMap([], np.zeros((0, 3)), db, {})
    mapstore.save(str(tmp_path / "m.npz"), m)
    back = mapstore.load(str(tmp_path / "m.npz"), vocab).places
    assert back.xfs[1] is None
    for k in (0, 2):
        np.testing.assert_array_equal(back.xfs[k][0], db.xfs[k][0])
        np.testing.assert_array_equal(back.xfs[k][1], db.xfs[k][1])
    db2 = PlaceDB(vocab)
    db2.extend(back, (1.0, 2.0, 0.5))
    assert db2.xfs[2][1] is back.xfs[2][1] or np.array_equal(db2.xfs[2][1], back.xfs[2][1])


def test_old_map_without_xfeat_loads(tmp_path, vocab):
    db = PlaceDB(vocab)
    db.add((0, 0, 0), np.zeros((3, 2), np.float32), np.zeros((3, 32), np.uint8))
    arrays = db.arrays()
    assert "place_xcounts" not in arrays
    assert PlaceDB.from_arrays(vocab, arrays).xfs == [None]


def test_add_to_map_from_recorded_frames(tmp_path, vocab):
    run = tmp_path / "run"
    (run / "frames").mkdir(parents=True)
    with open(run / "frames.csv", "w") as f:
        f.write("idx,t\n0,10.00\n1,10.12\n")
    for i in range(2):
        cv2.imwrite(str(run / "frames" / f"{i:06d}.jpg"), np.full((36, 64), 100 + i, np.uint8))
    db = PlaceDB(vocab)
    for tag in (10.04, 10.15, 11.0):  # the third: no frame within MAX_DT_S
        db.add((0, 0, 0), np.zeros((1, 2), np.float32), np.zeros((1, 32), np.uint8), tag=tag)

    class Fake:
        def features(self, gray):
            return np.array([[float(gray[0, 0]), 0]], np.float32), np.zeros((1, 64), np.int8)

    assert xfeat.add_to_map(db, Fake(), [str(run)], log=lambda m: None) == 1
    assert db.xfs[0][0][0, 0] == 100 and db.xfs[1][0][0, 0] == 101 and db.xfs[2] is None


# --- relocalisation from relative poses: a synthetic room seen by the robot's camera

CAM = FloorCamera(np.array([[400.0, 0, 320], [0, 400.0, 180], [0, 0, 1]]), np.zeros(5), 640, pitch_deg=15.0)
CAM_H = 0.27


def room(seed=0, n=3000, n_clutter=1500):
    """Points on the walls of a 10 x 8 m room (x 0..10, y 0..8), 0.05-1.5 m high, and on furniture-like clutter
    (20 boxes of points across the room: walls alone are planes, where a motion is ambiguous), each point with its
    own descriptor."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(0, 36, n)
    xy = np.where(s[:, None] < 10, np.c_[s, np.zeros(n)],
                  np.where(s[:, None] < 18, np.c_[np.full(n, 10.0), s - 10],
                           np.where(s[:, None] < 28, np.c_[38 - s, np.full(n, 8.0)], np.c_[np.zeros(n), 36 - s])))
    boxes = rng.uniform([0.5, 0.5], [9.5, 7.5], (20, 2))
    clutter = boxes[rng.integers(0, 20, n_clutter)] + rng.uniform(-0.3, 0.3, (n_clutter, 2))
    pts = np.r_[np.c_[xy, rng.uniform(0.05, 1.5, n)], np.c_[clutter, rng.uniform(0.05, 0.8, n_clutter)]]
    n += n_clutter
    d = rng.standard_normal((n, 64)).astype(np.float32)
    return pts, xfeat.quantise(d / np.linalg.norm(d, axis=1, keepdims=True))


def project(pts, pose, tilt_deg=0.0):
    """Pixels and visible mask of world points from a camera at pose (x, y, heading), CAM_H high, pitched down by
    CAM.pitch_deg (and rolled by tilt_deg: not a floor motion)."""
    x, y, h = pose
    d = pts[:, :2] - [x, y]
    f, l = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
    lev = np.c_[-(d @ l), -(pts[:, 2] - CAM_H), d @ f]  # level camera frame: x right, y down, z forward
    p = math.radians(CAM.pitch_deg)
    level = np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)], [0, -math.sin(p), math.cos(p)]])
    c = lev @ level  # camera = level^T applied to each row
    if tilt_deg:
        r = math.radians(tilt_deg)
        c = c @ np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    z = c[:, 2]
    px = (CAM.K @ (c / np.maximum(z, 1e-9)[:, None]).T).T[:, :2]
    ok = (z > 0.3) & (px[:, 0] >= 0) & (px[:, 0] < 640) & (px[:, 1] >= 0) & (px[:, 1] < 360)
    return px.astype(np.float32), ok


def features_at(pts, desc, pose, rng, tilt_deg=0.0, n=300, noise_px=0.5):
    px, ok = project(pts, pose, tilt_deg)
    i = np.flatnonzero(ok)
    i = rng.choice(i, min(n, len(i)), replace=False)
    return (px[i] + rng.normal(0, noise_px, (len(i), 2))).astype(np.float32), desc[i]


class Ref:
    """What relocalise_geo needs of a PlaceDB: poses, xfs, retrieve (here: every usable image)."""

    def __init__(self, poses, xfs):
        self.poses, self.xfs = poses, xfs

    def retrieve(self, desc, top_k, mask=None):
        return [i for i in range(len(self.poses)) if mask is None or mask[i]]


def map_ref(pts, desc, rng, tilt_deg=0.0, spots=None):
    """Map images every 1.5 m on a grid inside the room (or at spots), 8 headings each."""
    poses, xfs = [], []
    for x, y in spots or [(x, y) for x in np.arange(1.5, 9.0, 1.5) for y in np.arange(1.5, 7.0, 1.5)]:
        for k in range(8):
            pose = (float(x), float(y), k * math.pi / 4)
            poses.append(pose)
            xfs.append(features_at(pts, desc, pose, rng, tilt_deg))
    return Ref(poses, xfs)


def look(pts, desc, anchor, rng, n=12):
    """A turn in place at anchor: n views every 30 deg (rel = heading relative to the anchor's)."""
    out = []
    for k in range(n):
        rel = k * math.radians(30)
        xf = features_at(pts, desc, (anchor[0], anchor[1], anchor[2] + rel), rng)
        out.append((None, np.zeros((1, 32), np.uint8), rel, xf))
    return out


def drive_views(pts, desc, anchor, rng, n=6):
    """Views along a drive ending at anchor (rel: each camera pose in the anchor's frame, as a retry's)."""
    views = []
    for k in range(n):
        rel = np.array([-0.4 * k, 0.05 * k, -0.25 * k])  # earlier poses behind the anchor, turning
        c, s = math.cos(anchor[2]), math.sin(anchor[2])
        pose = (anchor[0] + c * rel[0] - s * rel[1], anchor[1] + s * rel[0] + c * rel[1], anchor[2] + rel[2])
        views.append((None, np.zeros((1, 32), np.uint8), tuple(rel), features_at(pts, desc, pose, rng)))
    return views


def test_planar_pose_of_a_known_motion():
    rng = np.random.default_rng(3)
    pts, desc = room()
    a, b = (4.0, 3.0, 0.3), (4.8, 3.5, 0.6)  # camera b: 0.94 m away, turned 0.3 rad left
    ka, da = features_at(pts, desc, a, rng)
    kb, db_ = features_at(pts, desc, b, rng)
    i1, i2 = xfeat.mutual_matches(da, db_, 0.82)
    p = georeloc.GeoParams()
    r = georeloc.planar_pose(georeloc.level_points(ka[i1], CAM, 640), georeloc.level_points(kb[i2], CAM, 640),
                             2.0 / 400.0, p)
    yaw, bearing, inliers = r
    assert abs(yaw - 0.3) < math.radians(1.5)
    want = math.atan2(b[1] - a[1], b[0] - a[0]) - a[2]  # direction a -> b in a's frame
    assert abs(georeloc.wrap(bearing - want)) < math.radians(4)
    assert inliers > 0.8 * len(i1)


def test_planar_pose_rejects_a_tilted_camera():
    rng = np.random.default_rng(4)
    pts, desc = room()
    ka, da = features_at(pts, desc, (4.0, 3.0, 0.3), rng)
    kb, db_ = features_at(pts, desc, (4.8, 3.5, 0.6), rng, tilt_deg=12.0)
    i1, i2 = xfeat.mutual_matches(da, db_, 0.82)
    p = georeloc.GeoParams()
    r = georeloc.planar_pose(georeloc.level_points(ka[i1], CAM, 640), georeloc.level_points(kb[i2], CAM, 640),
                             2.0 / 400.0, p)
    assert r is None or r[2] < p.min_inliers  # no floor motion explains the matches: no ray


RAYS = georeloc.GeoParams(solver="rays")


def test_rays_relocalise_between_the_map_images():
    """The look's spot is 0.5-0.8 m from every map image: the rays solver places it where it is (synthetic: exact
    matches all over the image; on real images the rays' directions are noise), heading right."""
    rng = np.random.default_rng(5)
    pts, desc = room()
    ref = map_ref(pts, desc, rng)
    anchor = (3.7, 3.6, 0.4)
    r = georeloc.relocalise_geo(ref, look(pts, desc, anchor, rng), CAM, RAYS)
    assert r.accepted, r.reason
    assert math.hypot(r.pose[0] - anchor[0], r.pose[1] - anchor[1]) < 0.15
    assert abs(math.degrees(georeloc.wrap(r.pose[2] - anchor[2]))) < 3


def test_snap_puts_a_look_at_the_nearby_map_spot_heading_right():
    """The default solver: the look 0.15 m from a map spot (the others 3 m away or more) -> placed at that spot,
    heading from the yaws. (On the dense grid every spot matches about equally: synthetic clutter, no nearest.)"""
    rng = np.random.default_rng(5)
    pts, desc = room()
    ref = map_ref(pts, desc, rng, spots=[(4.5, 3.0), (1.5, 1.5), (7.5, 6.0)])
    anchor = (4.6, 3.1, 0.4)  # map spot (4.5, 3.0)
    r = georeloc.relocalise_geo(ref, look(pts, desc, anchor, rng), CAM)
    assert r.accepted, r.reason
    assert math.hypot(r.pose[0] - 4.5, r.pose[1] - 3.0) < 0.05
    assert abs(math.degrees(georeloc.wrap(r.pose[2] - anchor[2]))) < 3


def test_snap_counts_distinct_views_and_reports_the_other_place():
    """Votes (ray origins): 3 views at one place (one of them twice), 2 at another 3 m away."""
    def ray(x, y, vi, h=0.0):
        return (h, x, y, 1.0, 0.0, vi, vi, 50)

    rays = [ray(1.0, 1.0, 0), ray(1.2, 1.1, 1), ray(0.9, 1.3, 2), ray(1.1, 0.9, 2), ray(4.0, 1.0, 3), ray(4.1, 1.0, 4)]
    pose, sup, second = georeloc.solve_snap(rays, georeloc.GeoParams())
    assert len({r[5] for r in sup}) == 3 and second == 2
    assert abs(pose[0] - 1.05) < 1e-9 and abs(pose[1] - 1.05) < 1e-9


def test_relocalise_while_driving_views_placed_by_odometry():
    """A retry (rays solver): views along a drive, rel = each camera pose in the anchor's frame."""
    rng = np.random.default_rng(6)
    pts, desc = room()
    ref = map_ref(pts, desc, rng)
    anchor = np.array([5.2, 4.1, 2.0])
    r = georeloc.relocalise_geo(ref, drive_views(pts, desc, anchor, rng), CAM, RAYS)
    assert r.accepted, r.reason
    assert math.hypot(r.pose[0] - anchor[0], r.pose[1] - anchor[1]) < 0.2
    assert abs(math.degrees(georeloc.wrap(r.pose[2] - anchor[2]))) < 3


def rays_to(spots, robot, heading=0.3):
    """Rays (as view_rays) of one view per map spot, each from the spot towards the robot: u = from robot to spot."""
    out = []
    for vi, (qx, qy) in enumerate(spots):
        d = math.hypot(qx - robot[0], qy - robot[1])
        out.append((heading, qx, qy, (qx - robot[0]) / d, (qy - robot[1]) / d, vi, vi, 50))
    return out


def test_rays_from_one_map_spot_are_not_a_place():
    """A map look (all its images at one pose) matched by 4 views: the rays all start at that spot and meet only
    there, whatever the robot's distance: no place (robot run 2026-11-25: placements 1-2 m off)."""
    spot = (3.0, 2.3)
    robot_dirs = [(4.5, 2.3), (3.0, 4.0), (1.8, 1.0), (4.2, 3.4)]  # each view sees the spot from another side
    rays = [(0.3, spot[0], spot[1], (spot[0] - x) / math.hypot(spot[0] - x, spot[1] - y),
             (spot[1] - y) / math.hypot(spot[0] - x, spot[1] - y), vi, vi, 50) for vi, (x, y) in enumerate(robot_dirs)]
    pose, sup, _ = georeloc.solve_rays(rays, georeloc.GeoParams())
    assert pose is None and sup == []


def test_a_spots_rays_and_one_crossing_ray_are_not_a_place():
    """Rays of random directions from one spot (their origins all "meet" there) and one ray from another spot
    through it: the near rays do not count, one ray is not a place."""
    spot = (5.6, 2.9)
    rays = [(0.0, spot[0], spot[1], math.cos(t), math.sin(t), vi, vi, 50)
            for vi, t in enumerate(np.radians([-137, -8, -103, -146, 10]))]
    rays += rays_to([(6.1, 3.7)], (5.6, 2.9))[:1]
    rays[-1] = rays[-1][:5] + (9, 9, 50)
    pose, _, _ = georeloc.solve_rays(rays, georeloc.GeoParams())
    assert pose is None


def test_rays_from_distinct_map_spots_meet_at_the_robot():
    robot = (2.0, 1.0)
    pose, sup, _ = georeloc.solve_rays(rays_to([(3.5, 1.2), (2.4, 2.8), (0.8, 2.5)], robot), georeloc.GeoParams())
    assert pose is not None and len(sup) == 3
    assert math.hypot(pose[0] - robot[0], pose[1] - robot[1]) < 0.01


def test_no_place_when_the_map_never_saw_it():
    """Views of another room: no match, not accepted."""
    rng = np.random.default_rng(7)
    pts, desc = room(0)
    other_pts, other_desc = room(1)
    r = georeloc.relocalise_geo(map_ref(pts, desc, rng), look(other_pts, other_desc, (5.0, 4.0, 0.0), rng), CAM)
    assert not r.accepted and r.cluster == 0


def test_the_orb_votes_ignore_a_views_xfeat():
    """relocalise_views takes the 4-item views of a geo look (its XFeat features unused)."""
    rng = np.random.default_rng(8)
    img = rng.integers(0, 255, (360, 640), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    kp, d = orb_features(img)
    vocab = Vocabulary(d[:16].copy())
    db = PlaceDB(vocab)
    db.add((1.0, 2.0, 0.5), kp, d)
    r = relocalise_views(db, [(kp, d, 0.0, None)] * 4)
    assert r.votes == 4


# --- structure-based: the map images' landmarks, each view's pose by planar PnP

# the synthetic camera's attitude (PlaceDB.atts): 'up' in the camera frame for CAM.pitch_deg down, CAM_H high,
# at the base pose (no offset)
P_RAD = math.radians(CAM.pitch_deg)
ATT = np.array([0.0, -math.cos(P_RAD), -math.sin(P_RAD), CAM_H, 0.0, 0.0])


class LmRef(Ref):
    """Ref with what the landmarks and the PnP need: atts, lms, len."""

    def __init__(self, poses, xfs, idx):
        super().__init__(poses, xfs)
        self.idx = idx  # the true world point of each keypoint (test only)
        self.atts = [ATT] * len(poses)
        self.lms = [None] * len(poses)

    def __len__(self):
        return len(self.poses)

    @property
    def has_landmarks(self):
        return any(lm is not None for lm in self.lms)


def features_idx(pts, desc, pose, rng, n=300, noise_px=0.5):
    """features_at, with the index of each keypoint's world point."""
    px, ok = project(pts, pose)
    i = rng.choice(np.flatnonzero(ok), min(n, int(ok.sum())), replace=False)
    return (px[i] + rng.normal(0, noise_px, (len(i), 2))).astype(np.float32), desc[i], i


def lm_map(pts, desc, rng):
    """Map images every 1.5 m (8 headings each), their landmarks built."""
    poses, xfs, idx = [], [], []
    for x in np.arange(1.5, 9.0, 1.5):
        for y in np.arange(1.5, 7.0, 1.5):
            for k in range(8):
                pose = (float(x), float(y), k * math.pi / 4)
                kp, d, i = features_idx(pts, desc, pose, rng)
                poses.append(pose)
                xfs.append((kp, d))
                idx.append(i)
    ref = LmRef(poses, xfs, idx)
    georeloc.build_landmarks(ref, CAM, georeloc.GeoParams(lm_max_b=2.2))  # the grid's diagonal neighbours too
    return ref


def test_landmarks_are_the_world_points():
    """Each map image's keypoints triangulated with its neighbours (known poses): the landmarks are the true
    points (0.5 px noise)."""
    pts, desc = room()
    ref = lm_map(pts, desc, np.random.default_rng(10))
    err = np.concatenate([np.linalg.norm(lm - pts[i], axis=1)[np.isfinite(lm[:, 0])]
                          for lm, i in zip(ref.lms, ref.idx)])
    assert len(err) > 20 * len(ref.lms) and np.median(err) < 0.03 and np.percentile(err, 95) < 0.15


@pytest.mark.parametrize("coarse_deg", [0.0, 4.0])
def test_planar_pnp_recovers_the_camera_with_half_outliers(coarse_deg):
    """Every heading on the 1 deg grid, or the coarse-to-fine search (4 deg, then 1 deg around the best)."""
    rng = np.random.default_rng(11)
    pts, _ = room()
    truth = (4.3, 3.1, 0.7)
    px, ok = project(pts, truth)
    i = rng.choice(np.flatnonzero(ok), 60, replace=False)
    n = georeloc.level_points_att(px[i], CAM, 640, ATT)
    n[30:] += rng.uniform(-0.3, 0.3, (30, 2))                       # half wrong matches
    r = georeloc.planar_pnp(n, pts[i], CAM_H, georeloc.GeoParams(pnp_coarse_deg=coarse_deg), 400.0)
    (x, y, h), inl = r
    assert math.hypot(x - truth[0], y - truth[1]) < 0.01 and abs(math.degrees(h - truth[2])) < 0.1
    assert inl[:30].all() and inl[30:].sum() <= 2


def test_pnp_relocalises_a_look_between_the_map_images():
    """The look 0.5-0.8 m from every map image (the snap would put it on one): placed where it is."""
    rng = np.random.default_rng(12)
    pts, desc = room()
    ref = lm_map(pts, desc, rng)
    anchor = (3.7, 3.6, 0.4)
    views = [(*v, ATT) for v in look(pts, desc, anchor, rng)]
    r = georeloc.relocalise_geo(ref, views, CAM)
    assert r.accepted, r.reason
    assert math.hypot(r.pose[0] - anchor[0], r.pose[1] - anchor[1]) < 0.05
    assert abs(math.degrees(georeloc.wrap(r.pose[2] - anchor[2]))) < 0.5
    assert r.cluster == r.votes == 3  # stopped once 3 views agreed (pnp_stop_views): the other 9 not matched
    full = georeloc.relocalise_geo(ref, views, CAM, georeloc.GeoParams(pnp_stop_views=0))
    assert full.cluster >= 6 and math.hypot(full.pose[0] - r.pose[0], full.pose[1] - r.pose[1]) < 0.05
    # featureless views (too few ORB keypoints) are not matched at all
    blank = [(np.zeros((50, 2), np.float32), *v[1:]) for v in views]
    assert georeloc.view_pnp(ref, blank[0], CAM, georeloc.GeoParams()) is None
    assert georeloc.view_pnp(ref, blank[0], CAM, georeloc.GeoParams(view_min_orb=0)) is not None
    # views without their attitude, or a map without landmarks: the snap
    snap = georeloc.relocalise_geo(ref, [v[:4] for v in views], CAM)
    assert snap.reason.startswith("ok") and math.hypot(snap.pose[0] - anchor[0], snap.pose[1] - anchor[1]) > 0.3


def test_map_keeps_attitudes_and_landmarks_and_moves_them(tmp_path, vocab):
    db = PlaceDB(vocab)
    kp, d = np.zeros((3, 2), np.float32), np.zeros((3, 32), np.uint8)
    lm = np.array([[1.0, 0.0, 0.5], [np.nan] * 3, [2.0, 1.0, 0.2]], np.float32)
    db.add((0, 0, 0), kp, d, xf=xf_of(3, 0), att=ATT, lm=lm)
    db.add((1, 0, 0), kp, d, xf=xf_of(2, 1))                      # no attitude, no landmarks
    db.add((2, 0, 0), kp, d)                                       # no features at all
    m = mapstore.SavedMap([], np.zeros((0, 3)), db, {})
    mapstore.save(str(tmp_path / "m.npz"), m)
    back = mapstore.load(str(tmp_path / "m.npz"), vocab).places
    assert np.allclose(back.atts[0], ATT) and back.atts[1] is None and back.atts[2] is None
    np.testing.assert_array_equal(back.lms[0], lm)
    assert back.lms[1] is None and back.has_landmarks
    moved = PlaceDB(vocab)
    moved.extend(back, (1.0, 2.0, math.pi / 2))                    # landmarks are map points: moved with T
    np.testing.assert_allclose(moved.lms[0][0], [1.0, 3.0, 0.5], atol=1e-6)
