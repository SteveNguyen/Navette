"""Place recognition (navette.slam.places), relocalisation (navette.slam.reloc) and map files
(navette.slam.mapstore), on synthetic images and points: no recorded run needed."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from navette.slam import mapstore  # noqa: E402
from navette.slam.frontend import Submap  # noqa: E402
from navette.slam.places import (FloorCamera, PlaceDB, PlaceParams, Vocabulary, cluster_votes,  # noqa: E402
                                 floor_relpose, orb_features, relocalise_views, train_vocabulary, verify)
from navette.slam.metrics import compose  # noqa: E402
from navette.slam.reloc import local, map_layers, relocalise  # noqa: E402


def scene(seed, w=640, h=360):
    """A textured synthetic image: blurred random noise (distinctive corners: flat shapes alone give the same
    corner patches in every image, which then match across scenes) with random shapes on it."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), 2.0)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    for _ in range(30):
        c = int(rng.integers(0, 255))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        k = rng.integers(3)
        if k == 0:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 80)), y + int(rng.integers(10, 80))), c, -1)
        elif k == 1:
            cv2.circle(img, (x, y), int(rng.integers(5, 40)), c, -1)
        else:
            cv2.line(img, (x, y), (int(rng.integers(0, w)), int(rng.integers(0, h))), c, 3)
    return img


def moved(img, dx=12, dy=6, deg=3, seed=0):
    """The same scene from a slightly different viewpoint (shift + rotation) with sensor noise."""
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    m[:, 2] += (dx, dy)
    out = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    noise = np.random.default_rng(seed).normal(0, 4, out.shape)
    return np.clip(out + noise, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def vocab():
    d = np.vstack([orb_features(scene(s))[1] for s in range(100, 110)])
    return Vocabulary(train_vocabulary(d, k=64, iters=5))


@pytest.fixture(scope="module")
def db(vocab):
    """Six places; place k's image at (k, 0) m, camera heading k x 30 deg."""
    db = PlaceDB(vocab)
    for k in range(6):
        kp, d = orb_features(scene(k))
        db.add((float(k), 0.0, math.radians(30 * k)), kp, d)
    return db


def test_vocabulary_is_binary_and_saved(tmp_path, vocab):
    assert vocab.words.shape == (64, 32) and vocab.words.dtype == np.uint8
    vocab.save(str(tmp_path / "v.npz"))
    v2 = Vocabulary.load(str(tmp_path / "v.npz"))
    assert np.array_equal(v2.words, vocab.words)
    h = vocab.histogram(orb_features(scene(1))[1])
    assert h.shape == (64,) and h.sum() > 100


def test_verify_tells_the_same_scene_from_another():
    a = orb_features(scene(1))
    assert verify(*a, *orb_features(moved(scene(1)))) >= 60
    assert verify(*a, *orb_features(scene(2))) < 30


def test_query_finds_the_place_first(db):
    for k in range(6):
        kp, d = orb_features(moved(scene(k), seed=k))
        cands = db.query(kp, d)
        assert cands[0][0] == k and cands[0][1] >= 60
    kp, d = orb_features(moved(scene(3)))
    mask = np.ones(len(db), bool)
    mask[3] = False  # place 3 excluded: whatever comes first is weak
    assert db.query(kp, d, mask=mask)[0][1] < PlaceParams().min_inliers


def test_votes_give_the_anchor_pose(db):
    """A look of 4 views (cameras at +0, +30, +60, +90 deg from the anchor) whose views are places 1..4: each
    place k sits at camera heading 30 k, so the anchor heading is 30 k - 30 (k - 1) = 30 deg... for all views;
    their positions differ by up to 3 m: one cluster needs them within cluster_m, so test with a wide one."""
    views = [(*orb_features(moved(scene(k), seed=k)), math.radians(30 * (k - 1))) for k in (1, 2, 3, 4)]
    p = PlaceParams(cluster_m=5.0, min_votes=4)
    r = relocalise_views(db, views, p)
    assert r.accepted and r.cluster == 4
    assert abs(math.degrees(r.pose[2]) - 30) < 1e-6 and 1.0 < r.pose[0] < 4.0
    # the default cluster (1 m): views 3 m apart are not one place -> not enough agreeing views
    r = relocalise_views(db, views)
    assert not r.accepted and "agreeing" in r.reason


def test_cluster_votes_and_ambiguity():
    a = [(0.0, 0.0, 0.0, 50.0, 0), (0.3, 0.1, 0.1, 40.0, 1), (0.2, -0.2, -0.1, 40.0, 2)]
    b = [(5.0, 5.0, 2.0, 60.0, 3), (5.2, 5.0, 2.1, 60.0, 4)]
    best, second = cluster_votes(a + b)
    assert len(best) == 3 and second == 2
    best, second = cluster_votes(a[:2] + b)
    assert len(best) == 2 and second == 2      # a tie: relocalise_views calls it ambiguous


def test_place_db_arrays_round_trip(db, vocab):
    db2 = PlaceDB.from_arrays(vocab, db.arrays())
    assert len(db2) == len(db) and db2.poses == db.poses
    assert all(np.array_equal(a, b) for a, b in zip(db2.descs, db.descs))
    assert all(np.array_equal(a, b) for a, b in zip(db2.hists, db.hists))


def room(n=400, seed=0):
    """Obstacle points of an L-shaped room with a few pieces of furniture (map frame), and observed cells."""
    rng = np.random.default_rng(seed)
    walls = [((0, 0), (5, 0)), ((5, 0), (5, 3)), ((5, 3), (2, 3)), ((2, 3), (2, 5)), ((2, 5), (0, 5)), ((0, 5), (0, 0)),
             ((1, 1), (1.6, 1)), ((3.5, 1.5), (3.5, 2.2)), ((0.5, 3.8), (1.2, 3.8))]
    pts = []
    for (x0, y0), (x1, y1) in walls:
        t = rng.random(n // len(walls))
        pts.append(np.column_stack([x0 + t * (x1 - x0), y0 + t * (y1 - y0)]))
    pts = np.vstack(pts)
    gx, gy = np.meshgrid(np.arange(0, 5, 0.05), np.arange(0, 5, 0.05))
    obs = np.column_stack([gx.ravel(), gy.ravel()])
    obs = obs[~((obs[:, 0] > 2) & (obs[:, 1] > 3))]
    return pts, obs


def to_anchor(points, pose):
    """Map-frame points seen from an anchor at pose: in the anchor frame."""
    x, y, t = pose
    d = points - (x, y)
    c, s = math.cos(t), math.sin(t)
    return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])


def test_local_scan_refinement_recovers_an_offset():
    pts, obs = room()
    truth = (1.5, 1.8, math.radians(20))
    near = pts[np.hypot(pts[:, 0] - truth[0], pts[:, 1] - truth[1]) < 2.5]
    q = to_anchor(near, truth)
    r = local(pts, obs, q, (truth[0] + 0.3, truth[1] - 0.2, truth[2] + math.radians(10)))
    assert math.hypot(r.pose[0] - truth[0], r.pose[1] - truth[1]) < 0.06
    assert abs(math.degrees(r.pose[2] - truth[2])) < 2


def test_local_fit_with_the_anchor_far_from_its_points():
    """A chunk's anchor (its odometry origin) 12 m from its points; the guess places the points 0.3 m and 8 deg
    off (turned about their centre, as an image placement errs where the robot is). The search turns the points
    about their centre: about the anchor, undoing the 8 deg needs a ~1.7 m shift, out of the 0.8 m window
    (robot run 2026-11-25: fits slid 2 m)."""
    pts, obs = room()
    anchor = np.array([-9.0, -7.0, math.radians(35)])
    near = pts[np.hypot(pts[:, 0] - 2.5, pts[:, 1] - 2.0) < 2.5]
    q = to_anchor(near, anchor)
    centre = np.r_[near.mean(0), 0.0]
    # the guess: the truth turned 8 deg about the points' centre, then shifted (0.3, -0.2)
    turn = compose(np.array([[*centre[:2], math.radians(8)]]), compose(-centre[None] * [1, 1, 0], anchor[None]))[0]
    guess = (turn[0] + 0.3, turn[1] - 0.2, turn[2])
    r = local(pts, obs, q, guess)
    assert r.pose is not None and abs(math.degrees(r.pose[2] - anchor[2])) < 1
    c = q.mean(0)  # where the points' centre lands, fitted vs true
    placed = [r.pose[0] + math.cos(r.pose[2]) * c[0] - math.sin(r.pose[2]) * c[1],
              r.pose[1] + math.sin(r.pose[2]) * c[0] + math.cos(r.pose[2]) * c[1]]
    assert math.hypot(placed[0] - near[:, 0].mean(), placed[1] - near[:, 1].mean()) < 0.06


def test_relocalise_takes_the_image_vote_and_rejects_without_one(db, monkeypatch):
    from navette.slam import places as pl

    pts, obs = room()
    voted = pl.PlaceResult(True, "ok", (1.5, 1.8, 0.3), votes=5, cluster=5)
    monkeypatch.setattr(pl, "relocalise_views", lambda *a, **k: voted)
    r = relocalise(db, [], pts, obs, None)
    assert r.accepted and r.source == "images" and r.pose == voted.pose
    monkeypatch.setattr(pl, "relocalise_views", lambda *a, **k: pl.PlaceResult(False, "1 agreeing views < 4"))
    r = relocalise(db, [], pts, obs, None)
    assert not r.accepted and r.reason.startswith("images:")


def test_map_file_round_trip(tmp_path, db, vocab):
    rng = np.random.default_rng(1)
    subs = [Submap(index=k, kind=("spin" if k % 2 else "travel"), first=0, anchor_odom=(0.0, 0.0, 0.0), last=1,
                   points=rng.random((20 + k, 2)), observed=rng.random((50 + k, 2))) for k in range(3)]
    poses = np.array([[0, 0, 0], [1, 0, 0.5], [2, 1, -0.5]], float)
    path = str(tmp_path / "home.npz")
    mapstore.save(path, mapstore.SavedMap(subs, poses, db, {"home": "test"}))
    m = mapstore.load(path, vocab)
    assert m.meta == {"home": "test"} and np.allclose(m.poses, poses)
    assert [s.kind for s in m.submaps] == [s.kind for s in subs]
    assert all(np.allclose(a.points, b.points) and np.allclose(a.observed, b.observed)
               for a, b in zip(m.submaps, subs))
    assert len(m.places) == len(db) and m.places.poses == db.poses
    assert mapstore.load(path).places is None     # no vocabulary: submaps only
    with pytest.raises(ValueError, match="vocabulary"):
        mapstore.load(path, Vocabulary(vocab.words[:10]))
    pts, obs = map_layers(m.submaps, m.poses)
    assert len(pts) == sum(len(s.points) for s in subs)


def project(points, cam_pose, h, pitch, K):
    """Pixels of world points (x fwd, y left, z up) in a camera at (x, y, yaw) and height h, pitched down."""
    x, y, yaw = cam_pose
    c, s = math.cos(yaw), math.sin(yaw)
    d = points - (x, y, h)
    lv = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]])  # level frame
    right, down = np.array([0, -1.0, 0]), np.array([-math.sin(pitch), 0, -math.cos(pitch)])
    fwd = np.array([math.cos(pitch), 0, -math.sin(pitch)])
    cam = np.column_stack([lv @ right, lv @ down, lv @ fwd])
    uv = (K @ (cam / cam[:, 2:3]).T).T[:, :2]
    return uv, cam[:, 2]


def test_floor_relpose_recovers_a_metric_motion():
    """Floor points seen by two cameras 0.27 m high, pitched 15 deg down; the second 0.22 m ahead, 0.08 m to the
    left, turned 9 deg left. Descriptors: one random 32-byte code per point (exact matches)."""
    rng = np.random.default_rng(3)
    K = np.array([[400.0, 0, 320], [0, 400.0, 180], [0, 0, 1]])
    cam = FloorCamera(K, np.zeros(5), 640, pitch_deg=15.0, height_m=0.27, min_inliers=30)
    pts = np.column_stack([rng.uniform(0.4, 2.5, 300), rng.uniform(-1.0, 1.0, 300), np.zeros(300)])
    a, za = project(pts, (0.0, 0.0, 0.0), 0.27, math.radians(15), K)
    b, zb = project(pts, (0.22, 0.08, math.radians(9)), 0.27, math.radians(15), K)
    inside = [(u[:, 0] > 0) & (u[:, 0] < 640) & (u[:, 1] > 0) & (u[:, 1] < 360) for u in (a, b)]
    ok = (za > 0) & (zb > 0) & inside[0] & inside[1]
    desc = rng.integers(0, 256, (len(pts), 32), dtype=np.uint8)
    r = floor_relpose(a[ok].astype(np.float32), desc[ok], b[ok].astype(np.float32), desc[ok], cam)
    assert r is not None and r[3] >= 100
    fw, lf, yaw, _ = r
    assert abs(fw - 0.22) < 0.01 and abs(lf - 0.08) < 0.01 and abs(math.degrees(yaw) - 9) < 0.3


class VoteDB:
    """A database whose query answers per view a preset (entry, inliers): the voting logic alone."""

    def __init__(self, poses, answers):
        self.poses, self.answers, self.n = poses, answers, 0

    def query(self, kp, desc, p=None, mask=None):
        a = self.answers[self.n]
        self.n += 1
        return [a] if a is not None else []


def views(n):
    return [(np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8), 0.0) for _ in range(n)]


def test_vote_margin_and_median_pose():
    # entries 0-3 at one place (headings 0, 0.05, 0.1, 0.6 rad: one stray), 4-5 at another
    poses = [(1.0, 2.0, 0.0), (1.1, 2.0, 0.05), (0.9, 2.1, 0.1), (1.0, 1.9, 0.38), (5.0, 5.0, 2.0), (5.1, 5.0, 2.0)]
    ok = relocalise_views(VoteDB(poses, [(0, 50), (1, 50), (2, 50), (3, 50), (4, 50), None]), views(6))
    assert ok.accepted and ok.cluster == 4 and ok.second == 1
    assert abs(ok.pose[0] - 1.0) < 0.06 and abs(ok.pose[1] - 2.0) < 0.06
    assert abs(ok.pose[2] - 0.075) < 0.03            # the median heading, not pulled by the 0.38 rad vote
    assert len(ok.all_votes) == 5
    amb = relocalise_views(VoteDB(poses, [(0, 50), (1, 50), (2, 50), (3, 50), (4, 50), (5, 50)]), views(6))
    assert not amb.accepted and "ambiguous" in amb.reason and amb.cluster == 4 and amb.second == 2


def test_views_taken_while_driving_vote_for_the_anchor():
    """rel as a full pose: views along a driven path (odometry poses relative to the newest, the anchor) each
    vote for the anchor's map pose."""
    from navette.slam.metrics import compose, inverse

    A = np.array([2.0, 1.0, 0.7])                                   # the anchor in the map
    rels = [(-1.5, 0.2, -0.3), (-1.0, 0.1, -0.1), (-0.5, 0.0, 0.2), (0.0, 0.0, 0.0)]
    poses = [tuple(compose(A[None], np.array([r]))[0]) for r in rels]  # each view's camera in the map
    kp, d = np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8)
    r = relocalise_views(VoteDB(poses, [(k, 50) for k in range(4)]), [(kp, d, rel) for rel in rels])
    assert r.accepted and r.cluster == 4
    assert np.allclose(r.pose, A, atol=1e-9)
    assert np.allclose(compose(inverse(A[None]), np.array([poses[0]]))[0], rels[0])


def test_extend_moves_entries_and_keeps_histograms(db, vocab):
    d2 = PlaceDB(vocab)
    d2.extend(db, (1.0, 2.0, math.pi / 2))
    x, y, h = db.poses[1]   # (1, 0, 30 deg)
    assert np.allclose(d2.poses[1], (1.0 - y, 2.0 + x, h + math.pi / 2))
    assert all(a is b for a, b in zip(d2.hists, db.hists))

