"""Place recognition from camera images (docs/SLAM.md, version 2): ORB features, a binary bag-of-words
vocabulary (DBoW-like), TF-IDF retrieval, geometric verification, and multi-view voting.

Why images: a floor scan (obstacle points within ~2 m of a 180-380 deg turn) does not tell places apart in a
home, its own place often scored lower than a wrong one (offline kidnap tests, 2026-11-22); images do (same
tests: 6 of 11 looks relocalised, all right, median 0.19 m / 6.5 deg; with MIN_VOTES 3, no false one).

- Vocabulary: K binary words (32-byte ORB-like bit patterns, k-majority centres), a word = the nearest by
  Hamming distance. Trained once (`train_vocabulary`), from images that are not a user's home (synthetic
  renders), stored as a small npz.
- PlaceDB: one entry per map keyframe image: the base pose (x, y) and camera heading in the map frame, its ORB
  keypoints and descriptors, its word histogram. query(): TF-IDF cosine over the histograms, the top candidates
  checked by matching descriptors (ratio test) and a RANSAC fundamental matrix: inliers.
- relocalise_views(): several views of one look (each with its camera heading relative to the look's anchor):
  each view's best verified candidate (>= min_inliers) votes for an anchor pose = the candidate's position and
  the heading offset between the two cameras; votes within cluster_m / cluster_deg form a cluster; accepted when
  the largest has >= min_votes and more votes than any other.

Vocabulary file (once; images of anything but a user's home, e.g. floor_seg's synthetic renders):

    python -m navette.slam.places --out VOCAB.npz [--k 1000] [--max-images 2000] IMAGE_DIR [IMAGE_DIR ...]

OpenCV is imported inside the functions (the robot has it; the core does not need it).
CM4 cost (laptop x ~8): ~30 ms per keyframe added, ~2-3 s per relocalisation of 12 views.
"""
import math
from dataclasses import dataclass, field

import numpy as np

N_FEATURES = 500
DESC_BYTES = 32


@dataclass
class PlaceParams:
    top_k: int = 10            # candidates verified per view
    ratio: float = 0.8         # descriptor ratio test
    ransac_px: float = 2.0     # fundamental matrix RANSAC threshold (px)
    min_inliers: int = 30      # a view's candidate counts as a vote from this many inliers
    cluster_m: float = 1.0     # votes of one place: within this distance ...
    cluster_deg: float = 25.0  # ... and heading
    min_votes: int = 4         # an accepted place: at least this many agreeing views. Offline (4 runs, 11 looks of
                               # 12 views, 8 negatives): 2 -> 1 false; 3 -> 5 found, 1 false (3 views agreeing on a
                               # keyframe 1.6 m from the truth: same scene, seen from elsewhere); 4 -> 4 found, 0
                               # false. The real fix: each vote's relative pose from the two views (to do)
    min_margin: float = 2.0    # the best cluster must have MORE than this many times the votes of the next. Robot test
                               # 2026-11-22: a 4 vs 2 vote gave a heading 20 deg off (recomputed offline)


@dataclass
class PlaceResult:
    accepted: bool
    reason: str
    pose: tuple | None = None      # anchor pose (x, y, theta) in the map frame
    votes: int = 0                 # views with a verified candidate
    cluster: int = 0               # votes in the best cluster
    second: int = 0                # votes in the next one
    entries: list = field(default_factory=list)  # database entries of the best cluster's votes
    all_votes: list = field(default_factory=list)  # every vote: (x, y, theta, inliers, entry, view index)


def orb_features(gray, n_features=N_FEATURES):
    """(keypoints (N, 2) float32 px, descriptors (N, 32) uint8) of a grayscale image (N may be 0)."""
    import cv2

    orb = cv2.ORB_create(nfeatures=n_features, scaleFactor=1.2, nlevels=8, fastThreshold=10)
    kp, d = orb.detectAndCompute(gray, None)
    if d is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, DESC_BYTES), np.uint8)
    return np.array([k.pt for k in kp], np.float32), d


def train_vocabulary(descriptors, k=1000, iters=10, seed=0):
    """Binary vocabulary (k, 32) uint8 from ORB descriptors (N, 32) uint8: k-means on the unpacked bits
    (k-means++ start), centres rounded to bits (k-majority)."""
    import cv2

    rng = np.random.default_rng(seed)
    d = descriptors[rng.choice(len(descriptors), min(len(descriptors), 60000), replace=False)]
    x = np.unpackbits(d, axis=1).astype(np.float32)
    cv2.setRNGSeed(seed)
    _, _, centres = cv2.kmeans(x, k, None, (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, iters, 1e-3), 2,
                               cv2.KMEANS_PP_CENTERS)
    return np.packbits(centres >= 0.5, axis=1)


class Vocabulary:
    def __init__(self, words):
        self.words = np.ascontiguousarray(words, np.uint8)
        self.k = len(self.words)
        self._matcher = None

    @classmethod
    def load(cls, path):
        return cls(np.load(path)["words"])

    def save(self, path):
        np.savez_compressed(path, words=self.words)

    def histogram(self, descriptors):
        """Word counts (k,) float32 of the descriptors (nearest word by Hamming distance)."""
        import cv2

        if len(descriptors) == 0:
            return np.zeros(self.k, np.float32)
        if self._matcher is None:
            self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        m = self._matcher.match(descriptors, self.words)
        return np.bincount([x.trainIdx for x in m], minlength=self.k).astype(np.float32)


def verify(kp1, d1, kp2, d2, p=None):
    """Inliers of a RANSAC fundamental matrix over the ratio-test descriptor matches of two images."""
    import cv2

    p = p or PlaceParams()
    if len(d1) < 8 or len(d2) < 8:
        return 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < p.ratio * b.distance]
    if len(good) < 8:
        return 0
    a = np.float32([kp1[g.queryIdx] for g in good])
    b = np.float32([kp2[g.trainIdx] for g in good])
    _, mask = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, p.ransac_px, 0.99)
    return int(mask.sum()) if mask is not None else 0


class PlaceDB:
    """Map keyframe images: pose (x, y, camera heading) in the map frame, ORB keypoints / descriptors, word
    histograms, and optionally XFeat features (navette.slam.xfeat; for navette.slam.georeloc). add() at any time;
    query() after."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.poses, self.kps, self.descs, self.hists, self.tags = [], [], [], [], []
        self.xfs = []       # per entry: (XFeat keypoints (n, 2) float32, descriptors (n, 64) int8), or None
        # per entry: the camera at capture, (6,) float: its 'up' in the camera frame (3; the floor scan's, from the
        # IMU), its height above the floor (m), its horizontal offset from the base pose (forward, left m); or None
        self.atts = []
        self.lms = []       # per entry: world point (n, 3) float32 of each XFeat keypoint (nan: none), or None
        self._index = None  # (normalised TF-IDF matrix, idf), rebuilt after add()

    def __len__(self):
        return len(self.poses)

    @property
    def has_xfeat(self):
        """Every entry has its XFeat features (a map saved before them has none)."""
        return len(self) > 0 and all(x is not None for x in self.xfs)

    @property
    def has_landmarks(self):
        """Some entry has landmarks (navette.slam.georeloc.build_landmarks): the PnP relocalisation can run."""
        return any(lm is not None for lm in self.lms)

    def add(self, pose, kp, desc, tag=float("nan"), hist=None, xf=None, att=None, lm=None):
        """pose: (x, y, camera heading rad) of the image in the map frame; tag: a number to find the image again
        (its capture time); hist: its word histogram if already known; xf: its XFeat (keypoints, descriptors);
        att: its camera at capture (see atts); lm: its landmarks (see lms). Returns the entry index."""
        self.poses.append(tuple(float(v) for v in pose))
        self.kps.append(np.asarray(kp, np.float32))
        self.descs.append(np.asarray(desc, np.uint8))
        self.hists.append(self.vocab.histogram(desc) if hist is None else hist)
        self.tags.append(float(tag))
        self.xfs.append(None if xf is None else (np.asarray(xf[0], np.float32), np.asarray(xf[1], np.int8)))
        self.atts.append(None if att is None else np.asarray(att, float).reshape(6))
        self.lms.append(None if lm is None else np.asarray(lm, np.float32).reshape(-1, 3))
        self._index = None
        return len(self.poses) - 1

    def extend(self, other, T=(0.0, 0.0, 0.0)):
        """Append another database's entries, their poses and landmarks moved by T (map <- its frame); histograms
        reused."""
        c, s = math.cos(T[2]), math.sin(T[2])
        for (x, y, h), kp, d, hist, tag, xf, att, lm in zip(other.poses, other.kps, other.descs, other.hists,
                                                             other.tags, other.xfs, other.atts, other.lms):
            if lm is not None:
                lm = np.c_[T[0] + c * lm[:, 0] - s * lm[:, 1], T[1] + s * lm[:, 0] + c * lm[:, 1], lm[:, 2]]
            self.add((T[0] + c * x - s * y, T[1] + s * x + c * y, h + T[2]), kp, d, tag, hist, xf, att, lm)

    def _tfidf(self):
        if self._index is None:
            h = np.array(self.hists, np.float32).reshape(len(self.hists), self.vocab.k)
            idf = np.log(max(len(h), 1) / np.maximum((h > 0).sum(0), 1)).astype(np.float32)
            m = h * idf
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
            self._index = (m, idf)
        return self._index

    def query(self, kp, desc, p=None, mask=None):
        """[(entry, inliers)] of the top_k entries by TF-IDF similarity (mask: bool (len,) of usable entries),
        best verified first."""
        p = p or PlaceParams()
        top = self.retrieve(desc, p.top_k, mask)
        out = [(i, verify(kp, desc, self.kps[i], self.descs[i], p)) for i in top]
        return sorted(out, key=lambda e: -e[1])

    def retrieve(self, desc, top_k, mask=None):
        """The top_k entries by TF-IDF similarity of the ORB descriptors' words (mask: bool (len,) of usable
        entries), most similar first."""
        if not len(self) or len(desc) == 0:
            return []
        m, idf = self._tfidf()
        v = self.vocab.histogram(desc) * idf
        v /= max(float(np.linalg.norm(v)), 1e-9)
        sim = m @ v
        if mask is not None:
            sim = np.where(mask, sim, -np.inf)
        return [int(i) for i in np.argsort(-sim)[:top_k] if np.isfinite(sim[i])]

    def arrays(self):
        """The database as flat arrays (map save): poses (n, 3), counts (n,), keypoints (sum, 2), descriptors
        (sum, 32)."""
        counts = np.array([len(k) for k in self.kps], np.int64)
        out = dict(place_poses=np.array(self.poses, float).reshape(-1, 3), place_counts=counts,
                   place_kps=np.vstack(self.kps) if len(self) else np.zeros((0, 2), np.float32),
                   place_descs=np.vstack(self.descs) if len(self) else np.zeros((0, DESC_BYTES), np.uint8),
                   place_tags=np.array(self.tags, float))
        if any(x is not None for x in self.xfs):  # XFeat (navette.slam.xfeat): count -1 = none for that entry
            xs = [x for x in self.xfs if x is not None]
            out.update(place_xcounts=np.array([-1 if x is None else len(x[0]) for x in self.xfs], np.int64),
                       place_xkps=np.vstack([x[0] for x in xs]).astype(np.float32),
                       place_xdescs=np.vstack([x[1] for x in xs]).astype(np.int8))
            if self.has_landmarks:  # one row per XFeat keypoint (nan: none), as place_xkps
                out["place_xlms"] = np.vstack([np.full((len(x[0]), 3), np.nan, np.float32) if lm is None else lm
                                               for x, lm in zip(self.xfs, self.lms) if x is not None])
        if any(a is not None for a in self.atts):  # the camera at capture, nan rows: unknown
            out["place_atts"] = np.array([np.full(6, np.nan) if a is None else a for a in self.atts], float)
        return out

    @classmethod
    def from_arrays(cls, vocab, a):
        db = cls(vocab)
        start = xstart = 0
        n_img = len(a["place_poses"])
        tags = a["place_tags"] if "place_tags" in a else np.full(n_img, np.nan)
        xcounts = a["place_xcounts"] if "place_xcounts" in a else np.full(n_img, -1)
        xkps, xdescs = (a["place_xkps"], a["place_xdescs"]) if "place_xcounts" in a else (None, None)
        xlms = a.get("place_xlms")
        atts = a["place_atts"] if "place_atts" in a else np.full((n_img, 6), np.nan)
        for pose, n, tag, xn, att in zip(a["place_poses"], a["place_counts"], tags, xcounts, atts):
            xf = lm = None
            if xn >= 0:
                xf = (xkps[xstart:xstart + xn], xdescs[xstart:xstart + xn])
                if xlms is not None and np.isfinite(xlms[xstart:xstart + xn, 0]).any():
                    lm = xlms[xstart:xstart + xn]
                xstart += int(xn)
            db.add(pose, a["place_kps"][start:start + n], a["place_descs"][start:start + n], tag, xf=xf,
                   att=att if np.isfinite(att).all() else None, lm=lm)
            start += int(n)
        return db


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def cluster_votes(votes, p=None):
    """votes: [(x, y, theta, weight, entry)]. (best cluster, size of the next one): a vote's cluster = the votes
    within cluster_m and cluster_deg of it; the largest wins, the next is the largest among the rest."""
    p = p or PlaceParams()

    def around(a, pool):
        return [b for b in pool if math.hypot(b[0] - a[0], b[1] - a[1]) <= p.cluster_m
                and abs(math.degrees(wrap(b[2] - a[2]))) <= p.cluster_deg]

    best = max((around(a, votes) for a in votes), key=len, default=[])
    rest = [v for v in votes if v not in best]
    second = max((len(around(a, rest)) for a in rest), default=0)
    return best, second


@dataclass
class FloorCamera:
    """What floor_relpose needs of the camera: calibration K, D at calib_width px wide (images may be smaller:
    their pixels are scaled), pitch (deg, down +) and height (m) over the floor at the navigation pose."""
    K: np.ndarray
    D: np.ndarray
    calib_width: int
    pitch_deg: float = 15.0
    height_m: float = 0.273
    min_inliers: int = 30          # floor homography inliers to use the relative pose
    ransac_px: float = 2.5

    @classmethod
    def from_calib(cls, path, **kw):
        import json

        with open(path) as f:
            c = json.load(f)
        return cls(np.array(c["K"], float), np.array(c["D"], float), int(c["image_resolution"][0]), **kw)


def floor_relpose(kp1, d1, kp2, d2, cam, image_width=640, ratio=0.8):
    """Pose of camera 2 relative to camera 1 from the FLOOR plane seen in both (homography of the matches below
    the horizon, decomposed with the floor's known normal and the camera height: metric). Returns (forward m,
    left m, yaw rad (left +), inliers) in camera 1's level frame, or None. Offline (562 revisit pairs of 5 runs):
    solved with >= 30 inliers only when the cameras are < 0.3 m apart (farther, too little common floor for a
    low camera); there, heading error median 1.3 deg (9.3 assuming the same heading), position 0.05 m."""
    import cv2

    if len(d1) < 12 or len(d2) < 12:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < ratio * b.distance]
    if len(good) < 12:
        return None
    sc = cam.calib_width / image_width

    def norm(px):
        return cv2.undistortPoints((np.asarray(px, np.float64) * sc).reshape(-1, 1, 2), cam.K, cam.D).reshape(-1, 2)

    n1, n2 = norm([kp1[g.queryIdx] for g in good]), norm([kp2[g.trainIdx] for g in good])
    p = math.radians(cam.pitch_deg)
    below = (n1[:, 1] > -math.tan(p) + 0.05) & (n2[:, 1] > -math.tan(p) + 0.05)  # below both horizons
    if below.sum() < 12:
        return None
    H, inl = cv2.findHomography(n1[below], n2[below], cv2.RANSAC, cam.ransac_px / (cam.K[0, 0] / sc))
    if H is None or inl.sum() < 12:
        return None
    _, Rs, ts, ns = cv2.decomposeHomographyMat(H, np.eye(3))
    right, fwd, down = np.array([1.0, 0, 0]), np.array([0, -math.sin(p), math.cos(p)]), np.array([0, math.cos(p), math.sin(p)])
    k = max(range(len(ns)), key=lambda i: float(ns[i].ravel() @ down))
    if float(ns[k].ravel() @ down) < 0.9:  # no solution with the floor's normal
        return None
    R, t = Rs[k], ts[k].ravel() * cam.height_m
    c2, f2 = -R.T @ t, R.T @ np.array([0.0, 0.0, 1.0])  # camera 2's centre and axis in camera 1's frame
    return float(c2 @ fwd), float(-(c2 @ right)), math.atan2(-(f2 @ right), f2 @ fwd), int(inl.sum())


def relocalise_views(db, views, p=None, mask=None, camera=None):
    """views: [(keypoints, descriptors, rel)]; rel: the view's camera heading relative to the look's anchor (rad;
    a look: all views from one spot), or its full camera pose (dx, dy, dheading) in the anchor's frame (views
    taken while driving, placed by odometry). The anchor pose in the map frame (see the module docstring), or not
    accepted. camera (FloorCamera): a vote whose floor relative pose solves (>= camera.min_inliers) puts the
    camera there instead of at the keyframe's."""
    p = p or PlaceParams()
    votes = []
    for vi, (kp, desc, rel, *_) in enumerate(views):  # (a 4th item: the view's XFeat features, for georeloc)
        cands = db.query(kp, desc, p, mask)
        if not cands or cands[0][1] < p.min_inliers:
            continue
        e, n = cands[0]
        x, y, cam = db.poses[e]
        if camera is not None:
            r = floor_relpose(db.kps[e], db.descs[e], kp, desc, camera)
            if r is not None and r[3] >= camera.min_inliers:
                fw, lf, yaw, _ = r
                x, y, cam = (x + fw * math.cos(cam) - lf * math.sin(cam), y + fw * math.sin(cam) + lf * math.cos(cam),
                             cam + yaw)
        if np.ndim(rel) == 0:
            votes.append((x, y, wrap(cam - rel), float(n), e, vi))
        else:  # the anchor = this camera pose o rel^-1
            dx, dy, dth = rel
            a = cam - dth
            votes.append((x - dx * math.cos(a) + dy * math.sin(a), y - dx * math.sin(a) - dy * math.cos(a),
                          wrap(a), float(n), e, vi))
    best, second = cluster_votes(votes, p)
    res = PlaceResult(False, "", votes=len(votes), cluster=len(best), second=second,
                      entries=[v[4] for v in best], all_votes=list(votes))
    if len(best) < p.min_votes:
        res.reason = f"{len(best)} agreeing views < {p.min_votes}"
        return res
    if second and len(best) <= p.min_margin * second:
        res.reason = f"ambiguous: {len(best)} vs {second} views (margin {p.min_margin:g}x)"
        return res
    # the cluster's median (robust to a stray vote inside the cluster window): position per axis, heading as the
    # median of the offsets from the circular mean
    h0 = math.atan2(sum(math.sin(v[2]) for v in best), sum(math.cos(v[2]) for v in best))
    res.pose = (float(np.median([v[0] for v in best])), float(np.median([v[1] for v in best])),
                float(wrap(h0 + np.median([wrap(v[2] - h0) for v in best]))))
    res.accepted, res.reason = True, "ok"
    return res


def main(argv=None):
    import argparse
    import glob
    import os

    import cv2

    ap = argparse.ArgumentParser(prog="python -m navette.slam.places", description="train a place vocabulary")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--max-images", type=int, default=2000)
    ap.add_argument("dirs", nargs="+", help="folders of .jpg / .png images (searched recursively)")
    a = ap.parse_args(argv)
    files = sorted(f for d in a.dirs for ext in ("jpg", "png") for f in glob.glob(os.path.join(d, "**", f"*.{ext}"),
                                                                                  recursive=True))
    files = [f for f in files if not os.path.basename(f).rsplit(".", 1)[0].rsplit("_", 1)[-1].isalpha()]  # not masks
    rng = np.random.default_rng(0)
    files = [files[i] for i in sorted(rng.choice(len(files), min(len(files), a.max_images), replace=False))]
    descs = [orb_features(cv2.imread(f, cv2.IMREAD_GRAYSCALE))[1] for f in files]
    d = np.vstack([x for x in descs if len(x)])
    Vocabulary(train_vocabulary(d, a.k)).save(a.out)
    print(f"{a.out}: {a.k} words from {len(d)} descriptors of {len(files)} images")


if __name__ == "__main__":
    main()
