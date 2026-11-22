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


@dataclass
class PlaceResult:
    accepted: bool
    reason: str
    pose: tuple | None = None      # anchor pose (x, y, theta) in the map frame
    votes: int = 0                 # views with a verified candidate
    cluster: int = 0               # votes in the best cluster
    second: int = 0                # votes in the next one
    entries: list = field(default_factory=list)  # database entries of the best cluster's votes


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
    histograms. add() at any time; query() after."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.poses, self.kps, self.descs, self.hists = [], [], [], []
        self._index = None  # (normalised TF-IDF matrix, idf), rebuilt after add()

    def __len__(self):
        return len(self.poses)

    def add(self, pose, kp, desc):
        """pose: (x, y, camera heading rad) of the image in the map frame. Returns the entry index."""
        self.poses.append(tuple(float(v) for v in pose))
        self.kps.append(np.asarray(kp, np.float32))
        self.descs.append(np.asarray(desc, np.uint8))
        self.hists.append(self.vocab.histogram(desc))
        self._index = None
        return len(self.poses) - 1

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
        if not len(self) or len(desc) == 0:
            return []
        m, idf = self._tfidf()
        v = self.vocab.histogram(desc) * idf
        v /= max(float(np.linalg.norm(v)), 1e-9)
        sim = m @ v
        if mask is not None:
            sim = np.where(mask, sim, -np.inf)
        top = [int(i) for i in np.argsort(-sim)[:p.top_k] if np.isfinite(sim[i])]
        out = [(i, verify(kp, desc, self.kps[i], self.descs[i], p)) for i in top]
        return sorted(out, key=lambda e: -e[1])

    def arrays(self):
        """The database as flat arrays (map save): poses (n, 3), counts (n,), keypoints (sum, 2), descriptors
        (sum, 32)."""
        counts = np.array([len(k) for k in self.kps], np.int64)
        return dict(place_poses=np.array(self.poses, float).reshape(-1, 3), place_counts=counts,
                    place_kps=np.vstack(self.kps) if len(self) else np.zeros((0, 2), np.float32),
                    place_descs=np.vstack(self.descs) if len(self) else np.zeros((0, DESC_BYTES), np.uint8))

    @classmethod
    def from_arrays(cls, vocab, a):
        db = cls(vocab)
        start = 0
        for pose, n in zip(a["place_poses"], a["place_counts"]):
            db.add(pose, a["place_kps"][start:start + n], a["place_descs"][start:start + n])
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


def relocalise_views(db, views, p=None, mask=None):
    """views: [(keypoints, descriptors, camera heading relative to the look's anchor (rad))]. The anchor pose in
    the map frame (see the module docstring), or not accepted."""
    p = p or PlaceParams()
    votes = []
    for kp, desc, rel in views:
        cands = db.query(kp, desc, p, mask)
        if not cands or cands[0][1] < p.min_inliers:
            continue
        e, n = cands[0]
        x, y, cam = db.poses[e]
        votes.append((x, y, wrap(cam - rel), float(n), e))
    best, second = cluster_votes(votes, p)
    res = PlaceResult(False, "", votes=len(votes), cluster=len(best), second=second,
                      entries=[v[4] for v in best])
    if len(best) < p.min_votes:
        res.reason = f"{len(best)} agreeing views < {p.min_votes}"
        return res
    if len(best) <= second:
        res.reason = f"ambiguous: {len(best)} vs {second} views"
        return res
    w = np.array([v[3] for v in best])
    res.pose = (float(np.average([v[0] for v in best], weights=w)), float(np.average([v[1] for v in best], weights=w)),
                float(math.atan2(np.average([math.sin(v[2]) for v in best], weights=w),
                                 np.average([math.cos(v[2]) for v in best], weights=w))))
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
