"""XFeat local features (Potje et al., CVPR 2024, github.com/verlab/accelerated_features, Apache-2.0) for the
relocalisation (navette.slam.georeloc.relocalise_geo): lighting-robust where ORB is not (office runs 2026-11-24, a
morning map queried in the afternoon: ORB 8 of 52 looks placed, XFeat 27 (2 wrong), docs/SLAM.md).

The network (the CNN only, exported to ONNX at one input size by the offline script of docs/SLAM.md) runs through
OpenCV's dnn module: no new dependency. Its outputs are turned into keypoints here in numpy as XFeat's
detectAndCompute does: softmax over each 8x8 cell's 64 positions + dustbin, NMS 5x5 above 0.05, score = keypoint
probability x the reliability map, the top_k best; descriptors sampled at the keypoints and L2-normalised.
One difference: descriptors are sampled bilinearly (XFeat: bicubic).

Settings chosen offline (CM4 timings, 2026-11-25): the frame at half width (320 x 180 -> 320 x 160 for the
network: 92 ms on 1 thread, 37 ms on 4; full size 410 / 160 ms), 500 keypoints, descriptors stored as int8
(x 127; no loss measured). A keyframe costs ~0.1 s, its features 500 x (8 + 64) bytes.

Descriptor similarity of two int8 sets: (d1 @ d2.T) / 127^2 (cosine).

A map saved without XFeat features gets them from the recorded frames of the runs that made it (each image found
by its capture time, the place tag, in a run's frames.csv):

    python -m navette.slam.xfeat --robot ROBOT.toml --map MAP.npz RUN_DIR [RUN_DIR ...]
"""
import numpy as np

MAX_DT_S = 0.06  # a map image's tag vs its recorded frame's time (seen: 38 ms constant; frames every ~117 ms)

DESC_DIM = 64
SCALE = 127.0  # int8 descriptors = round(unit descriptor x SCALE)


class XFeat:
    """model: the ONNX file (input "image" 1x1xHxW in [0, 1], outputs "feats", "keypoints", "heatmap"), H and W
    multiples of 32; width: the frame is resized to this width first (keeping its aspect), then to the network's
    size (height down to a multiple of 32, as XFeat's preprocessing)."""

    def __init__(self, model, width=320, top_k=500, threshold=0.05, threads=1):
        import cv2

        self.net = cv2.dnn.readNetFromONNX(model)
        self.width, self.top_k, self.threshold, self.threads = int(width), int(top_k), float(threshold), threads

    def features(self, gray):
        """gray (h, w) uint8 -> keypoints (n, 2) float32 in gray's pixels, descriptors (n, 64) int8; n <= top_k,
        best first."""
        import cv2

        h0, w0 = gray.shape[:2]
        sw, sh = self.width, int(round(h0 * self.width / w0))
        W, H = (sw // 32) * 32, (sh // 32) * 32
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        x = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)[None, None] / 255.0
        n = cv2.getNumThreads()
        cv2.setNumThreads(self.threads)
        try:
            self.net.setInput(x)
            feats, kp_logits, rel = self.net.forward(["feats", "keypoints", "heatmap"])
        finally:
            cv2.setNumThreads(n)
        kps, desc = keypoints(feats[0], kp_logits[0], rel[0, 0], self.top_k, self.threshold)
        kps *= np.float32([w0 / W, h0 / H])  # network pixels -> gray's (XFeat: x rw1, rh1)
        return kps, quantise(desc)


def keypoints(feats, kp_logits, rel, top_k, threshold=0.05):
    """XFeat's sparse extraction from its network outputs at an H x W input: feats (64, H/8, W/8), kp_logits
    (65, H/8, W/8), rel (H/8, W/8). -> keypoints (n, 2) float32 (x, y) in network pixels, unit descriptors (n, 64)
    float32, best score first."""
    import cv2

    c, h, w = kp_logits.shape
    H, W = h * 8, w * 8
    e = np.exp(kp_logits - kp_logits.max(0))
    p = (e / e.sum(0))[:64]
    # 64 channels of a cell -> its 8 x 8 pixels: channel 8 i + j = pixel row i, column j (XFeat get_kpts_heatmap)
    heat = np.ascontiguousarray(p.reshape(8, 8, h, w).transpose(2, 0, 3, 1).reshape(H, W))
    local_max = cv2.dilate(heat, np.ones((5, 5), np.uint8))  # max pool 5x5, stride 1 (XFeat NMS)
    ys, xs = np.nonzero((heat == local_max) & (heat > threshold))
    score = heat[ys, xs] * sample(rel[None], xs, ys, H, W)[:, 0]
    keep = np.argsort(-score, kind="stable")[:top_k]
    keep = keep[score[keep] > 0]
    xs, ys = xs[keep], ys[keep]
    m = feats / np.maximum(np.linalg.norm(feats, axis=0, keepdims=True), 1e-12)  # XFeat: F.normalize(M1, dim=1)
    d = sample(m, xs, ys, H, W)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    return np.c_[xs, ys].astype(np.float32), d.astype(np.float32)


def sample(m, xs, ys, H, W):
    """Bilinear samples (n, C) of m (C, h, w) at input pixels (xs, ys) of an H x W input, as XFeat's
    InterpolateSparse2d: grid = 2 x / (W - 1) - 1 then grid_sample(align_corners=False, zero padding), i.e. map
    coordinate u = x w / (W - 1) - 0.5."""
    C, h, w = m.shape
    u = xs * w / (W - 1) - 0.5
    v = ys * h / (H - 1) - 0.5
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    ax, ay = (u - x0)[:, None], (v - y0)[:, None]
    pad = np.pad(m, ((0, 0), (1, 1), (1, 1)))  # zero padding: a neighbour outside the map counts 0

    def at(yy, xx):
        return pad[:, np.clip(yy, -1, h) + 1, np.clip(xx, -1, w) + 1].T

    return (at(y0, x0) * (1 - ax) * (1 - ay) + at(y0, x0 + 1) * ax * (1 - ay) + at(y0 + 1, x0) * (1 - ax) * ay
            + at(y0 + 1, x0 + 1) * ax * ay)


def quantise(desc):
    """Unit float descriptors -> int8 (x SCALE)."""
    return np.clip(np.round(np.asarray(desc, np.float32) * SCALE), -127, 127).astype(np.int8)


def mutual_matches(d1, d2, min_cos):
    """Mutual nearest neighbours of two int8 descriptor sets with cosine > min_cos -> (i1, i2) index arrays."""
    if len(d1) == 0 or len(d2) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    s = (d1.astype(np.float32) @ d2.astype(np.float32).T) / (SCALE * SCALE)
    m12, m21 = s.argmax(1), s.argmax(0)
    i = np.flatnonzero((m21[m12] == np.arange(len(d1))) & (s[np.arange(len(d1)), m12] > min_cos))
    return i, m12[i]


def frame_attitudes(run):
    """{frame idx: (up in the camera frame (3,), camera height m)} of a recorded run (its steps.csv's attitude
    columns: runs recorded since they exist), or {}."""
    import csv
    import os

    out = {}
    with open(os.path.join(run, "steps.csv")) as f:
        for r in csv.DictReader(f):
            if not r.get("up_x"):
                return {}
            out.setdefault(int(r["frame"]), (np.array([float(r["up_x"]), float(r["up_y"]), float(r["up_z"])]),
                                             float(r["cam_h"])))
    return out


def add_to_map(db, xf, runs, log=print, redo=False, cam_forward=None):
    """XFeat features for the entries of PlaceDB db that have none (redo: all of them, e.g. at another input
    width), from the runs' recorded frames (run folders with frames.csv (idx, t) and frames/<idx:06d>.jpg). With
    cam_forward (the camera's offset ahead of the base pose, m): also each entry's camera attitude (PlaceDB.atts)
    from the frame's steps.csv row. Returns the number of entries still without features."""
    import csv
    import os

    import cv2

    frames = []  # (t, path, run, idx) of every recorded frame
    atts = {}
    for run in runs:
        with open(os.path.join(run, "frames.csv")) as f:
            frames += [(float(r["t"]), os.path.join(run, "frames", f"{int(r['idx']):06d}.jpg"), run, int(r["idx"]))
                       for r in csv.DictReader(f)]
        if cam_forward is not None and os.path.exists(os.path.join(run, "steps.csv")):
            atts[run] = frame_attitudes(run)
    if not frames:
        return sum(x is None for x in db.xfs)
    frames.sort()
    ts = np.array([f[0] for f in frames])
    missing = n_att = 0
    for k, tag in enumerate(db.tags):
        if db.xfs[k] is not None and not redo and (cam_forward is None or db.atts[k] is not None):
            continue
        i = int(np.clip(np.searchsorted(ts, tag), 1, len(ts) - 1))
        i = i - 1 if abs(ts[i - 1] - tag) <= abs(ts[i] - tag) else i
        if abs(ts[i] - tag) > MAX_DT_S:
            missing += db.xfs[k] is None or redo
            continue
        _, path, run, idx = frames[i]
        if db.xfs[k] is None or redo:
            gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                missing += 1
                continue
            db.xfs[k] = xf.features(gray)
        a = atts.get(run, {}).get(idx)
        if a is not None:
            db.atts[k] = np.r_[a[0], a[1], cam_forward, 0.0]
            n_att += 1
    log(f"{len(db) - missing} of {len(db)} map images with XFeat features" +
        (f", {n_att} with their camera attitude" if cam_forward is not None else ""))
    return missing


def main(argv=None):
    import argparse

    from navette_legacy import config
    from navette_legacy.slam import mapstore
    from navette_legacy.slam.places import Vocabulary

    ap = argparse.ArgumentParser(prog="python -m navette.slam.xfeat",
                                 description="add XFeat features (and, with --cam-forward, the camera attitudes and "
                                             "the landmarks) to a saved map from its runs' recordings")
    ap.add_argument("--robot", required=True, help="robot config (its [slam] vocab, xfeat_model, xfeat_width)")
    ap.add_argument("--map", required=True, help="the map (.npz), rewritten in place")
    ap.add_argument("--redo", action="store_true", help="recompute every image's features (another model width)")
    ap.add_argument("--cam-forward", type=float,
                    help="the camera's offset ahead of the base pose, m (Reachy Mini on Poussah: 0.057): adds each "
                         "image's camera attitude from steps.csv and builds the landmarks (PnP relocalisation)")
    ap.add_argument("runs", nargs="+", help="run folders whose frames made the map")
    a = ap.parse_args(argv)
    cfg = config.load(a.robot)
    m = mapstore.load(a.map, Vocabulary.load(cfg.slam.vocab))
    if m.places is None:
        raise SystemExit(f"{a.map}: no images")
    missing = add_to_map(m.places, XFeat(cfg.slam.xfeat_model, width=cfg.slam.xfeat_width, threads=4), a.runs,
                         redo=a.redo, cam_forward=a.cam_forward)
    if missing:
        raise SystemExit(f"{missing} images not found in the runs' frames: map not written")
    if a.cam_forward is not None:
        from navette_legacy.slam.georeloc import build_landmarks
        from navette_legacy.slam.places import FloorCamera

        print(f"{build_landmarks(m.places, FloorCamera.from_calib(cfg.adapter['calib']))} landmarks")
    mapstore.save(a.map, m)
    print(f"-> {a.map}")


if __name__ == "__main__":
    main()
