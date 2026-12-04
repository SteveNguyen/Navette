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

The implementation is navette-runtime's (crates/navette-runtime/src/slam/xfeat.rs), bound in
crates/navette-py/src/slamrt/xfeat.rs.
"""
from navette._core._slam import (  # noqa: F401
    DESC_DIM, MAX_DT_S, SCALE, XFeat, add_to_map, frame_attitudes, keypoints, mutual_matches, quantise, sample,
)


def main(argv=None):
    import argparse

    from navette import config
    from navette.slam import mapstore
    from navette.slam.places import Vocabulary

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
        from navette.slam.georeloc import build_landmarks
        from navette.slam.places import FloorCamera

        print(f"{build_landmarks(m.places, FloorCamera.from_calib(cfg.adapter['calib']))} landmarks")
    mapstore.save(a.map, m)
    print(f"-> {a.map}")


if __name__ == "__main__":
    main()
