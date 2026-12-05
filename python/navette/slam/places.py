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

The implementation is navette-runtime's (crates/navette-runtime/src/slam/places.rs), bound in
crates/navette-py/src/slamrt/places.rs.
"""
from navette._core._slam import (  # noqa: F401
    DESC_BYTES, N_FEATURES, FloorCamera, PlaceDB, PlaceParams, PlaceResult, Vocabulary, cluster_votes,
    floor_relpose, orb_features, relocalise_views, train_from_images, train_vocabulary, verify, wrap,
)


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
    vocab, n_desc, n_img = train_from_images(files, lambda f: cv2.imread(f, cv2.IMREAD_GRAYSCALE), a.k, a.max_images)
    vocab.save(a.out)
    print(f"{a.out}: {a.k} words from {n_desc} descriptors of {n_img} images")


if __name__ == "__main__":
    main()
