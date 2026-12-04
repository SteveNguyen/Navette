"""Persistent maps (docs/SLAM.md, version 2, item 2): one file per home.

A saved map holds what relocalisation and later sessions need, in the map frame:
- the submaps: kind, map pose of the anchor, obstacle points and observed cell centres (anchor frame), the
  time of their first frame (diagnostics);
- the place database (navette.slam.places.PlaceDB): keyframe image poses, ORB keypoints and descriptors (the
  histograms are rebuilt from the vocabulary at load, so a map does not depend on a vocabulary file's copy);
- meta: format version, vocabulary size, free text (home name, runs merged).
Format: one npz (uncompressed since 2026-11-28; compressed ones still load), written to a temporary file then
renamed (a crash never leaves half a map).
Size: ~60 KB per keyframe image (ORB and XFeat features, landmarks) + the submaps' points: 40 MB for 649 images.

The implementation is navette-runtime's (crates/navette-runtime/src/slam/mapstore.rs), bound in
crates/navette-py/src/slamrt/mapstore.rs.
"""
from navette._core._slam import (  # noqa: F401
    FORMAT, SavedMap, from_frontend, load, save,
)
