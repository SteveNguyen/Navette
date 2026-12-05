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
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np

from navette_legacy.slam.frontend import Submap
from navette_legacy.slam.places import PlaceDB

FORMAT = 1


@dataclass
class SavedMap:
    submaps: list                          # frontend.Submap (first / last -1: frames are not kept)
    poses: np.ndarray                      # (n, 3) map pose of each submap's anchor
    places: PlaceDB | None = None
    meta: dict = field(default_factory=dict)
    sub_runs: list | None = None             # per submap: the run that made it ("" unknown: maps before 2026-11-29)

    def runs_of_submaps(self):
        """sub_runs, or "" for each submap when unknown."""
        return list(self.sub_runs) if self.sub_runs is not None else [""] * len(self.submaps)


def from_frontend(fe, places=None, meta=None):
    """The closed submaps of a SlamFrontEnd at their corrected poses (its graph's nodes)."""
    nodes = np.array(fe.graph.poses(), float)
    subs = [s for s in fe.submaps if s.points is not None]
    return SavedMap(subs, nodes[[s.index for s in subs]].reshape(-1, 3), places, dict(meta or {}))


def save(path, m):
    counts = np.array([[len(s.points), len(s.observed) if s.observed is not None else 0] for s in m.submaps],
                      np.int64).reshape(-1, 2)
    arrays = dict(
        format=np.array(FORMAT),
        meta=np.array(json.dumps(m.meta)),
        sub_kind=np.array([s.kind for s in m.submaps]),
        sub_run=np.array(m.runs_of_submaps(), dtype=str),
        sub_pose=np.asarray(m.poses, float).reshape(-1, 3),
        sub_counts=counts,
        sub_points=np.vstack([s.points for s in m.submaps]) if m.submaps else np.zeros((0, 2)),
        sub_observed=np.vstack([s.observed for s in m.submaps if s.observed is not None and len(s.observed)])
        if counts[:, 1].sum() else np.zeros((0, 2)),
    )
    if m.places is not None:
        arrays.update(m.places.arrays())
        arrays["vocab_k"] = np.array(m.places.vocab.k)
    tmp = path + ".tmp.npz"
    # not compressed: robot 1, 2026-11-28, 649 images: zlib took 11.6 s on the CM4 (most of a save) for 40 -> 29 MB;
    # uncompressed 0.23 s. A compressed map (written before) loads the same.
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load(path, vocab=None):
    """The saved map; vocab (places.Vocabulary): needed to load its place database (else places is None)."""
    # every array read once: an NpzFile decompresses an array again at each a[key], and the loops below (and
    # PlaceDB.from_arrays) slice them per submap / image (a 4 MB map took 16 s on a laptop, ~55 s on the CM4)
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    if int(a["format"]) != FORMAT:
        raise ValueError(f"{path}: map format {int(a['format'])}, this code reads {FORMAT}")
    subs, ip, io = [], 0, 0
    for k, (kind, (n_p, n_o)) in enumerate(zip(a["sub_kind"], a["sub_counts"])):
        subs.append(Submap(index=k, kind=str(kind), first=-1, last=-1, anchor_odom=tuple(a["sub_pose"][k]),
                           points=a["sub_points"][ip:ip + n_p], observed=a["sub_observed"][io:io + n_o]))
        ip, io = ip + int(n_p), io + int(n_o)
    places = None
    if vocab is not None and "place_poses" in a:
        if int(a["vocab_k"]) != vocab.k:
            raise ValueError(f"{path}: map made with a {int(a['vocab_k'])}-word vocabulary, given {vocab.k}")
        places = PlaceDB.from_arrays(vocab, a)
    runs = [str(r) for r in a["sub_run"]] if "sub_run" in a else None
    return SavedMap(subs, np.array(a["sub_pose"], float), places, json.loads(str(a["meta"])), runs)
