"""Helpers of the equivalence tests that take the old Python (navette_legacy) as the reference: the inputs the
tests build with the current package (tests/sim_slam.py's Sequence, tests/test_slam_georeloc.py's generators)
turned into the legacy types, so the legacy code gets what it got before the bindings."""
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np

from navette_legacy.slam.data import SCAN_KEYS, Sequence, _SCAN_DTYPES

_PURE = r"(slam|runtime|config|interfaces|rays|testing)"
_IMPORT = re.compile(rf"^(\s*)(from|import) navette\.{_PURE}\b", re.M)
_IMPORT_FROM_PKG = re.compile(rf"^(\s*)from navette import {_PURE}\b", re.M)


def sequence(seq):
    """A navette_legacy.slam.data.Sequence with the arrays of seq (any object with the Sequence API: t, odom,
    cam_h, cam_heading, glance, scans, scan(i), meta, and gt / bearing_deg if it has them), in the legacy dtypes
    (Sequence.from_keyframes')."""
    gt = getattr(seq, "gt", None)
    bearing = getattr(seq, "bearing_deg", None)
    if bearing is None:
        bearing = seq.scan(0)["bearing_deg"]
    return Sequence(t=np.array(seq.t, float), odom=np.array(seq.odom, float).reshape(-1, 3),
                    cam_h=np.array(seq.cam_h, float), cam_heading=np.array(seq.cam_heading, float),
                    glance=np.array(seq.glance, bool), bearing_deg=np.array(bearing, float),
                    scans={k: np.array(seq.scans[k], _SCAN_DTYPES[k]) for k in SCAN_KEYS},
                    gt=None if gt is None else np.array(gt, float).reshape(-1, 3), meta=dict(seq.meta))


def legacy_module(path, name):
    """The module at path loaded again as `name`, its imports of navette's pure-Python modules
    (navette.{slam,runtime,config,interfaces,rays,testing}) pointed at navette_legacy: e.g. a test file's
    synthetic generators built on the legacy classes."""
    if name in sys.modules:
        return sys.modules[name]
    src = Path(path).read_text()
    src = _IMPORT.sub(r"\1\2 navette_legacy.\3", src)
    src = _IMPORT_FROM_PKG.sub(r"\1from navette_legacy import \2", src)
    spec = importlib.util.spec_from_loader(name, loader=None, origin=str(path))
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    try:
        exec(compile(src, str(path), "exec"), mod.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return mod
