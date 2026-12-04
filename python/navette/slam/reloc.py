"""Floor-scan refinement of a relocalisation (docs/SLAM.md, version 2, item 3): local() matches a look's spin
submap around a pose found from the images (navette.slam.georeloc), in the map's obstacle points (map_layers),
with the loop-closure checks. It mostly sharpens the heading (offline, ORB votes: median 6.5 -> 3.2 deg, position
unchanged ~0.2 m).

A global search over the floor-scan map alone was tried and dropped: offline (4 recorded runs, 11 looks) the true
place often scored lower than a wrong one (2 m scan views do not tell a home's places apart); it never accepted a
wrong place only because the checks rejected everything.

local() is also the "nudged, not carried" check: after a handling, the last pose first.

The implementation is navette-runtime's (crates/navette-runtime/src/slam/reloc.rs), bound in
crates/navette-py/src/slamrt/reloc.rs.
"""
from navette._core._slam import (  # noqa: F401
    RelocParams, RelocResult, local, map_layers,
)
