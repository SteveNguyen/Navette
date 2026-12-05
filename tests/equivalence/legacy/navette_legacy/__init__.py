"""The Python runtime and SLAM as they were before the Rust bindings (python/navette/{config,interfaces,rays}.py,
runtime/*, slam/*, testing/* at commit 414ffc9), copied untouched but for their imports of those pure-Python
modules (navette.{config,interfaces,rays,runtime,slam,testing} -> navette_legacy.), for the equivalence tests
(tests/equivalence/). Docstrings and argparse prog names still say navette. The core classes (navette._core:
Navigator, FreeSpace, UpFilter, Scan, PoseGraph, OccupancyGrid, LikelihoodGrid, match_points...) are still
imported from navette."""
