"""The Python runtime as it was before the Rust bindings (python/navette/{config,interfaces,rays}.py,
runtime/*, testing/*), copied untouched but for its imports of those pure-Python modules (navette. ->
navette_legacy.), for the equivalence tests (tests/equivalence/test_runtime_equivalence.py). The core
(navette._core: Navigator, FreeSpace, UpFilter...) and the SLAM modules (navette.slam, runtime.slam_*) are
still imported from navette."""
