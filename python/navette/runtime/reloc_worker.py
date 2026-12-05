"""Relocalisations in a process of their own, at the lowest CPU priority (navette.runtime.slam_shadow).

Why (robot 1, 2026-11-27): a relocalisation (13 views: XFeat matching and PnP against the map, ~15 s on the CM4)
ran in the shadow's thread, inside the navigation loop's process: the two shared the GIL and the CPU, the loop's
steps went from 0.13 s to 0.4-0.65 s and the watchdog stopped the base. Here it runs in a separate process at nice
19, single-threaded: the kernel serves the loop, the daemon and the rest first, the relocalisation takes what is
left (one core at most), and the loop keeps its timing. A relocalisation takes longer when the CPU is busy.

The process is started once (multiprocessing "spawn": no fork of a process with Bluetooth and web threads) and
loads the saved map itself; a request carries the look's views and this run's placed stretches (PlaceDB arrays
and their T). A dead or silent worker makes that relocalisation fail cleanly (the next one starts a new worker).

The implementation is navette-runtime's (crates/navette-runtime/src/slam/reloc_worker.rs), bound in
crates/navette-py/src/slamrt/reloc_worker.rs. There the worker is a low-priority thread, not a process (same
requests, timeout, restart and messages; see navette-runtime's DIFFERENCES.md).
"""
from navette._core._slam import (  # noqa: F401
    NICE, REQUEST_TIMEOUT_S, RelocWorker, entries_info, relocalise_reference)
