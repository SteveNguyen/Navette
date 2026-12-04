"""SLAM live ([slam] live, off by default; docs/SLAM.md step 2b): the navigator works in the SLAM-corrected frame
instead of the raw odometry. In shadow mode alone the navigator's map keeps the odometry's drift: office run
2026-11-24 (33 min of exploration), the shadow's loop closures moved the end of the path by 1.6 m / 33 deg, the
navigator's map stayed bent.

The shadow's worker publishes a Correction each time a loop closure re-optimised the current chunk's pose graph:
the map <- odom correction at each of the chunk's frames (SlamFrontEnd.corrections; a loop bends the path, so it
varies along it). SlamLive, in the perception loop:
  - pose(): the pose given to the navigator is T o odometry, T the correction in use (constant between swaps);
  - poll(), after each navigator step: on a new correction, the navigator's grid is copied and rebuilt in a
    thread (every keyframe moved to its corrected pose, then OccupancyGrid.replay: ~0.3 s on a laptop for 4000
    keyframes, several times that on the CM4: never in the perception loop, whose outputs the stale-perception
    watchdog needs). Once the rebuild is done, the keyframes the navigator took meanwhile are added to the copy
    (moved likewise), the copy replaces the navigator's grid (OccupancyGrid.swap), and the new T is used from
    the next frame on: the pose and the map change together, never one without the other.

Every keyframe of the navigator's grid holds the pose H(t_k) o q_k (q_k: its odometry pose), H = `held`, the last
correction applied (before the first: one constant T): a rebuild with H moved the keyframes then in the grid to
H(t_k), and the later ones were taken with H's newest value, which is also H(t) for any t after its last frame.
A new correction C moves each one to C(t_k) o q_k = C(t_k) o H(t_k)^-1 o pose_k. C(t), H(t): the correction of the
chunk's frame nearest t (head-glance keyframes are not chunk frames: the robot stands still then, the nearest
frame's correction is theirs).

Frames: the correction is in the frame of the current chunk (its odometry at its start), not the saved map's
(joining it is step 2a). A navigator lives within one chunk: a handling needs the robot sitting, then a START
makes a new navigator. Taken: corrections of the chunk current at START, or of a chunk that began after it (the
worker sees a handling only at its next frame, after the START).
"""
import math
import threading
import time

import numpy as np

from navette_legacy.slam.metrics import compose, inverse, wrap


class Correction:
    """A chunk's corrections after its version-th loop closure: frame times t (N,) and map <- odom corrections
    T (N, 3). Built by the shadow's worker, never changed afterwards (read from the perception loop)."""

    def __init__(self, chunk, version, t, T):
        self.chunk, self.version = chunk, version
        self.t, self.T = np.asarray(t, float), np.asarray(T, float).reshape(-1, 3)

    def at(self, times):
        """(N, 3) the corrections of the frames nearest the given times."""
        times = np.asarray(times, float)
        if len(self.t) == 1:
            return np.repeat(self.T, len(times), axis=0)
        i = np.clip(np.searchsorted(self.t, times), 1, len(self.t) - 1)
        i = i - ((times - self.t[i - 1]) < (self.t[i] - times)).astype(int)  # the nearer of the two neighbours
        return self.T[i]


def moved(c, held, times, poses):
    """Keyframe poses (N, 3) at `times`, holding the correction `held`, moved to the correction c:
    C(t) o H(t)^-1 o pose (see the module docstring)."""
    times = np.asarray(times, float)
    poses = np.asarray(poses, float).reshape(-1, 3)
    if not len(times):
        return poses
    return compose(c.at(times), compose(inverse(held.at(times)), poses))


class SlamLive:
    """shadow: the run's SlamShadow (its `correction`, published by its worker). status: one line for the page."""

    def __init__(self, shadow, log=print):
        self.shadow, self.log = shadow, log
        self.last_t, self.last_odom = -math.inf, (0.0, 0.0, 0.0)
        self.status = "SLAM live"
        self.start()

    def start(self, keep=False):
        """START: a new navigator, an empty map. Its poses begin with the current chunk's latest correction (no
        jump against the shadow's poses). keep: the new navigator takes the previous one's grid (same chunk,
        runtime.loop.keep_live_map): its keyframes hold the current correction, which is kept, and so is a rebuild
        under way (poll swaps it into the grid that holds them then)."""
        if keep:
            return
        c = self.shadow.correction
        self.chunk, self.t_start = len(self.shadow.chunks) - 1, self.last_t
        same = c is not None and c.chunk == self.chunk
        # the correction the grid's keyframes hold: one constant T until the first rebuild
        self.held = Correction(None, 0, [0.0], [c.T[-1] if same else (0.0, 0.0, 0.0)])
        self.applied = (c.chunk, c.version) if same else None
        self.job = None  # a rebuild under way: {correction, held, grid, t_last, thread, ms, error}

    def pose(self, t, odom):
        """The navigator's pose of the frame at t: T o odom (odom: base pose (x, y, theta) in odom), T the newest
        correction applied."""
        self.last_t, self.last_odom = t, tuple(odom)
        return tuple(float(v) for v in compose(self.held.T[-1], np.asarray(odom, float)))

    def poll(self, nav):
        """After a navigator step (never during one): swap a finished rebuild in; start one for a new correction."""
        grid = getattr(nav, "grid", None)
        if self.job is not None:
            if self.job["thread"].is_alive():
                return
            self._finish(grid)
        c = self.shadow.correction
        if c is None or (c.chunk, c.version) == self.applied or not len(c.t):
            return
        if c.chunk != self.chunk and c.t[0] < self.t_start:  # a chunk this navigator did not drive in
            return
        times = grid.keyframe_times if grid is not None else []
        if not times:  # nothing mapped yet (or a navigator without a map): only the pose changes
            self._use(c, 0, 0.0)
            return
        copy = grid.copy()
        self.job = dict(correction=c, held=self.held, grid=copy, t_last=times[-1], ms=0.0, error=None)
        self.job["thread"] = threading.Thread(target=self._rebuild, args=(self.job,), daemon=True)
        self.job["thread"].start()

    @staticmethod
    def _rebuild(job):
        """The worker thread: the copy's keyframes moved to the correction, the copy rebuilt (without the GIL)."""
        try:
            t0 = time.perf_counter()
            g = job["grid"]
            g.set_keyframe_poses([tuple(p) for p in moved(job["correction"], job["held"], g.keyframe_times,
                                                          g.keyframes)])
            g.replay()
            job["ms"] = (time.perf_counter() - t0) * 1e3
        except Exception as e:  # never take the run down: the navigator keeps its map and pose
            job["error"] = e

    def _finish(self, grid):
        job, self.job = self.job, None
        c = job["correction"]
        if job["error"] is not None:
            self.applied = (c.chunk, c.version)  # not retried: the next loop closure brings a new one
            self.log(f"slam live: map rebuild failed: {job['error']!r}")
            return
        times = np.asarray(grid.keyframe_times, float)
        start = int(np.searchsorted(times, job["t_last"], side="right"))  # taken during the rebuild
        # (they were taken with held's newest value, which held.at gives after its last frame)
        tail = moved(c, self.held, times[start:], np.asarray(grid.keyframes, float).reshape(-1, 3)[start:])
        job["grid"].append_keyframes(grid, start, [tuple(p) for p in tail])
        grid.swap(job["grid"])
        self._use(c, len(times), job["ms"])

    def _use(self, c, n_keyframes, ms):
        """c is now held by every keyframe (rebuilt) and gives the poses from the next frame on."""
        q = np.asarray(self.last_odom, float)
        a, b = compose(self.held.T[-1], q), compose(c.T[-1], q)
        jump_m, jump_deg = math.hypot(b[0] - a[0], b[1] - a[1]), abs(math.degrees(wrap(b[2] - a[2])))
        self.held = c
        self.applied, self.chunk = (c.chunk, c.version), c.chunk
        self.status = f"SLAM live: corrected {jump_m:.2f} m {jump_deg:.0f} deg"
        self.log(f"slam live: loop {c.version} of chunk {c.chunk}: pose moved {jump_m:.2f} m {jump_deg:.1f} deg, "
                 f"map rebuilt from {n_keyframes} keyframes in {ms:.0f} ms")
