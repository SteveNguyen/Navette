"""Relocalisations in a process of their own, at the lowest CPU priority (navette.runtime.slam_shadow).

Why (robot 1, 2026-11-27): a relocalisation (13 views: XFeat matching and PnP against the map, ~15 s on the CM4)
ran in the shadow's thread, inside the navigation loop's process: the two shared the GIL and the CPU, the loop's
steps went from 0.13 s to 0.4-0.65 s and the watchdog stopped the base. Here it runs in a separate process at nice
19, single-threaded: the kernel serves the loop, the daemon and the rest first, the relocalisation takes what is
left (one core at most), and the loop keeps its timing. A relocalisation takes longer when the CPU is busy.

The process is started once (multiprocessing "spawn": no fork of a process with Bluetooth and web threads) and
loads the saved map itself; a request carries the look's views and this run's placed stretches (PlaceDB arrays
and their T). A dead or silent worker makes that relocalisation fail cleanly (the next one starts a new worker).
"""
import multiprocessing as mp
import os
import queue

REQUEST_TIMEOUT_S = 180.0  # a relocalisation slower than this counts as failed (CM4, busy: ~15-40 s expected)
NICE = 19


def relocalise_reference(ref, views, camera, use_geo):
    """The relocalisation the shadow runs on a reference PlaceDB: georeloc when asked and possible (every
    reference image and every view with XFeat features), else the ORB votes. -> (places.PlaceResult, note or
    None). The same in the shadow's thread and in the worker process."""
    from navette_legacy.slam.places import PlaceParams, relocalise_views

    if use_geo and ref.has_xfeat and all(v[3] is not None for v in views):
        from navette_legacy.slam.georeloc import relocalise_geo

        return relocalise_geo(ref, views, camera), None
    note = "the reference has images without XFeat features: ORB votes" if use_geo else None
    return relocalise_views(ref, views, PlaceParams(), camera=camera), note


def entries_info(ref, result):
    """{entry: (tag, pose)} of the map images a result's votes name (the look's inspection file)."""
    return {int(v[4]): (float(ref.tags[v[4]]), tuple(float(x) for x in ref.poses[v[4]])) for v in result.all_votes}


def _serve(map_path, vocab_path, calib_path, requests, replies):
    """The worker process: lowest priority, one thread; the saved map loaded once; one reply per request."""
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        os.nice(NICE)
    except OSError:
        pass
    import cv2

    cv2.setNumThreads(1)
    from navette_legacy.slam import mapstore
    from navette_legacy.slam.places import FloorCamera, PlaceDB, Vocabulary

    vocab = Vocabulary.load(vocab_path)
    saved = mapstore.load(map_path, vocab).places if map_path and os.path.exists(map_path) else None
    camera = FloorCamera.from_calib(calib_path) if calib_path else None
    replies.put(("ready", None))
    while True:
        req = requests.get()
        if req is None:
            return
        n, views, extras, use_geo = req
        try:
            ref = PlaceDB(vocab)
            if saved is not None:
                ref.extend(saved)
            for arrays, T in extras:
                ref.extend(PlaceDB.from_arrays(vocab, arrays), T)
            r, note = relocalise_reference(ref, views, camera, use_geo)
            replies.put((n, (r, note, entries_info(ref, r))))
        except Exception as e:  # reported to the shadow, which logs it; the worker serves the next request
            replies.put((n, e))


class RelocWorker:
    """The relocalisation process. map_path: the saved map (or None / missing: this run's stretches only)."""

    def __init__(self, map_path, vocab_path, calib_path, log=print):
        self.args, self.log = (map_path, vocab_path, calib_path), log
        self.proc, self.n = None, 0
        self._start()

    def _start(self):
        ctx = mp.get_context("spawn")
        self.requests, self.replies = ctx.Queue(), ctx.Queue()
        self.proc = ctx.Process(target=_serve, args=(*self.args, self.requests, self.replies), daemon=True,
                                name="navette-reloc")
        self.proc.start()
        self.ready = False

    def relocalise(self, views, extras, use_geo, timeout_s=REQUEST_TIMEOUT_S):
        """(PlaceResult, note, {entry: (tag, pose)}) of one relocalisation, or raises RuntimeError (the worker
        died or did not answer in time: it is restarted for the next request)."""
        if self.proc is None or not self.proc.is_alive():
            self.log("slam: relocalisation worker not running: restarted")
            if self.proc is not None:
                self.close()  # the dead one's queues
            self._start()
        self.n += 1
        self.requests.put((self.n, views, extras, use_geo))
        try:
            while True:
                tag, value = self.replies.get(timeout=timeout_s)
                if tag == "ready":
                    self.ready = True
                    continue
                if tag == self.n:
                    break
        except queue.Empty:
            self.close()
            raise RuntimeError(f"relocalisation worker silent for {timeout_s:.0f} s") from None
        if isinstance(value, Exception):
            raise RuntimeError(f"relocalisation worker: {value!r}")
        return value

    def close(self):
        if self.proc is None:
            return
        try:
            self.requests.put(None)
            self.proc.join(2.0)
        finally:
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join(2.0)
            self.proc = None
            # a request a dead or stopped worker never read would block this process's exit (the queue's feeder
            # thread flushing into a pipe nobody reads): drop what is pending
            self.requests.cancel_join_thread()
            self.replies.cancel_join_thread()
