"""Relocalisations in a low-priority process (navette.runtime.reloc_worker): the same result as in the shadow's
thread, the run's placed stretches carried along, a dead worker failing cleanly and restarted, the lowest CPU
priority."""
import os

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from navette import config  # noqa: E402
from navette.runtime import reloc_worker  # noqa: E402
from navette.runtime.reloc_worker import RelocWorker, entries_info, relocalise_reference  # noqa: E402
from navette.slam import mapstore  # noqa: E402
from navette.slam.places import FloorCamera, PlaceDB, Vocabulary, orb_features  # noqa: E402

from test_runtime_loop import ROBOT_TOML  # noqa: E402


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """A saved map of 12 textured images (ORB + random XFeat features), and an in-run stretch of 4 more."""
    cfg = config.load(ROBOT_TOML)
    vocab = Vocabulary.load(cfg.slam.vocab)
    rng = np.random.default_rng(0)

    def image_db(n, x0):
        db, grays = PlaceDB(vocab), []
        for k in range(n):
            g = cv2.GaussianBlur(rng.integers(0, 255, (360, 640), dtype=np.uint8), (0, 0), 2.0)
            xf = (rng.uniform(0, 600, (300, 2)).astype(np.float32), rng.integers(-127, 128, (300, 64)).astype(np.int8))
            db.add((x0 + 0.5 * k, 0.0, 0.3 * k), *orb_features(g), tag=float(k), xf=xf)
            grays.append((g, xf))
        return db, grays

    saved, grays = image_db(12, 0.0)
    path = str(tmp_path_factory.mktemp("maps") / "flat.npz")
    mapstore.save(path, mapstore.SavedMap([], np.zeros((0, 3)), saved, {}))
    stretch, _ = image_db(4, 10.0)
    # views: three of the map's images seen again (their own features), a turn in place
    views = [(*orb_features(g), 0.5 * k, xf) for k, (g, xf) in enumerate(grays[:3])]
    return cfg, vocab, path, [(stretch.arrays(), (1.0, 2.0, 0.5))], views


def in_process(cfg, vocab, path, extras, views):
    ref = PlaceDB(vocab)
    ref.extend(mapstore.load(path, vocab).places)
    for arrays, T in extras:
        ref.extend(PlaceDB.from_arrays(vocab, arrays), T)
    r, note = relocalise_reference(ref, views, FloorCamera.from_calib(cfg.adapter["calib"]), True)
    return r, note, entries_info(ref, r), len(ref)


def test_the_worker_gives_the_shadows_result(setup):
    cfg, vocab, path, extras, views = setup
    w = RelocWorker(path, cfg.slam.vocab, cfg.adapter["calib"], log=lambda m: None)
    try:
        r, note, info = w.relocalise(views, extras, True)
    finally:
        w.close()
    r0, note0, info0, n_ref = in_process(cfg, vocab, path, extras, views)
    assert n_ref == 16  # the saved map's 12 images and the stretch's 4
    assert (r.accepted, r.reason, r.pose, r.cluster, r.votes) == (r0.accepted, r0.reason, r0.pose, r0.cluster, r0.votes)
    assert r.all_votes == r0.all_votes and info == info0 and note == note0


def test_a_dead_worker_is_restarted_and_a_silent_one_fails_the_request(setup):
    cfg, vocab, path, extras, views = setup
    logs = []
    w = RelocWorker(path, cfg.slam.vocab, cfg.adapter["calib"], log=logs.append)
    try:
        w.kill_for_test()                                      # the worker (a thread) ends, as a killed process
        r, _, _ = w.relocalise(views, extras, True)           # dead: restarted for this request
        assert any("restarted" in m for m in logs) and r.reason
        w.stall_for_test(3.0)                                  # alive but never answering (as SIGSTOP)
        with pytest.raises(RuntimeError, match="silent"):
            w.relocalise(views, extras, True, timeout_s=1.0)
        assert not w.has_proc()                                # stopped; the next request starts a new one
        r, _, _ = w.relocalise(views, extras, True)
        assert r.reason
    finally:
        w.close()


def test_a_spawned_worker_does_not_start_another_navette(monkeypatch):
    """multiprocessing "spawn" imports the main module again (as __mp_main__): `python -m navette.runtime` must not
    run its main then (it would open the robot a second time)."""
    import runpy

    from navette.runtime import cli

    called = []
    monkeypatch.setattr(cli, "main", lambda *a, **k: called.append(1))
    runpy.run_module("navette.runtime", run_name="__mp_main__")
    assert called == []
    runpy.run_module("navette.runtime", run_name="__main__")
    assert called == [1]


def test_the_worker_runs_at_the_lowest_priority(setup):
    cfg, vocab, path, extras, views = setup
    w = RelocWorker(path, cfg.slam.vocab, cfg.adapter["calib"], log=lambda m: None)
    try:
        w.relocalise(views, extras, True)  # answered: the worker has set its priority
        assert w.nice() == reloc_worker.NICE  # the worker thread's (os.getpriority of a process before)
    finally:
        w.close()
