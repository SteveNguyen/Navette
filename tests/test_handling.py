"""Handling detection (navette.runtime.handling): synthetic head accelerometer / base tilt streams shaped like the
recorded ones (lift test run 2026-11-22)."""
import math

import numpy as np

from navette.runtime.handling import HandlingDetector

G = 9.742  # the head IMU's reading at rest (not 9.807: the detector learns it)


def feed(det, t0, t1, acc=lambda t: G, tilt=lambda t: 14.5, hz=100.0, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    for t in np.arange(t0, t1, 1.0 / hz):
        det.add_accel(t, acc(t) + rng.normal(0, noise))
        if round(t * hz) % 2 == 0:  # base [nav] at 50 Hz
            det.add_tilt(t, tilt(t) + rng.normal(0, 0.1))
    return t1


def lift(t_start, dur=4.0, a=2.0, tilt=20.0):
    """Up, carry, down: the accel norm swings by +-a, the base tilts by `tilt` while held."""
    def acc(t):
        u = t - t_start
        return G + (a * math.sin(2 * math.pi * u / dur * 2) if 0 <= u <= dur else 0.0)

    def tl(t):
        u = t - t_start
        return 14.5 - (tilt * math.sin(math.pi * u / dur) if 0 <= u <= dur else 0.0)
    return acc, tl


def test_rest_learns_g_and_tilt_and_stays_quiet():
    det = HandlingDetector()
    feed(det, 0.0, 60.0)
    assert not det.handled and det.events == []
    assert abs(det.g - G) < 0.01 and abs(det.rest_tilt - 14.5) < 0.1


def test_lifts_are_events_nudges_are_not():
    det = HandlingDetector()
    t = feed(det, 0.0, 20.0)
    # a nudge: a short jolt of the accel (0.15 m/s2 mean over a window) and 1.5 deg of tilt
    t = feed(det, t, t + 1.0, acc=lambda x: G + 0.15, tilt=lambda x: 13.0)
    t = feed(det, t, t + 10.0)
    assert not det.handled
    for k in range(3):
        acc, tl = lift(t + 1.0)
        t = feed(det, t, t + 12.0, acc=acc, tilt=tl)
    assert det.handled and len(det.events) == 3
    assert all(e is not None and 2.0 < e - s < 6.0 for s, e in det.events)
    det.clear()
    assert not det.handled and len(det.events) == 3


def test_tilt_alone_or_accel_alone_is_enough():
    det = HandlingDetector()
    t = feed(det, 0.0, 20.0)
    t = feed(det, t, t + 2.0, tilt=lambda x: 9.0)   # tilt 5.5 deg off, accel unchanged
    assert det.handled
    det = HandlingDetector()
    t = feed(det, 0.0, 20.0)
    feed(det, t, t + 1.0, acc=lambda x: G + 1.2)    # accel only
    assert det.handled


def test_paused_while_the_base_is_up_and_while_it_settles():
    det = HandlingDetector()
    t = feed(det, 0.0, 20.0)
    det.set_balancing(True, t)
    acc, tl = lift(t + 1.0, tilt=40.0)                # the stand-up / driving: big motions
    t = feed(det, t, t + 20.0, acc=acc, tilt=lambda x: 0.0)
    det.set_balancing(False, t)
    t = feed(det, t, t + 2.0, tilt=lambda x: 10.0)    # landing on its rest, rocking (< settle_s)
    t = feed(det, t, t + 10.0)
    assert not det.handled and det.events == []
    acc, tl = lift(t + 1.0)                            # then a real lift
    feed(det, t, t + 10.0, acc=acc, tilt=tl)
    assert det.handled and len(det.events) == 1
