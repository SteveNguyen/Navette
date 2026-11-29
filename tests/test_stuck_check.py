"""Wheels turning, robot still (navette.runtime.stuck_check): robot 1, 2026-11-29, the wheels spun 15 m against an
obstacle and the odometry drew it into the map."""
import numpy as np
import pytest

from navette.runtime import stuck_check as sc
from navette.runtime.stuck_check import StuckCheck, small_gray

DT = 0.133  # ~7.5 Hz, the robot's step rate


def scene(rng):
    """A textured floor bigger than the view (grey, 0-255)."""
    return rng.uniform(0, 255, (240, 640 + 400)).astype(np.uint8)


def view(floor, shift, rng, noise=2.0):
    """The camera's view of the floor moved by `shift` px, plus sensor noise -> the small grey image."""
    img = floor[:, shift:shift + 640].astype(np.float32) + rng.normal(0, noise, (240, 640))
    return small_gray(np.clip(img, 0, 255).astype(np.uint8))


def run(check, n, v, moving, rng, floor, t0=0.0, driving=True, shift0=0):
    """n steps at wheel speed v; the view moves (moving) or not -> the step times it fired."""
    fired, shift = [], shift0
    for k in range(n):
        if moving:
            shift += 6  # ~0.3 m/s on the floor
        if check.update(t0 + k * DT, v, view(floor, shift % 400, rng), driving):
            fired.append(t0 + k * DT)
    return fired


def test_fires_when_the_wheels_turn_and_the_view_stays():
    rng = np.random.default_rng(0)
    floor = scene(rng)
    check = StuckCheck()
    assert run(check, 60, 0.3, True, rng, floor) == []                 # 8 s of driving: never
    fired = run(check, 40, 0.3, False, rng, floor, t0=8.0)             # wheels at 0.3 m/s, the view still
    assert fired and fired[0] - 8.0 < sc.WIN_S + 1.0                   # within ~1.5 s
    assert len(fired) == len(set(fired)) and all(b - a >= sc.COOLDOWN_S for a, b in zip(fired, fired[1:]))


def test_no_check_while_the_wheels_hardly_turn_or_the_base_does_not_drive():
    rng = np.random.default_rng(1)
    floor = scene(rng)
    # turning in place / waiting: the wheels' distance stays under MIN_M per WIN_S, the view may stay
    assert run(StuckCheck(), 60, 0.05, False, rng, floor) == []
    # not driving (stopped, standing up, carried): never
    assert run(StuckCheck(), 60, 0.3, False, rng, floor, driving=False) == []


def test_a_commanded_turn_that_does_not_happen_fires_after_turn_s():
    """Robot 1, 2026-11-29: leaning against a step, -0.5 rad/s commanded for 110 s, the gyro at 0."""
    check = StuckCheck()
    ts = np.arange(0.0, 10.0, 0.02)
    # a normal turn: the gyro follows within ~0.3 s
    assert not any(check.update_turn(t, -0.5, -0.5 * min(t / 0.3, 1.0), True) for t in ts)
    fired = [20.0 + t for t in ts if check.update_turn(20.0 + t, -0.5, 0.01, True)]
    assert fired and fired[0] == pytest.approx(20.0 + sc.TURN_S, abs=0.03)
    assert all(b - a >= sc.COOLDOWN_S for a, b in zip(fired, fired[1:]))
    # a slow turn, or not driving: never
    assert not any(StuckCheck().update_turn(t, 0.2, 0.0, True) for t in ts)
    assert not any(StuckCheck().update_turn(t, -0.5, 0.0, False) for t in ts)


def test_small_gray_takes_a_bgr_frame():
    img = np.zeros((480, 640, 3), np.uint8)
    g = small_gray(img)
    assert g.shape == (sc.SIZE[1], sc.SIZE[0]) and g.dtype == np.float32
    assert small_gray(None) is None
