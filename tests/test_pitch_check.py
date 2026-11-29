"""A step the base cannot climb (navette.runtime.pitch_check): the pitch check, the blocked strip, and the closed
loop on a doorway whose threshold stops the robot (robot 1, 2026-11-28: the base tipped onto its front rest on
the kitchen doorstep after 3 s of pushing at it)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

import sim2d
from navette import Scan
from navette.runtime import pitch_check as pc
from navette.runtime.pitch_check import PitchCheck, zone_ahead

DT = sim2d.DT


def feed(check, pitches, t0=0.0, driving=True):
    """Pitches one per DT from t0 -> the times it fired."""
    return [t0 + k * DT for k, p in enumerate(pitches) if check.update(t0 + k * DT, p, driving)]


def test_fires_on_a_sustained_rise_only():
    rng = np.random.default_rng(0)
    base = 19.0 + rng.normal(0, 0.7, int(12 / DT))  # 12 s of normal driving (+-0.7 deg: the robot's p99 ~2.5)
    n_hold = math.ceil(pc.HOLD_S / DT)
    check = PitchCheck()
    assert feed(check, base) == []
    assert feed(check, [19.0 + 5.0] * int(2 / DT), 12.0) == []          # +5 deg for 2 s: under the threshold
    assert feed(check, [19.0 + 8.0] * (n_hold - 1) + [19.0] * 20, 14.0) == []  # +8 deg, too short
    feed(check, [19.0] * int(10 / DT), 16.0)                            # back to normal: the baseline is 19 again
    fired = feed(check, [19.0 + 10.0] * int(2.5 / DT), 26.0)            # +10 deg for 2.5 s: rocking on a step
    assert len(fired) == 1 and fired[0] - 26.0 == pytest.approx(n_hold * DT, abs=DT + 1e-9)


def test_fires_again_only_after_the_cooldown():
    check = PitchCheck()
    feed(check, [19.0] * int(10 / DT))
    burst = [29.0] * int(0.6 / DT) + [19.0] * int(0.6 / DT)  # 1.2 s: twice within the cooldown, then after it
    fired = feed(check, burst * 4, 10.0)
    assert len(fired) == 2 and fired[1] - fired[0] >= pc.COOLDOWN_S


def test_no_check_without_a_baseline():
    check = PitchCheck()
    # a START: a high pitch from the first frame (standing up) is no rise above a baseline
    assert feed(check, [30.0] * int((pc.BASE_MIN_S - 0.2) / DT)) == []
    check = PitchCheck()
    feed(check, [19.0] * int(5 / DT))
    assert feed(check, [30.0] * 20, 5.0, driving=False) == []           # stopped: no check, the baseline forgotten
    assert feed(check, [30.0] * int(1.5 / DT), 7.0) == []               # driving again: a new baseline first


def test_the_blocked_strip_is_just_ahead_of_the_footprint():
    r = 0.13
    pts = zone_ahead(2.0, 1.0, math.pi / 2, r)  # facing +y
    along, side = pts[:, 1] - 1.0, pts[:, 0] - 2.0
    assert along.min() == pytest.approx(r) and along.max() == pytest.approx(r + pc.ZONE_DEPTH_M, abs=0.025)
    assert np.abs(side).max() == pytest.approx(r + pc.ZONE_MARGIN_M, abs=0.025)


class StepSim(sim2d.Sim):
    """The doorway room, its threshold a step the base cannot climb: driving forward with its front on it
    (x + radius > X0 in the doorway), the robot does not advance and pitches up 10 deg (stuck); it may still
    turn or back off."""

    X0 = 3.95

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.stuck = False

    def step(self, v_cmd, w_cmd, dt):
        before = self.pose.copy()
        acc = super().step(v_cmd, w_cmd, dt)
        x, y, th = self.pose
        on_step = 0.2 < y < 1.0 and x + self.radius * math.cos(th) > self.X0 and x < 4.1
        pushing = self.v > 0.01 and math.cos(th) > 0.3  # driving forward, toward the step
        self.stuck = bool(on_step and pushing)
        if self.stuck:
            self.pose[:2] = before[:2]  # pushing at the step: no progress
        return acc

    def pitch(self):
        return 19.0 + (10.0 if self.stuck else 0.0)


def explore_doorway(check_on, steps=1500):
    from navette import config
    from navette.runtime import loop
    from navette.runtime.controller import cap_speed

    from test_closed_loop import ROBOT_TOML

    cfg = config.load(ROBOT_TOML).replace("explore", look360_m=0.0, look_again_m=0.0)
    nav = loop.new_navigator(cfg, "explore", cfg.behaviour.forward_v, True)
    sim = StepSim(*sim2d.room("doorway"), seed=1, noise=0.0)
    check, stats = PitchCheck(), {"stuck": 0, "fired": 0, "stuck_after": 0}

    def step(t, dt, pose, scan, cam_h, a, v, w, v_prev):
        stats["stuck"] += sim.stuck
        stats["stuck_after"] += sim.stuck and stats["fired"] > 0
        if check_on and check.update(t, sim.pitch(), True):
            stats["fired"] += 1
            nav.grid.forbid(zone_ahead(*pose, cfg.footprint.radius))
        out = nav.step(t, dt, pose, Scan(**scan), cam_h, a, v, w, v_prev)
        v, w = cap_speed(out.v, out.w, cfg.controller.v_max, cfg.controller.w_max)
        return SimpleNamespace(v=v, w=w, finished=out.finished, blind_stop=out.blind_stop)

    _, summary = sim2d.run(sim, step, steps=steps)
    return dict(stats, collided=summary["collided"], finished=summary["finished_at"] is not None)


def test_a_step_the_base_cannot_climb_is_marked_costly_within_a_moment():
    """The check fires within ~0.5 s of pushing at the step and marks the strip ahead costly. A cost, not a wall
    (the user's choice, 2026-11-29: as a wall, one bump on a doorstep closed the living room and the exploration
    "finished"): here the doorway is the only way on, so the explorer goes on trying it (the step's sim never lets
    it through); with another way it goes round (navette-core frontier test
    a_costly_strip_is_gone_round_when_there_is_another_way_else_crossed)."""
    off, on = explore_doorway(False), explore_doorway(True)
    print(f"\noff {off}\non  {on}")
    assert off["stuck"] * DT > 5.0                           # the control: the step is reached and pushed at
    assert on["fired"] >= 1 and not on["collided"]
    assert (on["stuck"] - on["stuck_after"]) * DT < 1.0      # fired within HOLD_S of pushing (+ the lag)
