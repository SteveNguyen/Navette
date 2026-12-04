"""[survey] (navette.runtime.survey): frames into the map only standing still, and stops that sweep the head
slowly. Off when the table is absent (the reference robot's config: nothing changes)."""
import math
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from navette import config
from navette.runtime import controller as ctl
from navette.runtime.survey import HOLD, LOOK, TURN, Still, Survey, still_now, sweep_yaw
from navette.testing.fakes import FakeWorld
from test_end_to_end import ROOM, Live, fake_config, read

ON = replace(config.SURVEY_OFF, enabled=True, still_s=1.0, every_m=0.5, every_deg=60.0, yaw_deg=30.0,
             yaw_rate_dps=20.0, settle_s=0.5)


class TurnHead:
    """A head that turns (look_yaw) and does not glance, its moves instant unless `stuck`."""

    glances = False
    move_s = 0.2

    def __init__(self):
        self.yaws, self.calls, self.yaw, self.stuck = [], [], 0.0, False

    def look_yaw(self, yaw):
        self.yaws.append(yaw)
        self.yaw = yaw

    def look_back(self):
        self.calls.append("back")
        self.yaw = 0.3 if self.stuck else 0.0  # stuck: caught on something, still turned

    def is_back(self):
        return abs(self.yaw) < 1e-9

    def look_down(self):
        raise AssertionError("never called: glances = False")


def run_survey(s, still_from=0.0, dt=0.1, t_max=30.0, pose=(0.0, 0.0, 0.0)):
    out, t = [], 0.0
    while True:
        f = s.frame(t, t >= still_from, pose)
        if f is None:
            return out
        out.append((round(t, 3), f))
        t += dt
        assert t < t_max, "never ends"


def test_still_needs_still_s_without_a_break():
    s = Still(1.0)
    assert not s.update(0.0, True) and not s.update(0.9, True) and s.update(1.0, True)
    assert not s.update(1.1, False), "a step breaks it"
    assert not s.update(1.5, True) and s.update(2.5, True)
    assert still_now(ON, (0.0, 0.0), 0.01, 0.0)
    assert not still_now(ON, (0.1, 0.0), 0.0, 0.0), "a command sent is not still"
    assert not still_now(ON, (0.0, 0.0), 0.05, 0.0), "the legs still carrying it"
    assert not still_now(ON, (0.0, 0.0), 0.0, 0.1)


def test_the_sweep_goes_left_right_and_back_ahead_without_jumps():
    y = math.radians(30)
    s = np.arange(0, 4 * y + 0.1, 0.01)
    yaw = np.array([sweep_yaw(v, y) for v in s])
    assert yaw.max() == pytest.approx(y, abs=0.01) and yaw.min() == pytest.approx(-y, abs=0.01)
    assert np.abs(np.diff(yaw)).max() <= 0.01 + 1e-12
    assert yaw[-1] == 0.0 and s[np.argmax(yaw)] < s[np.argmin(yaw)], "left first"


def test_a_survey_maps_a_still_base_ahead_then_while_the_head_sweeps_slowly():
    head = TurnHead()
    s = Survey(ON, head)
    assert s.due((0.0, 0.0, 0.0)) and s.begin(0.0) and not s.begin(0.1)
    frames = run_survey(s, still_from=0.75)
    looks = [t for t, f in frames if f == LOOK]
    assert looks[0] >= 0.75, "nothing mapped before the base is still"
    assert all(f == HOLD for t, f in frames if t < 0.75)
    # 0.5 s ahead, then 4 x 30 deg at 20 deg/s = 6 s of sweep, then the move back: all of it mapped
    assert len(looks) >= 0.5 / 0.1 + 6.0 / 0.1
    assert max(head.yaws) == pytest.approx(math.radians(30), abs=0.04)
    assert min(head.yaws) == pytest.approx(-math.radians(30), abs=0.04)
    steps = np.abs(np.diff([0.0] + head.yaws))
    assert steps.max() <= math.radians(20) * 0.1 + 1e-9, "slowly: never more than rate x frame period"
    assert head.calls == ["back"] and not s.active and not s.failed
    assert not s.due((0.3, 0.0, math.radians(40)))
    assert s.due((0.5, 0.0, 0.0)) and s.due((0.0, 0.0, math.radians(61)))


def test_the_sweep_holds_while_the_legs_move():
    head = TurnHead()
    s = Survey(ON, head)
    s.begin(0.0)
    t, n = 0.0, 0
    while len(head.yaws) < 5:  # into the sweep
        s.frame(t, True, (0, 0, 0))
        t += 0.1
    yaw = head.yaw
    for _ in range(5):  # the legs move: no mapping, the head waits
        assert s.frame(t, False, (0, 0, 0)) == HOLD
        t += 0.1
        n += 1
    assert head.yaw == yaw
    assert s.frame(t, True, (0, 0, 0)) == LOOK
    assert abs(head.yaw - yaw) <= math.radians(20) * 0.1 + 1e-9, "goes on where it was, at the same rate"


def test_a_head_not_back_is_sent_back_once_more_then_reported():
    head = TurnHead()
    head.stuck = True
    s = Survey(ON, head)
    s.begin(0.0)
    run_survey(s)
    assert head.calls == ["back", "back"] and s.failed and not s.active


def test_without_a_turning_head_a_survey_maps_ahead_only():
    for head in (None, object()):
        s = Survey(ON, head)
        s.begin(0.0)
        frames = run_survey(s)
        assert [f for _, f in frames] == [LOOK] * 5  # settle_s 0.5 at 0.1 s
    s = Survey(ON, TurnHead())
    s.begin(0.0)
    s.frame(0.0, True, (0, 0, 0))
    s.cancel()
    assert not s.active and s.frame(0.1, True, (0, 0, 0)) is None


def test_the_table_is_optional_and_checked(tmp_path):
    ref = config.load(fake_config().path)
    assert ref.survey == config.SURVEY_OFF and not ref.survey.enabled
    text = open(ref.path).read()
    table = "\n[survey]\nenabled = true\nstill_s = 1.0\nstill_v = 0.02\nstill_w = 0.05\nevery_m = 0.5\n" \
            "every_deg = 60.0\nyaw_deg = 30.0\nyaw_rate_dps = {rate}\nsettle_s = 0.5\nturn_deg = 0.0\nturn_w = 0.5\n"
    p = tmp_path / "r.toml"
    p.write_text(text + table.format(rate=20.0))
    assert config.load(p).survey == ON
    p.write_text(text + table.format(rate=0.0))
    with pytest.raises(ValueError, match="yaw_rate_dps"):
        config.load(p)
    p.write_text(text + table.format(rate=20.0).replace("settle_s = 0.5\n", ""))
    with pytest.raises(ValueError, match="settle_s"):
        config.load(p)


# ------------------------------------------------------------------ in the loop, on the fake robot

def known(nav):
    obst, free = nav.grid.masks()
    return int(obst.sum() + free.sum())


def test_explore_surveys_first_then_drives_without_adding_to_the_map(tmp_path):
    """The START survey: hold, map ahead and through the sweep, head back; then explore drives on that map and
    adds nothing to it while it moves."""
    cfg = fake_config().replace("survey", **{k: getattr(ON, k) for k in vars(ON)}).replace(
        "survey", every_m=0.0, every_deg=0.0, still_s=0.5)
    head = TurnHead()
    world = FakeWorld(walls=ROOM)
    r = Live(tmp_path, world, cfg, patch=lambda robot: setattr(robot, "head", head))
    time.sleep(1.0)  # IDLE, still: mapped (the map is only gated, not off)
    nav0 = r.navs[-1]
    assert read(lambda: known(nav0)) > 0
    r.start()
    t_start = time.monotonic()
    r.wait(r.moving, "the first motion", timeout_s=15.0)
    surveyed_s = time.monotonic() - t_start
    assert surveyed_s > 0.5 + 0.5 + 6.0 * 0.9, "held through the survey"
    assert head.yaws and max(head.yaws) > math.radians(25) and min(head.yaws) < -math.radians(25)
    assert head.calls == ["back"]
    nav = r.navs[-1]
    after_survey = read(lambda: known(nav))
    assert after_survey > 0
    longest_still, still_since, t_end = 0.0, None, time.monotonic() + 3.0
    while time.monotonic() < t_end:  # driving: watch the robot never stand for still_s
        world.advance()
        if r.moving():
            still_since = None
        else:
            still_since = time.monotonic() if still_since is None else still_since
            longest_still = max(longest_still, time.monotonic() - still_since)
        time.sleep(0.02)
    grew = read(lambda: known(nav)) - after_survey
    assert r.ctrl.state == ctl.DRIVING, r.ctrl.reason
    steps = r.end()
    states = [s["state"] for s in steps if s["ctrl"] == "DRIVING"]
    assert states[0] == "SURVEY" and "SURVEY" in states and set(states) - {"SURVEY"}
    assert longest_still < 0.4, "it kept moving (else a pause of still_s may map, rightly)"
    assert grew == 0, "mapped while moving"
    assert world.min_clearance > cfg.footprint.radius


def test_the_survey_is_off_without_the_table(tmp_path):
    head = TurnHead()
    r = Live(tmp_path, FakeWorld(walls=ROOM), fake_config(), patch=lambda robot: setattr(robot, "head", head))
    r.start()
    r.wait(r.moving, "the first motion")
    steps = r.end()
    assert head.yaws == [] and "SURVEY" not in {s["state"] for s in steps}


def test_a_half_turn_between_two_sweeps_looks_all_around():
    """Sweep, turn 180 deg in place (the base's heading from the pose it is given), wait to be still, sweep."""
    head = TurnHead()
    s = Survey(replace(ON, turn_deg=180.0, turn_w=0.6), head)
    s.begin(0.0)
    t, th, still_since, log = 0.0, 0.0, 0.0, []
    while True:
        f = s.frame(t, t - still_since >= 1.0, (0.0, 0.0, math.remainder(th, 2 * math.pi)))
        if f is None:
            break
        log.append((f, th))
        if f == TURN:
            assert 0.3 - 1e-9 <= s.w <= 0.6
            th += s.w * 0.1
            still_since = t + 0.1  # moving: still again only 1 s after the last turning frame
        t += 0.1
        assert t < 60, "never ends"
    kinds = [f for f, _ in log]
    first_turn, last_turn = kinds.index(TURN), len(kinds) - 1 - kinds[::-1].index(TURN)
    assert LOOK in kinds[:first_turn] and LOOK in kinds[last_turn:], "a look each side of the turn"
    assert all(k == TURN for k in kinds[first_turn:last_turn + 1])
    assert math.degrees(th) == pytest.approx(180, abs=6), "turned by half, left"
    looks_after = [th for f, th in log[last_turn:] if f == LOOK]
    assert looks_after and all(abs(math.degrees(x) - 180) < 6 for x in looks_after), "the second look from there"
    assert head.calls == ["back", "back"] and s.notes == [] and not s.active
    assert max(head.yaws) > math.radians(25) and min(head.yaws) < -math.radians(25)


def test_a_turn_that_does_not_happen_times_out_and_looks_from_there():
    s = Survey(replace(ON, turn_deg=180.0, turn_w=0.6), TurnHead())
    s.begin(0.0)
    frames = run_survey(s, t_max=60.0)  # the pose never turns (a dry run)
    assert TURN in [f for _, f in frames] and frames[-1][1] == LOOK
    assert len(s.notes) == 1 and "turned 0 of 180" in s.notes[0]


def test_explore_turns_by_half_between_its_two_sweeps(tmp_path):
    cfg = fake_config().replace("survey", **{k: getattr(ON, k) for k in vars(ON)}).replace(
        "survey", every_m=0.0, every_deg=0.0, still_s=0.5, turn_deg=180.0, turn_w=0.6)
    head = TurnHead()
    world = FakeWorld(walls=ROOM)
    r = Live(tmp_path, world, cfg, patch=lambda robot: setattr(robot, "head", head))
    r.start()
    r.wait(lambda: head.calls == ["back"], "the first sweep")
    r.wait(lambda: len(head.calls) == 2, "the second sweep", timeout_s=30.0)
    world.advance()
    th = math.degrees(world.theta)
    assert abs(abs(math.remainder(th, 360)) - 180) < 15, th
    assert world.x == pytest.approx(0, abs=0.02) and world.y == pytest.approx(0, abs=0.02), "in place"
    steps = r.end()
    assert {s["state"] for s in steps if s["ctrl"] == "DRIVING"} >= {"SURVEY"}
