"""The goto mode closed-loop (runtime.loop.Goto + Navigator.set_goal on the real navigator, the 2-D simulator):
the goal and the saved map's walls in the map frame, the robot's odometry in another frame (T: map <- odom, as a
relocalised chunk's); the robot reaches the goal through the doorway and turns to its heading."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

import sim2d
from navette import Scan
from navette.slam.metrics import compose, inverse

T = np.array([1.0, -0.5, 0.3])  # map <- odom


def wall_points(walls, step=0.025):
    """Points every `step` along the wall segments (a saved map's obstacle points)."""
    pts = []
    for x1, y1, x2, y2 in walls:
        n = max(1, int(math.hypot(x2 - x1, y2 - y1) / step))
        pts += [(x1 + (x2 - x1) * k / n, y1 + (y2 - y1) * k / n) for k in range(n + 1)]
    return np.array(pts)


def goto_doorway(goal, prior_walls, steps=1500):
    """The doorway room (map frame = the simulator's): the robot in the corridor goes to `goal` (map frame) in the
    room beyond the doorway. prior_walls: the saved map's walls (map frame segments)."""
    from navette import config
    from navette.runtime import loop
    from navette.runtime.controller import cap_speed

    from test_closed_loop import ROBOT_TOML

    cfg = config.load(ROBOT_TOML)
    nav = loop.new_navigator(cfg, "explore", cfg.behaviour.forward_v, True)
    walls, start = sim2d.room("doorway")
    sim = sim2d.Sim(walls, start, seed=2, noise=0.01)
    logs = []
    slam = SimpleNamespace(chunk=SimpleNamespace(T=tuple(T)), wall_points=lambda: wall_points(prior_walls))
    goto = loop.Goto(goal, slam, logs.append)
    Tinv = inverse(T[None])

    def step(t, dt, pose, scan, cam_h, a, v, w, v_prev):
        odom = compose(Tinv, np.asarray(pose, float)[None])[0]  # what the robot's odometry says
        assert goto.update(nav, False) is None
        out = nav.step(t, dt, tuple(odom), Scan(**scan), cam_h, a, v, w, v_prev)
        v, w = cap_speed(out.v, out.w, cfg.controller.v_max, cfg.controller.w_max)
        return SimpleNamespace(v=v, w=w, finished=out.finished, blind_stop=out.blind_stop)

    _, summary = sim2d.run(sim, step, steps=steps)
    return sim, summary, nav, logs


@pytest.mark.parametrize("closed_door", [False, True])
def test_goto_reaches_the_goal_through_the_doorway_and_turns_to_its_heading(closed_door):
    """The saved map as the world (closed_door False), or with the doorway closed in it (a door shut that day):
    the prior gives no path, the plan without it goes to the doorway, which the camera sees open."""
    walls, _ = sim2d.room("doorway")
    prior = np.vstack([walls, [[4.05, 0.2, 4.05, 1.0]]]) if closed_door else walls
    goal = (5.5, 0.6, math.pi / 2)
    sim, summary, nav, logs = goto_doorway(goal, prior)
    print(f"\nclosed door {closed_door}: {summary}, pose {np.round(sim.pose, 2)}, {logs}")
    assert summary["finished_at"] is not None and not summary["collided"]
    assert nav.goal_state == "arrived" and "goto: arrived" in logs
    assert math.hypot(sim.pose[0] - goal[0], sim.pose[1] - goal[1]) < 0.25
    assert abs(math.remainder(sim.pose[2] - goal[2], 2 * math.pi)) < math.radians(15)


def test_the_pictures_frame_inverts_its_pixels():
    """SlamView.frame (the page's goalOf formula) maps a drawn pixel back to its map point (within a pixel)."""
    pytest.importorskip("cv2")
    from navette.runtime.slam_view import SlamView

    walls, _ = sim2d.room("doorway")
    view = SlamView(wall_points(walls))
    view.draw(goal=(5.5, 0.6, 1.0))
    f = view.frame()
    pts = np.array([[5.5, 0.6], [0.3, 1.1], [6.8, -0.9]])
    col, row, ok = view._px(pts)
    assert ok.all()
    x, y = f["x_max"] - (row - f["top"]) / f["k"], f["y_max"] - col / f["k"]
    assert np.abs(x - pts[:, 0]).max() <= 1.0 / f["k"] and np.abs(y - pts[:, 1]).max() <= 1.0 / f["k"]


def test_goto_stops_without_a_placement_once_the_relocalisation_is_over():
    from navette.runtime import loop

    slam = SimpleNamespace(chunk=SimpleNamespace(T=None), wall_points=lambda: np.zeros((0, 2)))
    goto = loop.Goto((1.0, 0.0, 0.0), slam, lambda m: None)
    nav = SimpleNamespace(set_goal=lambda *a: pytest.fail("no goal without a placement"))
    assert goto.update(nav, relocalising=True) is None           # still turning / relocalising: wait
    assert "unknown" in goto.update(nav, relocalising=False)       # over, not placed: stop
