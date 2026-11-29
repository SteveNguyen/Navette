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
    # the saved map observed the whole room (its walls' bounding box)
    lo, hi = np.min(np.reshape(walls, (-1, 2)), 0), np.max(np.reshape(walls, (-1, 2)), 0)
    xs, ys = np.meshgrid(np.arange(lo[0], hi[0], 0.05), np.arange(lo[1], hi[1], 0.05))
    seen = np.column_stack([xs.ravel(), ys.ravel()])
    slam = SimpleNamespace(chunk=SimpleNamespace(T=tuple(T)), prior_points=lambda: (wall_points(prior_walls), seen))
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


def smeared(walls, d=(-0.15, -0.075, 0.075, 0.15)):
    """A saved map merged from runs that drifted (robot 1, 2026-11-28): each wall again shifted by d along x and
    along y, a band ~0.3 m thick that closes gaps narrower than that."""
    walls = np.asarray(walls, float)
    return np.vstack([walls] + [walls + [s, 0, s, 0] for s in d] + [walls + [0, s, 0, s] for s in d])


@pytest.mark.parametrize("prior", ["same", "closed_door", "smeared_closed"])
def test_goto_reaches_the_goal_through_the_doorway_and_turns_to_its_heading(prior):
    """The saved map as the world, with the doorway closed in it (a door shut that day), or also smeared: its
    walls a cost of the plan, not obstacles, the plan crosses as little of them as it can (the doorway, which
    the camera sees open). Before (prior walls as obstacles, without them when no path): straight through the
    walls."""
    walls, _ = sim2d.room("doorway")
    closed = np.vstack([walls, [[4.05, 0.2, 4.05, 1.0]]])
    prior_walls = {"same": walls, "closed_door": closed, "smeared_closed": smeared(closed)}[prior]
    goal = (5.5, 0.6, math.pi / 2)
    sim, summary, nav, logs = goto_doorway(goal, prior_walls)
    print(f"\nprior {prior}: {summary}, pose {np.round(sim.pose, 2)}, {logs}")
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

    slam = SimpleNamespace(chunk=SimpleNamespace(T=None), prior_points=lambda: (np.zeros((0, 2)), np.zeros((0, 2))))
    goto = loop.Goto((1.0, 0.0, 0.0), slam, lambda m: None)
    nav = SimpleNamespace(set_goal=lambda *a: pytest.fail("no goal without a placement"))
    assert goto.update(nav, relocalising=True) is None           # still turning / relocalising: wait
    assert "unknown" in goto.update(nav, relocalising=False)       # over, not placed: stop


def test_the_prior_keeps_the_walls_most_submaps_saw_and_opens_a_smeared_doorway():
    """prior_layers: 4 submaps saw a 2 x 2 m area with a wall at x = 1 and a doorway |y| < 0.4; one of them
    drifted and put its wall across the doorway. Walls by evidence (> half of the submaps seeing the cell): the
    wall stays, the doorway is open."""
    from navette.runtime.slam_shadow import prior_layers

    xs, ys = np.meshgrid(np.arange(0.0, 2.0, 0.05) + 0.025, np.arange(-1.0, 1.0, 0.05) + 0.025)
    area = np.column_stack([xs.ravel(), ys.ravel()])
    y = np.arange(-1.0, 1.0, 0.05) + 0.025
    wall = np.column_stack([np.full(len(y), 1.025), y])
    with_door = wall[np.abs(wall[:, 1]) > 0.4]
    subs = [SimpleNamespace(points=with_door, observed=area) for _ in range(3)]
    subs.append(SimpleNamespace(points=wall, observed=area))  # the drifted one: the doorway shut
    walls, seen = prior_layers(subs, np.zeros((4, 3)))
    assert len(seen) == len(area)
    on_wall = np.abs(walls[:, 0] - 1.025) < 1e-6
    assert on_wall.all() and np.abs(walls[:, 1]).min() > 0.4      # the doorway open
    assert on_wall.sum() == len(with_door)                        # the rest of the wall kept


def test_a_goto_start_keeps_the_runs_map_and_its_blocked_cells():
    from navette import config
    from navette.runtime import loop

    from test_closed_loop import ROBOT_TOML

    cfg = config.load(ROBOT_TOML)
    old = loop.new_navigator(cfg, "explore", cfg.behaviour.forward_v, True)
    new = loop.new_navigator(cfg, "explore", cfg.behaviour.forward_v, True)
    n = old.grid.n
    lo = np.zeros((n, n), np.float32)
    lo[100:110, 50:60], lo[200:210, 50:60] = 2.0, -2.0  # an obstacle, a free patch
    old.grid.set_map(-6.0, -6.0, lo)
    old.grid.forbid(np.array([[1.0, 1.0]]))
    old.grid.drive(np.array([[0.5, 0.5], [0.55, 0.5]]))
    logs = []
    loop.keep_map(old, new, logs.append)
    assert (new.grid.x0, new.grid.y0) == (-6.0, -6.0)
    assert np.array_equal(new.grid.log_odds, old.grid.log_odds)
    assert np.array_equal(new.grid.forbidden, old.grid.forbidden) and new.grid.forbidden.sum() == 1
    assert np.array_equal(new.grid.driven, old.grid.driven) and new.grid.driven.sum() == 2
    assert "keeps this session's map" in logs[0]
    empty = loop.new_navigator(cfg, "explore", cfg.behaviour.forward_v, True)
    loop.keep_map(empty, new, logs.append)  # nothing seen yet: nothing to keep
    assert len(logs) == 1


def test_the_goal_path_for_the_page_is_in_the_map_frame():
    from navette.runtime import loop

    slam = SimpleNamespace(chunk=SimpleNamespace(T=tuple(T)))
    goto = loop.Goto((1.0, 0.0, 0.0), slam, lambda m: None)
    odom = np.column_stack([np.linspace(0, 3, 301), np.zeros(301)])
    got = np.array(goto.path_map(SimpleNamespace(path=odom)))
    assert len(got) <= 101 and np.allclose(got[[0, -1]], compose(np.broadcast_to(T, (2, 3)),
                                                                   np.c_[odom[[0, -1]], [0, 0]])[:, :2], atol=1e-3)
    assert goto.path_map(SimpleNamespace(path=None)) is None
    slam.chunk.T = None
    assert goto.path_map(SimpleNamespace(path=odom)) is None


def test_with_the_live_map_the_goal_and_path_go_through_the_held_correction():
    """[slam] live: the navigator's frame is held o odom (a loop closure turned it 6 deg); T is map <- odom.
    The goal given to the navigator and the path drawn on the page use map <- nav = T o held^-1: the same map
    point as in odometry, moved by held. Robot 1, 2026-11-29: the live map rotated against the goal and walls."""
    from navette.runtime import loop

    held = np.array([0.2, -0.1, math.radians(6.0)])  # nav <- odom
    goals = []
    nav = SimpleNamespace(set_goal=lambda *g: goals.append(g), grid=None, goal_state="")
    slam = SimpleNamespace(chunk=SimpleNamespace(T=tuple(T)))
    goal = np.array([3.0, 1.0, 0.5])
    loop.Goto(goal, slam, lambda m: None, held=lambda: held).update(nav, False)
    in_odom = compose(inverse(T[None]), goal[None])[0]
    assert np.allclose(goals[0], compose(held[None], in_odom[None])[0], atol=1e-9)
    path_nav = np.array([[0.0, 0.0], [1.0, 0.5]])
    goto = loop.Goto(goal, slam, lambda m: None, held=lambda: held)
    got = np.array(goto.path_map(SimpleNamespace(path=path_nav)))
    want = compose(np.broadcast_to(T, (2, 3)), compose(np.broadcast_to(inverse(held[None]), (2, 3)),
                                                       np.c_[path_nav, [0, 0]]))[:, :2]
    assert np.allclose(got, want, atol=1e-3)


def test_the_placement_is_of_the_corrected_frame_and_goto_follows_the_latest_correction():
    """Chunk.T is map <- corrected (SlamShadow._placement: the look anchor moved by the loop correction at its
    frame). Two fixes of the same true placement, one before and one after a +6 deg loop closure, agree (built
    on raw odometry anchors they differed by the closure). Goto then maps through T o C o held^-1."""
    from navette.runtime import loop
    from navette.runtime.slam_live import Correction
    from navette.runtime.slam_shadow import SlamShadow

    P = np.array([1.0, 2.0, 0.3])                       # the true map <- corrected
    C = np.array([0.1, -0.2, math.radians(6.0)])         # the loop correction from frame 1 on
    corr = np.array([[0.0, 0.0, 0.0], C, C])
    c = SimpleNamespace(fe=SimpleNamespace(corrections=lambda: corr))
    for frame, anchor in [(0, np.array([0.5, 0.0, 0.2])), (2, np.array([2.0, 1.0, -0.4]))]:
        corrected = compose(corr[frame][None], anchor[None])[0]
        pose = compose(P[None], corrected[None])[0]     # where the look found the anchor in the map
        assert np.allclose(SlamShadow._placement(c, pose, anchor, frame), P, atol=1e-9)
    chunk = SimpleNamespace(T=tuple(P))
    slam = SimpleNamespace(chunk=chunk, chunks=[chunk], correction=Correction(0, 1, [0.0, 1.0], [C, C]))
    want = compose(P[None], C[None])[0]                 # map <- odom
    assert np.allclose(loop.Goto((0, 0, 0), slam, None).map_from_nav(), want, atol=1e-9)
    live = loop.Goto((0, 0, 0), slam, None, held=lambda: C).map_from_nav()  # the live map holds C
    assert np.allclose(live, P, atol=1e-9)


def test_a_start_with_the_live_map_keeps_the_keyframes_for_the_next_rebuild():
    """keep_live_map: the new navigator's grid takes the old one's keyframes too (keep_map's copy forgets them),
    so a loop closure after the START rebuilds what the earlier STARTs saw."""
    from navette import config
    from navette.runtime import loop

    from test_closed_loop import ROBOT_TOML

    cfg = config.load(ROBOT_TOML)
    old = loop.new_navigator(cfg, "explore", cfg.behaviour.forward_v, True)
    new = loop.new_navigator(cfg, "explore", cfg.behaviour.forward_v, True)
    scan = Scan(**sim2d.scan_arrays(np.array([], int), np.array([]), 0.2, 2.5, 0.05))
    for k in range(3):
        old.grid.update(float(k), (0.3 * k, 0.0, 0.0), scan, force=True)
    old.grid.forbid(np.array([[0.3, 0.0]]))
    lo = np.array(old.grid.log_odds)
    logs = []
    loop.keep_live_map(old, new, logs.append)
    assert len(new.grid.keyframes) == 3 and np.array_equal(new.grid.log_odds, lo)
    assert new.grid.forbidden.sum() == 1 and "3 keyframes" in logs[0]
    new.grid.set_keyframe_poses([(x, y + 0.5, th) for x, y, th in new.grid.keyframes])
    new.grid.replay()  # what the old navigator saw follows the correction
    assert not np.array_equal(new.grid.log_odds, lo)


def test_an_unreachable_goal_says_why_and_saves_the_grid(tmp_path):
    """Robot 1, 2026-11-28: every goal unreachable, from wherever the robot stood, and not reproduced offline: at
    'unreachable' the obstacles near the robot and the goal are logged and the grid saved in the run folder."""
    from navette import config
    from navette.runtime import loop

    from test_closed_loop import ROBOT_TOML

    cfg = config.load(ROBOT_TOML)
    nav = loop.new_navigator(cfg, "explore", cfg.behaviour.forward_v, True)
    n = nav.grid.n
    lo = np.full((n, n), -2.0, np.float32)  # all seen free...
    c = n // 2
    lo[c - 8:c + 9, c - 8:c + 9] = 2.0      # ...but a closed box round the robot (cells of 0.05 m)
    lo[c - 6:c + 7, c - 6:c + 7] = -2.0
    nav.grid.set_map(-c * nav.grid.res, -c * nav.grid.res, lo)
    slam = SimpleNamespace(chunk=SimpleNamespace(T=(0.0, 0.0, 0.0)), prior_points=lambda: (np.zeros((0, 2)),) * 2)
    logs = []
    goto = loop.Goto((2.0, 0.0, 0.0), slam, logs.append, str(tmp_path))
    pose = (0.0, 0.0, 0.0)
    scan = Scan(**sim2d.scan_arrays(np.array([], int), np.array([]), 0.2, 2.5, 0.05))
    for t in range(3):
        assert goto.update(nav, False, pose) is None
        nav.step(float(t), 0.1, pose, scan, 0.26, 0.0, 0.0, 0.0, 0.0)
    assert goto.state == "unreachable", logs
    why = [m for m in logs if m.startswith("goto: unreachable from")]
    assert len(why) == 1 and "nearest obstacle 0.3" in why[0], logs
    d = np.load(tmp_path / "goto_unreachable_0.npz")
    assert d["obst"].shape == (n, n) and np.allclose(d["goal"][:2], (2.0, 0.0)) and np.allclose(d["pose"], pose)
