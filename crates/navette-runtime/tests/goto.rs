//! Port of tests/test_goto.py: the goto mode closed-loop (nav_loop::Goto + the core Navigator's goal, the 2-D
//! simulator): the goal and the saved map's walls in the map frame, the robot's odometry in another frame (T:
//! map <- odom, as a relocalised chunk's); the robot reaches the goal through the doorway and turns to its
//! heading. The SLAM shadow is a test double of the calls Goto makes (Python: a SimpleNamespace).
//!
//! Not ported (the code they test is not ported): test_the_pictures_frame_inverts_its_pixels (SlamView,
//! OpenCV), test_the_prior_keeps_the_walls_most_submaps_saw_and_opens_a_smeared_doorway (slam_shadow's
//! prior_layers), and in test_the_placement_is_of_the_corrected_frame_... the SlamShadow._placement half.

mod common;

use std::any::Any;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use common::sim2d::{self, Segment, StepOut};
use navette_core::geometry::{Point2, Pose2};
use navette_core::navigator::Navigator;
use navette_core::scan::Scan;
use navette_runtime::config::{self, Config};
use navette_runtime::controller::{cap_speed, Log};
use navette_runtime::interfaces::ImuSample;
use navette_runtime::nav_loop::{self, Goto, Nav, NavOut};
use navette_runtime::numpy::remainder;
use navette_runtime::slam::{compose, inverse, Pose3, Slam, SlamLive};

const T: Pose3 = [1.0, -0.5, 0.3]; // map <- odom

fn robot_toml() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../robots/reachy_poussah.toml")
}

fn cfg() -> Config {
    config::load(robot_toml()).unwrap()
}

fn navigator(cfg: &Config) -> Navigator {
    nav_loop::new_navigator(cfg, "explore", cfg.behaviour.forward_v, true).unwrap()
}

fn logger() -> (Log, Arc<Mutex<Vec<String>>>) {
    let logs = Arc::new(Mutex::new(Vec::new()));
    let l = logs.clone();
    (
        Arc::new(move |m: &str| l.lock().unwrap().push(m.to_owned())),
        logs,
    )
}

fn quiet() -> Log {
    Arc::new(|_: &str| {})
}

/// The calls Goto makes on the SLAM shadow: the chunk's placement T, its loop correction, the prior.
#[derive(Default)]
struct FakeSlam {
    placement: Option<Pose3>,
    correction: Option<Pose3>,
    walls: Vec<Point2>,
    seen: Vec<Point2>,
}

impl Slam for FakeSlam {
    fn chunk_id(&self) -> u64 {
        0
    }
    fn request_checkpoint(&mut self) {}
    fn add_imu(&mut self, _: &[ImuSample]) {}
    fn set_moving(&mut self, _: bool, _: f64) {}
    fn needs_reloc(&self) -> bool {
        false
    }
    fn relocalising(&self) -> bool {
        false
    }
    fn mark_stuck(&mut self, _: f64) {}
    fn step(
        &mut self,
        _: f64,
        _: (f64, f64, f64),
        _: &Scan,
        _: f64,
        _: f64,
        _: Option<(usize, usize, Vec<u8>)>,
        _: bool,
        _: [f64; 3],
        _: (f64, f64),
        _: bool,
    ) {
    }
    fn status(&self) -> String {
        String::new()
    }
    fn view_jpg(&self) -> Option<Arc<Vec<u8>>> {
        None
    }
    fn view_frame(&self) -> Option<serde_json::Value> {
        None
    }
    fn goal(&self) -> Option<Pose3> {
        None
    }
    fn set_goal(&mut self, _: Option<Pose3>) {}
    fn save(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn chunk_placement(&self) -> Option<Pose3> {
        self.placement
    }
    fn chunk_correction(&self) -> Option<Pose3> {
        self.correction
    }
    fn prior_points(&self) -> (Vec<Point2>, Vec<Point2>) {
        (self.walls.clone(), self.seen.clone())
    }
    fn begin_look(&mut self, _: Pose3) {}
    fn request_end_look(&mut self) {}
    fn make_live(&mut self) -> Box<dyn SlamLive> {
        unimplemented!("not used by Goto")
    }
}

/// A navigator double: records set_goal, has a path (or not), no grid (Python: a SimpleNamespace).
#[derive(Default)]
struct PathNav {
    path: Option<Vec<Point2>>,
    goals: Vec<[f64; 3]>,
    /// set_goal must not be called
    no_goal: bool,
}

impl Nav for PathNav {
    fn step(
        &mut self,
        _: f64,
        _: f64,
        _: [f64; 3],
        _: &Scan,
        _: f64,
        _: f64,
        _: f64,
        _: f64,
        _: f64,
    ) -> NavOut {
        unreachable!()
    }
    fn observe(&mut self, _: f64, _: [f64; 3], _: &Scan, _: f64) {}
    fn set_request(&mut self, _: f64, _: f64, _: f64) {}
    fn set_goal(&mut self, x: f64, y: f64, theta: f64) {
        assert!(!self.no_goal, "no goal without a placement");
        self.goals.push([x, y, theta]);
    }
    fn goal_state(&self) -> String {
        String::new() // Python's double: goal_state = ""
    }
    fn path(&self) -> Option<&[Point2]> {
        self.path.as_deref()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// numpy's arange(start, stop, step) (n = ceil((stop - start) / step), start + i * step).
fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let n = ((stop - start) / step).ceil().max(0.0) as usize;
    (0..n).map(|i| start + i as f64 * step).collect()
}

/// Points every `step` along the wall segments (a saved map's obstacle points).
fn wall_points(walls: &[Segment], step: f64) -> Vec<Point2> {
    let mut pts = Vec::new();
    for &[x1, y1, x2, y2] in walls {
        let n = 1usize.max(((x2 - x1).hypot(y2 - y1) / step) as usize);
        for k in 0..=n {
            pts.push([
                x1 + (x2 - x1) * k as f64 / n as f64,
                y1 + (y2 - y1) * k as f64 / n as f64,
            ]);
        }
    }
    pts
}

/// The doorway room (map frame = the simulator's): the robot in the corridor goes to `goal` (map frame) in
/// the room beyond the doorway. prior_walls: the saved map's walls (map frame segments).
fn goto_doorway(
    goal: Pose3,
    prior_walls: &[Segment],
    steps: usize,
) -> (sim2d::Sim, sim2d::Summary, Navigator, Vec<String>) {
    let cfg = cfg();
    let mut nav = navigator(&cfg);
    let (walls, start) = sim2d::room("doorway");
    let mut sim = sim2d::Sim::new(walls.clone(), start, 2, 0.01);
    let (log, logs) = logger();
    // the saved map observed the whole room (its walls' bounding box)
    let xs_all: Vec<f64> = walls.iter().flat_map(|w| [w[0], w[2]]).collect();
    let ys_all: Vec<f64> = walls.iter().flat_map(|w| [w[1], w[3]]).collect();
    let mn = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let mx = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (xs, ys) = (
        arange(mn(&xs_all), mx(&xs_all), 0.05),
        arange(mn(&ys_all), mx(&ys_all), 0.05),
    );
    let seen: Vec<Point2> = ys.iter().flat_map(|y| xs.iter().map(move |x| [*x, *y])).collect();
    let slam = FakeSlam {
        placement: Some(T),
        walls: wall_points(prior_walls, 0.025),
        seen,
        ..Default::default()
    };
    let mut goto = Goto::new(goal, log, None);
    let tinv = inverse(T);
    let (v_max, w_max) = (cfg.controller.v_max, cfg.controller.w_max);
    let mut step =
        |t: f64, dt: f64, pose: [f64; 3], scan: &Scan, cam_h: f64, a: f64, v: f64, w: f64, v_prev: f64| {
            let odom = compose(tinv, pose); // what the robot's odometry says
            assert!(goto.update(&mut nav, &slam, false, None, None).is_none());
            let out = Nav::step(&mut nav, t, dt, odom, scan, cam_h, a, v, w, v_prev);
            let (v, w) = cap_speed(out.v, out.w, v_max, w_max);
            StepOut {
                v,
                w,
                finished: out.finished,
                blind_stop: out.blind_stop,
            }
        };
    let (_, summary) = sim2d::run(&mut sim, &mut step, None, steps, sim2d::DT, 3, 0);
    let logs = logs.lock().unwrap().clone();
    (sim, summary, nav, logs)
}

/// A saved map merged from runs that drifted: each wall again shifted by d along x and along y.
fn smeared(walls: &[Segment]) -> Vec<Segment> {
    let d = [-0.15, -0.075, 0.075, 0.15];
    let mut out = walls.to_vec();
    for s in d {
        out.extend(walls.iter().map(|w| [w[0] + s, w[1], w[2] + s, w[3]]));
    }
    for s in d {
        out.extend(walls.iter().map(|w| [w[0], w[1] + s, w[2], w[3] + s]));
    }
    out
}

fn goto_reaches_the_goal(prior: &str) {
    let (walls, _) = sim2d::room("doorway");
    let mut closed = walls.clone();
    closed.push([4.05, 0.2, 4.05, 1.0]);
    let prior_walls = match prior {
        "same" => walls,
        "closed_door" => closed,
        "smeared_closed" => smeared(&closed),
        _ => unreachable!(),
    };
    let goal = [5.5, 0.6, std::f64::consts::FRAC_PI_2];
    let (sim, summary, nav, logs) = goto_doorway(goal, &prior_walls, 1500);
    println!("prior {prior}: {summary:?}, pose {:?}, {logs:?}", sim.pose);
    assert!(
        summary.finished_at.is_some() && !summary.collided,
        "{prior}: {summary:?}"
    );
    assert!(
        nav.goal_state() == "arrived" && logs.iter().any(|m| m == "goto: arrived"),
        "{prior}: {logs:?}"
    );
    assert!(
        (sim.pose[0] - goal[0]).hypot(sim.pose[1] - goal[1]) < 0.25,
        "{prior}: {:?}",
        sim.pose
    );
    assert!(
        remainder(sim.pose[2] - goal[2], std::f64::consts::TAU).abs() < 15f64.to_radians(),
        "{prior}"
    );
}

#[test]
fn test_goto_reaches_the_goal_through_the_doorway_and_turns_to_its_heading_same() {
    goto_reaches_the_goal("same");
}

#[test]
fn test_goto_reaches_the_goal_through_the_doorway_and_turns_to_its_heading_closed_door() {
    goto_reaches_the_goal("closed_door");
}

#[test]
fn test_goto_reaches_the_goal_through_the_doorway_and_turns_to_its_heading_smeared_closed() {
    goto_reaches_the_goal("smeared_closed");
}

#[test]
fn test_goto_stops_without_a_placement_once_the_relocalisation_is_over() {
    let slam = FakeSlam::default();
    let mut goto = Goto::new([1.0, 0.0, 0.0], quiet(), None);
    let mut nav = PathNav {
        no_goal: true,
        ..Default::default()
    };
    assert!(goto.update(&mut nav, &slam, true, None, None).is_none()); // still relocalising: wait
    assert!(goto
        .update(&mut nav, &slam, false, None, None)
        .unwrap()
        .contains("unknown")); // over, not placed
}

#[test]
fn test_a_goto_start_keeps_the_runs_map_and_its_blocked_cells() {
    let cfg = cfg();
    let mut old = navigator(&cfg);
    let mut new = navigator(&cfg);
    let n = old.grid().n();
    let mut lo = vec![0.0f32; n * n];
    for i in 100..110 {
        for j in 50..60 {
            lo[i * n + j] = 2.0; // an obstacle
        }
    }
    for i in 200..210 {
        for j in 50..60 {
            lo[i * n + j] = -2.0; // a free patch
        }
    }
    old.grid_mut().set_map([-6.0, -6.0], &lo);
    old.grid_mut().forbid(&[[1.0, 1.0]]);
    old.grid_mut().drive(&[[0.5, 0.5], [0.55, 0.5]]);
    let (log, logs) = logger();
    nav_loop::keep_map(&old, &mut new, &log);
    let (og, ng) = (old.grid(), new.grid());
    assert_eq!(ng.origin(), Some([-6.0, -6.0]));
    assert_eq!(ng.log_odds(), og.log_odds());
    assert!(ng.forbidden() == og.forbidden() && ng.forbidden().iter().filter(|b| **b).count() == 1);
    assert!(ng.driven() == og.driven() && ng.driven().iter().filter(|b| **b).count() == 2);
    assert!(logs.lock().unwrap()[0].contains("keeps this session's map"));
    let empty = navigator(&cfg);
    nav_loop::keep_map(&empty, &mut new, &log); // nothing seen yet: nothing to keep
    assert_eq!(logs.lock().unwrap().len(), 1);
}

fn close_to(a: &[f64], b: &[f64], atol: f64) -> bool {
    // np.allclose: |a - b| <= atol + 1e-5 |b|
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| (x - y).abs() <= atol + 1e-5 * y.abs())
}

#[test]
fn test_the_goal_path_for_the_page_is_in_the_map_frame() {
    let mut slam = FakeSlam {
        placement: Some(T),
        ..Default::default()
    };
    let goto = Goto::new([1.0, 0.0, 0.0], quiet(), None);
    // np.linspace(0, 3, 301)
    let odom: Vec<Point2> = (0..301).map(|k| [3.0 * k as f64 / 300.0, 0.0]).collect();
    let nav = PathNav {
        path: Some(odom.clone()),
        ..Default::default()
    };
    let got = goto.path_map(&nav, &slam, None, 100).unwrap();
    assert!(got.len() <= 101);
    for (g, o) in [(got[0], odom[0]), (*got.last().unwrap(), *odom.last().unwrap())] {
        let want = compose(T, [o[0], o[1], 0.0]);
        assert!(close_to(&g, &want[..2], 1e-3), "{g:?} {want:?}");
    }
    assert!(goto.path_map(&PathNav::default(), &slam, None, 100).is_none());
    slam.placement = None;
    assert!(goto.path_map(&nav, &slam, None, 100).is_none());
}

#[test]
fn test_with_the_live_map_the_goal_and_path_go_through_the_held_correction() {
    let held: Pose3 = [0.2, -0.1, 6f64.to_radians()]; // nav <- odom
    let mut nav = PathNav::default();
    let slam = FakeSlam {
        placement: Some(T),
        ..Default::default()
    };
    let goal = [3.0, 1.0, 0.5];
    Goto::new(goal, quiet(), None).update(&mut nav, &slam, false, None, Some(held));
    let in_odom = compose(inverse(T), goal);
    assert!(
        close_to(&nav.goals[0], &compose(held, in_odom), 1e-9),
        "{:?}",
        nav.goals
    );
    let path_nav = vec![[0.0, 0.0], [1.0, 0.5]];
    let goto = Goto::new(goal, quiet(), None);
    let got = goto.path_map(
        &PathNav {
            path: Some(path_nav.clone()),
            ..Default::default()
        },
        &slam,
        Some(held),
        100,
    );
    let got = got.unwrap();
    for (g, p) in got.iter().zip(&path_nav) {
        let want = compose(T, compose(inverse(held), [p[0], p[1], 0.0]));
        assert!(close_to(g, &want[..2], 1e-3), "{g:?} {want:?}");
    }
}

#[test]
fn test_the_placement_is_of_the_corrected_frame_and_goto_follows_the_latest_correction() {
    // The first half (SlamShadow._placement agreeing before and after a loop closure) is the SLAM shadow's,
    // not ported. Goto's half: it maps through T o C o held^-1.
    let p: Pose3 = [1.0, 2.0, 0.3]; // the true map <- corrected
    let c: Pose3 = [0.1, -0.2, 6f64.to_radians()]; // the loop correction, this chunk's latest
    let slam = FakeSlam {
        placement: Some(p),
        correction: Some(c),
        ..Default::default()
    };
    let want = compose(p, c); // map <- odom
    let goto = Goto::new([0.0, 0.0, 0.0], quiet(), None);
    assert!(close_to(&goto.map_from_nav(&slam, None).unwrap(), &want, 1e-9));
    let live = goto.map_from_nav(&slam, Some(c)).unwrap(); // the live map holds C
    assert!(close_to(&live, &p, 1e-9), "{live:?}");
}

fn empty_scan() -> Scan {
    sim2d::scan_arrays(&[], &[], 0.2, 2.5, 0.05)
}

#[test]
fn test_a_start_with_the_live_map_keeps_the_keyframes_for_the_next_rebuild() {
    let cfg = cfg();
    let mut old = navigator(&cfg);
    let mut new = navigator(&cfg);
    let scan = empty_scan();
    for k in 0..3 {
        // the bindings' defaults: sigma None, h 0.35, max_range None
        old.grid_mut().update(
            k as f64,
            Pose2::new(0.3 * k as f64, 0.0, 0.0),
            &scan,
            None,
            0.35,
            None,
            true,
        );
    }
    old.grid_mut().forbid(&[[0.3, 0.0]]);
    let lo = old.grid().log_odds().to_vec();
    let (log, logs) = logger();
    nav_loop::keep_live_map(&mut old, &mut new, &log);
    let g = new.grid();
    assert!(g.keyframes().len() == 3 && g.log_odds() == lo.as_slice());
    assert!(
        g.forbidden().iter().filter(|b| **b).count() == 1 && logs.lock().unwrap()[0].contains("3 keyframes")
    );
    for k in new.grid_mut().keyframes_mut() {
        k.pose = Pose2::new(k.pose.x, k.pose.y + 0.5, k.pose.theta);
    }
    new.grid_mut().replay(); // what the old navigator saw follows the correction
    assert!(new.grid().log_odds() != lo.as_slice());
}

#[test]
fn test_an_unreachable_goal_says_why_and_saves_the_grid() {
    // The grid's npz (goto_unreachable_<n>.npz) is not written by the port (no npz writer): the log is
    // checked, and that Goto counted the dump it would have made.
    let cfg = cfg();
    let mut nav = navigator(&cfg);
    let (n, res) = (nav.grid().n(), nav.grid().params().res);
    let mut lo = vec![-2.0f32; n * n]; // all seen free...
    let c = n / 2;
    for i in c - 8..c + 9 {
        for j in c - 8..c + 9 {
            lo[i * n + j] = 2.0; // ...but a closed box round the robot (cells of 0.05 m)
        }
    }
    for i in c - 6..c + 7 {
        for j in c - 6..c + 7 {
            lo[i * n + j] = -2.0;
        }
    }
    nav.grid_mut()
        .set_map([-(c as f64) * res, -(c as f64) * res], &lo);
    let slam = FakeSlam {
        placement: Some([0.0, 0.0, 0.0]),
        ..Default::default()
    };
    let (log, logs) = logger();
    let tmp = std::env::temp_dir().join(format!("navette-goto-{}", std::process::id()));
    let mut goto = Goto::new([2.0, 0.0, 0.0], log, Some(tmp));
    let pose = [0.0, 0.0, 0.0];
    let scan = empty_scan();
    for t in 0..3 {
        assert!(goto.update(&mut nav, &slam, false, Some(pose), None).is_none());
        Nav::step(&mut nav, t as f64, 0.1, pose, &scan, 0.26, 0.0, 0.0, 0.0, 0.0);
    }
    let logs = logs.lock().unwrap().clone();
    assert_eq!(goto.state, "unreachable", "{logs:?}");
    let why: Vec<&String> = logs
        .iter()
        .filter(|m| m.starts_with("goto: unreachable from"))
        .collect();
    assert!(
        why.len() == 1 && why[0].contains("nearest obstacle 0.3"),
        "{logs:?}"
    );
    assert_eq!(goto.n_unreachable, 1);
}
