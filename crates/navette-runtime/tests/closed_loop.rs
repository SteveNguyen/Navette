//! Port of tests/test_closed_loop.py (read side by side): closed-loop properties with the core's Navigator
//! itself driving the 2-D simulator (tests/common/sim2d.rs), in the rooms, with the seeds and the parameters
//! of the golden sequences (tests/golden/navigator_*.npz), which hold what the Python prototype reached there.
//! See the Python module's docstring for the list of properties.
//!
//! The golden files' scalars are in GOLDEN below (read from the .npz files, which are not regenerated; a test
//! checks the list against the folder). sim2d's range noise is numpy's own stream (common::sim2d::Rng), so
//! these runs are the Python runs, step for step.

mod common;

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use common::sim2d::{self, Segment, Sim, StepOut, World};
use navette_core::collision_monitor::SafetyParams;
use navette_core::geometry::Pose2;
use navette_core::navigator::{NavOut, Navigator, NavigatorParams};
use navette_core::scan::Scan;
use navette_runtime::config::{self, Config, Explore};
use navette_runtime::controller::cap_speed;
use navette_runtime::nav_loop::{behaviour_of, new_navigator};
use navette_runtime::numpy::py_mod;

/// The scalars of a golden sequence (tests/golden/<name>.npz).
#[derive(Clone, Copy, Debug)]
struct Golden {
    name: &'static str,
    room: &'static str,
    behaviour: &'static str,
    odometry: bool,
    resume_n: u32,
    forward_v: f64,
    seed: u64,
    noise: f64,
    steps: usize,
    /// radius, margin, v_max, decel, latency, unseen_m, reverse_max, step
    safety: [f64; 8],
    n_speeds: usize,
    free_cells: i64,
    finished_at: i64,
    min_clearance: f64,
    travelled: f64,
}

#[rustfmt::skip]
const GOLDEN: &[Golden] = &[
    Golden { name: "navigator_clutter_default", room: "clutter", behaviour: "explore", odometry: true, resume_n: 2, forward_v: 0.15, seed: 21, noise: 0.01, steps: 1300, safety: [0.13, 0.05, 0.4, 0.5, 0.15, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 6650, finished_at: -1, min_clearance: 0.30169918456619754, travelled: 28.664272194057418 },
    Golden { name: "navigator_clutter_live", room: "clutter", behaviour: "explore", odometry: true, resume_n: 2, forward_v: 0.15, seed: 22, noise: 0.01, steps: 1300, safety: [0.13, 0.05, 0.4, 0.64, 1.53, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 6672, finished_at: -1, min_clearance: 0.29021150635354914, travelled: 28.805169115767466 },
    Golden { name: "navigator_doorway_default", room: "doorway", behaviour: "explore", odometry: true, resume_n: 2, forward_v: 0.15, seed: 11, noise: 0.01, steps: 1300, safety: [0.13, 0.05, 0.4, 0.5, 0.15, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 5194, finished_at: -1, min_clearance: 0.3298698829827077, travelled: 23.908045977011483 },
    Golden { name: "navigator_doorway_live", room: "doorway", behaviour: "explore", odometry: true, resume_n: 2, forward_v: 0.15, seed: 12, noise: 0.01, steps: 1300, safety: [0.13, 0.05, 0.4, 0.64, 1.53, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 5186, finished_at: -1, min_clearance: 0.32079751771074255, travelled: 28.172413793103452 },
    Golden { name: "navigator_forward_box_default", room: "box", behaviour: "forward", odometry: true, resume_n: 2, forward_v: 0.15, seed: 61, noise: 0.01, steps: 220, safety: [0.13, 0.05, 0.4, 0.5, 0.15, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 1791, finished_at: -1, min_clearance: 0.21551724137931627, travelled: 1.9844827586206861 },
    Golden { name: "navigator_forward_box_live", room: "box", behaviour: "forward", odometry: true, resume_n: 2, forward_v: 0.15, seed: 62, noise: 0.01, steps: 220, safety: [0.13, 0.05, 0.4, 0.64, 1.53, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 1792, finished_at: -1, min_clearance: 0.22241379310345177, travelled: 1.977586206896548 },
    Golden { name: "navigator_forward_fast_live", room: "box", behaviour: "forward", odometry: true, resume_n: 2, forward_v: 0.3, seed: 73, noise: 0.01, steps: 220, safety: [0.13, 0.05, 0.4, 0.64, 1.53, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 1526, finished_at: -1, min_clearance: 0.2413793103448274, travelled: 1.9586206896551723 },
    Golden { name: "navigator_forward_no_odometry", room: "box", behaviour: "forward", odometry: false, resume_n: 2, forward_v: 0.15, seed: 72, noise: 0.01, steps: 220, safety: [0.13, 0.05, 0.4, 0.5, 0.15, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 0, finished_at: -1, min_clearance: 0.4931034482758654, travelled: 1.7068965517241352 },
    Golden { name: "navigator_forward_side_box_glance", room: "side_box", behaviour: "forward", odometry: true, resume_n: 1, forward_v: 0.15, seed: 71, noise: 0.0, steps: 120, safety: [0.13, 0.05, 0.4, 0.5, 0.15, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 1735, finished_at: -1, min_clearance: 0.25, travelled: 2.0022717131986254 },
    Golden { name: "navigator_open_default", room: "open", behaviour: "explore", odometry: true, resume_n: 2, forward_v: 0.15, seed: 1, noise: 0.01, steps: 1600, safety: [0.13, 0.05, 0.4, 0.5, 0.15, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 4459, finished_at: 1002, min_clearance: 0.3096638619574793, travelled: 22.827586206896537 },
    Golden { name: "navigator_open_live", room: "open", behaviour: "explore", odometry: true, resume_n: 2, forward_v: 0.15, seed: 2, noise: 0.01, steps: 1600, safety: [0.13, 0.05, 0.4, 0.64, 1.53, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 4519, finished_at: 952, min_clearance: 0.3137566313150535, travelled: 21.942528735632205 },
    Golden { name: "navigator_small_default", room: "small", behaviour: "explore", odometry: true, resume_n: 2, forward_v: 0.15, seed: 41, noise: 0.01, steps: 700, safety: [0.13, 0.05, 0.4, 0.5, 0.15, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 1603, finished_at: 486, min_clearance: 0.31737907362975815, travelled: 8.321839080459773 },
    Golden { name: "navigator_small_live", room: "small", behaviour: "explore", odometry: true, resume_n: 2, forward_v: 0.15, seed: 42, noise: 0.01, steps: 700, safety: [0.13, 0.05, 0.4, 0.64, 1.53, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 1599, finished_at: 386, min_clearance: 0.32797388544004996, travelled: 6.218390804597704 },
    Golden { name: "navigator_wall_default", room: "wall", behaviour: "explore", odometry: true, resume_n: 2, forward_v: 0.15, seed: 31, noise: 0.01, steps: 1600, safety: [0.13, 0.05, 0.4, 0.5, 0.15, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 4512, finished_at: 1142, min_clearance: 0.34603165055205526, travelled: 23.471264367816076 },
    Golden { name: "navigator_wall_live", room: "wall", behaviour: "explore", odometry: true, resume_n: 2, forward_v: 0.15, seed: 32, noise: 0.01, steps: 1600, safety: [0.13, 0.05, 0.4, 0.64, 1.53, 0.35, 0.0, 0.02], n_speeds: 20, free_cells: 4480, finished_at: 1111, min_clearance: 0.311571958213312, travelled: 24.735632183908024 },
];

fn explore_files() -> Vec<Golden> {
    GOLDEN
        .iter()
        .copied()
        .filter(|g| !g.name.contains("forward"))
        .collect()
}

fn forward_box_files() -> Vec<Golden> {
    GOLDEN
        .iter()
        .copied()
        .filter(|g| g.name.contains("forward") && !g.name.contains("side_box"))
        .collect()
}

fn golden(part: &str) -> Golden {
    *GOLDEN
        .iter()
        .find(|g| g.name.contains(part))
        .expect("a golden sequence")
}

/// (navigator, simulator) of a golden sequence: the same room, seed, noise and parameters.
fn setup(g: &Golden) -> (Navigator, Sim) {
    let s = g.safety;
    let safety = SafetyParams {
        radius: s[0],
        margin: s[1],
        v_max: s[2],
        decel: s[3],
        latency: s[4],
        unseen_m: s[5],
        reverse_max: s[6],
        step: s[7],
        n_speeds: g.n_speeds,
    };
    let nav = Navigator::new(NavigatorParams {
        safety,
        behaviour: behaviour_of(g.behaviour).expect("behaviour"),
        odometry: g.odometry,
        resume_n: g.resume_n,
        forward_v: g.forward_v,
        ..Default::default()
    })
    .expect("navigator");
    let (walls, pose) = sim2d::room(g.room);
    (nav, Sim::new(walls, pose, g.seed, g.noise))
}

fn pose2(p: [f64; 3]) -> Pose2 {
    Pose2::new(p[0], p[1], p[2])
}

fn step_out(o: &NavOut) -> StepOut {
    StepOut {
        v: o.v,
        w: o.w,
        finished: o.finished,
        blind_stop: o.blind_stop,
    }
}

/// sim2d.run with the navigator (glance: its observe gets the head-glance frames). Returns (frames, the
/// navigator's outputs of the steps, summary).
fn run(
    nav: &mut Navigator,
    world: &mut dyn World,
    steps: usize,
    glance: bool,
) -> (Vec<sim2d::SimFrame>, Vec<NavOut>, sim2d::Summary) {
    let nav = RefCell::new(nav);
    let outs = RefCell::new(Vec::new());
    let mut step = |t: f64, dt: f64, pose: [f64; 3], scan: &Scan, cam_h, a, v, w, v_prev| {
        let out = nav
            .borrow_mut()
            .step(t, dt, pose2(pose), scan, cam_h, a, v, w, v_prev);
        let s = step_out(&out);
        outs.borrow_mut().push(out);
        s
    };
    let mut observe =
        |t: f64, pose: [f64; 3], scan: &Scan, cam_h| nav.borrow_mut().observe(t, pose2(pose), scan, cam_h);
    let observe: Option<&mut sim2d::ObserveFn> = if glance { Some(&mut observe) } else { None };
    let (frames, summary) = sim2d::run(world, &mut step, observe, steps, sim2d::DT, 3, 0);
    (frames, outs.into_inner(), summary)
}

fn free_cells(nav: &Navigator) -> i64 {
    nav.grid().masks().1.iter().filter(|f| **f).count() as i64
}

#[test]
fn test_rooms() {
    let rooms: std::collections::BTreeSet<String> = explore_files()
        .iter()
        .map(|g| {
            g.name
                .strip_prefix("navigator_")
                .unwrap()
                .rsplit_once('_')
                .unwrap()
                .0
                .to_owned()
        })
        .collect();
    let want: std::collections::BTreeSet<String> = ["open", "doorway", "clutter", "wall", "small"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(rooms, want);
    assert!(forward_box_files().len() >= 4);
    // GOLDEN is the folder's list of navigator sequences
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden");
    let mut files: Vec<String> = std::fs::read_dir(dir)
        .expect("tests/golden")
        .filter_map(|e| {
            let n = e.ok()?.file_name().to_string_lossy().into_owned();
            (n.starts_with("navigator_") && n.ends_with(".npz"))
                .then(|| n.trim_end_matches(".npz").to_owned())
        })
        .collect();
    files.sort();
    let mut names: Vec<String> = GOLDEN.iter().map(|g| g.name.to_owned()).collect();
    names.sort();
    assert_eq!(files, names);
}

#[test]
fn test_exploration() {
    for g in explore_files() {
        let (mut nav, mut sim) = setup(&g);
        let (_, outs, summary) = run(&mut nav, &mut sim, g.steps, true);
        println!(
            "{}: free {} finished_at {:?} min_clearance {:?} travelled {:?}",
            g.name,
            free_cells(&nav),
            summary.finished_at,
            summary.min_clearance,
            summary.travelled
        );
        assert!(!summary.collided, "{}: {summary:?}", g.name);
        // well clear of the walls, as the prototype
        assert!(
            summary.min_clearance > nav.params().safety.radius + 0.1,
            "{}: {summary:?}",
            g.name
        );
        if g.finished_at >= 0 {
            // the prototype explored the room within the budget: so does navette
            assert!(
                summary.finished_at.is_some(),
                "{}: not finished in {} steps",
                g.name,
                g.steps
            );
            assert!(
                outs.last().unwrap().state.as_str() == "DONE" && nav.target().is_none(),
                "{}",
                g.name
            );
        }
        let free = free_cells(&nav);
        assert!(
            (free - g.free_cells).abs() as f64 <= 0.05 * g.free_cells as f64,
            "{}: {free} {}",
            g.name,
            g.free_cells
        );
        assert!(summary.travelled > 3.0, "{}", g.name);
    }
}

#[test]
fn test_forward_stops_before_the_box() {
    for g in forward_box_files() {
        let (mut nav, mut sim) = setup(&g);
        let sp = nav.params().safety;
        let forward_v = nav.params().forward_v;
        let (_, outs, summary) = run(&mut nav, &mut sim, g.steps, true);
        println!(
            "{}: pose {:?} min_clearance {:?}",
            g.name, sim.pose, summary.min_clearance
        );
        assert!(!summary.collided && summary.travelled > 1.0, "{}", g.name);
        // reached the requested speed
        assert_eq!(
            outs.iter().map(|o| o.v).fold(f64::NEG_INFINITY, f64::max),
            forward_v,
            "{}",
            g.name
        );
        // and ended at rest
        assert!(
            outs[outs.len() - 20..].iter().all(|o| o.v == 0.0) && sim.v.abs() < 1e-3,
            "{}",
            g.name
        );
        // the box's near face is at x = 3.0; the robot drives along y = 1.5 toward it
        let gap = 3.0 - sim.pose[0];
        assert!(
            (sim.pose[1] - 1.5).abs() < 0.05 && (gap - sim.clearance()).abs() < 0.01,
            "{}",
            g.name
        );
        if nav.params().odometry {
            // stops by the collision monitor's plan: see the Python test
            let slack = sp.latency * forward_v / sp.n_speeds as f64 + sp.step + 0.03;
            assert!(
                sp.radius + sp.margin <= gap && gap <= sp.radius + sp.margin + slack,
                "{}: {gap}",
                g.name
            );
        } else {
            // no map: one frame's travel past the box filling the image bottom
            assert!(
                sim.closest - forward_v * 2.0 * sim2d::DT - 0.02 <= gap && gap <= sim.closest + sim.near_tol,
                "{}: {gap}",
                g.name
            );
        }
        assert!(
            (gap - g.min_clearance).abs() <= 0.02 + 1e-12,
            "{}: {gap} {}",
            g.name,
            g.min_clearance
        ); // as the prototype
    }
}

#[test]
fn test_blind_stop_is_flagged_and_a_glance_clears_it() {
    let g = golden("side_box");
    // without a glance: a box in the never-seen blind zone holds the robot for good, and says why
    let (mut nav, mut sim) = setup(&g);
    let (_, outs, summary) = run(&mut nav, &mut sim, 40, false);
    assert!(outs.iter().all(|o| o.blind_stop && o.v == 0.0 && o.v_req > 0.0));
    assert_eq!(summary.travelled, 0.0);
    // with one: the frames looking down put the box and the floor around it in the map; the robot goes
    let (mut nav, mut sim) = setup(&g);
    let forward_v = nav.params().forward_v;
    let (frames, outs, summary) = run(&mut nav, &mut sim, g.steps, true);
    let ops: Vec<&str> = frames.iter().map(|f| f.op).collect();
    assert!(
        ops[..4] == ["step", "observe", "observe", "step"]
            && ops.iter().filter(|o| **o == "observe").count() == 2
    );
    // passing the box, a sector the glance did not cover holds the robot again for a moment
    let blind: Vec<bool> = outs.iter().map(|o| o.blind_stop).collect();
    assert!(
        blind[0] && !blind[1] && blind[1..].iter().filter(|b| **b).count() <= 3,
        "{blind:?}"
    );
    assert!(outs[1].v == forward_v && !summary.collided);
    assert!(sim.pose[0] > 1.56 + sim.radius); // past the box (x up to 1.56), 0.25 m to its left
    assert!(
        (summary.min_clearance - 0.25).abs() <= 0.01 + 1e-12,
        "{summary:?}"
    );
    println!(
        "side_box: travelled {:?} golden {:?}",
        summary.travelled, g.travelled
    );
    assert!(
        (summary.travelled - g.travelled).abs() <= 0.02 + 1e-12,
        "{summary:?}"
    ); // as the prototype
}

/// The simulator of follow_receding_box: the box (walls 4..) moved 5 cm per whole second of the last step's
/// time, set by the step for the next frame (Python's step function writes sim.walls).
struct RecedingBox {
    sim: Sim,
    box_: Vec<Segment>,
    shift: Rc<Cell<i64>>,
}

impl RecedingBox {
    fn place(&mut self) {
        let k = self.shift.get() as f64;
        for (j, b) in self.box_.iter().enumerate() {
            // box + [0.05, 0, 0.05, 0] * int(t)
            self.sim.walls[4 + j] = [b[0] + 0.05 * k, b[1] + 0.0 * k, b[2] + 0.05 * k, b[3] + 0.0 * k];
        }
    }
}

impl World for RecedingBox {
    fn sim(&self) -> &Sim {
        &self.sim
    }
    fn sim_mut(&mut self) -> &mut Sim {
        &mut self.sim
    }
    fn step(&mut self, v_cmd: f64, w_cmd: f64, dt: f64) -> f64 {
        self.place();
        self.sim.step(v_cmd, w_cmd, dt)
    }
}

/// Forward (0.15 m/s, resume_n = 4) toward a box that moves 5 cm away every second from t = 1 s; see the
/// Python. Returns (burst durations in s: runs of steps with v > 0, the run summary).
fn follow_receding_box(resume_margin: f64) -> (Vec<f64>, sim2d::Summary) {
    let (walls, _) = sim2d::room("box");
    let mut sim = Sim::new(walls, [2.2, 1.5, 0.0], 0, 0.0);
    sim.closest = 0.1; // box face 0.8 m ahead
    let box_ = sim.walls[4..].to_vec();
    let shift = Rc::new(Cell::new(0));
    let mut world = RecedingBox {
        sim,
        box_,
        shift: shift.clone(),
    };
    let mut nav = Navigator::new(NavigatorParams {
        behaviour: behaviour_of("forward").unwrap(),
        odometry: false,
        resume_n: 4,
        resume_margin,
        ..Default::default()
    })
    .expect("navigator");
    let mut vs = Vec::new();
    let mut step = |t: f64, dt: f64, pose: [f64; 3], scan: &Scan, cam_h, a, v, w, v_prev| {
        let out = nav.step(t, dt, pose2(pose), scan, cam_h, a, v, w, v_prev);
        shift.set(t as i64); // for the next frame
        vs.push(out.v);
        step_out(&out)
    };
    let (_, summary) = sim2d::run(&mut world, &mut step, None, 200, sim2d::DT, 3, 0);
    // starts and ends of the runs of moving steps
    let mut bursts = Vec::new();
    let mut run = 0usize;
    for v in vs.iter().chain([0.0].iter()) {
        if *v > 0.0 {
            run += 1;
        } else if run > 0 {
            bursts.push(run as f64 * sim2d::DT);
            run = 0;
        }
    }
    (bursts, summary)
}

#[test]
fn test_restart_hysteresis_avoids_short_bursts() {
    let (plain, plain_run) = follow_receding_box(0.0);
    assert!(!plain_run.collided);
    // without it: stop-and-go, a burst under 0.5 s for each 5 cm step of the box
    let max_after_first = plain[1..].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(plain.len() > 15 && max_after_first < 0.5, "{plain:?}");
    let (hyst, hyst_run) = follow_receding_box(0.1);
    assert!(!hyst_run.collided);
    // with 0.10 m: it waits for 10 cm more room, then drives: no burst under 1 s
    let min = hyst.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        2 <= hyst.len() && (hyst.len() as f64) < plain.len() as f64 / 2.0 && min >= 1.0,
        "{hyst:?}"
    );
    // and it keeps up with the box: within the 10 cm it waits for
    assert!(hyst_run.travelled > plain_run.travelled - 0.1);
}

// ------------------------------------------------------------------ the exploration switches, with latency

/// The [explore] switches at the core's defaults: the prototype's behaviour.
fn prototype(e: &mut Explore) {
    e.near_known = false;
    e.spin_flip_deg = 0.0;
    e.spin_lead_s = 0.0;
    e.spin_accel = 0.0;
    e.blocked_s = 1.0;
    e.blocked_progress = false;
    e.recover_replan = false;
    e.recover_hold_s = 0.0;
    e.look360_m = 0.0;
    e.look_again_m = 0.0;
}

/// SWITCHES: the [explore] keys of each group.
const SWITCHES: [(&str, &[&str]); 5] = [
    ("A", &["near_known"]),
    ("B", &["spin_flip_deg", "spin_lead_s", "spin_accel"]),
    ("D", &["blocked_s", "blocked_progress"]),
    ("C", &["recover_replan", "recover_hold_s"]),
    ("E", &["look360_m"]),
];
/// frames: commands reach the base ~0.46 s after their frame
const DELAY: usize = 4;
/// s, the yaw rate's first-order lag
const W_LAG_S: f64 = 0.2;

/// Copy one [explore] key from `from` to `to`.
fn copy_key(to: &mut Explore, from: &Explore, key: &str) {
    match key {
        "near_known" => to.near_known = from.near_known,
        "spin_flip_deg" => to.spin_flip_deg = from.spin_flip_deg,
        "spin_lead_s" => to.spin_lead_s = from.spin_lead_s,
        "spin_accel" => to.spin_accel = from.spin_accel,
        "blocked_s" => to.blocked_s = from.blocked_s,
        "blocked_progress" => to.blocked_progress = from.blocked_progress,
        "recover_replan" => to.recover_replan = from.recover_replan,
        "recover_hold_s" => to.recover_hold_s = from.recover_hold_s,
        "look360_m" => to.look360_m = from.look360_m,
        other => panic!("{other}"),
    }
}

fn robot_config() -> Config {
    config::load(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../robots/reachy_poussah.toml"))
        .expect("robot config")
}

/// An L-shaped corridor 1 m wide into a 3 x 2 m room, small boxes along the walls; see the Python.
fn corridor() -> (Vec<Segment>, [f64; 3]) {
    let mut w = sim2d::polygon(&[
        (0.0, 0.0),
        (4.5, 0.0),
        (4.5, 4.0),
        (5.5, 4.0),
        (5.5, 6.0),
        (2.5, 6.0),
        (2.5, 4.0),
        (3.5, 4.0),
        (3.5, 1.0),
        (0.0, 1.0),
    ]);
    let s = 0.12;
    w.extend(sim2d::rect(1.6, 0.0, 1.6 + s, s));
    w.extend(sim2d::rect(2.7, 1.0 - s, 2.7 + s, 1.0));
    w.extend(sim2d::rect(4.5 - s, 2.0, 4.5, 2.0 + s));
    w.extend(sim2d::rect(3.5, 3.0, 3.5 + s, 3.0 + s));
    w.extend(sim2d::rect(4.2, 5.2, 4.5, 5.5));
    (w, [0.5, 0.5, 0.0])
}

#[derive(Clone, Copy, Debug)]
struct Metrics {
    reversals: usize,
    spin: f64,
    blocks: u32,
    looks: u32,
    free: i64,
    finished_s: Option<f64>,
    collided: bool,
    min_clearance: f64,
}

/// One trace entry: (pose, state, full looks started so far).
type Trace = Vec<([f64; 3], String, u32)>;

/// The reference robot's navigator with these [explore] switches in the corridor, with latency; see the
/// Python. switches(cfg.explore) sets them.
fn explore_corridor(
    switches: &dyn Fn(&mut Explore),
    steps: usize,
    seed: u64,
    mut trace: Option<&mut Trace>,
) -> Metrics {
    let mut cfg = robot_config();
    switches(&mut cfg.explore);
    // the map size the measurements below were made with
    cfg.perception.map_size_m = 24.0;
    let mut nav = new_navigator(&cfg, "explore", cfg.behaviour.forward_v, true).expect("navigator");
    let (walls, pose) = corridor();
    let mut sim = Sim::new(walls, pose, seed, 0.01);
    sim.w_lag_s = W_LAG_S;
    let mut cmds: Vec<(f64, f64)> = Vec::new();
    let mut step = |t: f64, dt: f64, pose: [f64; 3], scan: &Scan, cam_h, a, v, w, v_prev| {
        let out = nav.step(t, dt, pose2(pose), scan, cam_h, a, v, w, v_prev);
        if let Some(tr) = trace.as_mut() {
            tr.push((pose, out.state.as_str().to_owned(), nav.full_looks()));
        }
        let (v, w) = cap_speed(out.v, out.w, cfg.controller.v_max, cfg.controller.w_max);
        cmds.push((v, w));
        StepOut {
            v,
            w,
            finished: out.finished,
            blind_stop: out.blind_stop,
        }
    };
    let (_, summary) = sim2d::run(&mut sim, &mut step, None, steps, sim2d::DT, 3, DELAY);
    let n = summary.finished_at.map_or(cmds.len(), |f| f + 1);
    // in place: np.sign(w)
    let turns: Vec<f64> = cmds[..n]
        .iter()
        .filter(|(v, w)| *v == 0.0 && *w != 0.0)
        .map(|(_, w)| w.signum())
        .collect();
    Metrics {
        reversals: turns.windows(2).filter(|p| p[0] != p[1]).count(),
        spin: turns.len() as f64 / n as f64,
        blocks: nav.blocks(),
        looks: nav.full_looks(),
        free: free_cells(&nav),
        finished_s: summary.finished_at.map(|f| f as f64 * sim2d::DT),
        collided: summary.collided,
        min_clearance: summary.min_clearance,
    }
}

fn no_looks(e: &mut Explore) {
    e.look360_m = 0.0;
    e.look_again_m = 0.0;
}

#[test]
fn test_exploration_switches_turn_less_in_a_cluttered_corridor_with_latency() {
    let off = explore_corridor(&prototype, 2000, 1, None);
    let on = explore_corridor(&no_looks, 2000, 1, None);
    println!("\noff {off:?}\non  {on:?}");
    assert!(!off.collided && !on.collided);
    assert!(on.min_clearance > 0.13 + 0.05); // the collision monitor's clearance (radius + margin) held
    assert!(on.reversals < off.reversals && on.spin < off.spin);
    assert!(on.blocks < off.blocks);
    assert!(on.free as f64 >= 0.95 * off.free as f64);
    assert!(off.finished_s.is_some() && on.finished_s.is_some());
}

/// np.unwrap of headings (period 2 pi, discont pi).
fn unwrap(p: &[f64]) -> Vec<f64> {
    use std::f64::consts::PI;
    let mut out = vec![p[0]];
    let mut correction = 0.0;
    for k in 1..p.len() {
        let dd = p[k] - p[k - 1];
        let mut ddmod = py_mod(dd + PI, 2.0 * PI) - PI;
        if ddmod == -PI && dd > 0.0 {
            ddmod = PI;
        }
        let mut ph = ddmod - dd;
        if dd.abs() < PI {
            ph = 0.0;
        }
        correction += ph; // np.cumsum
        out.push(p[k] + correction);
    }
    out
}

/// The full looks of a trace of explore_corridor: per look, (m driven since the last one ended or the start,
/// deg turned from its start to its end).
fn full_looks(trace: &Trace) -> Vec<(f64, f64)> {
    let (mut looks, mut k, n) = (Vec::new(), 0usize, trace.len());
    let (mut driven, mut last) = (0.0, trace[0].0);
    while k < n {
        let (pose, _, started) = &trace[k];
        driven += (pose[0] - last[0]).hypot(pose[1] - last[1]);
        last = *pose;
        if *started as usize > looks.len() {
            // this step started a look; it ends at step j, the first one out of LOOK
            let mut j = k + 1;
            while j < n - 1 && trace[j].1 == "LOOK" {
                j += 1;
            }
            let heading = unwrap(&trace[k..=j].iter().map(|e| e.0[2]).collect::<Vec<_>>());
            looks.push((
                driven,
                (heading[heading.len() - 1] - heading[0]).abs().to_degrees(),
            ));
            driven = 0.0;
            last = trace[j].0;
            k = j + 1; // the distance counts again from the step after the end
            continue;
        }
        k += 1;
    }
    looks
}

#[test]
fn test_full_looks_every_look360_m_and_exploration_still_finishes() {
    let look360_m = robot_config().explore.look360_m;
    let mut trace = Trace::new();
    // without look again: its looks are not every look360_m
    let off = explore_corridor(&no_looks, 2000, 1, None);
    let on = explore_corridor(&|e: &mut Explore| e.look_again_m = 0.0, 2000, 1, Some(&mut trace));
    let looks = full_looks(&trace);
    println!("\noff {off:?}\non  {on:?}\nlooks (m driven, deg turned) {looks:?}");
    assert!(look360_m > 0.0 && off.looks == 0 && on.looks as usize == looks.len() && looks.len() >= 2);
    for (driven, turned) in &looks {
        assert!(look360_m <= *driven && *driven < look360_m + 0.3, "{looks:?}");
        assert!(*turned >= 360.0, "{looks:?}");
    }
    assert!(!on.collided && on.min_clearance > 0.13 + 0.05);
    assert!(on.finished_s.is_some() && on.free as f64 >= 0.95 * off.free as f64);
}

/// sim2d's Sim whose scans also see `phantom` (wall segments that are not there) while active(t, pose).
struct PhantomSim {
    sim: Sim,
    real: Vec<Segment>,
    phantom: Vec<Segment>,
    active: Box<dyn FnMut(f64, [f64; 3]) -> bool>,
    t: f64,
}

impl World for PhantomSim {
    fn sim(&self) -> &Sim {
        &self.sim
    }
    fn sim_mut(&mut self) -> &mut Sim {
        &mut self.sim
    }
    fn scan_with(&mut self, closest: Option<f64>, max_range: Option<f64>) -> Scan {
        if (self.active)(self.t, self.sim.pose) {
            let mut w = self.real.clone();
            w.extend(self.phantom.iter().copied());
            self.sim.walls = w;
        } else {
            self.sim.walls = self.real.clone();
        }
        let s = self.sim.scan_with(closest, max_range);
        self.sim.walls = self.real.clone(); // collisions and clearance: the real walls only
        s
    }
    fn step(&mut self, v_cmd: f64, w_cmd: f64, dt: f64) -> f64 {
        self.t += dt;
        self.sim.step(v_cmd, w_cmd, dt)
    }
}

#[derive(Clone, Copy, Debug)]
struct DoorwayRun {
    min_x: f64,
    phantom: bool,
    #[allow(dead_code)] // returned as in the Python, printed, not asserted
    looks: u32,
    finished_s: Option<f64>,
    collided: bool,
    min_clearance: f64,
}

/// The reference robot's navigator in sim2d's "doorway" world with a phantom wall past the doorway seen
/// from afar; see the Python.
fn explore_doorway_with_phantom(look_again_m: f64, steps: usize, seed: u64) -> DoorwayRun {
    let mut cfg = robot_config();
    cfg.explore.look_again_m = look_again_m;
    cfg.perception.map_size_m = 24.0;
    let mut nav = new_navigator(&cfg, "explore", cfg.behaviour.forward_v, true).expect("navigator");
    let (walls, _) = sim2d::room("doorway");
    let (start, door) = ([6.0, 0.6, std::f64::consts::PI], [4.05, 0.6]);
    let seen = Rc::new(Cell::new(false));
    let seen2 = seen.clone();
    let active = move |_t: f64, pose: [f64; 3]| {
        let on = (pose[0] - door[0]).hypot(pose[1] - door[1]) > 0.5;
        if on {
            seen2.set(true);
        }
        on
    };
    // x = 3.95 across the corridor, but for y 0.45 .. 0.75
    let phantom = vec![
        sim2d::polygon(&[(3.95, 0.0), (3.95, 0.45)])[0],
        sim2d::polygon(&[(3.95, 0.75), (3.95, 1.2)])[0],
    ];
    let mut sim = Sim::new(walls.clone(), start, seed, 0.01);
    sim.w_lag_s = W_LAG_S;
    let mut world = PhantomSim {
        sim,
        real: walls,
        phantom,
        active: Box::new(active),
        t: 0.0,
    };
    let mut step = |t: f64, dt: f64, pose: [f64; 3], scan: &Scan, cam_h, a, v, w, v_prev| {
        let out = nav.step(t, dt, pose2(pose), scan, cam_h, a, v, w, v_prev);
        let (v, w) = cap_speed(out.v, out.w, cfg.controller.v_max, cfg.controller.w_max);
        StepOut {
            v,
            w,
            finished: out.finished,
            blind_stop: out.blind_stop,
        }
    };
    let (frames, summary) = sim2d::run(&mut world, &mut step, None, steps, sim2d::DT, 3, DELAY);
    // how far into the corridor the robot went
    let min_x = frames.iter().map(|f| f.pose[0]).fold(f64::INFINITY, f64::min);
    DoorwayRun {
        min_x,
        phantom: seen.get(),
        looks: nav.full_looks(),
        finished_s: summary.finished_at.map(|f| f as f64 * sim2d::DT),
        collided: summary.collided,
        min_clearance: summary.min_clearance,
    }
}

#[test]
fn test_look_again_reopens_a_doorway_closed_by_bad_frames() {
    let off = explore_doorway_with_phantom(0.0, 3000, 1);
    let on = explore_doorway_with_phantom(1.2, 3000, 1);
    println!("\noff {off:?}\non  {on:?}");
    assert!(off.phantom && on.phantom);
    assert!(off.finished_s.is_some() && on.finished_s.is_some());
    assert!(!off.collided && !on.collided && on.min_clearance > 0.13 + 0.05);
    assert!(off.min_x > 4.0 && on.min_x < 2.0); // off: never through the doorway; on: down the corridor
}

/// The reference robot's navigator, forward behaviour, scan alone, toward the box 2.2 m ahead, with
/// single-frame near flicker on a random third of the frames; see the Python. Returns (steps' v, the gap to
/// the box at each step, frames with a flicker, the run summary).
fn forward_with_flicker(
    near_k: i64,
    near_n: i64,
    seed: u64,
    p: f64,
) -> (Vec<f64>, Vec<f64>, Vec<usize>, sim2d::Summary) {
    let mut cfg = robot_config();
    cfg.perception.near_k = near_k;
    cfg.perception.near_n = near_n;
    let mut nav = new_navigator(&cfg, "forward", cfg.behaviour.forward_v, false).expect("navigator");
    let (walls, pose) = sim2d::room("box");
    let mut sim = Sim::new(walls, pose, 1, 0.01);
    let mut rng = sim2d::Rng::new(seed);
    let bearing = sim2d::bearing_deg();
    let (mut vs, mut gaps, mut flickers, mut last) = (Vec::new(), Vec::new(), Vec::new(), 2usize); // the first flicker from frame 5 on
    let mut step = |t: f64, dt: f64, pose: [f64; 3], scan: &Scan, cam_h, a, v, w, v_prev| {
        let k = vs.len();
        let mut scan = scan.clone();
        if k >= last + 3 && rng.random() < p {
            last = k;
            flickers.push(k);
            let b = rng.uniform(-30.0, 26.0);
            #[allow(clippy::needless_range_loop)] // numpy's masks over the sectors
            for j in 0..scan.len() {
                let s = bearing[j] >= b && bearing[j] <= b + 4.0 && scan.seen[j];
                if s {
                    scan.obstacle[j] = scan.closest[j];
                    scan.floor[j] = scan.closest[j];
                    scan.near[j] = true;
                }
            }
        }
        let out = nav.step(t, dt, pose2(pose), &scan, cam_h, a, v, w, v_prev);
        vs.push(out.v);
        gaps.push(3.0 - pose[0]);
        step_out(&out)
    };
    let (_, summary) = sim2d::run(&mut sim, &mut step, None, 200, sim2d::DT, 3, 0);
    (vs, gaps, flickers, summary)
}

#[test]
fn test_near_persistence_ignores_a_single_frame_flicker_and_still_stops_for_a_real_obstacle() {
    let (walls, pose) = sim2d::room("box");
    let sim = Sim::new(walls, pose, 0, 0.0);
    let reach = sim.closest + sim.near_tol; // the box fills the image bottom from this gap on
    let (v_off, gap_off, flick_off, off) = forward_with_flicker(1, 1, 3, 0.3);
    let (v_on, gap_on, flick_on, on) = forward_with_flicker(2, 3, 3, 0.3);
    assert!(!off.collided && !on.collided);
    assert!(flick_on.len() > 10); // every one of them is in the robot's way or near it
    let first_stop = |v: &[f64]| (1..v.len()).find(|&k| v[k] == 0.0).expect("a stop");
    // off: stopped by a flicker, more than 1 m from the box
    let k = first_stop(&v_off);
    assert!(flick_off.contains(&k) && gap_off[k] > 1.0, "{k} {}", gap_off[k]);
    // on: no stop before the box, then stopped by it for good
    let k = first_stop(&v_on);
    assert!(gap_on[k] <= reach && v_on[k..].iter().all(|v| *v == 0.0));
    // one frame (2 of 3) after the box first filled the image bottom, at 0.15 m/s: within 2 frames' travel
    let last = *gap_on.last().unwrap();
    println!(
        "flicker: off first stop {:?}, on last gap {last:?}, flickers {}",
        first_stop(&v_off),
        flick_on.len()
    );
    assert!(last >= reach - 2.0 * 0.15 * sim2d::DT - 0.02 - 0.03, "{last}"); // 0.03: range noise at 0.5 m
    assert!(on.min_clearance > 0.13 + 0.05 + 0.1);
}

#[test]
fn test_each_exploration_switch_alone_is_collision_free() {
    let reference = robot_config().explore;
    let proto_free = explore_corridor(&prototype, 2000, 1, None).free;
    for (group, keys) in SWITCHES {
        // this group as configured, the others at the prototype's
        let switches = |e: &mut Explore| {
            prototype(e);
            for k in keys {
                copy_key(e, &reference, k);
            }
        };
        let r = explore_corridor(&switches, 2000, 1, None);
        println!("{group}: {r:?}");
        assert!(!r.collided && r.min_clearance > 0.18, "{group}: {r:?}");
        assert!(r.free as f64 >= 0.95 * proto_free as f64, "{group}: {r:?}");
    }
}

/// sim2d's Rng is numpy's default_rng: the first normals and uniforms of a seed, as numpy gives them.
#[test]
fn sim2d_rng_is_numpys() {
    let mut r = sim2d::Rng::new(1);
    let got: Vec<u64> = (0..3).map(|_| r.next_u64()).collect();
    assert_eq!(
        got,
        [9441442522235856127, 17532960557476522086, 2659275481604167885]
    );
    let mut r = sim2d::Rng::new(21);
    let got: Vec<f64> = (0..4).map(|_| r.standard_normal()).collect();
    assert_eq!(
        got,
        [
            0.35877340800391416,
            1.5106773081434572,
            -1.7863312373111822,
            1.686613508665752
        ]
    );
    let mut r = sim2d::Rng::new(3);
    assert_eq!(
        (r.random(), r.uniform(-30.0, 26.0)),
        (0.08564916714362436, -16.738611630618415)
    );
}
