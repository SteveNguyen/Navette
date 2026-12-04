//! Port of tests/test_pitch_check.py: a step the base cannot climb (pitch_check): the pitch check and the
//! blocked strip. Noise: tests/common's Rng (numpy's default_rng streams are not reproduced).
//!
//! test_a_step_the_base_cannot_climb_is_marked_costly_within_a_moment runs the closed loop on tests/common's
//! sim2d (numpy's noise stream; noise 0 here anyway): the same run as the Python's.

mod common;
mod helpers;

use helpers::{approx, approx_abs, Rng};
use navette_runtime::pitch_check::{self as pc, zone_ahead, PitchCheck};

const DT: f64 = 1.0 / 8.7; // sim2d.DT, the robot's camera rate

/// Pitches one per DT from t0 -> the times it fired.
fn feed(check: &mut PitchCheck, pitches: &[f64], t0: f64, driving: bool) -> Vec<f64> {
    pitches
        .iter()
        .enumerate()
        .filter_map(|(k, &p)| {
            let t = t0 + k as f64 * DT;
            check.update(t, p, driving).then_some(t)
        })
        .collect()
}

fn n(s: f64) -> usize {
    (s / DT) as usize // Python's int()
}

#[test]
fn test_fires_on_a_sustained_rise_only() {
    let mut rng = Rng::new(0);
    // 12 s of normal driving (+-0.7 deg: the robot's p99 ~2.5)
    let base: Vec<f64> = (0..n(12.0)).map(|_| 19.0 + rng.normal(0.0, 0.7)).collect();
    let n_hold = (pc::HOLD_S / DT).ceil() as usize;
    let mut check = PitchCheck::new();
    assert!(feed(&mut check, &base, 0.0, true).is_empty());
    assert!(feed(&mut check, &vec![19.0 + 5.0; n(2.0)], 12.0, true).is_empty()); // +5 deg for 2 s: under the threshold
    let mut short = vec![19.0 + 8.0; n_hold - 1];
    short.extend([19.0; 20]);
    assert!(feed(&mut check, &short, 14.0, true).is_empty()); // +8 deg, too short
    feed(&mut check, &vec![19.0; n(10.0)], 16.0, true); // back to normal: the baseline is 19 again
    let fired = feed(&mut check, &vec![19.0 + 10.0; n(2.5)], 26.0, true); // +10 deg for 2.5 s: rocking on a step
    assert!(
        fired.len() == 1 && approx_abs(fired[0] - 26.0, n_hold as f64 * DT, DT + 1e-9),
        "{fired:?}"
    );
}

#[test]
fn test_fires_again_only_after_the_cooldown() {
    let mut check = PitchCheck::new();
    feed(&mut check, &vec![19.0; n(10.0)], 0.0, true);
    // 1.2 s: twice within the cooldown, then after it
    let mut burst = vec![29.0; n(0.6)];
    burst.extend(vec![19.0; n(0.6)]);
    let fired = feed(&mut check, &burst.repeat(4), 10.0, true);
    assert!(
        fired.len() == 2 && fired[1] - fired[0] >= pc::COOLDOWN_S,
        "{fired:?}"
    );
}

#[test]
fn test_no_check_without_a_baseline() {
    let mut check = PitchCheck::new();
    // a START: a high pitch from the first frame (standing up) is no rise above a baseline
    assert!(feed(&mut check, &vec![30.0; n(pc::BASE_MIN_S - 0.2)], 0.0, true).is_empty());
    let mut check = PitchCheck::new();
    feed(&mut check, &vec![19.0; n(5.0)], 0.0, true);
    assert!(feed(&mut check, &[30.0; 20], 5.0, false).is_empty()); // stopped: no check, the baseline forgotten
    assert!(feed(&mut check, &vec![30.0; n(1.5)], 7.0, true).is_empty()); // driving again: a new baseline first
}

#[test]
fn test_the_blocked_strip_is_just_ahead_of_the_footprint() {
    let r = 0.13;
    let pts = zone_ahead(2.0, 1.0, std::f64::consts::FRAC_PI_2, r, pc::ZONE_RES); // facing +y
    let along: Vec<f64> = pts.iter().map(|p| p[1] - 1.0).collect();
    let side: Vec<f64> = pts.iter().map(|p| p[0] - 2.0).collect();
    let min = along.iter().copied().fold(f64::INFINITY, f64::min);
    let max = along.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        approx(min, r) && approx_abs(max, r + pc::ZONE_DEPTH_M, 0.025),
        "{min} {max}"
    );
    let side_max = side.iter().map(|s| s.abs()).fold(f64::NEG_INFINITY, f64::max);
    assert!(approx_abs(side_max, r + pc::ZONE_MARGIN_M, 0.025), "{side_max}");
}

/// The doorway room, its threshold a step the base cannot climb: driving forward with its front on it
/// (x + radius > X0 in the doorway), the robot does not advance and pitches up 10 deg (stuck); it may still
/// turn or back off. (Python: StepSim, a Sim subclass.)
struct StepSim {
    sim: common::sim2d::Sim,
    stuck: std::rc::Rc<std::cell::Cell<bool>>,
}

impl StepSim {
    const X0: f64 = 3.95;
}

impl common::sim2d::World for StepSim {
    fn sim(&self) -> &common::sim2d::Sim {
        &self.sim
    }
    fn sim_mut(&mut self) -> &mut common::sim2d::Sim {
        &mut self.sim
    }
    fn step(&mut self, v_cmd: f64, w_cmd: f64, dt: f64) -> f64 {
        let before = self.sim.pose;
        let acc = self.sim.step(v_cmd, w_cmd, dt);
        let [x, y, th] = self.sim.pose;
        let on_step = 0.2 < y && y < 1.0 && x + self.sim.radius * th.cos() > Self::X0 && x < 4.1;
        let pushing = self.sim.v > 0.01 && th.cos() > 0.3; // driving forward, toward the step
        self.stuck.set(on_step && pushing);
        if self.stuck.get() {
            self.sim.pose[0] = before[0]; // pushing at the step: no progress
            self.sim.pose[1] = before[1];
        }
        acc
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct DoorwayStats {
    stuck: usize,
    fired: usize,
    stuck_after: usize,
    collided: bool,
    finished: bool,
}

fn explore_doorway(check_on: bool, steps: usize) -> DoorwayStats {
    use common::sim2d::{self, StepOut};
    use navette_core::geometry::Pose2;
    use navette_runtime::controller::cap_speed;
    use navette_runtime::nav_loop::new_navigator;

    let mut cfg = navette_runtime::config::load(helpers::robot_toml()).expect("robot config");
    cfg.explore.look360_m = 0.0;
    cfg.explore.look_again_m = 0.0;
    let mut nav = new_navigator(&cfg, "explore", cfg.behaviour.forward_v, true).expect("navigator");
    let (walls, pose) = sim2d::room("doorway");
    let stuck = std::rc::Rc::new(std::cell::Cell::new(false));
    let mut world = StepSim {
        sim: sim2d::Sim::new(walls, pose, 1, 0.0),
        stuck: stuck.clone(),
    };
    let mut check = PitchCheck::new();
    let mut stats = DoorwayStats::default();
    let mut step =
        |t: f64, dt: f64, pose: [f64; 3], scan: &navette_core::scan::Scan, cam_h, a, v, w, v_prev| {
            stats.stuck += stuck.get() as usize;
            stats.stuck_after += (stuck.get() && stats.fired > 0) as usize;
            let pitch = 19.0 + if stuck.get() { 10.0 } else { 0.0 };
            if check_on && check.update(t, pitch, true) {
                stats.fired += 1;
                nav.grid_mut().forbid(&zone_ahead(
                    pose[0],
                    pose[1],
                    pose[2],
                    cfg.footprint.radius,
                    pc::ZONE_RES,
                ));
            }
            let out = nav.step(
                t,
                dt,
                Pose2::new(pose[0], pose[1], pose[2]),
                scan,
                cam_h,
                a,
                v,
                w,
                v_prev,
            );
            let (v, w) = cap_speed(out.v, out.w, cfg.controller.v_max, cfg.controller.w_max);
            StepOut {
                v,
                w,
                finished: out.finished,
                blind_stop: out.blind_stop,
            }
        };
    let (_, summary) = sim2d::run(&mut world, &mut step, None, steps, sim2d::DT, 3, 0);
    stats.collided = summary.collided;
    stats.finished = summary.finished_at.is_some();
    stats
}

/// The check fires within ~0.5 s of pushing at the step and marks the strip ahead costly. A cost, not a wall:
/// here the doorway is the only way on, so the explorer goes on trying it. See the Python docstring.
#[test]
fn test_a_step_the_base_cannot_climb_is_marked_costly_within_a_moment() {
    let (off, on) = (explore_doorway(false, 1500), explore_doorway(true, 1500));
    println!("\noff {off:?}\non  {on:?}");
    assert!(off.stuck as f64 * DT > 5.0); // the control: the step is reached and pushed at
    assert!(on.fired >= 1 && !on.collided);
    assert!(((on.stuck - on.stuck_after) as f64) * DT < 1.0); // fired within HOLD_S of pushing (+ the lag)
}
