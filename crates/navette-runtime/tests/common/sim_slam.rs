//! Port of tests/sim_slam.py (read side by side): the SLAM scenario with ground truth on the 2-D simulator
//! (common/sim2d.rs): a two-room world with a loop, a scripted waypoint follower steering on the true pose,
//! drifting odometry, spins every SPIN_EVERY_M. The noise is numpy's stream (sim2d's Rng), and every operation
//! is the Python's (separate cos / sin, libm hypot for np.hypot, plain sums for 2-vector dot products), so a
//! scenario is the Python's frame for frame.
#![allow(dead_code)]

use std::f64::consts::PI;

use navette_runtime::numpy::{cos_sin, py_mod};
use navette_runtime::slam::data::{Keyframe, Sequence};
use navette_runtime::slam::Pose3;
use serde_json::json;

use super::sim2d::{polygon, rect, Rng, Segment, Sim, CAM_H};

/// s, frame period (the robot processes ~8 Hz)
pub const DT: f64 = 1.0 / 8.0;
/// m/s, the robot's cap
pub const V_MAX: f64 = 0.15;
/// rad/s, turns and spins
pub const W_MAX: f64 = 0.6;
/// m, pure pursuit
pub const LOOKAHEAD: f64 = 0.35;
/// m of travel between spins
pub const SPIN_EVERY_M: f64 = 3.0;
/// in the left room, facing the block
pub const START: Pose3 = [1.1, 2.0, 0.0];
/// around the loop: bottom corridor, right room, top corridor, back to the start
pub const WAYPOINTS: [(f64, f64); 8] = [
    (1.5, 0.6),
    (3.0, 0.6),
    (4.5, 0.6),
    (4.9, 2.0),
    (4.5, 3.4),
    (3.0, 3.4),
    (1.5, 3.4),
    (1.1, 2.0),
];

fn turn_in_place() -> f64 {
    50f64.to_radians()
}

/// Wall segments of the scenario's world.
pub fn world() -> Vec<Segment> {
    let mut stubs = Vec::new();
    for x in [2.2, 3.8] {
        stubs.extend([
            [x, 0.0, x, 0.15],
            [x, 1.1, x, 0.95],
            [x, 4.0, x, 3.85],
            [x, 2.9, x, 3.05],
        ]);
    }
    let mut w = rect(0.0, 0.0, 6.0, 4.0);
    w.extend(rect(2.2, 1.1, 3.8, 2.9));
    w.extend(stubs);
    w.extend(rect(0.4, 2.9, 0.8, 3.4));
    w.extend(rect(5.2, 1.6, 5.6, 2.3));
    w.extend(polygon(&[(0.5, 0.5), (0.9, 0.4), (1.0, 0.8), (0.6, 0.9)]));
    w
}

/// The drift model's parameters (Python: Odometry's keyword arguments).
#[derive(Clone, Copy, Debug)]
pub struct OdomKw {
    pub scale: f64,
    pub yaw_scale: f64,
    pub bias_deg_min: f64,
    pub noise_s: f64,
    pub noise_th: f64,
    pub noise_th0_deg: f64,
}

impl Default for OdomKw {
    fn default() -> Self {
        Self {
            scale: 0.015,
            yaw_scale: -0.01,
            bias_deg_min: 3.0,
            noise_s: 0.01,
            noise_th: 0.01,
            noise_th0_deg: 0.03,
        }
    }
}

impl OdomKw {
    /// All zero: perfect odometry.
    pub fn perfect() -> Self {
        Self {
            scale: 0.0,
            yaw_scale: 0.0,
            bias_deg_min: 0.0,
            noise_s: 0.0,
            noise_th: 0.0,
            noise_th0_deg: 0.0,
        }
    }
}

/// Wheel + gyro odometry with drift, integrating the true motion increments.
pub struct Odometry {
    pub pose: Pose3,
    rng: Rng,
    kw: OdomKw,
    bias: f64,
    noise_th0: f64,
}

impl Odometry {
    pub fn new(rng: Rng, kw: OdomKw) -> Self {
        Self {
            pose: [0.0; 3],
            rng,
            kw,
            bias: kw.bias_deg_min.to_radians() / 60.0,
            noise_th0: kw.noise_th0_deg.to_radians(),
        }
    }

    /// True increments: ds (m, along the heading after the turn), dth (rad), over dt (s).
    pub fn step(&mut self, ds: f64, dth: f64, dt: f64) -> Pose3 {
        let n = [self.rng.standard_normal(), self.rng.standard_normal()];
        let k = &self.kw;
        let ds_o = ds * (1.0 + k.scale) + k.noise_s * ds.abs() * n[0];
        let dth_o =
            dth * (1.0 + k.yaw_scale) + self.bias * dt + (k.noise_th * dth.abs() + self.noise_th0) * n[1];
        self.pose[2] += dth_o;
        let (c, s) = cos_sin(self.pose[2]);
        self.pose[0] += ds_o * c;
        self.pose[1] += ds_o * s;
        self.pose
    }
}

fn wrap(a: f64) -> f64 {
    py_mod(a + PI, 2.0 * PI) - PI
}

type P2 = [f64; 2];

fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}

/// (segment index, point) of the path point nearest p, searching forward from segment `seg` only.
fn closest_on_path(path: &[P2], p: P2, seg: usize) -> (usize, P2) {
    let mut best: Option<(f64, usize, P2)> = None;
    for k in seg..(seg + 2).min(path.len() - 1) {
        let (a, b) = (path[k], path[k + 1]);
        let e = sub(b, a);
        let pa = sub(p, a);
        let u = ((pa[0] * e[0] + pa[1] * e[1]) / (e[0] * e[0] + e[1] * e[1])).clamp(0.0, 1.0);
        let q = [a[0] + u * e[0], a[1] + u * e[1]];
        let qp = sub(q, p);
        let d = qp[0].hypot(qp[1]);
        if best.is_none_or(|b| d < b.0) {
            best = Some((d, k, q));
        }
    }
    let b = best.expect("a segment");
    (b.1, b.2)
}

/// The point `dist` metres further along the path from q (on segment seg); the path's end at most.
fn lookahead_point(path: &[P2], seg: usize, q: P2, mut dist: f64) -> P2 {
    let (mut k, mut p) = (seg, q);
    while k < path.len() - 1 {
        let d = sub(path[k + 1], p);
        let left = d[0].hypot(d[1]);
        if left >= dist {
            let f = dist / left;
            return [p[0] + d[0] * f, p[1] + d[1] * f];
        }
        dist -= left;
        k += 1;
        p = path[k];
    }
    path[path.len() - 1]
}

/// The scenario's Sequence (sim_slam.py `scenario`; odom None: the default drift).
pub fn scenario(seed: u64, loops: usize, odom: Option<OdomKw>, noise: f64, max_steps: usize) -> Sequence {
    let mut sim = Sim::new(world(), START, seed, noise);
    sim.fov_deg = 35.0;
    sim.closest = 0.34;
    sim.max_range = 2.5;
    let kw = odom.unwrap_or_default();
    let mut odo = Odometry::new(Rng::from_entropy(&[seed as u32, 1]), kw);
    let mut path: Vec<P2> = vec![[START[0], START[1]]];
    for _ in 0..loops {
        path.extend(WAYPOINTS.iter().map(|&(x, y)| [x, y]));
    }
    let mut frames = Vec::new();
    let mut spins: Vec<[usize; 2]> = Vec::new();
    let (mut seg, mut travelled, mut since_spin, mut odom) = (0usize, 0.0, 0.0, [0.0; 3]);
    // spin in progress: (odometry yaw still to turn, first frame); the first: at the start
    let mut spin: Option<(f64, usize)> = Some((2.0 * PI, 0));
    let (mut done_path, mut min_clearance) = (false, sim.clearance());
    let mut q: P2 = [0.0; 2];
    let mut finished = false;
    for n in 0..max_steps {
        frames.push(Keyframe {
            t: n as f64 * DT,
            odom,
            scan: sim.scan(),
            cam_h: CAM_H,
            cam_heading: 0.0,
            gt: Some(sim.pose),
            glance: false,
        });
        let (p, th) = ([sim.pose[0], sim.pose[1]], sim.pose[2]);
        if spin.is_none() && !done_path && since_spin >= SPIN_EVERY_M {
            spin = Some((2.0 * PI, n));
            since_spin = 0.0;
        }
        if spin.is_none() && !done_path {
            (seg, q) = closest_on_path(&path, p, seg);
            let e = sub(path[path.len() - 1], p);
            done_path = seg == path.len() - 2 && e[0].hypot(e[1]) < 0.05;
            if done_path {
                // back at the start: a last spin there (the loop closure's view), then stop
                spin = Some((2.0 * PI, n));
            }
        }
        let (v, w) = if spin.is_some() {
            (0.0, W_MAX)
        } else if done_path {
            if sim.v.abs() < 1e-3 && sim.w.abs() < 1e-3 {
                finished = true;
                break;
            }
            (0.0, 0.0)
        } else {
            let target = lookahead_point(&path, seg, q, LOOKAHEAD);
            let alpha = wrap((target[1] - p[1]).atan2(target[0] - p[0]) - th);
            if alpha.abs() > turn_in_place() {
                (0.0, W_MAX.copysign(alpha))
            } else {
                // pure pursuit: curvature 2 sin(alpha) / L; slower when the arc is tight
                let (ca, sa) = cos_sin(alpha);
                let v = V_MAX * if ca > 0.3 { ca } else { 0.3 };
                let w = (v * 2.0 * sa / LOOKAHEAD).clamp(-W_MAX, W_MAX);
                (v, w)
            }
        };
        let th_before = sim.pose[2];
        sim.step(v, w, DT);
        min_clearance = min_clearance.min(sim.clearance());
        let (ds, dth) = (sim.v * DT, sim.pose[2] - th_before);
        let odom_before = odom;
        odom = odo.step(ds, dth, DT);
        travelled += ds.abs();
        since_spin += ds.abs();
        if let Some((left, start)) = spin.as_mut() {
            *left -= odom[2] - odom_before[2]; // measured on the odometry heading, as the robot would
            if *left <= 0.0 {
                spins.push([*start, n + 1]);
                spin = None;
            }
        }
    }
    assert!(finished, "scenario did not finish within max_steps");
    assert!(
        min_clearance >= sim.radius,
        "scenario collided (clearance {min_clearance:.3} m)"
    );
    let meta = json!({
        "source": "tests/sim_slam.py", "seed": seed, "loops": loops, "dt": DT, "noise": noise,
        "odom": {}, "start": START.to_vec(), "spins": spins, "travelled_m": travelled,
        "min_clearance": min_clearance, "cam_h": CAM_H,
    });
    Sequence::from_keyframes(&frames, Some(meta)).expect("frames")
}

/// scenario(seed, loops) with the defaults (noise 0.01).
pub fn scenario_default(seed: u64, loops: usize) -> Sequence {
    scenario(seed, loops, None, 0.01, 20000)
}

/// A scripted run on a sim2d world (test_slam_frontend.py `scripted`): plan = [("drive", m) | ("turn", rad,
/// counter-clockwise)], with sim_slam's drifting odometry and camera-like scan, then 10 settling frames.
pub fn scripted(walls: Vec<Segment>, start: Pose3, plan: &[(&str, f64)], seed: u64) -> Sequence {
    let mut sim = Sim::new(walls, start, seed, 0.01);
    sim.fov_deg = 35.0;
    sim.closest = 0.34;
    sim.max_range = 2.5;
    let mut odo = Odometry::new(Rng::from_entropy(&[seed as u32, 1]), OdomKw::default());
    let mut frames = Vec::new();
    let mut odom = [0.0; 3];
    let frame = |frames: &mut Vec<Keyframe>, sim: &mut Sim, odom: Pose3| {
        let t = frames.len() as f64 * DT;
        frames.push(Keyframe {
            t,
            odom,
            scan: sim.scan(),
            cam_h: CAM_H,
            cam_heading: 0.0,
            gt: Some(sim.pose),
            glance: false,
        });
    };
    for &(kind, amount) in plan {
        let mut done = 0.0;
        while done < amount {
            frame(&mut frames, &mut sim, odom);
            let th = sim.pose[2];
            let drive = kind == "drive";
            sim.step(
                if drive { V_MAX } else { 0.0 },
                if drive { 0.0 } else { W_MAX },
                DT,
            );
            let (ds, dth) = (sim.v * DT, sim.pose[2] - th);
            odom = odo.step(ds, dth, DT);
            done += if drive { ds.abs() } else { dth.abs() };
        }
    }
    for _ in 0..10 {
        // settle (the sim's speed lags the command)
        frame(&mut frames, &mut sim, odom);
        let th = sim.pose[2];
        sim.step(0.0, 0.0, DT);
        odom = odo.step(sim.v * DT, sim.pose[2] - th, DT);
    }
    Sequence::from_keyframes(&frames, None).expect("frames")
}
