//! A small 2-D room simulator for closed-loop navigation tests: port of tests/sim2d.py (read side by side).
//! It gives scans as the core's Scan and takes (v, w) commands.
//!
//! One difference, on purpose: the range noise. Python draws it from numpy's `default_rng(seed)`
//! (PCG64 + ziggurat normals), which is not reproduced here; this port uses its own seeded generator
//! (SplitMix64 + Box-Muller). Same distribution (standard normal x noise x range^2), other samples: a noisy
//! run is not the Python run step for step, and tests assert the same properties, not the same trajectory.
//! With noise = 0 the simulator is deterministic and computes what the Python computes.
#![allow(dead_code)]

use std::f64::consts::PI;

use navette_core::scan::Scan;

pub const N_SECTORS: usize = 180;
/// rays of a sector, from its centre
pub const SUB_RAYS_DEG: [f64; 3] = [-2.0 / 3.0, 0.0, 2.0 / 3.0];

pub fn bearing_deg() -> Vec<f64> {
    (0..N_SECTORS).map(|k| (k as f64 + 0.5) * 2.0 - 180.0).collect()
}

pub type Segment = [f64; 4];

/// Wall segments [x1, y1, x2, y2] of a closed polygon.
pub fn polygon(points: &[(f64, f64)]) -> Vec<Segment> {
    let n = points.len();
    (0..n)
        .map(|k| {
            [
                points[k].0,
                points[k].1,
                points[(k + 1) % n].0,
                points[(k + 1) % n].1,
            ]
        })
        .collect()
}

pub fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Segment> {
    polygon(&[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
}

/// (wall segments, start pose) of a named test room.
pub fn room(name: &str) -> (Vec<Segment>, [f64; 3]) {
    match name {
        "open" => (rect(0.0, 0.0, 4.0, 3.0), [1.0, 1.5, 0.0]),
        "wall" => (rect(0.0, 0.0, 4.0, 3.0), [0.4, 1.5, PI]),
        "small" => (rect(0.0, 0.0, 2.2, 2.0), [1.1, 1.0, 0.0]),
        "doorway" => (
            polygon(&[
                (0.0, 0.0),
                (4.0, 0.0),
                (4.0, 0.2),
                (4.1, 0.2),
                (4.1, -1.0),
                (7.0, -1.0),
                (7.0, 2.2),
                (4.1, 2.2),
                (4.1, 1.0),
                (4.0, 1.0),
                (4.0, 1.2),
                (0.0, 1.2),
            ]),
            [0.6, 0.6, 0.0],
        ),
        "clutter" => {
            let mut w = rect(0.0, 0.0, 5.0, 4.0);
            w.extend(rect(1.8, 1.0, 2.3, 1.5));
            w.extend(rect(3.2, 2.4, 3.6, 3.0));
            w.extend(rect(1.0, 2.8, 1.4, 3.2));
            w.extend(polygon(&[(3.5, 0.8), (4.0, 1.0), (3.8, 1.5), (3.3, 1.3)]));
            (w, [0.7, 0.7, 0.3])
        }
        "box" => {
            let mut w = rect(0.0, 0.0, 5.0, 3.0);
            w.extend(rect(3.0, 1.2, 3.4, 1.8));
            (w, [0.8, 1.5, 0.0])
        }
        "side_box" => {
            let mut w = rect(0.0, 0.0, 4.0, 3.0);
            w.extend(rect(1.36, 1.75, 1.56, 1.95));
            (w, [1.0, 1.5, 0.0])
        }
        other => panic!("{other}"),
    }
}

/// The scan whose sectors `seen_idx` are in view, with the floor visible from `closest` up to the range
/// `floor` (one per sector in view, at most max_range).
pub fn scan_arrays(seen_idx: &[usize], floor: &[f64], closest: f64, max_range: f64, near_tol: f64) -> Scan {
    let mut seen = vec![false; N_SECTORS];
    let mut obstacle = vec![f64::INFINITY; N_SECTORS];
    let mut full_floor = vec![0.0; N_SECTORS];
    for (j, &k) in seen_idx.iter().enumerate() {
        seen[k] = true;
        obstacle[k] = if floor[j] < max_range {
            floor[j]
        } else {
            f64::INFINITY
        };
        full_floor[k] = floor[j];
    }
    let near = obstacle
        .iter()
        .map(|o| o.is_finite() && *o <= closest + near_tol)
        .collect();
    let closest = seen
        .iter()
        .map(|s| if *s { closest } else { f64::INFINITY })
        .collect();
    Scan {
        bearing_deg: bearing_deg(),
        seen,
        obstacle,
        near,
        floor: full_floor,
        closest,
    }
}

/// Seeded standard normals (SplitMix64 + Box-Muller): see the module doc.
pub struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform in (0, 1)
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let (u1, u2) = (self.uniform(), self.uniform());
        let r = (-2.0 * u1.ln()).sqrt();
        self.spare = Some(r * (2.0 * PI * u2).sin());
        r * (2.0 * PI * u2).cos()
    }
}

pub struct Sim {
    pub walls: Vec<Segment>,
    pub pose: [f64; 3],
    pub v: f64,
    pub w: f64,
    pub rng: Rng,
    pub noise: f64,
    pub radius: f64,
    pub lag_s: f64,
    pub w_lag_s: f64,
    pub fov_deg: f64,
    pub closest: f64,
    pub max_range: f64,
    pub near_tol: f64,
}

impl Sim {
    /// Python's Sim(walls, pose, seed, noise) with the other defaults.
    pub fn new(walls: Vec<Segment>, pose: [f64; 3], seed: u64, noise: f64) -> Self {
        Self {
            walls,
            pose,
            v: 0.0,
            w: 0.0,
            rng: Rng::new(seed),
            noise,
            radius: 0.13,
            lag_s: 0.15,
            w_lag_s: 0.15,
            fov_deg: 35.0,
            closest: 0.47,
            max_range: 2.5,
            near_tol: 0.05,
        }
    }

    /// Distance from the robot centre to the nearest wall along a fixed-frame direction (rad); inf if none.
    pub fn ray_range(&self, angle: f64) -> f64 {
        let d = [angle.cos(), angle.sin()];
        let mut best = f64::INFINITY;
        for wl in &self.walls {
            let a = [wl[0] - self.pose[0], wl[1] - self.pose[1]];
            let e = [wl[2] - wl[0], wl[3] - wl[1]];
            let den = d[0] * e[1] - d[1] * e[0];
            let t = (a[0] * e[1] - a[1] * e[0]) / den;
            let u = (a[0] * d[1] - a[1] * d[0]) / den;
            if den != 0.0 && t > 0.0 && (0.0..=1.0).contains(&u) && t < best {
                best = t;
            }
        }
        best
    }

    /// The scan from the current pose; closest, max_range: this frame's instead of the simulator's.
    pub fn scan_with(&mut self, closest: Option<f64>, max_range: Option<f64>) -> Scan {
        let closest = closest.unwrap_or(self.closest);
        let max_range = max_range.unwrap_or(self.max_range);
        let b = bearing_deg();
        let k: Vec<usize> = (0..N_SECTORS).filter(|&i| b[i].abs() < self.fov_deg).collect();
        let mut d: Vec<f64> = k
            .iter()
            .map(|&i| {
                SUB_RAYS_DEG
                    .iter()
                    .map(|s| self.ray_range(self.pose[2] + (b[i] + s).to_radians()))
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        if self.noise != 0.0 {
            for x in d.iter_mut() {
                let z = self.rng.standard_normal();
                *x = (*x + self.noise * *x * *x * z).max(0.02);
            }
        }
        let floor: Vec<f64> = d.iter().map(|x| x.max(closest).min(max_range)).collect();
        scan_arrays(&k, &floor, closest, max_range, self.near_tol)
    }

    pub fn scan(&mut self) -> Scan {
        self.scan_with(None, None)
    }

    /// Advance by dt (s) under the command. Returns the forward acceleration (m/s^2).
    pub fn step(&mut self, v_cmd: f64, w_cmd: f64, dt: f64) -> f64 {
        let k = 1.0 - (-dt / self.lag_s).exp();
        let k_w = if self.w_lag_s == self.lag_s {
            k
        } else {
            1.0 - (-dt / self.w_lag_s).exp()
        };
        let v_old = self.v;
        self.v += k * (v_cmd - self.v);
        self.w += k_w * (w_cmd - self.w);
        self.pose[2] += self.w * dt;
        self.pose[0] += self.v * dt * self.pose[2].cos();
        self.pose[1] += self.v * dt * self.pose[2].sin();
        (self.v - v_old) / dt
    }

    /// Distance from the robot centre to the nearest wall (m).
    pub fn clearance(&self) -> f64 {
        let p = self.pose;
        let mut best = f64::INFINITY;
        for wl in &self.walls {
            let (a, e) = ([wl[0], wl[1]], [wl[2] - wl[0], wl[3] - wl[1]]);
            let u =
                (((p[0] - a[0]) * e[0] + (p[1] - a[1]) * e[1]) / (e[0] * e[0] + e[1] * e[1])).clamp(0.0, 1.0);
            let d = ((a[0] + u * e[0]) - p[0]).hypot((a[1] + u * e[1]) - p[1]);
            best = best.min(d);
        }
        best
    }

    pub fn collided(&self) -> bool {
        self.clearance() < self.radius
    }
}

pub const DT: f64 = 1.0 / 8.7;
pub const CAM_H: f64 = 0.35;
pub const GLANCE_CAM_H: f64 = 0.33;
pub const GLANCE_CLOSEST: f64 = 0.15;
pub const GLANCE_RANGE: f64 = 0.6;
pub const GLANCE_FRAMES: usize = 2;
pub const GLANCE_AGAIN_M: f64 = 0.2;

/// What a step function returns.
#[derive(Clone, Copy, Debug)]
pub struct StepOut {
    pub v: f64,
    pub w: f64,
    pub finished: bool,
    pub blind_stop: bool,
}

#[derive(Clone, Debug)]
pub struct SimFrame {
    /// "step" or "observe"
    pub op: &'static str,
    pub t: f64,
    pub pose: [f64; 3],
    pub scan: Scan,
    pub closest: f64,
    pub max_range: f64,
    pub cam_h: f64,
    pub out: Option<StepOut>,
}

#[derive(Clone, Copy, Debug)]
pub struct Summary {
    pub min_clearance: f64,
    pub travelled: f64,
    pub finished_at: Option<usize>,
    pub collided: bool,
}

/// step(t, dt, pose, scan, cam_h, a, v, w, v_prev)
pub type StepFn<'a> = dyn FnMut(f64, f64, [f64; 3], &Scan, f64, f64, f64, f64, f64) -> StepOut + 'a;
/// observe(t, pose, scan, cam_h)
pub type ObserveFn<'a> = dyn FnMut(f64, [f64; 3], &Scan, f64) + 'a;

/// The closed loop (Python's `run`): see sim2d.py.
pub fn run(
    sim: &mut Sim,
    step: &mut StepFn,
    mut observe: Option<&mut ObserveFn>,
    steps: usize,
    dt: f64,
    extra_steps: usize,
    delay: usize,
) -> (Vec<SimFrame>, Summary) {
    let mut frames = Vec::new();
    let mut k = 0usize;
    let (mut a, mut v_prev) = (0.0, 0.0);
    let (mut glanced_at, mut finished_at, mut stop_at): (Option<[f64; 2]>, Option<usize>, usize) =
        (None, None, steps);
    let (mut min_clearance, mut travelled) = (sim.clearance(), 0.0);
    let mut late: std::collections::VecDeque<(f64, f64)> = std::iter::repeat_n((0.0, 0.0), delay).collect();
    let mut advance = |sim: &mut Sim, a: &mut f64, v: f64, w: f64| {
        late.push_back((v, w));
        let (vc, wc) = late.pop_front().expect("one at least");
        *a = sim.step(vc, wc, dt);
        min_clearance = min_clearance.min(sim.clearance());
        travelled += sim.v.abs() * dt;
    };
    let mut n = 0;
    while n < stop_at {
        let (pose, scan) = (sim.pose, sim.scan());
        let t = k as f64 * dt;
        let out = step(t, dt, pose, &scan, CAM_H, a, sim.v, sim.w, v_prev);
        frames.push(SimFrame {
            op: "step",
            t,
            pose,
            scan,
            closest: sim.closest,
            max_range: sim.max_range,
            cam_h: CAM_H,
            out: Some(out),
        });
        k += 1;
        n += 1;
        if out.finished && finished_at.is_none() {
            finished_at = Some(n - 1);
            stop_at = steps.min(n + extra_steps);
        }
        let moved = glanced_at.is_none_or(|g| (g[0] - pose[0]).hypot(g[1] - pose[1]) >= GLANCE_AGAIN_M);
        if let (Some(obs), true, true) = (observe.as_mut(), out.blind_stop, moved) {
            glanced_at = Some([pose[0], pose[1]]);
            for _ in 0..GLANCE_FRAMES {
                advance(sim, &mut a, 0.0, 0.0);
                let (pose, scan) = (sim.pose, sim.scan_with(Some(GLANCE_CLOSEST), Some(GLANCE_RANGE)));
                obs(k as f64 * dt, pose, &scan, GLANCE_CAM_H);
                frames.push(SimFrame {
                    op: "observe",
                    t: k as f64 * dt,
                    pose,
                    scan,
                    closest: GLANCE_CLOSEST,
                    max_range: GLANCE_RANGE,
                    cam_h: GLANCE_CAM_H,
                    out: None,
                });
                k += 1;
            }
            v_prev = 0.0;
            advance(sim, &mut a, 0.0, 0.0);
        } else {
            v_prev = out.v;
            advance(sim, &mut a, out.v, out.w);
        }
    }
    let collided = min_clearance < sim.radius;
    (
        frames,
        Summary {
            min_clearance,
            travelled,
            finished_at,
            collided,
        },
    )
}
