//! Port of slam/frontend.py: the SLAM front end (docs/SLAM.md, section 3): odometry-primary, spin submaps, SE(2)
//! pose graph. Read side by side with the Python: the same methods, in the same order of operations, so that
//! the results are the same (see DIFFERENCES.md for the last-bit ones).
//!
//! Fed one frame at a time (time, odometry base pose, scan, camera height, camera heading), it cuts the frame
//! stream into submaps ("spin": a turn in place spanning spin_deg; "travel": travel_m of driving), adds one
//! pose-graph node per submap chained by odometry edges, and when a spin submap closes, matches it against the
//! earlier submaps around it: an accepted match is a robust loop edge and the graph is re-optimised. See the
//! Python module's docstring for the details and the measured reasons behind the parameters.
//!
//! The Python calls navette-core through the bindings; here the same core calls are made directly:
//! `OccupancyGrid.update / log_odds / masks / centres` ([`OccupancyGrid`]), `LikelihoodGrid(ref, observed=...)`
//! ([`LikelihoodGrid::new_with_observed`]), `match_points` ([`scan_matcher::match_points`]: its result dict's
//! `observed` / `n` / `xy_eigenvalues[1]` / `covariance` are [`MatchResult`]'s fields), `PoseGraph`.

use std::f64::consts::PI;
use std::sync::OnceLock;
use std::time::Instant;

use navette_core::geometry::{Mat3, Point2, Pose2};
use navette_core::occupancy_grid::{OccupancyGrid, OccupancyGridParams};
use navette_core::scan::Scan;
use navette_core::slam::pose_graph::{PoseGraph, PoseGraphParams};
use navette_core::slam::scan_matcher::{
    self, LikelihoodGrid, LikelihoodGridParams, MatchParams, MatchResult,
};

use super::data::py_float_repr;
use super::metrics::relative;
use super::{compose, inverse, wrap, Pose3};
use crate::numpy::{cos_sin, py_hypot};

/// Front-end parameters (frontend.py `SlamParams`, same defaults). Lengths in m, angles in deg unless the name
/// says rad, times in s. See the Python for each one's measured reason.
#[derive(Clone, Debug, PartialEq)]
pub struct SlamParams {
    // --- submaps
    pub spin_deg: f64,
    pub spin_max_trans_m: f64,
    pub travel_m: f64,
    pub travel_max_s: f64,
    // --- local grid of a submap
    pub grid_res: f64,
    pub grid_size_m: f64,
    pub grid_max_range_m: Option<f64>,
    pub grid_sigma: Option<f64>,
    /// obstacle point = cell with log-odds above this (compared in float32, as numpy compares the grid's
    /// float32 log-odds with a Python float)
    pub points_logodds: f64,
    // --- odometry noise model
    pub odom_xy_per_m: f64,
    pub odom_xy_min: f64,
    pub odom_th_per_rad: f64,
    pub odom_th_per_m: f64,
    pub odom_bias_deg_min: f64,
    pub odom_th_min_deg: f64,
    // --- matching
    pub match_res: f64,
    pub match_sigma: f64,
    pub ref_radius_m: f64,
    pub loop_min_path_m: f64,
    pub loop_min_s: f64,
    pub ref_max_path_m: f64,
    pub window_nsigma: f64,
    pub window_xy_min: f64,
    pub window_xy_max: f64,
    pub window_th_min_deg: f64,
    pub window_th_max_deg: f64,
    pub min_points: usize,
    pub min_ref_points: usize,
    pub min_score: f64,
    pub observed_score: bool,
    pub min_observed_frac: f64,
    pub min_observed_points: usize,
    pub max_cond_frac: f64,
    pub max_th_cond_frac: f64,
    pub border_frac: f64,
    pub match_travel: bool,
    pub travel_min_score: f64,
    // --- loop edge information
    pub cov_scale: f64,
    pub cov_xy_min: f64,
    pub cov_th_min_deg: f64,
    // --- back end
    pub dcs_phi: f64,
    pub opt_iters: usize,
    pub min_dcs_scale: f64,
}

impl Default for SlamParams {
    fn default() -> Self {
        Self {
            spin_deg: 180.0,
            spin_max_trans_m: 0.2,
            travel_m: 1.0,
            travel_max_s: 60.0,
            grid_res: 0.05,
            grid_size_m: 8.0,
            grid_max_range_m: Some(2.0),
            grid_sigma: None,
            points_logodds: 0.6,
            odom_xy_per_m: 0.03,
            odom_xy_min: 0.01,
            odom_th_per_rad: 0.015,
            odom_th_per_m: 0.005,
            odom_bias_deg_min: 4.0,
            odom_th_min_deg: 0.5,
            match_res: 0.05,
            match_sigma: 0.05,
            ref_radius_m: 3.0,
            loop_min_path_m: 2.0,
            loop_min_s: 30.0,
            ref_max_path_m: 4.0,
            window_nsigma: 1.5,
            window_xy_min: 0.2,
            window_xy_max: 1.0,
            window_th_min_deg: 10.0,
            window_th_max_deg: 30.0,
            min_points: 60,
            min_ref_points: 100,
            min_score: 0.6,
            observed_score: true,
            min_observed_frac: 0.5,
            min_observed_points: 60,
            max_cond_frac: 0.2,
            max_th_cond_frac: 0.2,
            border_frac: 0.9,
            match_travel: false,
            travel_min_score: 0.6,
            cov_scale: 4.0,
            cov_xy_min: 0.02,
            cov_th_min_deg: 1.0,
            dcs_phi: 10.0,
            opt_iters: 20,
            min_dcs_scale: 0.5,
        }
    }
}

/// One submap. first / last: frame indices [first, last] (last None while open; -1 in a loaded map: its
/// frames are not kept). anchor_odom: odometry pose of frame `first` (a loaded map: its map pose). points:
/// obstacle points in the anchor frame (None until closed); observed: centres of its known cells.
#[derive(Clone, Debug, PartialEq)]
pub struct Submap {
    pub index: usize,
    /// "spin", "travel" or "open"
    pub kind: String,
    pub first: i64,
    pub anchor_odom: Pose3,
    pub last: Option<i64>,
    pub points: Option<Vec<Point2>>,
    pub observed: Option<Vec<Point2>>,
}

/// One matching attempt of submap `query` (frontend.py `Match`; `ref` is `refs` here).
#[derive(Clone, Debug, PartialEq)]
pub struct Match {
    pub query: usize,
    pub kind: String,
    pub refs: Vec<usize>,
    pub base: Option<usize>,
    /// accumulated odometry (sigma_xy m, sigma_theta rad) since refs[0]
    pub odom_sigma: Option<(f64, f64)>,
    pub guess: Option<Pose3>,
    pub pose: Option<Pose3>,
    pub window: Option<(f64, f64, f64)>,
    pub score: f64,
    pub n: usize,
    pub n_obs: usize,
    pub n_ref: usize,
    pub sigma_xy: f64,
    pub sigma_th: f64,
    pub accepted: bool,
    pub reason: String,
    pub edge: Option<usize>,
    pub z: Option<Pose3>,
    pub dcs_scale: f64,
    pub ms: f64,
}

impl Match {
    fn new(query: usize, kind: &str, refs: Vec<usize>, guess: Pose3) -> Self {
        Self {
            query,
            kind: kind.to_string(),
            refs,
            base: None,
            odom_sigma: None,
            guess: Some(guess),
            pose: None,
            window: None,
            score: 0.0,
            n: 0,
            n_obs: 0,
            n_ref: 0,
            sigma_xy: f64::NAN,
            sigma_th: f64::NAN,
            accepted: false,
            reason: String::new(),
            edge: None,
            z: None,
            dcs_scale: f64::NAN,
            ms: 0.0,
        }
    }
}

/// One odometry edge: (i, j, z, sigma_xy, sigma_th).
pub type OdomEdge = (usize, usize, Pose3, f64, f64);

/// Counts for a report (frontend.py `stats()`'s dict).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    pub frames: usize,
    pub submaps: usize,
    pub spins: usize,
    pub travel: usize,
    pub tried: usize,
    pub accepted: usize,
    pub kept: usize,
    pub correction_m: f64,
    pub correction_deg: f64,
}

/// (sigma_xy (m), sigma_theta (rad)) of the odometry motion over one edge: dist driven (m), turn = total
/// |rotation| (rad), dt (s). Linear in the three (systematic errors), not root-sum-square.
pub fn odometry_sigmas(p: &SlamParams, dist: f64, turn: f64, dt: f64) -> (f64, f64) {
    let s_xy = py_max(p.odom_xy_min, p.odom_xy_per_m * dist);
    let s_th = py_max(
        p.odom_th_min_deg.to_radians(),
        p.odom_th_per_rad * turn + p.odom_th_per_m * dist + p.odom_bias_deg_min.to_radians() / 60.0 * dt,
    );
    (s_xy, s_th)
}

/// Python's `max(a, b)`: a unless b > a.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// `np.clip` of a scalar (NaN stays NaN).
fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() {
        x
    } else {
        x.max(lo).min(hi)
    }
}

/// Span (max - min, rad) of unwrapped headings: the field turned through, back-and-forth counted once.
pub fn heading_span(heading: &[f64]) -> f64 {
    if heading.is_empty() {
        return 0.0;
    }
    super::metrics::np_max(heading) - super::metrics::np_min(heading)
}

fn pose2(p: Pose3) -> Pose2 {
    Pose2::new(p[0], p[1], p[2])
}

fn pose3(p: Pose2) -> Pose3 {
    [p.x, p.y, p.theta]
}

/// Points of a submap (its anchor frame) at the anchor's map pose: compose(pose, (x, y, 0))[:2] per point.
pub(crate) fn to_map(pose: Pose3, xy: &[Point2]) -> Vec<Point2> {
    xy.iter()
        .map(|q| {
            let r = compose(pose, [q[0], q[1], 0.0]);
            [r[0], r[1]]
        })
        .collect()
}

/// 3x3 product as numpy's matmul gets it from its BLAS: per element, the first product, then the next two
/// accumulated with fused multiply-adds (c = a0 b0; c = fma(a1, b1, c); c = fma(a2, b2, c)). Measured: equal to
/// numpy 2.5 with Accelerate (macOS arm64) on 300 random products (reference BLAS's separate multiply and add
/// matched 6).
#[allow(clippy::needless_range_loop)]
fn matmul3(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut v = a[i][0] * b[0][j];
            v = a[i][1].mul_add(b[1][j], v);
            v = a[i][2].mul_add(b[2][j], v);
            c[i][j] = v;
        }
    }
    c
}

/// `a @ b.T` of 3x3 matrices (b.T a transposed view: numpy hands BLAS the transpose flag) as numpy gets it
/// from its BLAS: rows 0 and 1 as [`matmul3`] (fused multiply-adds), row 2 with separate multiplies and adds,
/// left to right. Measured: equal to numpy 2.5 with Accelerate (macOS arm64) on 300 random products, each
/// element (it is the kernel's: two rows at a time in vector registers, the odd row in scalar code).
#[allow(clippy::needless_range_loop)]
fn matmul3_bt(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = if i < 2 {
                let mut v = a[i][0] * b[j][0];
                v = a[i][1].mul_add(b[j][1], v);
                a[i][2].mul_add(b[j][2], v)
            } else {
                a[i][0] * b[j][0] + a[i][1] * b[j][1] + a[i][2] * b[j][2]
            };
        }
    }
    c
}

/// `np.linalg.inv` of a 3x3 (LAPACK dgesv on the identity) as numpy gets it from its LAPACK: an LU with partial
/// pivoting (pivot rows by first largest |value|, the column below the pivot scaled by its reciprocal, the
/// trailing update a - l u without fused multiply-add), then the solves: forward (unit L) column by column,
/// backward (U) row by row as (b_i - dot(u_i, b)) x (1 / u_ii), the dot product accumulated with fused
/// multiply-adds. Measured: equal to numpy 2.5 with Accelerate (macOS arm64) on 900 random and covariance-like
/// matrices (reference LAPACK's order: 46%). None if singular.
#[allow(clippy::needless_range_loop)] // the loops of LAPACK
fn inv3(m: &Mat3) -> Option<Mat3> {
    let mut a = *m;
    let mut piv = [0usize; 3];
    // column k's pivot, swap, scale by the reciprocal (dgetrf2 on one column)
    fn panel(a: &mut Mat3, k: usize, piv: &mut [usize; 3]) -> bool {
        let mut p = k;
        for i in k + 1..3 {
            if a[i][k].abs() > a[p][k].abs() {
                p = i;
            }
        }
        piv[k] = p;
        if a[p][k] == 0.0 {
            return false;
        }
        if p != k {
            let t = a[p][k];
            a[p][k] = a[k][k];
            a[k][k] = t;
        }
        if a[k][k].abs() >= f64::MIN_POSITIVE {
            let r = 1.0 / a[k][k];
            for i in k + 1..3 {
                a[i][k] *= r;
            }
        } else {
            for i in k + 1..3 {
                a[i][k] /= a[k][k];
            }
        }
        true
    }
    fn swap_rows(a: &mut Mat3, r1: usize, r2: usize, cols: std::ops::Range<usize>) {
        if r1 != r2 {
            for c in cols {
                let t = a[r1][c];
                a[r1][c] = a[r2][c];
                a[r2][c] = t;
            }
        }
    }
    // n1 = 1: column 0, then the trailing 2x2 (itself split 1 + 1)
    if !panel(&mut a, 0, &mut piv) {
        return None;
    }
    swap_rows(&mut a, 0, piv[0], 1..3);
    for j in 1..3 {
        let t = -a[0][j];
        for i in 1..3 {
            a[i][j] += t * a[i][0];
        }
    }
    if !panel(&mut a, 1, &mut piv) {
        return None;
    }
    swap_rows(&mut a, 1, piv[1], 2..3);
    let t = -a[1][2];
    a[2][2] += t * a[2][1];
    piv[2] = 2;
    if a[2][2] == 0.0 {
        return None;
    }
    swap_rows(&mut a, 1, piv[1], 0..1); // the 2x2's pivots on the first column
                                        // B = I with the row interchanges, then the forward and backward solves, column by column
    let mut b = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (k, &p) in piv.iter().enumerate() {
        swap_rows(&mut b, k, p, 0..3);
    }
    for j in 0..3 {
        for k in 0..3 {
            for i in k + 1..3 {
                b[i][j] -= b[k][j] * a[i][k];
            }
        }
        for i in (0..3).rev() {
            let mut z = b[i][j];
            if i < 2 {
                let mut dot = a[i][i + 1] * b[i + 1][j];
                for k in i + 2..3 {
                    dot = a[i][k].mul_add(b[k][j], dot);
                }
                z -= dot;
            }
            b[i][j] = z * (1.0 / a[i][i]);
        }
    }
    Some(b)
}

/// The information of a loop edge (frontend.py `_match_run`): the matcher's covariance (map frame) rotated into
/// the matched pose's frame (heading theta: the graph's edge error has its translation in j's frame), scaled by
/// cov_scale, plus the floors, inverted (`np.linalg.inv`) and symmetrised. None if singular.
pub fn loop_information(p: &SlamParams, cov: &Mat3, theta: f64) -> Option<Mat3> {
    let (c, s) = cos_sin(theta);
    let jm = [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]];
    // p.cov_scale * J @ cov @ J.T, left to right
    let sj = jm.map(|row| row.map(|v| p.cov_scale * v));
    let mut cov_j = matmul3_bt(&matmul3(&sj, cov), &jm);
    let floor = [
        p.cov_xy_min.powf(2.0),
        p.cov_xy_min.powf(2.0),
        p.cov_th_min_deg.to_radians().powf(2.0),
    ];
    for (k, row) in cov_j.iter_mut().enumerate() {
        for (l, v) in row.iter_mut().enumerate() {
            *v += if k == l { floor[k] } else { 0.0 };
        }
    }
    let inv = inv3(&cov_j)?;
    // exactly symmetric (the binding checks)
    Some(std::array::from_fn(|a| {
        std::array::from_fn(|b| 0.5 * (inv[a][b] + inv[b][a]))
    }))
}

/// `a @ b` of 3x3 matrices, as ported (numpy's BLAS: fused multiply-adds).
pub fn matmul3_ref(a: &Mat3, b: &Mat3) -> Mat3 {
    matmul3(a, b)
}

/// `a @ b.T` of 3x3 matrices, as ported (see `matmul3_bt`).
pub fn matmul3_bt_ref(a: &Mat3, b: &Mat3) -> Mat3 {
    matmul3_bt(a, b)
}

/// `np.linalg.inv` of a 3x3, as ported (numpy's LAPACK's order of operations, see `inv3`). None if singular.
pub fn inv3_ref(a: &Mat3) -> Option<Mat3> {
    inv3(a)
}

/// One open frame: (frame index, scan, cam_h, glance).
type OpenFrame = (usize, Scan, f64, bool);

/// The SLAM front end (frontend.py `SlamFrontEnd`). Use: [`Self::add`] per frame (in time order), then
/// [`Self::finish`] at the end of a run; poses, map_to_odom, ... at any time; `submaps`, `matches`, `graph` for
/// diagnostics. An `Err` is what raised a Python exception (an invalid parameter, a core error).
#[derive(Clone, Debug)]
pub struct SlamFrontEnd {
    pub p: SlamParams,
    /// false: odometry chain only (the same graph, no loop edge): the baseline
    pub loops: bool,
    pub graph: PoseGraph,
    pub submaps: Vec<Submap>,
    pub matches: Vec<Match>,
    pub odom_edges: Vec<OdomEdge>,
    t: Vec<f64>,
    odom: Vec<Pose3>,
    cam_heading: Vec<f64>,
    submap: Vec<usize>,
    cum_dist: Vec<f64>,
    cum_turn: Vec<f64>,
    heading: Vec<f64>,
    open_frames: Vec<OpenFrame>,
    episode: usize,
    poses_cache: OnceLock<Vec<Pose3>>,
}

impl SlamFrontEnd {
    pub fn new(params: Option<SlamParams>, loops: bool) -> Result<Self, String> {
        let p = params.unwrap_or_default();
        let graph = PoseGraph::new(PoseGraphParams { dcs_phi: p.dcs_phi }).map_err(|e| e.0)?;
        Ok(Self {
            p,
            loops,
            graph,
            submaps: Vec::new(),
            matches: Vec::new(),
            odom_edges: Vec::new(),
            t: Vec::new(),
            odom: Vec::new(),
            cam_heading: Vec::new(),
            submap: Vec::new(),
            cum_dist: Vec::new(),
            cum_turn: Vec::new(),
            heading: Vec::new(),
            open_frames: Vec::new(),
            episode: 0,
            poses_cache: OnceLock::new(),
        })
    }

    // ------------------------------------------------------------------ input

    /// Feed one frame. odom: (x, y, theta) base pose in odom; cam_h: camera height (m); cam_heading: camera
    /// heading in the base frame (rad); glance: a head-glance frame (always integrated into the submap's grid).
    pub fn add(
        &mut self,
        t: f64,
        odom: Pose3,
        scan: &Scan,
        cam_h: f64,
        cam_heading: f64,
        glance: bool,
    ) -> Result<(), String> {
        let i = self.t.len();
        if i > 0 {
            let prev = self.odom[i - 1];
            let dth = wrap(odom[2] - prev[2]);
            self.cum_dist
                .push(self.cum_dist[i - 1] + py_hypot(odom[0] - prev[0], odom[1] - prev[1]));
            self.cum_turn.push(self.cum_turn[i - 1] + dth.abs());
            self.heading.push(self.heading[i - 1] + dth);
        } else {
            self.cum_dist.push(0.0);
            self.cum_turn.push(0.0);
            self.heading.push(odom[2]);
        }
        self.t.push(t);
        self.odom.push(odom);
        self.cam_heading.push(cam_heading);
        self.poses_cache = OnceLock::new();
        if self.submaps.last().is_none_or(|s| s.last.is_some()) {
            self.open(i)?;
        }
        self.submap.push(self.submaps.len() - 1);
        self.open_frames.push((i, scan.clone(), cam_h, glance));
        self.check_close()
    }

    /// Close the open submap (end of the run): its last turn-in-place episode as a spin if it is one, the rest
    /// as travel.
    pub fn finish(&mut self) -> Result<(), String> {
        if self.submaps.last().is_some_and(|s| s.last.is_none()) {
            let (n, e) = (self.t.len() - 1, self.episode);
            if e <= n && heading_span(&self.heading[e..]) >= self.p.spin_deg.to_radians() {
                self.close_spin(e, n)?;
            } else {
                self.close_at("travel", n)?;
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------ outputs

    /// (N, 3) corrected base poses of all frames fed: corrected anchor o (anchor_odom^-1 o odom).
    pub fn poses(&self) -> Vec<Pose3> {
        if self.t.is_empty() {
            return Vec::new();
        }
        self.poses_cache
            .get_or_init(|| {
                let nodes = self.graph.poses();
                self.submap
                    .iter()
                    .zip(&self.odom)
                    .map(|(&k, &o)| compose(pose3(nodes[k]), relative(self.submaps[k].anchor_odom, o)))
                    .collect()
            })
            .clone()
    }

    /// (N, 3) corrected scan poses (theta + cam_heading, wrapped): what OccupancyGrid keyframes hold.
    pub fn scan_poses(&self) -> Vec<Pose3> {
        self.poses()
            .iter()
            .zip(&self.cam_heading)
            .map(|(p, h)| [p[0], p[1], wrap(p[2] + h)])
            .collect()
    }

    /// Corrected base pose of the latest frame (map frame), or None before the first.
    pub fn pose(&self) -> Option<Pose3> {
        self.poses().last().copied()
    }

    /// The map -> odom correction T (REP 105): map pose = T o odom pose. Identity before any loop.
    pub fn map_to_odom(&self) -> Pose3 {
        match self.poses().last() {
            None => [0.0; 3],
            Some(&p) => compose(p, inverse(self.odom[self.odom.len() - 1])),
        }
    }

    /// (N, 3) odometry base poses of the frames fed.
    pub fn odometry(&self) -> Vec<Pose3> {
        self.odom.clone()
    }

    /// (N,) times of the frames fed.
    pub fn times(&self) -> Vec<f64> {
        self.t.clone()
    }

    /// (N, 3) map -> odom correction at each frame fed: corrected pose = correction o odometry pose.
    pub fn corrections(&self) -> Vec<Pose3> {
        self.poses()
            .iter()
            .zip(&self.odom)
            .map(|(&p, &o)| compose(p, inverse(o)))
            .collect()
    }

    /// (N,) submap index of each frame.
    pub fn frame_submaps(&self) -> Vec<usize> {
        self.submap.clone()
    }

    /// Camera heading of each frame fed (rad, in the base frame).
    pub fn cam_headings(&self) -> Vec<f64> {
        self.cam_heading.clone()
    }

    /// Frames fed.
    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    // ------------------------------------------------------------------ submaps

    /// New submap anchored at frame i; its node, and the odometry edge from the previous anchor.
    fn open(&mut self, i: usize) -> Result<(), String> {
        let k = self.submaps.len();
        self.submaps.push(Submap {
            index: k,
            kind: "open".into(),
            first: i as i64,
            anchor_odom: self.odom[i],
            last: None,
            points: None,
            observed: None,
        });
        if k == 0 {
            // node 0 (fixed) at its odometry pose: map = odom at the start
            self.graph.add_node(pose2(self.odom[i])).map_err(|e| e.0)?;
            return Ok(());
        }
        let a = self.submaps[k - 1].first as usize;
        let z = relative(self.odom[a], self.odom[i]);
        let (s_xy, s_th) = odometry_sigmas(
            &self.p,
            self.cum_dist[i] - self.cum_dist[a],
            self.cum_turn[i] - self.cum_turn[a],
            self.t[i] - self.t[a],
        );
        let (ixy, ith) = (1.0 / s_xy.powf(2.0), 1.0 / s_th.powf(2.0));
        let info = [[ixy, 0.0, 0.0], [0.0, ixy, 0.0], [0.0, 0.0, ith]];
        let prev = pose3(self.graph.pose(k - 1).map_err(|e| e.0)?);
        self.graph.add_node(pose2(compose(prev, z))).map_err(|e| e.0)?;
        self.graph
            .add_edge(k - 1, k, pose2(z), info, false)
            .map_err(|e| e.0)?;
        self.odom_edges.push((k - 1, k, z, s_xy, s_th));
        Ok(())
    }

    /// Close submaps after the new frame n (see frontend.py `_check_close`).
    fn check_close(&mut self) -> Result<(), String> {
        let n = self.t.len() - 1;
        let mut e = self.episode;
        let spin_rad = self.p.spin_deg.to_radians();
        if py_hypot(
            self.odom[n][0] - self.odom[e][0],
            self.odom[n][1] - self.odom[e][1],
        ) > self.p.spin_max_trans_m
        {
            // left the spot: the episode [e, n - 1] is over
            if e < n && heading_span(&self.heading[e..n]) >= spin_rad {
                self.close_spin(e, n - 1)?;
                self.episode = n;
                return Ok(());
            }
            e = n;
            self.episode = n;
        } else if heading_span(&self.heading[e..n + 1]) >= 2.0 * PI {
            self.close_spin(e, n)?;
            self.episode = n + 1;
            return Ok(());
        }
        let first = self.submaps[self.submaps.len() - 1].first as usize;
        let long = self.t[n] - self.t[first] >= self.p.travel_max_s;
        if self.cum_dist[n] - self.cum_dist[first] >= self.p.travel_m || long {
            if long && heading_span(&self.heading[e..n + 1]) >= spin_rad {
                self.close_spin(e, n)?;
                self.episode = n + 1;
            } else if e > first {
                self.close_at("travel", e - 1)?;
            } else {
                self.close_at("travel", n)?;
                self.episode = n + 1;
            }
        }
        Ok(())
    }

    /// Close frames [e, last] of the open submap as a spin; the frames before e first, as travel.
    fn close_spin(&mut self, e: usize, last: usize) -> Result<(), String> {
        if e as i64 > self.submaps[self.submaps.len() - 1].first {
            self.close_at("travel", e - 1)?;
        }
        self.close_at("spin", last)
    }

    /// Close the open submap at frame `last`; its later frames (if any) open the next submap.
    fn close_at(&mut self, kind: &str, last: usize) -> Result<(), String> {
        let k = self.submaps.len() - 1;
        let keep = last + 1 - self.submaps[k].first as usize;
        let rest = self.open_frames.split_off(keep.min(self.open_frames.len()));
        self.close(k, kind, last)?;
        if let Some(f0) = rest.first() {
            self.open(f0.0)?;
            let s = self.submaps.len() - 1;
            for f in &rest {
                self.submap[f.0] = s;
            }
            self.open_frames = rest;
        }
        Ok(())
    }

    /// Close submap k: build its local grid and points from the open frames, then match it.
    fn close(&mut self, k: usize, kind: &str, last: usize) -> Result<(), String> {
        self.submaps[k].kind = kind.to_string();
        self.submaps[k].last = Some(last as i64);
        let frames = std::mem::take(&mut self.open_frames);
        let (points, observed) = self.points(self.submaps[k].anchor_odom, &frames)?;
        self.submaps[k].points = Some(points);
        self.submaps[k].observed = Some(observed);
        if self.loops && (kind == "spin" || self.p.match_travel) {
            self.match_submap(k)?;
        }
        Ok(())
    }

    /// (obstacle points, observed cell centres) of a submap in its anchor frame, from a local OccupancyGrid of
    /// its frames. Observed = known to the grid (free or obstacle, |log-odds| > its thr).
    fn points(&self, anchor: Pose3, frames: &[OpenFrame]) -> Result<(Vec<Point2>, Vec<Point2>), String> {
        let p = &self.p;
        let mut grid = OccupancyGrid::new(OccupancyGridParams {
            res: p.grid_res,
            size_m: p.grid_size_m,
            ..Default::default()
        })
        .map_err(|e| e.0)?;
        for (i, scan, cam_h, glance) in frames {
            let rel = relative(anchor, self.odom[*i]);
            let pose = Pose2::new(rel[0], rel[1], rel[2] + self.cam_heading[*i]);
            if scan.len() < 2 {
                return Err("the scan needs at least two sectors".into());
            }
            grid.update(
                self.t[*i],
                pose,
                scan,
                p.grid_sigma,
                *cam_h,
                p.grid_max_range_m,
                *glance,
            );
        }
        if grid.origin().is_none() {
            return Ok((Vec::new(), Vec::new()));
        }
        let n = grid.n();
        // numpy compares the float32 log-odds with the Python float in float32 (NEP 50)
        let thr = p.points_logodds as f32;
        let (obstacle, free) = grid.masks();
        let mut pts = Vec::new();
        let mut obs = Vec::new();
        for (idx, &l) in grid.log_odds().iter().enumerate() {
            let ij = [(idx / n) as i64, (idx % n) as i64];
            if l > thr {
                pts.push(grid.centre(ij));
            }
            if obstacle[idx] || free[idx] {
                obs.push(grid.centre(ij));
            }
        }
        Ok((pts, obs))
    }

    // ------------------------------------------------------------------ matching

    /// Accumulated odometry (sigma_xy, sigma_theta) from node r to node j > r, conservative.
    fn chain_sigmas(&self, r: usize, j: usize) -> (f64, f64) {
        let (mut s_xy, mut s_th) = (0.0, 0.0);
        for &(i, k, _, e_xy, e_th) in &self.odom_edges[r..j] {
            let dist =
                self.cum_dist[self.submaps[k].first as usize] - self.cum_dist[self.submaps[i].first as usize];
            s_xy += e_xy + dist * s_th;
            s_th += e_th;
        }
        (s_xy, s_th)
    }

    /// Match submap j (just closed) against the earlier submaps around it: one attempt per run of consecutive
    /// candidate submaps; each accepted match adds a loop edge.
    fn match_submap(&mut self, j: usize) -> Result<(), String> {
        let p = &self.p;
        let guess = pose3(self.graph.poses()[j]);
        let sm = &self.submaps[j];
        let n_points = sm.points.as_ref().map_or(0, |v| v.len());
        if n_points < p.min_points {
            let mut m = Match::new(j, &sm.kind, Vec::new(), guess);
            m.reason = format!("query points {n_points} < {}", p.min_points);
            self.matches.push(m);
            return Ok(());
        }
        let fj = sm.first as usize;
        let nodes = self.graph.poses();
        let cands: Vec<usize> = self.submaps[..j]
            .iter()
            .filter(|s| {
                let f = s.first as usize;
                s.points.as_ref().is_some_and(|v| !v.is_empty())
                    && (self.cum_dist[fj] - self.cum_dist[f] >= p.loop_min_path_m
                        || self.t[fj] - self.t[f] >= p.loop_min_s)
                    && py_hypot(nodes[s.index].x - guess[0], nodes[s.index].y - guess[1])
                        <= p.ref_radius_m + p.window_xy_max
            })
            .map(|s| s.index)
            .collect();
        if cands.is_empty() {
            let mut m = Match::new(j, &sm.kind, Vec::new(), guess);
            m.reason = "no reference submap".into();
            self.matches.push(m);
            return Ok(());
        }
        // runs of consecutive submaps (one pass through the place), at most ref_max_path_m of driving long
        let mut runs: Vec<Vec<usize>> = Vec::new();
        let mut run = vec![cands[0]];
        for &c in &cands[1..] {
            if c == run[run.len() - 1] + 1
                && self.cum_dist[self.submaps[c].first as usize]
                    - self.cum_dist[self.submaps[run[0]].first as usize]
                    < p.ref_max_path_m
            {
                run.push(c);
            } else {
                runs.push(std::mem::replace(&mut run, vec![c]));
            }
        }
        runs.push(run);
        for run in runs {
            self.match_run(j, run)?;
        }
        Ok(())
    }

    /// One match of submap j against the submaps `run` (consecutive indices); loop edge if accepted.
    fn match_run(&mut self, j: usize, run: Vec<usize>) -> Result<(), String> {
        let t0 = Instant::now();
        // current: an earlier run's loop edge may have moved them
        let nodes: Vec<Pose3> = self.graph.poses().iter().map(|&q| pose3(q)).collect();
        let guess = nodes[j];
        let mut m = Match::new(j, &self.submaps[j].kind, run.clone(), guess);
        let mi = self.matches.len();
        // window: the odometry uncertainty accumulated since the run's oldest submap
        let (s_xy, s_th) = self.chain_sigmas(run[0], j);
        let p = self.p.clone();
        let wxy = np_clip(p.window_nsigma * s_xy, p.window_xy_min, p.window_xy_max);
        let wth = np_clip(
            p.window_nsigma * s_th,
            p.window_th_min_deg.to_radians(),
            p.window_th_max_deg.to_radians(),
        );
        m.window = Some((wxy, wxy, wth));
        m.odom_sigma = Some((s_xy, s_th));
        // edge base: the run's submap whose anchor is nearest the guess (ties: the lowest index)
        let dist = |c: usize| py_hypot(nodes[c][0] - guess[0], nodes[c][1] - guess[1]);
        let mut base = run[0];
        for &c in &run[1..] {
            let (dc, db) = (dist(c), dist(base));
            if dc < db || (dc == db && c < base) {
                base = c;
            }
        }
        m.base = Some(base);
        // the reference: the run's points at their corrected poses (map frame)
        let mut refp = Vec::new();
        for &c in &run {
            refp.extend(to_map(nodes[c], self.submaps[c].points.as_deref().unwrap_or(&[])));
        }
        m.n_ref = refp.len();
        if m.n_ref < p.min_ref_points {
            m.reason = format!("reference points {} < {}", m.n_ref, p.min_ref_points);
            self.matches.push(m);
            return Ok(());
        }
        let lgp = LikelihoodGridParams {
            res: p.match_res,
            sigma: p.match_sigma,
            margin: 3.0 * p.match_sigma,
            ..Default::default()
        };
        let observed = p.observed_score.then(|| {
            let mut o = Vec::new();
            for &c in &run {
                o.extend(to_map(
                    nodes[c],
                    self.submaps[c].observed.as_deref().unwrap_or(&[]),
                ));
            }
            o
        });
        let lg = match &observed {
            Some(o) => LikelihoodGrid::new_with_observed(&refp, o, lgp),
            None => LikelihoodGrid::new(&refp, lgp),
        }
        .map_err(|e| e.0)?;
        let query = self.submaps[j].points.clone().unwrap_or_default();
        let mp = |dx: f64, dth: f64, frac: f64| MatchParams {
            dx,
            dy: dx,
            dtheta: dth,
            theta_step: None,
            score_gain: 30.0,
            min_observed_frac: frac,
        };
        let mut frac = p.min_observed_frac;
        if observed.is_some() {
            // observed score floor: at least the points observed at the guess (see frontend.py)
            let at =
                scan_matcher::match_points(&lg, &query, pose2(guess), &mp(0.0, 0.0, 0.0)).map_err(|e| e.0)?;
            frac = py_max(frac, at.observed as f64 / at.n as f64);
        }
        let res: MatchResult =
            scan_matcher::match_points(&lg, &query, pose2(guess), &mp(wxy, wth, frac)).map_err(|e| e.0)?;
        m.ms = 1000.0 * t0.elapsed().as_secs_f64();
        let r = base;
        let mpose = pose3(res.pose);
        m.pose = Some(mpose);
        m.score = res.score;
        m.n = res.n;
        m.n_obs = res.observed;
        let cov = res.covariance;
        m.sigma_xy = res.xy_eigenvalues[1].sqrt();
        m.sigma_th = cov[2][2].sqrt();
        let off = [
            mpose[0] - guess[0],
            mpose[1] - guess[1],
            wrap(mpose[2] - guess[2]),
        ];
        let min_score = if m.kind == "spin" {
            p.min_score
        } else {
            py_max(p.min_score, p.travel_min_score)
        };
        let need = py_max_usize(
            p.min_observed_points,
            (p.min_observed_frac * m.n as f64).ceil() as usize,
        );
        if p.observed_score && m.n_obs < need {
            m.reason = format!(
                "observed query points {} of {} < {} or {:.0}%",
                m.n_obs,
                m.n,
                p.min_observed_points,
                p.min_observed_frac * 100.0
            );
        } else if m.score < min_score {
            m.reason = format!("score {:.2} < {}", m.score, py_float_repr(min_score));
        } else if m.sigma_xy > p.max_cond_frac * wxy {
            m.reason = format!(
                "ill-conditioned xy: {:.3} m > {} x {:.2}",
                m.sigma_xy,
                py_float_repr(p.max_cond_frac),
                wxy
            );
        } else if m.sigma_th > p.max_th_cond_frac * wth {
            m.reason = format!(
                "ill-conditioned theta: {:.1} deg > {} x {:.0}",
                m.sigma_th.to_degrees(),
                py_float_repr(p.max_th_cond_frac),
                wth.to_degrees()
            );
        } else if off[0].abs().max(off[1].abs()) > p.border_frac * wxy || off[2].abs() > p.border_frac * wth {
            m.reason = "best at the window border".into();
        } else {
            m.reason = "ok".into();
            m.accepted = true;
        }
        if !m.accepted {
            self.matches.push(m);
            return Ok(());
        }
        // the edge r -> j: j's matched pose in r's frame
        let info = loop_information(&p, &cov, mpose[2]).ok_or("Singular matrix")?;
        let z = relative(nodes[r], mpose);
        m.z = Some(z);
        self.matches.push(m);
        let edge = self.graph.add_edge(r, j, pose2(z), info, true).map_err(|e| e.0)?;
        self.matches[mi].edge = Some(edge);
        self.graph.optimize(p.opt_iters);
        self.poses_cache = OnceLock::new();
        let m = &mut self.matches[mi];
        m.dcs_scale = self.graph.edge_scales()[edge];
        m.ms = 1000.0 * t0.elapsed().as_secs_f64();
        if m.dcs_scale < p.min_dcs_scale {
            m.reason = format!("down-weighted by the graph (DCS scale {:.2})", m.dcs_scale);
        }
        Ok(())
    }

    // ------------------------------------------------------------------ diagnostics

    /// Current DCS scale of every accepted loop edge (updated: later loops can re-weight earlier ones).
    pub fn loop_scales(&mut self) -> Vec<f64> {
        let scales = self.graph.edge_scales();
        let mut out = Vec::new();
        for m in &mut self.matches {
            if let Some(e) = m.edge {
                m.dcs_scale = scales[e];
                out.push(m.dcs_scale);
            }
        }
        out
    }

    /// Counts for a report: submaps per kind, matches tried / accepted / kept by the graph, map->odom.
    pub fn stats(&mut self) -> Stats {
        self.loop_scales();
        let count = |k: &str| self.submaps.iter().filter(|s| s.kind == k).count();
        let t = self.map_to_odom();
        Stats {
            frames: self.t.len(),
            submaps: self.submaps.len(),
            spins: count("spin"),
            travel: count("travel"),
            tried: self.matches.len(),
            accepted: self.matches.iter().filter(|m| m.edge.is_some()).count(),
            kept: self
                .matches
                .iter()
                .filter(|m| m.edge.is_some() && m.dcs_scale >= self.p.min_dcs_scale)
                .count(),
            correction_m: py_hypot(t[0], t[1]),
            correction_deg: t[2].to_degrees(),
        }
    }
}

fn py_max_usize(a: usize, b: usize) -> usize {
    a.max(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn inverse_of_a_covariance() {
        let a: Mat3 = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]];
        let b = inv3(&a).unwrap();
        let i = matmul3(&a, &b);
        for r in 0..3 {
            for c in 0..3 {
                assert!((i[r][c] - if r == c { 1.0 } else { 0.0 }).abs() < 1e-14);
            }
        }
        // a pivot below the diagonal
        let a: Mat3 = [[0.0, 2.0, 1.0], [3.0, 1.0, 0.0], [1.0, 0.0, 4.0]];
        let b = inv3(&a).unwrap();
        let i = matmul3(&a, &b);
        for r in 0..3 {
            for c in 0..3 {
                assert!((i[r][c] - if r == c { 1.0 } else { 0.0 }).abs() < 1e-14);
            }
        }
    }
}
