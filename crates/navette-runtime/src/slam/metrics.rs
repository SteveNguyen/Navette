//! Port of slam/metrics.py: trajectory metrics for SE(2) poses ((N, 3) arrays of (x, y, theta) there, slices of
//! [`Pose3`] here). `est` is an estimate (odometry or SLAM output), `ref_` the ground truth at the same frames.
//! See the Python module for the conventions (ATE after a rigid alignment, RPE over a travelled distance, end
//! drift anchored at the start, return to start).
//!
//! The scalar `compose` / `inverse` / `wrap` are in `slam/mod.rs` (re-exported here); the array forms apply them
//! row by row (numpy's element-wise expressions are the same operations in the same order). numpy's reductions
//! are replicated: a 1-D `sum` / `mean` is numpy's pairwise sum ([`np_sum`]), a `mean(0)` over the rows of an
//! (N, k) array a plain sequential sum per column ([`mean_rows`]: numpy reduces the outer axis row by row).

pub use super::{compose, inverse, wrap, Pose3};
use crate::numpy::cos_sin;

/// numpy's pairwise summation of a 1-D float64 array (`np.sum`, `np.add.reduce`; numpy's loops_utils.h
/// `pairwise_sum`): 8 partial sums up to 128 values, halves (multiples of 8) above. Checked against numpy 2.5
/// on random arrays of 1-20000 values: identical.
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for (j, rj) in r.iter_mut().enumerate() {
                *rj += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

/// `np.mean` of a 1-D float64 array: the pairwise sum / n (NaN when empty, as numpy, without its warning).
pub fn np_mean(a: &[f64]) -> f64 {
    np_sum(a) / a.len() as f64
}

/// `np.max` of a 1-D float64 array: NaN if any value is NaN. Panics when empty (numpy raises).
pub fn np_max(a: &[f64]) -> f64 {
    assert!(!a.is_empty(), "max of an empty array");
    let mut m = a[0];
    for &x in a {
        if x.is_nan() {
            return x;
        }
        if x > m {
            m = x;
        }
    }
    m
}

/// `np.min` of a 1-D float64 array: NaN if any value is NaN. Panics when empty (numpy raises).
pub fn np_min(a: &[f64]) -> f64 {
    assert!(!a.is_empty(), "min of an empty array");
    let mut m = a[0];
    for &x in a {
        if x.is_nan() {
            return x;
        }
        if x < m {
            m = x;
        }
    }
    m
}

/// `a.mean(0)` of an (N, K) float64 array: per column, the sum over the rows in order, / N (numpy reduces the
/// outer axis of a C-ordered array row by row: no pairwise sum there; checked against numpy 2.5).
pub fn mean_rows<const K: usize>(a: &[[f64; K]]) -> [f64; K] {
    let mut s = [0.0; K];
    for r in a {
        for k in 0..K {
            s[k] += r[k];
        }
    }
    let n = a.len() as f64;
    s.map(|v| v / n)
}

/// `wrap` of an array: angles to [-pi, pi) (numpy's floor modulo), element-wise.
pub fn wrap_all(a: &[f64]) -> Vec<f64> {
    a.iter().map(|&x| wrap(x)).collect()
}

/// a o b row by row (metrics.py `compose` on (N, 3) arrays). Panics if the lengths differ.
pub fn compose_all(a: &[Pose3], b: &[Pose3]) -> Vec<Pose3> {
    assert_eq!(a.len(), b.len(), "compose: lengths differ");
    a.iter().zip(b).map(|(&x, &y)| compose(x, y)).collect()
}

/// `inverse` row by row.
pub fn inverse_all(a: &[Pose3]) -> Vec<Pose3> {
    a.iter().map(|&x| inverse(x)).collect()
}

/// a^-1 o b: pose b in the frame of pose a (metrics.py `relative`).
pub fn relative(a: Pose3, b: Pose3) -> Pose3 {
    compose(inverse(a), b)
}

/// `relative` row by row. Panics if the lengths differ.
pub fn relative_all(a: &[Pose3], b: &[Pose3]) -> Vec<Pose3> {
    assert_eq!(a.len(), b.len(), "relative: lengths differ");
    a.iter().zip(b).map(|(&x, &y)| relative(x, y)).collect()
}

/// The SE(2) transform T = (tx, ty, theta) minimising sum_i |T(est_i.xy) - ref_i.xy|^2 (positions only, no
/// scale): metrics.py `align`.
pub fn align(est: &[Pose3], ref_: &[Pose3]) -> Pose3 {
    let p: Vec<[f64; 2]> = est.iter().map(|e| [e[0], e[1]]).collect();
    let q: Vec<[f64; 2]> = ref_.iter().map(|e| [e[0], e[1]]).collect();
    let (mp, mq) = (mean_rows(&p), mean_rows(&q));
    let pc: Vec<[f64; 2]> = p.iter().map(|v| [v[0] - mp[0], v[1] - mp[1]]).collect();
    let qc: Vec<[f64; 2]> = q.iter().map(|v| [v[0] - mq[0], v[1] - mq[1]]).collect();
    let cross: Vec<f64> = pc
        .iter()
        .zip(&qc)
        .map(|(a, b)| a[0] * b[1] - a[1] * b[0])
        .collect();
    // (pc * qc).sum(): the (N, 2) product summed whole, as one flat contiguous array
    let dot: Vec<f64> = pc
        .iter()
        .zip(&qc)
        .flat_map(|(a, b)| [a[0] * b[0], a[1] * b[1]])
        .collect();
    let th = np_sum(&cross).atan2(np_sum(&dot));
    let (c, s) = cos_sin(th);
    [
        mq[0] - (c * mp[0] - s * mp[1]),
        mq[1] - (s * mp[0] + c * mp[1]),
        th,
    ]
}

/// Poses moved by the SE(2) transform T (applied on the left: T o pose).
pub fn transform(t: Pose3, poses: &[Pose3]) -> Vec<Pose3> {
    poses.iter().map(|&p| compose(t, p)).collect()
}

/// est moved so that its first pose is ref's first pose.
pub fn anchor(est: &[Pose3], ref_: &[Pose3]) -> Vec<Pose3> {
    transform(compose(ref_[0], inverse(est[0])), est)
}

/// Travelled distance (m): sum of the position steps (in-place turns add nothing).
pub fn path_length(poses: &[Pose3]) -> f64 {
    let d: Vec<f64> = poses
        .windows(2)
        .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
        .collect();
    np_sum(&d)
}

/// Absolute trajectory error (metrics.py `ate`'s dict).
#[derive(Clone, Debug, PartialEq)]
pub struct Ate {
    pub rmse: f64,
    pub mean: f64,
    pub max: f64,
    pub rot_rmse: f64,
    /// the alignment used
    pub t: Pose3,
    pub est_aligned: Vec<Pose3>,
}

/// Absolute trajectory error (m) of the positions; aligned = false: est as given (e.g. already anchored).
pub fn ate(est: &[Pose3], ref_: &[Pose3], aligned: bool) -> Ate {
    let t = if aligned { align(est, ref_) } else { [0.0; 3] };
    let e = transform(t, est);
    let d: Vec<f64> = e
        .iter()
        .zip(ref_)
        .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
        .collect();
    let r: Vec<f64> = e.iter().zip(ref_).map(|(a, b)| wrap(a[2] - b[2])).collect();
    let dd: Vec<f64> = d.iter().map(|x| x * x).collect();
    let rr: Vec<f64> = r.iter().map(|x| x * x).collect();
    Ate {
        rmse: np_mean(&dd).sqrt(),
        mean: np_mean(&d),
        max: np_max(&d),
        rot_rmse: np_mean(&rr).sqrt(),
        t,
        est_aligned: e,
    }
}

/// (i, j) pairs: j is the first frame at which ref's path has gone at least delta (m) beyond frame i.
pub fn rpe_pairs(ref_: &[Pose3], delta: f64) -> (Vec<usize>, Vec<usize>) {
    let mut s = Vec::with_capacity(ref_.len());
    s.push(0.0);
    let mut acc = 0.0;
    for w in ref_.windows(2) {
        acc += (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]); // np.cumsum: sequential
        s.push(acc);
    }
    let (mut ii, mut jj) = (Vec::new(), Vec::new());
    for (i, &si) in s.iter().enumerate() {
        let v = si + delta;
        let j = s.partition_point(|&x| x < v); // searchsorted, side="left"
        if j < s.len() {
            ii.push(i);
            jj.push(j);
        }
    }
    (ii, jj)
}

/// Relative pose error over delta metres of travel (metrics.py `rpe`'s dict). No pairs: n = 0 and NaNs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rpe {
    pub n: usize,
    pub trans_rmse: f64,
    pub trans_mean: f64,
    pub trans_max: f64,
    pub trans_pct: f64,
    pub rot_rmse: f64,
    pub rot_mean: f64,
    pub rot_per_m: f64,
}

pub fn rpe(est: &[Pose3], ref_: &[Pose3], delta: f64) -> Rpe {
    let (i, j) = rpe_pairs(ref_, delta);
    if i.is_empty() {
        let nan = f64::NAN;
        return Rpe {
            n: 0,
            trans_rmse: nan,
            trans_mean: nan,
            trans_max: nan,
            trans_pct: nan,
            rot_rmse: nan,
            rot_mean: nan,
            rot_per_m: nan,
        };
    }
    let e: Vec<Pose3> = i
        .iter()
        .zip(&j)
        .map(|(&a, &b)| relative(relative(ref_[a], ref_[b]), relative(est[a], est[b])))
        .collect();
    let tr: Vec<f64> = e.iter().map(|x| x[0].hypot(x[1])).collect();
    let rot: Vec<f64> = e.iter().map(|x| x[2].abs()).collect();
    let tr2: Vec<f64> = tr.iter().map(|x| x * x).collect();
    let rot2: Vec<f64> = rot.iter().map(|x| x * x).collect();
    let (tm, rm) = (np_mean(&tr), np_mean(&rot));
    Rpe {
        n: i.len(),
        trans_rmse: np_mean(&tr2).sqrt(),
        trans_mean: tm,
        trans_max: np_max(&tr),
        trans_pct: 100.0 * tm / delta,
        rot_rmse: np_mean(&rot2).sqrt(),
        rot_mean: rm,
        rot_per_m: rm / delta,
    }
}

/// (translation m, |rotation| rad) of the error of the start -> end motion. ref None: the run is known to end
/// at its start pose; else ref's start -> end motion is the truth.
pub fn return_to_start(est: &[Pose3], ref_: Option<&[Pose3]>) -> (f64, f64) {
    let mut m = relative(est[0], est[est.len() - 1]);
    if let Some(r) = ref_ {
        m = relative(relative(r[0], r[r.len() - 1]), m);
    }
    (m[0].hypot(m[1]), wrap(m[2]).abs())
}

/// End-point drift with est anchored on ref's start (metrics.py `drift`'s dict).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drift {
    pub end_m: f64,
    pub end_rot: f64,
    pub path_m: f64,
    pub pct: f64,
}

pub fn drift(est: &[Pose3], ref_: &[Pose3]) -> Drift {
    let a = anchor(est, ref_);
    let (al, rl) = (a[a.len() - 1], ref_[ref_.len() - 1]);
    let end = (al[0] - rl[0]).hypot(al[1] - rl[1]);
    let length = path_length(ref_);
    Drift {
        end_m: end,
        end_rot: wrap(al[2] - rl[2]).abs(),
        path_m: length,
        pct: if length > 0.0 {
            100.0 * end / length
        } else {
            f64::NAN
        },
    }
}

/// metrics.py `summary`'s flat dict.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    pub path_m: f64,
    pub ate_rmse: f64,
    pub ate_max: f64,
    pub ate_anchored_rmse: f64,
    pub ate_anchored_max: f64,
    pub rpe_trans_mean: f64,
    pub rpe_trans_pct: f64,
    pub rpe_rot_deg_per_m: f64,
    pub end_m: f64,
    pub end_pct: f64,
    pub end_rot_deg: f64,
}

/// The usual numbers in one flat struct (delta: the RPE's distance, Python's default 1.0).
pub fn summary(est: &[Pose3], ref_: &[Pose3], delta: f64) -> Summary {
    let a = ate(est, ref_, true);
    let an = ate(&anchor(est, ref_), ref_, false);
    let r = rpe(est, ref_, delta);
    let d = drift(est, ref_);
    Summary {
        path_m: d.path_m,
        ate_rmse: a.rmse,
        ate_max: a.max,
        ate_anchored_rmse: an.rmse,
        ate_anchored_max: an.max,
        rpe_trans_mean: r.trans_mean,
        rpe_trans_pct: r.trans_pct,
        rpe_rot_deg_per_m: r.rot_per_m.to_degrees(),
        end_m: d.end_m,
        end_pct: d.pct,
        end_rot_deg: d.end_rot.to_degrees(),
    }
}
