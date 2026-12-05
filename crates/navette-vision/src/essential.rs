//! cv::findEssentialMat(USAC_FAST) and cv::recoverPose, as OpenCV 5.1.0 (modules/geometry/src/usac/*,
//! five-point.cpp, triangulate.cpp), for calibrated points (K = I).
//!
//! What USAC_FAST runs for an essential matrix (ransac_solvers.cpp setParameters / UniversalRANSAC):
//! - the points converted to float; the threshold squared; the error is the Sampson distance (in float);
//! - a uniform sampler (cv::RNG(0), a Fisher-Yates pool) drawing 5 points;
//! - Nister's 5-point solver as OpenCV writes it (the null space by Gaussian elimination, the 10 x 20 constraint
//!   matrix, an LU solve, the degree-10 polynomial whose real roots are found with a Sturm sequence and regula
//!   falsi), each solution kept when the sample passes the oriented epipolar constraint;
//! - MSAC scoring (k = 2.25), with OpenCV's pre-emptive stop against the best score;
//! - the adaptive SPRT verifier (cv::RNG(1)): the first 21 iterations score every model, then the SPRT test
//!   (a shuffled point order, a random start) when it is cheaper;
//! - the standard termination (confidence, 5-point samples, maxIters 1000);
//! - the inner + iterative local optimisation: for an essential matrix its non-minimal solver (Larsson's
//!   optimiser) only refines an initial model, and LO calls it without one, so LO never changes anything (it
//!   only draws from its own generators): it is left out;
//! - the final polish: up to 7 rounds of Larsson's 5-DoF Levenberg-Marquardt (15 iterations, Cauchy-weighted
//!   Sampson errors) on the inliers, kept while the MSAC score improves and the inliers change;
//! - the mask: Sampson error < thr^2.
//!
//! recoverPose: decomposeEssentialMat (SVD, U and V made proper rotations), the four (R, t) candidates
//! triangulated (DLT by SVD, OpenCV's), the one with the most points in front of both cameras (and nearer than
//! 50) among the masked points, first on a tie.
//!
//! Products summed inside one C++ expression are fused multiply-adds, in clang's contraction order, as the OpenCV
//! wheels are compiled; see DIFFERENCES.md for what that buys, measured.

// Index loops and negated float comparisons on purpose: the code follows OpenCV's statement for statement (the
// same operations in the same order, NaN handled as OpenCV's comparisons handle it).
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

use crate::cvcore::{self, det3, gemm3, gemm3_bt, mul3, Rng};
use crate::fundamental::M3;

/// Calibrated correspondences, float as OpenCV keeps them: (x1, y1, x2, y2).
type Pts = [[f32; 4]];

// ------------------------------------------------------------------------------------------------ errors

/// The Sampson error of one correspondence for a model given in float (SampsonError::getError).
#[inline]
fn sampson(m: &[f32; 9], p: &[f32; 4]) -> f32 {
    if std::env::var_os("NAVETTE_NOFMA").is_some() {
        return sampson_plain(m, p);
    }
    let (x1, y1, x2, y2) = (p[0], p[1], p[2], p[3]);
    let f_pt1_x = m[0].mul_add(x1, m[1] * y1) + m[2];
    let f_pt1_y = m[3].mul_add(x1, m[4] * y1) + m[5];
    let pt2_f_x = x2.mul_add(m[0], y2 * m[3]) + m[6];
    let pt2_f_y = x2.mul_add(m[1], y2 * m[4]) + m[7];
    let t = x2.mul_add(f_pt1_x, y2 * f_pt1_y);
    let t = m[6].mul_add(x1, t);
    let t = m[7].mul_add(y1, t);
    let pt2_f_pt1 = t + m[8];
    let d = f_pt1_x.mul_add(f_pt1_x, f_pt1_y * f_pt1_y);
    let d = pt2_f_x.mul_add(pt2_f_x, d);
    let d = pt2_f_y.mul_add(pt2_f_y, d);
    pt2_f_pt1 * pt2_f_pt1 / d
}

fn sampson_plain(m: &[f32; 9], p: &[f32; 4]) -> f32 {
    let (x1, y1, x2, y2) = (p[0], p[1], p[2], p[3]);
    let f_pt1_x = m[0] * x1 + m[1] * y1 + m[2];
    let f_pt1_y = m[3] * x1 + m[4] * y1 + m[5];
    let pt2_f_x = x2 * m[0] + y2 * m[3] + m[6];
    let pt2_f_y = x2 * m[1] + y2 * m[4] + m[7];
    let pt2_f_pt1 = x2 * f_pt1_x + y2 * f_pt1_y + m[6] * x1 + m[7] * y1 + m[8];
    pt2_f_pt1 * pt2_f_pt1 / (f_pt1_x * f_pt1_x + f_pt1_y * f_pt1_y + pt2_f_x * pt2_f_x + pt2_f_y * pt2_f_y)
}

fn model_f32(e: &M3) -> [f32; 9] {
    std::array::from_fn(|i| e[i / 3][i % 3] as f32)
}

fn errors(pts: &Pts, e: &M3) -> Vec<f32> {
    let m = model_f32(e);
    pts.iter().map(|p| sampson(&m, p)).collect()
}

// ------------------------------------------------------------------------------------------------ scores

/// usac::Score: lower is better.
#[derive(Clone, Copy, Debug)]
struct Score {
    inliers: usize,
    score: f32,
}

impl Score {
    fn worst() -> Score {
        Score {
            inliers: 0,
            score: f32::MAX,
        }
    }
    fn is_better(&self, other: &Score) -> bool {
        self.score < other.score
    }
}

/// MsacQuality
struct Msac {
    threshold: f64,
    norm_thr: f32,
    one_over_thr: f32,
    best_score: f32,
}

impl Msac {
    fn new(threshold: f64) -> Msac {
        let norm_thr = (threshold * 2.25) as f32;
        Msac {
            threshold,
            norm_thr,
            one_over_thr: 1.0 / norm_thr,
            best_score: f32::MAX,
        }
    }

    /// getScore(model): stops early once the model cannot beat the best score.
    fn score_model(&self, pts: &Pts, e: &M3) -> Score {
        let m = model_f32(e);
        let n = pts.len();
        let mut sum_errors = 0.0f32;
        let mut inliers = 0;
        let preemptive_thr = n as f32 + self.best_score;
        for (point, p) in pts.iter().enumerate() {
            let err = sampson(&m, p);
            if err < self.norm_thr {
                sum_errors -= (-err).mul_add(self.one_over_thr, 1.0);
                if (err as f64) < self.threshold {
                    inliers += 1;
                }
            } else if sum_errors + point as f32 > preemptive_thr {
                break;
            }
        }
        Score {
            inliers,
            score: sum_errors,
        }
    }

    /// getScore(errors): every point.
    fn score_errors(&self, errs: &[f32]) -> Score {
        let mut sum_errors = 0.0f32;
        let mut inliers = 0;
        for &err in errs {
            if err < self.norm_thr {
                sum_errors -= (-err).mul_add(self.one_over_thr, 1.0);
                if (err as f64) < self.threshold {
                    inliers += 1;
                }
            }
        }
        Score {
            inliers,
            score: sum_errors,
        }
    }

    fn set_best_score(&mut self, s: f32) {
        if self.best_score > s {
            self.best_score = s;
        }
    }
}

/// AdaptiveSPRT (ASPRT, MSAC scores).
struct Sprt {
    rng: Rng,
    points_size: usize,
    inlier_threshold: f64,
    norm_thr: f64,
    one_over_thr: f64,
    t_m: f64,
    m_s: f64,
    highest_inlier_number: usize,
    lowest_sum_errors: f64,
    current_epsilon: f64,
    current_delta: f64,
    current_a: f64,
    delta_to_epsilon: f64,
    complement_delta_to_complement_epsilon: f64,
    time_ver_corr_sprt: f64,
    time_ver_corr: f64,
    pool: Vec<usize>,
    do_sprt: bool,
    adapt: bool,
}

impl Sprt {
    fn new(state: u64, points_size: usize, threshold: f64) -> Sprt {
        let mut rng = Rng::new(state);
        let mut pool: Vec<usize> = (0..points_size).collect();
        // cv::randShuffle(pool, 1, &rng)
        for i in 0..points_size {
            let j = (rng.next_u32() % points_size as u32) as usize;
            pool.swap(j, i);
        }
        let norm_thr = threshold * 2.25;
        Sprt {
            rng,
            points_size,
            inlier_threshold: threshold,
            norm_thr,
            one_over_thr: 1.0 / norm_thr,
            t_m: 1000.0,
            m_s: 3.93,
            highest_inlier_number: 0,
            lowest_sum_errors: f64::MAX,
            current_epsilon: 0.02,
            current_delta: 0.008,
            current_a: -1.0,
            delta_to_epsilon: -1.0,
            complement_delta_to_complement_epsilon: -1.0,
            time_ver_corr_sprt: 0.0,
            time_ver_corr: 0.0,
            pool,
            do_sprt: false,
            adapt: true,
        }
    }

    fn is_model_good(&mut self, pts: &Pts, e: &M3, quality: &Msac) -> Option<Score> {
        let mut last_model_is_good = true;
        let mut sum_errors = 0.0f64;
        let mut tested_inliers = 0;
        let mut out = Score::worst();
        if !self.do_sprt || self.adapt {
            out = quality.score_model(pts, e);
            tested_inliers = out.inliers;
            sum_errors = out.score as f64;
        } else {
            let m = model_f32(e);
            let mut lambda = 1.0f64;
            let n = self.points_size;
            let mut idx = self.rng.uniform_i32(0, n as i32) as usize;
            let preemptive_thr = n as f64 + self.lowest_sum_errors;
            let mut tested_point = 0;
            while tested_point < n {
                if idx == n {
                    idx = 0;
                }
                let error = sampson(&m, &pts[self.pool[idx]]);
                idx += 1;
                if (error as f64) < self.inlier_threshold {
                    tested_inliers += 1;
                    lambda *= self.delta_to_epsilon;
                } else {
                    lambda *= self.complement_delta_to_complement_epsilon;
                    if lambda > self.current_a {
                        break;
                    }
                }
                if (error as f64) < self.norm_thr {
                    sum_errors -= (-(error as f64)).mul_add(self.one_over_thr, 1.0);
                } else if sum_errors + tested_point as f64 > preemptive_thr {
                    break;
                }
                tested_point += 1;
            }
            last_model_is_good = tested_point == n;
        }
        if last_model_is_good && self.do_sprt {
            out.inliers = tested_inliers;
            out.score = sum_errors as f32;
        }
        last_model_is_good.then_some(out)
    }

    fn update_sprt(&mut self, new_avg_models: f64, new_delta: f64, new_epsilon: f64, best: &Score) {
        if self.adapt {
            self.adapt = false;
            self.m_s = new_avg_models;
            self.t_m = 1000.0 / 1.0;
            self.time_ver_corr = 1.0;
            self.time_ver_corr_sprt = 1.0 * 1.05;
            self.create_test(new_epsilon, new_delta);
            self.highest_inlier_number = best.inliers;
            self.lowest_sum_errors = best.score as f64;
        }
    }

    fn update(&mut self, score: &Score) {
        if self.adapt || self.highest_inlier_number > score.inliers {
            return;
        }
        self.highest_inlier_number = score.inliers;
        self.lowest_sum_errors = score.score as f64;
        let eps = self.highest_inlier_number as f64 / self.points_size as f64;
        self.create_test(eps, self.current_delta);
    }

    fn create_test(&mut self, mut epsilon: f64, mut delta: f64) -> bool {
        let fe = f32::EPSILON as f64;
        if (self.current_epsilon - epsilon).abs() < fe && (self.current_delta - delta).abs() < fe {
            return false;
        }
        if epsilon > 0.999999 {
            epsilon = 0.999;
        }
        if epsilon < delta {
            delta = epsilon - 0.001;
        }
        if delta > 0.3 {
            delta = 0.3;
        }
        // estimateThresholdA
        let c = (1.0 - delta) * ((1.0 - delta) / (1.0 - epsilon)).ln() + delta * (delta / epsilon).ln();
        let k = self.t_m * c / self.m_s + 1.0;
        let mut an = 0.0;
        let mut an_1 = k;
        for _ in 0..10 {
            an = k + an_1.ln();
            if (an - an_1).abs() < fe {
                break;
            }
            an_1 = an;
        }
        self.current_a = an;
        self.current_delta = delta;
        self.current_epsilon = epsilon;
        let one_over_complement_alpha = 1.0 / (1.0 - 1.0 / self.current_a);
        self.delta_to_epsilon = delta / epsilon;
        self.complement_delta_to_complement_epsilon = (1.0 - delta) / (1.0 - epsilon);
        let avg_num_checked_pts =
            ((self.current_a.ln() / c) * one_over_complement_alpha).min(self.points_size as f64);
        self.do_sprt =
            self.time_ver_corr_sprt * avg_num_checked_pts < self.time_ver_corr * self.points_size as f64;
        true
    }
}

// ------------------------------------------------------------------------------------------------ 5-point

/// SolvePoly (utils.cpp): the real roots of a polynomial by a Sturm sequence and regula falsi.
mod poly {
    fn sgn(v: f64) -> i32 {
        (0.0 < v) as i32 - (v < 0.0) as i32
    }

    #[derive(Clone)]
    pub struct Poly {
        pub coef: Vec<f64>,
    }

    impl Poly {
        fn new(coef: Vec<f64>) -> Poly {
            let mut p = Poly { coef };
            p.check_degree();
            p
        }
        fn degree(&self) -> usize {
            self.coef.len() - 1
        }
        fn multiply_scalar(&mut self, s: f64) {
            if s.abs() < f64::EPSILON {
                self.coef = vec![0.0];
                return;
            }
            for c in self.coef.iter_mut() {
                *c *= s;
            }
        }
        fn check_degree(&mut self) {
            let mut deg = self.degree();
            while self.coef[deg].abs() < f64::EPSILON {
                self.coef.pop();
                if deg == 1 {
                    break;
                }
                deg -= 1;
            }
        }
        fn eval(&self, x: f64) -> f64 {
            let d = self.degree();
            let mut y = self.coef[d];
            for i in (1..=d).rev() {
                y = x.mul_add(y, self.coef[i - 1]);
            }
            y
        }
        fn signs_at_inf(&self) -> (i32, i32) {
            let d = self.degree();
            let s = sgn(self.coef[d]);
            (s, if d.is_multiple_of(2) { s } else { -s })
        }
        fn derivative(&self) -> Poly {
            if self.degree() == 0 {
                return Poly { coef: vec![0.0] };
            }
            let mut c = vec![0.0; self.coef.len() - 1];
            for i in (1..=self.degree()).rev() {
                c[i - 1] = i as f64 * self.coef[i];
            }
            Poly { coef: c }
        }
    }

    fn divide(p1: &Poly, p2: &Poly) -> Poly {
        let mut rem = p1.clone();
        let p2_degree = p2.degree();
        let mut rem_degree = rem.degree();
        if p1.degree() < p2_degree {
            return rem;
        }
        if p2_degree == 0 {
            rem.multiply_scalar(1.0 / p2.coef[0]);
            return rem;
        }
        let p2_term = 1.0 / p2.coef[p2_degree];
        while rem_degree >= p2_degree {
            let temp = rem.coef[rem_degree] * p2_term;
            let mut j = rem_degree as isize;
            for i in (0..=p2_degree).rev() {
                rem.coef[j as usize] = (-temp).mul_add(p2.coef[i], rem.coef[j as usize]);
                j -= 1;
            }
            rem.check_degree();
            rem_degree = rem.degree();
            if rem_degree == 0 && p2_degree == 0 {
                break;
            }
        }
        rem
    }

    const REGULA_FALSI_MAX_ITERS: usize = 500;
    const MAX_POWER: usize = 10;
    const MAX_LEVEL: usize = 200;
    const TOLERANCE: f64 = 1e-10;
    const DIFF_TOLERANCE: f64 = 1e-7;

    fn regula_falsi(poly: &Poly, mut min: f64, mut max: f64) -> Option<f64> {
        let mut f_min = poly.eval(min);
        let mut f_max = poly.eval(max);
        if f_min * f_max > 0.0 || min > max {
            return None;
        }
        let mut sign = 0;
        for _ in 0..REGULA_FALSI_MAX_ITERS {
            let root = f_min.mul_add(max, -(f_max * min)) / (f_min - f_max);
            let f_root = poly.eval(root);
            if f_root.abs() < TOLERANCE || (min - max).abs() < DIFF_TOLERANCE {
                return Some(root);
            }
            if f_root * f_max > 0.0 {
                max = root;
                f_max = f_root;
                if sign == -1 {
                    f_min *= 0.5;
                }
                sign = -1;
            } else if f_min * f_root > 0.0 {
                min = root;
                f_min = f_root;
                if sign == 1 {
                    f_max *= 0.5;
                }
                sign = 1;
            }
        }
        None
    }

    fn sign_changes(sturm: &[Poly], x: f64) -> i32 {
        let (mut prev, mut changes) = (0, 0);
        for p in sturm {
            let s = sgn(p.eval(x));
            if s != 0 && prev != 0 && s != prev {
                changes += 1;
            }
            prev = s;
        }
        changes
    }

    #[allow(clippy::too_many_arguments)]
    fn roots_rec(
        poly: &Poly,
        sturm: &[Poly],
        min: f64,
        max: f64,
        at_min: i32,
        at_max: i32,
        roots: &mut Vec<f64>,
        level: usize,
    ) {
        let num_roots = at_min - at_max;
        if level == MAX_LEVEL {
            let mid = (min + max) * 0.5;
            if poly.eval(mid).abs() < f64::EPSILON {
                roots.push(mid);
            }
        } else if num_roots == 1 {
            if let Some(r) = regula_falsi(poly, min, max) {
                roots.push(r);
            }
        } else if num_roots > 1 {
            let mid = (min + max) * 0.5;
            let at_mid = sign_changes(sturm, mid);
            if at_min - at_mid > 0 {
                roots_rec(poly, sturm, min, mid, at_min, at_mid, roots, level + 1);
            }
            if at_mid - at_max > 0 {
                roots_rec(poly, sturm, mid, max, at_mid, at_max, roots, level + 1);
            }
        }
    }

    /// SolvePoly::getRealRoots; coeffs[i]: the coefficient of x^i.
    pub fn real_roots(coeffs: &[f64]) -> Vec<f64> {
        if coeffs.is_empty() || coeffs.iter().any(|c| !c.is_finite()) {
            return vec![];
        }
        let input = Poly::new(coeffs.to_vec());
        if input.degree() < 1 {
            return vec![];
        }
        let input_der = input.derivative();
        let mut p = input.clone();
        let mut q = input_der.clone();
        let mut signs = vec![p.signs_at_inf(), q.signs_at_inf()];
        let mut sturm = vec![input.clone(), input_der];
        while q.degree() > 0 {
            let mut rem = divide(&p, &q);
            rem.multiply_scalar(-1.0);
            p = q;
            q = rem.clone();
            signs.push(rem.signs_at_inf());
            sturm.push(rem);
        }
        let (mut at_pos, mut at_neg) = (0, 0);
        let (mut prev_pos, mut prev_neg) = signs[0];
        for &(sp, sn) in &signs[1..] {
            if sp != 0 {
                if prev_pos != 0 && prev_pos != sp {
                    at_pos += 1;
                }
                prev_pos = sp;
            }
            if sn != 0 {
                if prev_neg != 0 && prev_neg != sn {
                    at_neg += 1;
                }
                prev_neg = sn;
            }
        }
        let (mut neg_bound, mut pos_bound) = (-0.01, 0.01);
        let (mut at_min_x, mut at_pos_x) = (-1, -1);
        for _ in 0..MAX_POWER {
            if at_min_x != at_neg {
                neg_bound *= 10.0;
                at_min_x = sign_changes(&sturm, neg_bound);
            }
            if at_pos_x != at_pos {
                pos_bound *= 10.0;
                at_pos_x = sign_changes(&sturm, pos_bound);
            }
        }
        let mut roots = vec![];
        roots_rec(
            &input, &sturm, neg_bound, pos_bound, at_min_x, at_pos_x, &mut roots, 0,
        );
        roots.truncate(input.degree());
        roots
    }
}

fn mult_deg_one(p: &[f64; 4], q: &[f64; 4]) -> [f64; 10] {
    [
        p[0] * q[0],
        p[0].mul_add(q[1], p[1] * q[0]),
        p[1] * q[1],
        p[0].mul_add(q[2], p[2] * q[0]),
        p[1].mul_add(q[2], p[2] * q[1]),
        p[2] * q[2],
        p[0].mul_add(q[3], p[3] * q[0]),
        p[1].mul_add(q[3], p[3] * q[1]),
        p[2].mul_add(q[3], p[3] * q[2]),
        p[3] * q[3],
    ]
}

fn mult_deg_one_two_nister(p: &[f64; 10], q: &[f64; 4]) -> [f64; 20] {
    [
        p[0] * q[0],
        p[2] * q[1],
        p[0].mul_add(q[1], p[1] * q[0]),
        p[1].mul_add(q[1], p[2] * q[0]),
        p[0].mul_add(q[2], p[3] * q[0]),
        p[0].mul_add(q[3], p[6] * q[0]),
        p[2].mul_add(q[2], p[4] * q[1]),
        p[2].mul_add(q[3], p[7] * q[1]),
        p[4].mul_add(q[0], p[1].mul_add(q[2], p[3] * q[1])),
        p[7].mul_add(q[0], p[1].mul_add(q[3], p[6] * q[1])),
        p[3].mul_add(q[2], p[5] * q[0]),
        p[8].mul_add(q[0], p[3].mul_add(q[3], p[6] * q[2])),
        p[6].mul_add(q[3], p[9] * q[0]),
        p[4].mul_add(q[2], p[5] * q[1]),
        p[8].mul_add(q[1], p[4].mul_add(q[3], p[7] * q[2])),
        p[7].mul_add(q[3], p[9] * q[1]),
        p[5] * q[2],
        p[5].mul_add(q[3], p[8] * q[2]),
        p[8].mul_add(q[3], p[9] * q[2]),
        p[9] * q[3],
    ]
}

fn add<const N: usize>(a: &[f64; N], b: &[f64; N]) -> [f64; N] {
    std::array::from_fn(|i| a[i] + b[i])
}

fn sub<const N: usize>(a: &[f64; N], b: &[f64; N]) -> [f64; N] {
    std::array::from_fn(|i| a[i] - b[i])
}

/// Utils::getRightEpipole: row 0 x row 2, or row 1 x row 2 when that is ~0.
fn right_epipole(f: &M3) -> [f64; 3] {
    let e = cross(&f[0], &f[2]);
    let small = |x: f64| x <= f64::EPSILON && x > -f64::EPSILON;
    if small(e[0]) && small(e[1]) && small(e[2]) {
        cross(&f[1], &f[2])
    } else {
        e
    }
}

/// Math::eliminateUpperTriangular
fn eliminate_upper_triangular(a: &mut [f64], m: usize, n: usize) {
    for r in 0..m {
        let mut pivot = a[r * n + r];
        let mut row_with_pivot = r;
        for k in r + 1..m {
            if pivot.abs() < a[k * n + r].abs() {
                pivot = a[k * n + r];
                row_with_pivot = k;
            }
        }
        if pivot.abs() < f64::EPSILON {
            continue;
        }
        for c in r..n {
            a.swap(row_with_pivot * n + c, r * n + c);
        }
        for j in r + 1..m {
            let (r1, r2) = (j * n, r * n);
            let fac = a[r1 + r] / pivot;
            a[r1 + r] = 0.0;
            for c in r + 1..n {
                a[r1 + c] = (-fac).mul_add(a[r2 + c], a[r1 + c]);
            }
        }
    }
}

/// The coefficients of the degree-10 polynomial det(E) = 0 (Nister) as OpenCV writes them, each sum contracted
/// into fused multiply-adds as clang does (-ffp-contract=on): one product chain fused per `+` / `-`, left to right.
#[rustfmt::skip]
fn nister_coeffs(b: &[f64; 39]) -> [f64; 11] {
    let mut c = [0.0f64; 11];
    // the coefficients of the degree-10 polynomial det(E) = 0 (Nister), as OpenCV writes them
    c[10] = (b[13] * b[30]).mul_add(b[8], (-(b[0] * b[21])).mul_add(b[30], (-(b[13] * b[4])).mul_add(b[34], (-(b[26] * b[17])).mul_add(b[8], (b[0] * b[17]).mul_add(b[34], (b[26] * b[4]) * b[21])))));
    c[9] = (-(b[26] * b[18])).mul_add(b[8], (-(b[13] * b[4])).mul_add(b[35], (-(b[14] * b[4])).mul_add(b[34], (-(b[27] * b[17])).mul_add(b[8], (b[0] * b[18]).mul_add(b[34], (b[13] * b[30]).mul_add(b[9], (-(b[0] * b[22])).mul_add(b[30], (b[0] * b[17]).mul_add(b[35], (b[27] * b[4]).mul_add(b[21], (-(b[1] * b[21])).mul_add(b[30], (-(b[26] * b[17])).mul_add(b[9], (-(b[0] * b[21])).mul_add(b[31], (b[26] * b[5]).mul_add(b[21], (-(b[13] * b[5])).mul_add(b[34], (b[1] * b[17]).mul_add(b[34], (b[13] * b[31]).mul_add(b[8], (b[26] * b[4]).mul_add(b[22], (b[14] * b[30]) * b[8])))))))))))))))));
    c[8] = (-(b[2] * b[21])).mul_add(b[30], (b[1] * b[17]).mul_add(b[35], (b[1] * b[18]).mul_add(b[34], (-(b[1] * b[22])).mul_add(b[30], (b[0] * b[19]).mul_add(b[34], (b[0] * b[17]).mul_add(b[36], (-(b[0] * b[22])).mul_add(b[31], (b[0] * b[18]).mul_add(b[35], (b[2] * b[17]).mul_add(b[34], (-(b[28] * b[17])).mul_add(b[8], (b[28] * b[4]).mul_add(b[21], (-(b[0] * b[21])).mul_add(b[32], (-(b[0] * b[23])).mul_add(b[30], (-(b[1] * b[21])).mul_add(b[31], (-(b[27] * b[18])).mul_add(b[8], (-(b[27] * b[17])).mul_add(b[9], (b[27] * b[5]).mul_add(b[21], (b[27] * b[4]).mul_add(b[22], (-(b[26] * b[19])).mul_add(b[8], (-(b[26] * b[18])).mul_add(b[9], (-(b[15] * b[4])).mul_add(b[34], (-(b[26] * b[17])).mul_add(b[10], (b[26] * b[6]).mul_add(b[21], (b[26] * b[5]).mul_add(b[22], (b[26] * b[4]).mul_add(b[23], (-(b[14] * b[5])).mul_add(b[34], (-(b[14] * b[4])).mul_add(b[35], (b[13] * b[32]).mul_add(b[8], (b[13] * b[30]).mul_add(b[10], (-(b[13] * b[6])).mul_add(b[34], (b[15] * b[30]).mul_add(b[8], (-(b[13] * b[5])).mul_add(b[35], (-(b[13] * b[4])).mul_add(b[36], (b[13] * b[31]).mul_add(b[9], (b[14] * b[30]).mul_add(b[9], (b[14] * b[31]) * b[8])))))))))))))))))))))))))))))))))));
    c[7] = (b[2] * b[18]).mul_add(b[34], (b[1] * b[17]).mul_add(b[36], (b[2] * b[17]).mul_add(b[35], (-(b[2] * b[22])).mul_add(b[30], (-(b[1] * b[22])).mul_add(b[31], (b[1] * b[18]).mul_add(b[35], (-(b[1] * b[21])).mul_add(b[32], (-(b[1] * b[23])).mul_add(b[30], (-(b[0] * b[22])).mul_add(b[32], (b[0] * b[18]).mul_add(b[36], (b[0] * b[19]).mul_add(b[35], (b[0] * b[20]).mul_add(b[34], (-(b[2] * b[21])).mul_add(b[31], (b[1] * b[19]).mul_add(b[34], (b[29] * b[4]).mul_add(b[21], (-(b[28] * b[18])).mul_add(b[8], (-(b[28] * b[17])).mul_add(b[9], (b[28] * b[5]).mul_add(b[21], (b[28] * b[4]).mul_add(b[22], (-(b[29] * b[17])).mul_add(b[8], (-(b[0] * b[21])).mul_add(b[33], (-(b[0] * b[24])).mul_add(b[30], (-(b[0] * b[23])).mul_add(b[31], (b[0] * b[17]).mul_add(b[37], (-(b[27] * b[19])).mul_add(b[8], (-(b[27] * b[18])).mul_add(b[9], (-(b[27] * b[17])).mul_add(b[10], (b[27] * b[6]).mul_add(b[21], (b[27] * b[5]).mul_add(b[22], (b[27] * b[4]).mul_add(b[23], (-(b[26] * b[19])).mul_add(b[9], (-(b[26] * b[18])).mul_add(b[10], (-(b[15] * b[5])).mul_add(b[34], (-(b[15] * b[4])).mul_add(b[35], (-(b[26] * b[17])).mul_add(b[11], (b[26] * b[7]).mul_add(b[21], (b[26] * b[6]).mul_add(b[22], (b[26] * b[5]).mul_add(b[23], (b[26] * b[4]).mul_add(b[24], (-(b[26] * b[20])).mul_add(b[8], (b[16] * b[30]).mul_add(b[8], (-(b[14] * b[6])).mul_add(b[34], (-(b[14] * b[5])).mul_add(b[35], (-(b[14] * b[4])).mul_add(b[36], (b[14] * b[31]).mul_add(b[9], (b[13] * b[31]).mul_add(b[10], (b[13] * b[30]).mul_add(b[11], (-(b[13] * b[7])).mul_add(b[34], (-(b[13] * b[6])).mul_add(b[35], (-(b[16] * b[4])).mul_add(b[34], (b[15] * b[31]).mul_add(b[8], (b[15] * b[30]).mul_add(b[9], (-(b[13] * b[5])).mul_add(b[36], (-(b[13] * b[4])).mul_add(b[37], (b[13] * b[33]).mul_add(b[8], (b[13] * b[32]).mul_add(b[9], (b[3] * b[17]).mul_add(b[34], (-(b[3] * b[21])).mul_add(b[30], (b[14] * b[30]).mul_add(b[10], (b[14] * b[32]) * b[8])))))))))))))))))))))))))))))))))))))))))))))))))))))))))));
    c[6] = (-(b[2] * b[22])).mul_add(b[31], (b[2] * b[17]).mul_add(b[36], (b[1] * b[18]).mul_add(b[36], (b[1] * b[19]).mul_add(b[35], (b[1] * b[20]).mul_add(b[34], (-(b[1] * b[21])).mul_add(b[33], (-(b[1] * b[24])).mul_add(b[30], (-(b[1] * b[23])).mul_add(b[31], (b[1] * b[17]).mul_add(b[37], (-(b[0] * b[24])).mul_add(b[31], (b[0] * b[18]).mul_add(b[37], (b[0] * b[17]).mul_add(b[38], (-(b[0] * b[25])).mul_add(b[30], (-(b[0] * b[23])).mul_add(b[32], (b[0] * b[20]).mul_add(b[35], (-(b[0] * b[22])).mul_add(b[33], (b[0] * b[19]).mul_add(b[36], (b[2] * b[19]).mul_add(b[34], (-(b[2] * b[21])).mul_add(b[32], (-(b[1] * b[22])).mul_add(b[32], (b[2] * b[18]).mul_add(b[35], (-(b[2] * b[23])).mul_add(b[30], (b[29] * b[5]).mul_add(b[21], (b[29] * b[4]).mul_add(b[22], (-(b[28] * b[19])).mul_add(b[8], (-(b[28] * b[18])).mul_add(b[9], (-(b[28] * b[17])).mul_add(b[10], (b[28] * b[6]).mul_add(b[21], (b[28] * b[5]).mul_add(b[22], (b[28] * b[4]).mul_add(b[23], (-(b[29] * b[18])).mul_add(b[8], (-(b[29] * b[17])).mul_add(b[9], (-(b[16] * b[5])).mul_add(b[34], (-(b[27] * b[19])).mul_add(b[9], (-(b[27] * b[18])).mul_add(b[10], (-(b[27] * b[17])).mul_add(b[11], (b[27] * b[7]).mul_add(b[21], (b[27] * b[6]).mul_add(b[22], (b[27] * b[5]).mul_add(b[23], (b[27] * b[4]).mul_add(b[24], (-(b[27] * b[20])).mul_add(b[8], (-(b[26] * b[19])).mul_add(b[10], (-(b[26] * b[18])).mul_add(b[11], (-(b[15] * b[5])).mul_add(b[35], (-(b[15] * b[4])).mul_add(b[36], (b[15] * b[31]).mul_add(b[9], (b[14] * b[31]).mul_add(b[10], (b[14] * b[30]).mul_add(b[11], (-(b[26] * b[17])).mul_add(b[12], (b[26] * b[7]).mul_add(b[22], (b[26] * b[6]).mul_add(b[23], (b[26] * b[5]).mul_add(b[24], (b[26] * b[4]).mul_add(b[25], (-(b[26] * b[20])).mul_add(b[9], (b[16] * b[31]).mul_add(b[8], (b[16] * b[30]).mul_add(b[9], (-(b[14] * b[5])).mul_add(b[36], (-(b[14] * b[4])).mul_add(b[37], (b[14] * b[33]).mul_add(b[8], (b[14] * b[32]).mul_add(b[9], (b[13] * b[30]).mul_add(b[12], (b[13] * b[31]).mul_add(b[11], (-(b[13] * b[7])).mul_add(b[35], (-(b[13] * b[6])).mul_add(b[36], (-(b[16] * b[4])).mul_add(b[35], (b[15] * b[32]).mul_add(b[8], (b[15] * b[30]).mul_add(b[10], (-(b[15] * b[6])).mul_add(b[34], (-(b[13] * b[5])).mul_add(b[37], (-(b[13] * b[4])).mul_add(b[38], (b[13] * b[33]).mul_add(b[9], (b[13] * b[32]).mul_add(b[10], (b[3] * b[18]).mul_add(b[34], (b[3] * b[17]).mul_add(b[35], (-(b[3] * b[21])).mul_add(b[31], (-(b[3] * b[22])).mul_add(b[30], (-b[14] * b[6]).mul_add(b[35], -((b[14] * b[7]) * b[34]))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))));
    c[5] = (b[2] * b[18]).mul_add(b[36], (-(b[1] * b[23])).mul_add(b[32], (b[1] * b[17]).mul_add(b[38], (b[1] * b[18]).mul_add(b[37], (-(b[1] * b[25])).mul_add(b[30], (b[2] * b[17]).mul_add(b[37], (b[2] * b[20]).mul_add(b[34], (-(b[2] * b[23])).mul_add(b[31], (-(b[2] * b[24])).mul_add(b[30], (b[2] * b[19]).mul_add(b[35], (b[1] * b[20]).mul_add(b[35], (-(b[1] * b[22])).mul_add(b[33], (b[1] * b[19]).mul_add(b[36], (-(b[0] * b[23])).mul_add(b[33], (-(b[0] * b[25])).mul_add(b[31], (b[0] * b[20]).mul_add(b[36], (b[0] * b[19]).mul_add(b[37], (-(b[0] * b[24])).mul_add(b[32], (b[0] * b[18]).mul_add(b[38], (-(b[1] * b[24])).mul_add(b[31], (-(b[2] * b[21])).mul_add(b[33], (-(b[2] * b[22])).mul_add(b[32], (b[29] * b[4]).mul_add(b[23], (-(b[28] * b[19])).mul_add(b[9], (-(b[28] * b[18])).mul_add(b[10], (-(b[28] * b[17])).mul_add(b[11], (b[28] * b[7]).mul_add(b[21], (b[28] * b[6]).mul_add(b[22], (b[28] * b[5]).mul_add(b[23], (b[28] * b[4]).mul_add(b[24], (-(b[29] * b[19])).mul_add(b[8], (-(b[29] * b[18])).mul_add(b[9], (-(b[29] * b[17])).mul_add(b[10], (-(b[16] * b[5])).mul_add(b[35], (-(b[16] * b[4])).mul_add(b[36], (-(b[28] * b[20])).mul_add(b[8], (-(b[27] * b[19])).mul_add(b[10], (-(b[27] * b[18])).mul_add(b[11], (-(b[27] * b[17])).mul_add(b[12], (b[27] * b[7]).mul_add(b[22], (b[27] * b[6]).mul_add(b[23], (b[27] * b[5]).mul_add(b[24], (b[27] * b[4]).mul_add(b[25], (-(b[27] * b[20])).mul_add(b[9], (-(b[26] * b[19])).mul_add(b[11], (-(b[26] * b[18])).mul_add(b[12], (b[29] * b[6]).mul_add(b[21], (b[29] * b[5]).mul_add(b[22], (-(b[15] * b[5])).mul_add(b[36], (-(b[15] * b[4])).mul_add(b[37], (b[15] * b[33]).mul_add(b[8], (b[15] * b[32]).mul_add(b[9], (b[14] * b[30]).mul_add(b[12], (b[26] * b[7]).mul_add(b[23], (b[26] * b[6]).mul_add(b[24], (b[26] * b[5]).mul_add(b[25], (-(b[26] * b[20])).mul_add(b[10], (b[16] * b[32]).mul_add(b[8], (b[16] * b[30]).mul_add(b[10], (-(b[16] * b[6])).mul_add(b[34], (-(b[14] * b[5])).mul_add(b[37], (-(b[14] * b[4])).mul_add(b[38], (b[14] * b[33]).mul_add(b[9], (b[14] * b[32]).mul_add(b[10], (b[13] * b[31]).mul_add(b[12], (-(b[13] * b[7])).mul_add(b[36], (-(b[13] * b[6])).mul_add(b[37], (b[16] * b[31]).mul_add(b[9], (b[15] * b[31]).mul_add(b[10], (b[15] * b[30]).mul_add(b[11], (-(b[15] * b[7])).mul_add(b[34], (-(b[15] * b[6])).mul_add(b[35], (-(b[13] * b[5])).mul_add(b[38], (b[13] * b[33]).mul_add(b[10], (b[13] * b[32]).mul_add(b[11], (b[3] * b[19]).mul_add(b[34], (b[3] * b[17]).mul_add(b[36], (-(b[3] * b[22])).mul_add(b[31], (b[3] * b[18]).mul_add(b[35], (-(b[3] * b[21])).mul_add(b[32], (-(b[3] * b[23])).mul_add(b[30], (b[14] * b[31]).mul_add(b[11], (-b[14] * b[6]).mul_add(b[36], -((b[14] * b[7]) * b[35]))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))));
    c[4] = (-(b[2] * b[25])).mul_add(b[30], (-(b[1] * b[23])).mul_add(b[33], (b[2] * b[20]).mul_add(b[35], (-(b[2] * b[23])).mul_add(b[32], (-(b[2] * b[22])).mul_add(b[33], (-(b[2] * b[24])).mul_add(b[31], (b[2] * b[19]).mul_add(b[36], (b[2] * b[17]).mul_add(b[38], (-(b[1] * b[25])).mul_add(b[31], (b[1] * b[20]).mul_add(b[36], (b[1] * b[19]).mul_add(b[37], (-(b[1] * b[24])).mul_add(b[32], (b[1] * b[18]).mul_add(b[38], (-(b[0] * b[25])).mul_add(b[32], (b[2] * b[18]).mul_add(b[37], (b[29] * b[4]).mul_add(b[24], (-(b[29] * b[20])).mul_add(b[8], (-(b[28] * b[19])).mul_add(b[10], (-(b[28] * b[18])).mul_add(b[11], (-(b[28] * b[17])).mul_add(b[12], (b[28] * b[7]).mul_add(b[22], (b[28] * b[6]).mul_add(b[23], (b[28] * b[5]).mul_add(b[24], (b[28] * b[4]).mul_add(b[25], (-(b[29] * b[19])).mul_add(b[9], (-(b[29] * b[18])).mul_add(b[10], (-(b[29] * b[17])).mul_add(b[11], (b[0] * b[20]).mul_add(b[37], (-(b[0] * b[24])).mul_add(b[33], (b[0] * b[19]).mul_add(b[38], (-(b[16] * b[5])).mul_add(b[36], (-(b[16] * b[4])).mul_add(b[37], (-(b[28] * b[20])).mul_add(b[9], (-(b[27] * b[19])).mul_add(b[11], (-(b[27] * b[18])).mul_add(b[12], (b[27] * b[7]).mul_add(b[23], (b[27] * b[6]).mul_add(b[24], (b[27] * b[5]).mul_add(b[25], (-(b[27] * b[20])).mul_add(b[10], (b[29] * b[7]).mul_add(b[21], (b[29] * b[6]).mul_add(b[22], (b[29] * b[5]).mul_add(b[23], (-(b[15] * b[5])).mul_add(b[37], (-(b[15] * b[4])).mul_add(b[38], (b[15] * b[33]).mul_add(b[9], (b[15] * b[32]).mul_add(b[10], (b[26] * b[7]).mul_add(b[24], (b[26] * b[6]).mul_add(b[25], (-(b[26] * b[20])).mul_add(b[11], (-(b[26] * b[19])).mul_add(b[12], (b[16] * b[31]).mul_add(b[10], (b[16] * b[30]).mul_add(b[11], (-(b[16] * b[7])).mul_add(b[34], (-(b[16] * b[6])).mul_add(b[35], (-(b[14] * b[5])).mul_add(b[38], (b[14] * b[33]).mul_add(b[10], (b[14] * b[32]).mul_add(b[11], (-(b[13] * b[7])).mul_add(b[37], (-(b[13] * b[6])).mul_add(b[38], (b[16] * b[33]).mul_add(b[8], (b[16] * b[32]).mul_add(b[9], (b[15] * b[30]).mul_add(b[12], (b[15] * b[31]).mul_add(b[11], (-(b[15] * b[7])).mul_add(b[35], (-(b[15] * b[6])).mul_add(b[36], (b[13] * b[33]).mul_add(b[11], (b[13] * b[32]).mul_add(b[12], (-(b[3] * b[22])).mul_add(b[32], (b[3] * b[18]).mul_add(b[36], (b[3] * b[19]).mul_add(b[35], (b[3] * b[20]).mul_add(b[34], (-(b[3] * b[21])).mul_add(b[33], (-(b[3] * b[24])).mul_add(b[30], (-(b[3] * b[23])).mul_add(b[31], (b[3] * b[17]).mul_add(b[37], (b[14] * b[31]).mul_add(b[12], (-b[14] * b[6]).mul_add(b[37], -((b[14] * b[7]) * b[36]))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))));
    c[3] = (-(b[2] * b[23])).mul_add(b[33], (b[2] * b[18]).mul_add(b[38], (b[2] * b[19]).mul_add(b[37], (-(b[1] * b[25])).mul_add(b[32], (b[2] * b[20]).mul_add(b[36], (-(b[2] * b[25])).mul_add(b[31], (b[1] * b[20]).mul_add(b[37], (-(b[1] * b[24])).mul_add(b[33], (b[1] * b[19]).mul_add(b[38], (-(b[0] * b[25])).mul_add(b[33], (b[0] * b[20]).mul_add(b[38], (-(b[2] * b[24])).mul_add(b[32], (b[29] * b[4]).mul_add(b[25], (-(b[29] * b[20])).mul_add(b[9], (-(b[28] * b[19])).mul_add(b[11], (-(b[28] * b[18])).mul_add(b[12], (b[28] * b[7]).mul_add(b[23], (b[28] * b[6]).mul_add(b[24], (b[28] * b[5]).mul_add(b[25], (-(b[29] * b[19])).mul_add(b[10], (-(b[29] * b[18])).mul_add(b[11], (-(b[29] * b[17])).mul_add(b[12], (b[29] * b[7]).mul_add(b[22], (-(b[16] * b[5])).mul_add(b[37], (-(b[16] * b[4])).mul_add(b[38], (-(b[28] * b[20])).mul_add(b[10], (b[27] * b[7]).mul_add(b[24], (b[27] * b[6]).mul_add(b[25], (-(b[27] * b[20])).mul_add(b[11], (-(b[27] * b[19])).mul_add(b[12], (b[26] * b[7]).mul_add(b[25], (-(b[26] * b[20])).mul_add(b[12], (b[29] * b[6]).mul_add(b[23], (b[29] * b[5]).mul_add(b[24], (-(b[15] * b[5])).mul_add(b[38], (b[15] * b[33]).mul_add(b[10], (b[15] * b[32]).mul_add(b[11], (b[16] * b[30]).mul_add(b[12], (b[16] * b[31]).mul_add(b[11], (-(b[16] * b[7])).mul_add(b[35], (-(b[16] * b[6])).mul_add(b[36], (b[14] * b[33]).mul_add(b[11], (b[14] * b[32]).mul_add(b[12], (-(b[13] * b[7])).mul_add(b[38], (b[13] * b[33]).mul_add(b[12], (b[16] * b[33]).mul_add(b[9], (b[16] * b[32]).mul_add(b[10], (b[15] * b[31]).mul_add(b[12], (-(b[15] * b[7])).mul_add(b[36], (-(b[15] * b[6])).mul_add(b[37], (-(b[3] * b[24])).mul_add(b[31], (b[3] * b[18]).mul_add(b[37], (b[3] * b[17]).mul_add(b[38], (-(b[3] * b[25])).mul_add(b[30], (-(b[3] * b[23])).mul_add(b[32], (b[3] * b[20]).mul_add(b[35], (-(b[3] * b[22])).mul_add(b[33], (b[3] * b[19]).mul_add(b[36], (-b[14] * b[6]).mul_add(b[38], -((b[14] * b[7]) * b[37]))))))))))))))))))))))))))))))))))))))))))))))))))))))))))));
    c[2] = (b[1] * b[20]).mul_add(b[38], (-(b[2] * b[25])).mul_add(b[32], (-(b[2] * b[24])).mul_add(b[33], (b[2] * b[20]).mul_add(b[37], (-(b[1] * b[25])).mul_add(b[33], (b[2] * b[19]).mul_add(b[38], (-(b[29] * b[20])).mul_add(b[10], (b[28] * b[7]).mul_add(b[24], (b[28] * b[6]).mul_add(b[25], (-(b[29] * b[19])).mul_add(b[11], (-(b[29] * b[18])).mul_add(b[12], (b[29] * b[7]).mul_add(b[23], (-(b[28] * b[20])).mul_add(b[11], (-(b[28] * b[19])).mul_add(b[12], (b[27] * b[7]).mul_add(b[25], (-(b[27] * b[20])).mul_add(b[12], (b[29] * b[6]).mul_add(b[24], (b[29] * b[5]).mul_add(b[25], (b[15] * b[33]).mul_add(b[11], (b[15] * b[32]).mul_add(b[12], (-(b[14] * b[7])).mul_add(b[38], (b[14] * b[33]).mul_add(b[12], (b[16] * b[31]).mul_add(b[12], (-(b[16] * b[7])).mul_add(b[36], (-(b[16] * b[6])).mul_add(b[37], (-(b[16] * b[5])).mul_add(b[38], (b[16] * b[33]).mul_add(b[10], (b[16] * b[32]).mul_add(b[11], (-(b[15] * b[7])).mul_add(b[37], (-(b[15] * b[6])).mul_add(b[38], (-(b[3] * b[23])).mul_add(b[33], (-(b[3] * b[25])).mul_add(b[31], (b[3] * b[20]).mul_add(b[36], (b[3] * b[19]).mul_add(b[37], (b[3] * b[18]).mul_add(b[38], -((b[3] * b[24]) * b[32]))))))))))))))))))))))))))))))))))));
    c[1] = (b[16] * b[33]).mul_add(b[11], (-(b[15] * b[7])).mul_add(b[38], (-(b[3] * b[25])).mul_add(b[32], (-(b[16] * b[7])).mul_add(b[37], (b[29] * b[6]).mul_add(b[25], (b[16] * b[32]).mul_add(b[12], (b[3] * b[20]).mul_add(b[37], (-(b[16] * b[6])).mul_add(b[38], (b[3] * b[19]).mul_add(b[38], (b[15] * b[33]).mul_add(b[12], (-(b[3] * b[24])).mul_add(b[33], (-(b[29] * b[19])).mul_add(b[12], (b[28] * b[7]).mul_add(b[25], (-(b[28] * b[20])).mul_add(b[12], (-(b[2] * b[25])).mul_add(b[33], (b[2] * b[20]).mul_add(b[38], (b[29] * b[7]).mul_add(b[24], -((b[29] * b[20]) * b[11]))))))))))))))))));
    c[0] = (-(b[3] * b[25])).mul_add(b[33], (b[3] * b[20]).mul_add(b[38], (-(b[16] * b[7])).mul_add(b[38], (b[16] * b[33]).mul_add(b[12], (-b[29] * b[20]).mul_add(b[12], (b[29] * b[7]) * b[25])))));
    c
}

/// EssentialMinimalSolver5pts::estimate (Nister, Gaussian elimination).
fn five_point(pts: &Pts, sample: &[usize]) -> Vec<M3> {
    let mut coefficients = vec![0.0f64; 45];
    for i in 0..5 {
        let p = &pts[sample[i]];
        let (x1, y1, x2, y2) = (p[0], p[1], p[2], p[3]);
        let row = [x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1.0f32];
        for j in 0..9 {
            coefficients[i * 9 + j] = row[j] as f64;
        }
    }
    let num_cols = 9;
    let mut ee = [0.0f64; 36];
    eliminate_upper_triangular(&mut coefficients, 5, num_cols);
    for i in 0..4 {
        for j in 5..num_cols {
            ee[num_cols * i + j] = if i + 5 == j { 1.0 } else { 0.0 };
        }
    }
    for e in 0..4 {
        let curr_e = num_cols * e;
        for i in (0..5).rev() {
            let row_i = i * num_cols;
            let mut acc = 0.0;
            for j in i + 1..num_cols {
                acc = (-coefficients[row_i + j]).mul_add(ee[curr_e + j], acc);
            }
            ee[curr_e + i] = acc / coefficients[row_i + i];
            if ee[curr_e + i].is_nan() {
                return vec![];
            }
        }
    }
    // null_space_mat[i][j]: column i + 3 j of the 4 x 9 null space (one value per null vector)
    let nsm: [[[f64; 4]; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| std::array::from_fn(|e| ee[e * 9 + i + 3 * j])));
    let mut eet = [[[0.0f64; 10]; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            eet[i][j] = add(
                &add(
                    &mult_deg_one(&nsm[i][0], &nsm[j][0]),
                    &mult_deg_one(&nsm[i][1], &nsm[j][1]),
                ),
                &mult_deg_one(&nsm[i][2], &nsm[j][2]),
            );
        }
    }
    let tr = add(&add(&eet[0][0], &eet[1][1]), &eet[2][2]);
    let trace: [f64; 10] = std::array::from_fn(|k| 0.5 * tr[k]);
    let mut constraint = [[0.0f64; 20]; 10];
    for i in 0..3 {
        for j in 0..3 {
            let t0 = if i == 0 {
                sub(&eet[i][0], &trace)
            } else {
                eet[i][0]
            };
            let t1 = if i == 1 {
                sub(&eet[i][1], &trace)
            } else {
                eet[i][1]
            };
            let t2 = if i == 2 {
                sub(&eet[i][2], &trace)
            } else {
                eet[i][2]
            };
            constraint[1 + 3 * j + i] = add(
                &add(
                    &mult_deg_one_two_nister(&t0, &nsm[0][j]),
                    &mult_deg_one_two_nister(&t1, &nsm[1][j]),
                ),
                &mult_deg_one_two_nister(&t2, &nsm[2][j]),
            );
        }
    }
    let d0 = sub(
        &mult_deg_one(&nsm[0][1], &nsm[1][2]),
        &mult_deg_one(&nsm[0][2], &nsm[1][1]),
    );
    let d1 = sub(
        &mult_deg_one(&nsm[0][2], &nsm[1][0]),
        &mult_deg_one(&nsm[0][0], &nsm[1][2]),
    );
    let d2 = sub(
        &mult_deg_one(&nsm[0][0], &nsm[1][1]),
        &mult_deg_one(&nsm[0][1], &nsm[1][0]),
    );
    constraint[0] = add(
        &add(
            &mult_deg_one_two_nister(&d0, &nsm[2][0]),
            &mult_deg_one_two_nister(&d1, &nsm[2][1]),
        ),
        &mult_deg_one_two_nister(&d2, &nsm[2][2]),
    );
    let mut acoef = [0.0f64; 100];
    let mut bcoef = [0.0f64; 100];
    for r in 0..10 {
        for c in 0..10 {
            acoef[r * 10 + c] = constraint[r][c];
            bcoef[r * 10 + c] = constraint[r][10 + c];
        }
    }
    let Some(a) = cvcore::solve_lu(&acoef, 10, &bcoef, 10) else {
        return vec![];
    };
    let mut b = [0.0f64; 39];
    for i in 0..3 {
        let (r1_idx, r2_idx) = (i * 2 + 4, i * 2 + 5);
        let (mut r1_j, mut r2_j) = (0, 0);
        for j in 0..13 {
            let first = if j == 0 || j == 4 || j == 8 {
                0.0
            } else {
                r1_j += 1;
                a[r1_idx * 10 + r1_j - 1]
            };
            let second = if j == 3 || j == 7 || j == 12 {
                0.0
            } else {
                r2_j += 1;
                a[r2_idx * 10 + r2_j - 1]
            };
            b[i * 13 + j] = first - second;
        }
    }
    let c = nister_coeffs(&b);
    let roots = poly::real_roots(&c);
    let mut models = Vec::with_capacity(roots.len());
    for &z1 in &roots {
        let z2 = z1 * z1;
        let z3 = z2 * z1;
        let z4 = z3 * z1;
        let mut bz = [0.0f64; 9];
        let mut norm_bz = 0.0;
        for j in 0..3 {
            let br = &b[j * 13..j * 13 + 13];
            bz[3 * j] = br[2].mul_add(z1, br[0].mul_add(z3, br[1] * z2)) + br[3];
            bz[3 * j + 1] = br[6].mul_add(z1, br[4].mul_add(z3, br[5] * z2)) + br[7];
            bz[3 * j + 2] = br[11].mul_add(z1, br[10].mul_add(z2, br[8].mul_add(z4, br[9] * z3))) + br[12];
            let (b0, b1, b2) = (bz[3 * j], bz[3 * j + 1], bz[3 * j + 2]);
            norm_bz += b2.mul_add(b2, b0.mul_add(b0, b1 * b1));
        }
        let s = 1.0 / norm_bz.sqrt();
        let bzm: M3 = std::array::from_fn(|r| std::array::from_fn(|k| bz[3 * r + k] * s));
        let mut xy1 = right_epipole(&bzm);
        let inv = 1.0
            / xy1[2]
                .mul_add(xy1[2], xy1[0].mul_add(xy1[0], xy1[1] * xy1[1]))
                .sqrt();
        for v in xy1.iter_mut() {
            *v *= inv;
        }
        if xy1[2].abs() < 1e-10 {
            continue;
        }
        let (x, y) = (xy1[0] / xy1[2], xy1[1] / xy1[2]);
        let e: [f64; 9] =
            std::array::from_fn(|k| ee[18 + k].mul_add(z1, ee[k].mul_add(x, ee[9 + k] * y)) + ee[27 + k]);
        models.push([[e[0], e[1], e[2]], [e[3], e[4], e[5]], [e[6], e[7], e[8]]]);
    }
    models
}

/// The oriented epipolar constraint on the sample (EpipolarGeometryDegeneracy::isModelValid).
fn is_model_valid(pts: &Pts, f: &M3, sample: &[usize]) -> bool {
    let e = right_epipole(f);
    let fl = [
        f[0][0], f[0][1], f[0][2], f[1][0], f[1][1], f[1][2], f[2][0], f[2][1], f[2][2],
    ];
    let side = |p: &[f32; 4]| {
        (
            fl[0].mul_add(p[2] as f64, fl[3] * p[3] as f64) + fl[6],
            (-e[2]).mul_add(p[1] as f64, e[1]),
        )
    };
    let (a, b) = side(&pts[sample[0]]);
    let sign1 = a * b;
    for &s in &sample[1..5] {
        let (a, b) = side(&pts[s]);
        if sign1 * a * b < 0.0 {
            return false;
        }
    }
    true
}

// ------------------------------------------------------------------------------------------------ Larsson

fn skew(t: &[f64; 3]) -> M3 {
    [[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]]
}

/// Vec3d::cross / Mat::cross
fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1].mul_add(b[2], -(a[2] * b[1])),
        a[2].mul_add(b[0], -(a[0] * b[2])),
        a[0].mul_add(b[1], -(a[1] * b[0])),
    ]
}

/// Matx::dot and the Matx product's inner loop: `s += a[k] * b[k]` from 0, contracted.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b) {
        s = x.mul_add(*y, s);
    }
    s
}

fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    dot(a, b)
}

/// cv::norm of a small vector: normL2Sqr unrolled by 4, then sqrt.
fn norm_l2(v: &[f64]) -> f64 {
    let mut s = 0.0;
    let mut i = 0;
    while i + 4 <= v.len() {
        let (v0, v1, v2, v3) = (v[i], v[i + 1], v[i + 2], v[i + 3]);
        s += v3.mul_add(v3, v2.mul_add(v2, v0.mul_add(v0, v1 * v1)));
        i += 4;
    }
    while i < v.len() {
        s = v[i].mul_add(v[i], s);
        i += 1;
    }
    s.sqrt()
}

fn mulv(m: &M3, v: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| dot(&m[i], v))
}

/// cv::decomposeEssentialMat: (R1, R2, t).
fn decompose_essential(e: &M3) -> (M3, M3, [f64; 3]) {
    let flat: Vec<f64> = e.iter().flatten().copied().collect();
    let s = cvcore::svd(&flat, 3, 3, false);
    let mut u: M3 = std::array::from_fn(|i| std::array::from_fn(|j| s.u[i * s.ucols + j]));
    let mut vt: M3 = std::array::from_fn(|i| std::array::from_fn(|j| s.vt[i * 3 + j]));
    if det3(&u) < 0.0 {
        u = u.map(|r| r.map(|x| -x));
    }
    if det3(&vt) < 0.0 {
        vt = vt.map(|r| r.map(|x| -x));
    }
    let w: M3 = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    // R1 = U * W * Vt, R2 = U * W.t() * Vt: Mat products (the transposed one as GEMM_2_T)
    let r1 = gemm3(&gemm3(&u, &w), &vt);
    let r2 = gemm3(&gemm3_bt(&u, &w), &vt);
    (r1, r2, [u[0][2], u[1][2], u[2][2]])
}

fn satisfy_cheirality(r: &M3, t: &[f64; 3], x1: &[f64; 3], x2: &[f64; 3]) -> bool {
    let rx1 = mulv(r, x1);
    let a = -dot3(&rx1, x2);
    let b1 = -dot3(&rx1, t);
    let b2 = dot3(x2, t);
    ((-a).mul_add(b2, b1) > 0.0) && ((-a).mul_add(b1, b2) > 0.0)
}

/// The Larsson relative-pose refinement (bundle.cpp refine_relpose) with MlesacLoss(loss_scale).
struct RelPose<'a> {
    pts: &'a Pts,
    sample: &'a [usize],
    squared_thr: f64,
    norm_thr: f64,
    one_over_thr: f64,
    inv_sq_thr: f64,
}

impl RelPose<'_> {
    fn residual(&self, r: &M3, t: &[f64; 3]) -> f64 {
        let e = mul3(&skew(t), r);
        let m = model_f32(&e);
        let mut cost = 0.0;
        for &k in self.sample {
            let r2 = sampson(&m, &self.pts[k]) as f64;
            cost += if r2 < self.norm_thr {
                r2.mul_add(self.one_over_thr, -1.0)
            } else {
                0.0
            };
        }
        cost
    }

    fn accumulate(&self, r: &M3, t: &[f64; 3], jtj: &mut [[f64; 5]; 5], jtr: &mut [f64; 5]) -> [[f64; 2]; 3] {
        let col0 = if t[0].abs() < t[1].abs() {
            if t[0].abs() < t[2].abs() {
                cross(t, &[1.0, 0.0, 0.0])
            } else {
                cross(t, &[0.0, 0.0, 1.0])
            }
        } else if t[1].abs() < t[2].abs() {
            cross(t, &[0.0, 1.0, 0.0])
        } else {
            cross(t, &[0.0, 0.0, 1.0])
        };
        let n0 = norm_l2(&col0);
        let col0 = col0.map(|x| x / n0);
        let col1 = cross(t, &col0);
        let n1 = norm_l2(&col1);
        let col1 = col1.map(|x| x / n1);
        let tangent: [[f64; 2]; 3] = std::array::from_fn(|i| [col0[i], col1[i]]);
        let e = mul3(&skew(t), r);
        let dr: [[f64; 3]; 9] = [
            [0.0, -e[0][2], e[0][1]],
            [0.0, -e[1][2], e[1][1]],
            [0.0, -e[2][2], e[2][1]],
            [e[0][2], 0.0, -e[0][0]],
            [e[1][2], 0.0, -e[1][0]],
            [e[2][2], 0.0, -e[2][0]],
            [-e[0][1], e[0][0], 0.0],
            [-e[1][1], e[1][0], 0.0],
            [-e[2][1], e[2][0], 0.0],
        ];
        let mut dt = [[0.0f64; 2]; 9];
        for i in 0..3 {
            let r_i = [r[0][i], r[1][i], r[2][i]];
            for j in 0..2 {
                let v = cross(if j == 0 { &col0 } else { &col1 }, &r_i);
                for k in 0..3 {
                    dt[3 * i + k][j] = v[k];
                }
            }
        }
        let sample_size = self.sample.len() as f64;
        for &k in self.sample {
            let p = &self.pts[k];
            let pt1 = [p[0] as f64, p[1] as f64, 1.0];
            let pt2 = [p[2] as f64, p[3] as f64, 1.0];
            let c = dot3(&pt2, &mulv(&e, &pt1));
            let j_c = [
                dot(&[e[0][0], e[1][0], e[2][0]], &pt2),
                dot(&[e[0][1], e[1][1], e[2][1]], &pt2),
                dot(&e[0], &pt1),
                dot(&e[1], &pt1),
            ];
            let n_jc = norm_l2(&j_c);
            let inv_njc = 1.0 / n_jc;
            let res = c * inv_njc;
            if res * res > self.squared_thr {
                continue;
            }
            let r2 = res * res;
            let weight = 1.0 / r2.mul_add(self.inv_sq_thr, 1.0) / sample_size;
            if weight < f64::EPSILON {
                continue;
            }
            let mut df = [
                pt1[0] * pt2[0],
                pt1[0] * pt2[1],
                pt1[0],
                pt1[1] * pt2[0],
                pt1[1] * pt2[1],
                pt1[1],
                pt2[0],
                pt2[1],
                1.0,
            ];
            let s = c * inv_njc * inv_njc;
            let ns = -s;
            df[0] = ns.mul_add(j_c[2].mul_add(pt1[0], j_c[0] * pt2[0]), df[0]);
            df[1] = ns.mul_add(j_c[3].mul_add(pt1[0], j_c[0] * pt2[1]), df[1]);
            df[2] = ns.mul_add(j_c[0], df[2]);
            df[3] = ns.mul_add(j_c[2].mul_add(pt1[1], j_c[1] * pt2[0]), df[3]);
            df[4] = ns.mul_add(j_c[3].mul_add(pt1[1], j_c[1] * pt2[1]), df[4]);
            df[5] = ns.mul_add(j_c[1], df[5]);
            df[6] = ns.mul_add(j_c[2], df[6]);
            df[7] = ns.mul_add(j_c[3], df[7]);
            for v in df.iter_mut() {
                *v *= inv_njc;
            }
            let mut dfdr = [0.0f64; 3];
            for (c3, o) in dfdr.iter_mut().enumerate() {
                let mut acc = 0.0f64;
                for q in 0..9 {
                    acc = df[q].mul_add(dr[q][c3], acc);
                }
                *o = acc;
            }
            let mut dfdt = [0.0f64; 2];
            for (c2, o) in dfdt.iter_mut().enumerate() {
                let mut acc = 0.0f64;
                for q in 0..9 {
                    acc = df[q].mul_add(dt[q][c2], acc);
                }
                *o = acc;
            }
            let jv = [dfdr[0], dfdr[1], dfdr[2], dfdt[0], dfdt[1]];
            let f = weight * c * inv_njc;
            for q in 0..5 {
                jtr[q] += f * jv[q];
            }
            for a in 0..5 {
                for b in 0..=a {
                    jtj[a][b] = weight.mul_add(jv[a] * jv[b], jtj[a][b]);
                }
            }
        }
        tangent
    }

    /// refine_relpose: Levermberg-Marquardt on (R, t), max_iterations steps.
    fn refine(&self, r: &mut M3, t: &mut [f64; 3], max_iterations: usize) {
        let mut lambda = 1e-3;
        let (gradient_tol, step_tol) = (1e-8, 1e-8);
        let mut cost = self.residual(r, t);
        let mut recompute_jac = true;
        let mut jtj = [[0.0f64; 5]; 5];
        let mut jtr = [0.0f64; 5];
        let mut tangent = [[0.0f64; 2]; 3];
        for _ in 0..max_iterations {
            if recompute_jac {
                jtj = [[0.0; 5]; 5];
                jtr = [0.0; 5];
                tangent = self.accumulate(r, t, &mut jtj, &mut jtr);
                if norm_l2(&jtr) < gradient_tol {
                    break;
                }
            }
            for i in 0..5 {
                jtj[i][i] += lambda;
            }
            // solve(-JtJ_symm, Jtr) by LU
            let mut a = [0.0f64; 25];
            for i in 0..5 {
                for j in 0..5 {
                    a[i * 5 + j] = -(if j > i { jtj[j][i] } else { jtj[i][j] });
                }
            }
            let sol = cvcore::solve_lu(&a, 5, &jtr, 1);
            let Some(sol) = sol.filter(|s| norm_l2(s) >= step_tol) else {
                break;
            };
            let mut w = [sol[0], sol[1], sol[2]];
            let theta = norm_l2(&w);
            w = w.map(|x| x / theta);
            let (sa, cb) = (theta.sin(), theta.cos());
            let sw = skew(&w);
            let sw2 = mul3(&sw.map(|row| row.map(|x| (1.0 - cb) * x)), &sw);
            let inner: M3 = std::array::from_fn(|i| std::array::from_fn(|j| sa * sw[i][j] + sw2[i][j]));
            let rinner = mul3(r, &inner);
            let r_new: M3 = std::array::from_fn(|i| std::array::from_fn(|j| r[i][j] + rinner[i][j]));
            let t_new: [f64; 3] = std::array::from_fn(|i| t[i] + dot(&tangent[i], &sol[3..5]));
            let cost_new = self.residual(&r_new, &t_new);
            if cost_new < cost {
                *r = r_new;
                *t = t_new;
                lambda /= 10.0;
                cost = cost_new;
                recompute_jac = true;
            } else {
                for i in 0..5 {
                    jtj[i][i] -= lambda;
                }
                lambda *= 10.0;
                recompute_jac = false;
            }
        }
    }
}

/// LarssonOptimizer::estimate(model, sample): the refined E, None below 5 points.
fn larsson(pts: &Pts, e: &M3, sample: &[usize], max_iterations: usize) -> Option<M3> {
    let n = sample.len();
    if n < 5 {
        return None;
    }
    let mut rng = Rng::new(n as u64);
    let (r1, r2, t) = decompose_essential(e);
    let neg_t = t.map(|x| -x);
    let mut positive = [0; 4];
    for _ in 0..3 {
        let p = &pts[sample[rng.uniform_i32(0, n as i32) as usize]];
        let p1 = [p[0] as f64, p[1] as f64, 1.0];
        let p2 = [p[2] as f64, p[3] as f64, 1.0];
        let (n1, n2) = (norm_l2(&p1), norm_l2(&p2));
        let p1 = p1.map(|x| x / n1);
        let p2 = p2.map(|x| x / n2);
        positive[0] += satisfy_cheirality(&r1, &t, &p1, &p2) as i32;
        positive[1] += satisfy_cheirality(&r1, &neg_t, &p1, &p2) as i32;
        positive[2] += satisfy_cheirality(&r2, &t, &p1, &p2) as i32;
        positive[3] += satisfy_cheirality(&r2, &neg_t, &p1, &p2) as i32;
    }
    let mut corr = 0;
    for i in 1..4 {
        if positive[corr] < positive[i] {
            corr = i;
        }
    }
    let mut r = if corr < 2 { r1 } else { r2 };
    let mut tt = if corr % 2 == 1 { neg_t } else { t };
    // MlesacLoss(loss_scale = 1.5): the threshold is max(1.5, 1) / the mean focal (1 here)
    let squared_thr = 1.5 * 1.5;
    let norm_thr = squared_thr * 3.0;
    let rp = RelPose {
        pts,
        sample,
        squared_thr,
        norm_thr,
        one_over_thr: 1.0 / norm_thr,
        inv_sq_thr: 1.0 / squared_thr,
    };
    rp.refine(&mut r, &mut tt, max_iterations);
    Some(mul3(&skew(&tt), &r))
}

// ------------------------------------------------------------------------------------------------ USAC

fn termination(confidence: f64, points_size: usize, max_iters: usize, inliers: usize) -> usize {
    let predicted = (1.0 - confidence).ln() / (1.0 - (inliers as f64 / points_size as f64).powf(5.0)).ln();
    if !predicted.is_infinite() && predicted < max_iters as f64 {
        predicted as usize
    } else {
        max_iters
    }
}

/// getLambda (ransac_solvers.cpp) with cdf_thr 2.32, not independent: (lambda, min_non_random_inliers).
fn get_lambda(supports: &mut [usize], points_size: usize) -> (f64, usize) {
    supports.sort_unstable();
    let n = supports.len();
    let mut lambda = if n % 2 == 1 {
        (supports[n / 2] + supports[n / 2 + 1]) as f64 * 0.5
    } else {
        supports[n / 2] as f64
    };
    let ps = points_size as f64;
    let cdf = lambda + 2.32 * (lambda * (1.0 - lambda / ps)).sqrt();
    let mut lower = 0;
    lambda = 0.0;
    for &inl in supports.iter() {
        if (inl as f64) < cdf {
            lambda += inl as f64;
            lower += 1;
        } else {
            break;
        }
    }
    lambda /= lower as f64;
    if lambda < 1.0 || lower == 0 {
        lambda = 1.0;
    }
    let min_non_random = (lambda + 2.32 * (lambda * (1.0 - lambda / ps)).sqrt()) as i64 + 1;
    (lambda, min_non_random.max(0) as usize)
}

fn inliers_of(pts: &Pts, e: &M3, threshold: f64) -> Vec<bool> {
    errors(pts, e).iter().map(|&x| (x as f64) < threshold).collect()
}

fn iou(a: &[bool], b: &[bool]) -> f64 {
    let (mut inter, mut uni) = (0, 0);
    for (x, y) in a.iter().zip(b) {
        if *x || *y {
            uni += 1;
            if *x && *y {
                inter += 1;
            }
        }
    }
    if uni == 0 {
        0.0
    } else {
        inter as f64 / uni as f64
    }
}

/// cv2.findEssentialMat(n1, n2, np.eye(3), cv2.USAC_FAST, prob, thr) on normalised points: Ok(Some((E, mask))),
/// Ok(None) when OpenCV returns none / not a 3 x 3, Err when OpenCV raises (a degenerate sample).
pub fn find_essential_usac(
    n1: &[[f64; 2]],
    n2: &[[f64; 2]],
    prob: f64,
    thr: f64,
) -> Result<Option<(M3, Vec<bool>)>, String> {
    assert_eq!(n1.len(), n2.len(), "find_essential_usac: point counts differ");
    let points_size = n1.len();
    if points_size < 5 {
        // UniformSampler's CV_Assert(sample_size <= points_size)
        return Err(format!(
            "findEssentialMat: {points_size} points, at least 5 needed"
        ));
    }
    let max_iters_param = 1000;
    // mergePoints (float), calibratePoints with K = I (exact in float)
    let pts: Vec<[f32; 4]> = n1
        .iter()
        .zip(n2)
        .map(|(a, b)| [a[0] as f32, a[1] as f32, b[0] as f32, b[1] as f32])
        .collect();
    let threshold = thr * thr;
    let mut quality = Msac::new(threshold);
    let mut sampler_rng = Rng::new(0);
    let mut pool: Vec<usize> = (0..points_size).collect();
    let mut sprt = Sprt::new(1, points_size, threshold);

    const MAX_MODELS_ADAPT: usize = 21;
    let mut adapt = true;
    let mut min_non_random_inliers = 30;
    let mut iters = 0;
    let mut num_estimations = 0usize;
    let mut mean_num_est_models = 0.0f64;
    let mut num_total_tested_models = 0usize;
    let mut max_iters = max_iters_param;
    let mut supports: Vec<usize> = Vec::with_capacity(3 * MAX_MODELS_ADAPT);
    let mut best_model: Option<M3> = None;
    let mut best_score = Score::worst();
    let mut best_score_sample = Score::worst();
    let mut sample = [0usize; 5];
    while iters < max_iters {
        // UniformSampler::generateSample
        let mut pool_size = points_size;
        for s in sample.iter_mut() {
            let k = sampler_rng.uniform_i32(0, pool_size as i32) as usize;
            *s = pool[k];
            pool_size -= 1;
            pool.swap(k, pool_size);
        }
        let models: Vec<M3> = five_point(&pts, &sample)
            .into_iter()
            .filter(|e| is_model_valid(&pts, e, &sample))
            .collect();
        if adapt {
            mean_num_est_models += models.len() as f64;
            num_estimations += 1;
        }
        for model in &models {
            num_total_tested_models += 1;
            let current = if adapt {
                let s = quality.score_model(&pts, model);
                supports.push(s.inliers);
                s
            } else {
                match sprt.is_model_good(&pts, model, &quality) {
                    Some(s) => s,
                    None => continue,
                }
            };
            if current.is_better(&best_score_sample) {
                best_score_sample = current;
                // update_best
                best_score = current;
                best_model = Some(*model);
                sprt.update(&best_score);
                max_iters = termination(prob, points_size, max_iters_param, best_score.inliers);
                if !adapt {
                    quality.set_best_score(best_score.score);
                }
                // (local optimisation: a no-op for an essential matrix, see the module doc)
            }
        }
        if adapt && iters >= MAX_MODELS_ADAPT && num_total_tested_models >= MAX_MODELS_ADAPT {
            adapt = false;
            let (lambda, mnr) = get_lambda(&mut supports, points_size);
            min_non_random_inliers = mnr;
            sprt.update_sprt(
                mean_num_est_models / num_estimations as f64,
                lambda / points_size as f64,
                min_non_random_inliers.max(best_score.inliers) as f64 / points_size as f64,
                &best_score,
            );
        }
        iters += 1;
    }
    let _ = min_non_random_inliers;
    let Some(mut best) = best_model else {
        return Ok(None);
    };
    // the final polish (NonMinimalPolisher with Larsson's optimiser, 7 rounds, IoU 0.99)
    {
        let mut mask_best = inliers_of(&pts, &best, threshold);
        let mut inl: Vec<usize> = (0..points_size).filter(|&p| mask_best[p]).collect();
        let mut new_model = best;
        let mut new_score = best_score;
        let mut last_update: i64 = -1;
        let mut errors_best: Vec<f32> = vec![];
        for iter in 0..7i64 {
            if let Some(m) = larsson(&pts, &new_model, &inl, 15) {
                let errs = errors(&pts, &m);
                let score = quality.score_errors(&errs);
                if score.is_better(&new_score) {
                    last_update = iter;
                    new_model = m;
                    errors_best = errs;
                    new_score = score;
                }
            }
            if iter > last_update {
                break;
            }
            let mask: Vec<bool> = errors_best.iter().map(|&x| (x as f64) < threshold).collect();
            if iou(&mask, &mask_best) >= 0.99 {
                break;
            }
            mask_best = mask;
            inl = (0..points_size).filter(|&p| mask_best[p]).collect();
        }
        if last_update >= 0 && new_score.is_better(&best_score) {
            best = new_model;
        }
    }
    let mask = inliers_of(&pts, &best, threshold);
    Ok(Some((best, mask)))
}

// ------------------------------------------------------------------------------------------------ recoverPose

/// cv::triangulatePoints for one correspondence: the homogeneous point (OpenCV's SVD of the 4 x 4 system).
fn triangulate(p1: &[[f64; 4]; 3], p2: &[[f64; 4]; 3], x1: f64, y1: f64, x2: f64, y2: f64) -> [f64; 4] {
    // rows of A: the four equations; matrA(k, j) = A(j, k)
    let mut a = [0.0f64; 16];
    for k in 0..4 {
        a[k] = x1 * p1[2][k] - p1[0][k];
        a[4 + k] = y1 * p1[2][k] - p1[1][k];
        a[8 + k] = x2 * p2[2][k] - p2[0][k];
        a[12 + k] = y2 * p2[2][k] - p2[1][k];
    }
    let s = cvcore::svd(&a, 4, 4, false);
    [s.vt[12], s.vt[13], s.vt[14], s.vt[15]]
}

/// cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask): the rotation R.
pub fn recover_pose(e: &M3, n1: &[[f64; 2]], n2: &[[f64; 2]], mask: &[bool]) -> M3 {
    let dist = 50.0;
    let (r1, r2, t) = decompose_essential(e);
    let neg_t = t.map(|x| -x);
    let p0: [[f64; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    let proj = |r: &M3, t: &[f64; 3]| -> [[f64; 4]; 3] {
        std::array::from_fn(|i| [r[i][0], r[i][1], r[i][2], t[i]])
    };
    let cands = [proj(&r1, &t), proj(&r2, &t), proj(&r1, &neg_t), proj(&r2, &neg_t)];
    let mut good = [0usize; 4];
    for (c, p) in cands.iter().enumerate() {
        for i in 0..n1.len() {
            if !mask.get(i).copied().unwrap_or(true) {
                continue;
            }
            let q = triangulate(&p0, p, n1[i][0], n1[i][1], n2[i][0], n2[i][1]);
            let mut ok = q[2] * q[3] > 0.0;
            let w = q[3];
            let qn = [q[0] / w, q[1] / w, q[2] / w, q[3] / w];
            ok &= qn[2] < dist;
            let z2 = p[2][0] * qn[0] + p[2][1] * qn[1] + p[2][2] * qn[2] + p[2][3] * qn[3];
            ok &= z2 > 0.0 && z2 < dist;
            good[c] += ok as usize;
        }
    }
    let (g1, g2, g3, g4) = (good[0], good[1], good[2], good[3]);
    if g1 >= g2 && g1 >= g3 && g1 >= g4 {
        r1
    } else if g2 >= g1 && g2 >= g3 && g2 >= g4 {
        r2
    } else if g3 >= g1 && g3 >= g2 && g3 >= g4 {
        r1
    } else {
        r2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rot(ax: [f64; 3], deg: f64) -> M3 {
        let n = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
        let k = skew(&ax.map(|x| x / n));
        let a = deg.to_radians();
        let k2 = mul3(&k, &k);
        std::array::from_fn(|i| {
            std::array::from_fn(|j| (i == j) as i32 as f64 + a.sin() * k[i][j] + (1.0 - a.cos()) * k2[i][j])
        })
    }

    fn scene(n: usize, seed: u64, r: &M3, t: &[f64; 3]) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
        let mut rng = Rng::new(seed);
        let (mut a, mut b) = (vec![], vec![]);
        for _ in 0..n {
            let x = [
                rng.uniform_f64(-2.0, 2.0),
                rng.uniform_f64(-1.5, 1.5),
                rng.uniform_f64(3.0, 8.0),
            ];
            let x2 = mulv(r, &x);
            let x2 = [x2[0] + t[0], x2[1] + t[1], x2[2] + t[2]];
            a.push([x[0] / x[2], x[1] / x[2]]);
            b.push([x2[0] / x2[2], x2[1] / x2[2]]);
        }
        (a, b)
    }

    #[test]
    fn sturm_roots() {
        // (x - 1)(x + 2)(x - 3) = x^3 - 2x^2 - 5x + 6
        let mut r = poly::real_roots(&[6.0, -5.0, -2.0, 1.0]);
        r.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (x, e) in r.iter().zip([-2.0, 1.0, 3.0]) {
            assert!((x - e).abs() < 1e-7, "{r:?}");
        }
    }

    #[test]
    fn five_point_contains_the_true_motion() {
        let r = rot([0.2, 1.0, 0.1], 10.0);
        let t = [0.3, 0.05, -0.1];
        let (a, b) = scene(5, 1, &r, &t);
        let pts: Vec<[f32; 4]> = a
            .iter()
            .zip(&b)
            .map(|(p, q)| [p[0] as f32, p[1] as f32, q[0] as f32, q[1] as f32])
            .collect();
        let models = five_point(&pts, &[0, 1, 2, 3, 4]);
        let etrue = mul3(&skew(&t), &r);
        let nt = etrue.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
        let found = models.iter().any(|e| {
            let ne = e.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
            let s = if e[0][0] * etrue[0][0] < 0.0 { -1.0 } else { 1.0 };
            (0..9).all(|k| (s * e[k / 3][k % 3] / ne - etrue[k / 3][k % 3] / nt).abs() < 1e-4)
        });
        assert!(found, "{} models", models.len());
    }

    #[test]
    fn ransac_and_recover_pose() {
        let r = rot([0.1, 1.0, -0.2], 12.0);
        let t = [0.4, 0.0, 0.1];
        let (a, mut b) = scene(120, 9, &r, &t);
        for (i, p) in b.iter_mut().enumerate().take(30) {
            p[1] += 0.05 + 0.001 * i as f64; // across the (near horizontal) epipolar lines
        }
        let (e, mask) = find_essential_usac(&a, &b, 0.999, 0.002).unwrap().unwrap();
        assert!(mask[30..].iter().all(|&m| m));
        assert!(mask[..30].iter().filter(|&&m| m).count() <= 3);
        let rr = recover_pose(&e, &a, &b, &mask);
        for i in 0..3 {
            for j in 0..3 {
                assert!((rr[i][j] - r[i][j]).abs() < 1e-6, "{rr:?}");
            }
        }
        assert!(find_essential_usac(&a[..4], &b[..4], 0.999, 0.002).is_err());
    }
}
