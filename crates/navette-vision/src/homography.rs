//! cv::findHomography(RANSAC) and cv::decomposeHomographyMat, as OpenCV 5.1.0 (modules/geometry/src/fundam.cpp,
//! homography_decomp.cpp, levmarq.cpp).
//!
//! findHomography(RANSAC): RANSAC (8) is not a USAC flag, so OpenCV runs its classic registrator (ptsetreg.cpp):
//! the points converted to float, samples of 4 drawn with cv::RNG((uint64)-1) and checked (the last point not
//! on a line through two others, the same orientation of the 4 triangles in both images), the normalised DLT
//! kernel (smallest eigenvector of LtL by OpenCV's Jacobi eigen solver), the forward reprojection error in
//! float, inliers err <= thr^2. Then, with more than 4 points: the DLT refit on the inliers, 10 iterations of
//! cv::LevMarq (geodesic acceleration) on the inliers' reprojection error, H scaled to H(2,2) = 1 and the mask
//! recomputed on all the points.
//!
//! decomposeHomographyMat: the analytic decomposition of Malis and Vargas (INRIA, 2007) OpenCV implements
//! (HomographyDecompInria), 4 solutions (R, t, n) in OpenCV's order (1 when H is a rotation).

// Index loops and negated float comparisons on purpose: the code follows OpenCV's statement for statement (the
// same operations in the same order, NaN handled as OpenCV's comparisons handle it).
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

use crate::cvcore::{self, det3, gemm3, inv3, mul3, transpose3};
use crate::fundamental::M3;
use crate::ptsetreg::{have_collinear_points, run_ransac, Callback};

#[inline]
fn scale_for(x: f64) -> f64 {
    if x.abs() > f32::EPSILON as f64 {
        1.0 / x
    } else {
        1.0
    }
}

fn det3_rows(r: [[f64; 3]; 3]) -> f64 {
    det3(&r)
}

/// HomographyEstimatorCallback::runKernel: the normalised DLT (None where OpenCV returns 0).
fn dlt(m_src: &[[f32; 2]], m_dst: &[[f32; 2]]) -> Option<M3> {
    let count = m_src.len();
    let (mut cm, mut c_m, mut sm, mut s_m) = ([0.0f64; 2], [0.0f64; 2], [0.0f64; 2], [0.0f64; 2]);
    for i in 0..count {
        cm[0] += m_dst[i][0] as f64;
        cm[1] += m_dst[i][1] as f64;
        c_m[0] += m_src[i][0] as f64;
        c_m[1] += m_src[i][1] as f64;
    }
    for v in [&mut cm, &mut c_m] {
        v[0] /= count as f64;
        v[1] /= count as f64;
    }
    for i in 0..count {
        sm[0] += (m_dst[i][0] as f64 - cm[0]).abs();
        sm[1] += (m_dst[i][1] as f64 - cm[1]).abs();
        s_m[0] += (m_src[i][0] as f64 - c_m[0]).abs();
        s_m[1] += (m_src[i][1] as f64 - c_m[1]).abs();
    }
    if sm[0].abs() < f64::EPSILON
        || sm[1].abs() < f64::EPSILON
        || s_m[0].abs() < f64::EPSILON
        || s_m[1].abs() < f64::EPSILON
    {
        return None;
    }
    let n = count as f64;
    sm = [n / sm[0], n / sm[1]];
    s_m = [n / s_m[0], n / s_m[1]];
    let inv_hnorm: M3 = [
        [1.0 / sm[0], 0.0, cm[0]],
        [0.0, 1.0 / sm[1], cm[1]],
        [0.0, 0.0, 1.0],
    ];
    let hnorm2: M3 = [
        [s_m[0], 0.0, -c_m[0] * s_m[0]],
        [0.0, s_m[1], -c_m[1] * s_m[1]],
        [0.0, 0.0, 1.0],
    ];
    let mut ltl = [0.0f64; 81];
    for i in 0..count {
        let x = (m_dst[i][0] as f64 - cm[0]) * sm[0];
        let y = (m_dst[i][1] as f64 - cm[1]) * sm[1];
        let xx = (m_src[i][0] as f64 - c_m[0]) * s_m[0];
        let yy = (m_src[i][1] as f64 - c_m[1]) * s_m[1];
        let lx = [xx, yy, 1.0, 0.0, 0.0, 0.0, -x * xx, -x * yy, -x];
        let ly = [0.0, 0.0, 0.0, xx, yy, 1.0, -y * xx, -y * yy, -y];
        for j in 0..9 {
            for k in j..9 {
                ltl[j * 9 + k] += lx[j].mul_add(lx[k], ly[j] * ly[k]);
            }
        }
    }
    // completeSymm: lower from upper
    for j in 0..9 {
        for k in 0..j {
            ltl[j * 9 + k] = ltl[k * 9 + j];
        }
    }
    let (_, v) = cvcore::eigen_sym(&ltl, 9);
    let h0: M3 = [
        [v[72], v[73], v[74]],
        [v[75], v[76], v[77]],
        [v[78], v[79], v[80]],
    ];
    // Mat products
    let htemp = gemm3(&inv_hnorm, &h0);
    let mut h = gemm3(&htemp, &hnorm2);
    let s = scale_for(h[2][2]);
    for row in h.iter_mut() {
        for x in row.iter_mut() {
            *x *= s;
        }
    }
    Some(h)
}

/// The forward reprojection error, squared, in float (computeError).
fn reprojection_errors(m_src: &[[f32; 2]], m_dst: &[[f32; 2]], h: &M3) -> Vec<f32> {
    let hf: [f32; 9] = std::array::from_fn(|i| h[i / 3][i % 3] as f32);
    m_src
        .iter()
        .zip(m_dst)
        .map(|(mm, m)| {
            let ww = 1.0f32 / (hf[6].mul_add(mm[0], hf[7] * mm[1]) + hf[8]);
            let dx = (hf[0].mul_add(mm[0], hf[1] * mm[1]) + hf[2]).mul_add(ww, -m[0]);
            let dy = (hf[3].mul_add(mm[0], hf[4] * mm[1]) + hf[5]).mul_add(ww, -m[1]);
            dx.mul_add(dx, dy * dy)
        })
        .collect()
}

struct HCallback;

impl Callback for HCallback {
    fn run_kernel(&self, m1: &[[f32; 2]], m2: &[[f32; 2]]) -> Vec<M3> {
        dlt(m1, m2).into_iter().collect()
    }

    fn compute_error(&self, m1: &[[f32; 2]], m2: &[[f32; 2]], model: &M3) -> Vec<f32> {
        reprojection_errors(m1, m2, model)
    }

    fn check_subset(&self, ms1: &[[f32; 2]], ms2: &[[f32; 2]]) -> bool {
        if have_collinear_points(ms1) || have_collinear_points(ms2) {
            return false;
        }
        if ms1.len() == 4 {
            const TT: [[usize; 3]; 4] = [[0, 1, 2], [1, 2, 3], [0, 2, 3], [0, 1, 3]];
            let mut negative = 0;
            for t in TT {
                let row = |p: &[[f32; 2]], i: usize| [p[t[i]][0] as f64, p[t[i]][1] as f64, 1.0];
                let a = det3_rows([row(ms1, 0), row(ms1, 1), row(ms1, 2)]);
                let b = det3_rows([row(ms2, 0), row(ms2, 1), row(ms2, 2)]);
                negative += (a * b < 0.0) as i32;
            }
            if negative != 0 && negative != 4 {
                return false;
            }
        }
        true
    }
}

/// simdDotProduct (matmul.simd.hpp, NEON): 4 two-lane fused accumulators over 8 values, summed lane-wise, a
/// two-lane fused loop, the lanes added, then a contracted scalar tail.
fn simd_dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let mut vs = [[0.0f64; 2]; 4];
    let mut k = 0;
    while k + 8 <= n {
        for (q, v) in vs.iter_mut().enumerate() {
            for (l, lane) in v.iter_mut().enumerate() {
                *lane = a[k + 2 * q + l].mul_add(b[k + 2 * q + l], *lane);
            }
        }
        k += 8;
    }
    let mut v0: [f64; 2] = std::array::from_fn(|l| (vs[0][l] + vs[1][l]) + (vs[2][l] + vs[3][l]));
    while k + 2 <= n {
        for (l, lane) in v0.iter_mut().enumerate() {
            *lane = a[k + l].mul_add(b[k + l], *lane);
        }
        k += 2;
    }
    let mut s = v0[0] + v0[1];
    while k < n {
        s = a[k].mul_add(b[k], s);
        k += 1;
    }
    s
}

/// cv::norm(v, NORM_L2SQR) of doubles: NormL2_SIMD<double, double> (4 two-lane fused accumulators over 8
/// values, reduced ((r00 + r01) + r10) + r11 then across lanes, a contracted scalar tail).
fn norm_l2sqr(v: &[f64]) -> f64 {
    let n = v.len();
    let mut r = [[0.0f64; 2]; 4];
    let mut j = 0;
    while j + 8 <= n {
        for (q, rq) in r.iter_mut().enumerate() {
            for (l, lane) in rq.iter_mut().enumerate() {
                let x = v[j + 2 * q + l];
                *lane = x.mul_add(x, *lane);
            }
        }
        j += 8;
    }
    let red: [f64; 2] = std::array::from_fn(|l| ((r[0][l] + r[1][l]) + r[2][l]) + r[3][l]);
    let mut s = 0.0 + (red[0] + red[1]);
    while j < n {
        s = v[j].mul_add(v[j], s);
        j += 1;
    }
    s
}

/// Mat::dot of doubles (dotProd_: unrolled by 4, contracted).
fn dot_prod(a: &[f64], b: &[f64]) -> f64 {
    let mut r = 0.0;
    let mut i = 0;
    while i + 4 <= a.len() {
        r += a[i + 3].mul_add(
            b[i + 3],
            a[i + 2].mul_add(b[i + 2], a[i].mul_add(b[i], a[i + 1] * b[i + 1])),
        );
        i += 4;
    }
    while i < a.len() {
        r = a[i].mul_add(b[i], r);
        i += 1;
    }
    r
}

/// cv::sum of doubles (unrolled by 4).
fn sum_unrolled4(v: &[f64]) -> f64 {
    let mut s = 0.0;
    let mut i = 0;
    while i + 4 <= v.len() {
        s += v[i] + v[i + 1] + v[i + 2] + v[i + 3];
        i += 4;
    }
    while i < v.len() {
        s += v[i];
        i += 1;
    }
    s
}

/// The residuals (and Jacobian) of the refinement callback, at h (9 values).
fn h_residuals(src: &[[f32; 2]], dst: &[[f32; 2]], h: &[f64; 9], jac: Option<&mut Vec<f64>>) -> Vec<f64> {
    let count = src.len();
    let mut err = vec![0.0; count * 2];
    let mut jac = jac;
    if let Some(j) = jac.as_deref_mut() {
        j.clear();
        j.resize(count * 2 * 9, 0.0);
    }
    for i in 0..count {
        let (mx, my) = (src[i][0] as f64, src[i][1] as f64);
        let mut ww = h[6].mul_add(mx, h[7] * my) + h[8];
        ww = if ww.abs() > f64::EPSILON { 1.0 / ww } else { 0.0 };
        let xi = (h[0].mul_add(mx, h[1] * my) + h[2]) * ww;
        let yi = (h[3].mul_add(mx, h[4] * my) + h[5]) * ww;
        err[i * 2] = xi - dst[i][0] as f64;
        err[i * 2 + 1] = yi - dst[i][1] as f64;
        if let Some(j) = jac.as_deref_mut() {
            let jp = &mut j[i * 18..i * 18 + 18];
            jp[0] = mx * ww;
            jp[1] = my * ww;
            jp[2] = ww;
            jp[6] = -mx * ww * xi;
            jp[7] = -my * ww * xi;
            jp[8] = -ww * xi;
            jp[12] = mx * ww;
            jp[13] = my * ww;
            jp[14] = ww;
            jp[15] = -mx * ww * yi;
            jp[16] = -my * ww * yi;
            jp[17] = -ww * yi;
        }
    }
    err
}

/// cv::LevMarq (dense backend, long callback, DECOMP_SVD solves) as findHomography configures it: 10
/// iterations, geodesic acceleration, the other settings default.
fn refine_levmarq(src: &[[f32; 2]], dst: &[[f32; 2]], h: &mut [f64; 9]) {
    const N: usize = 9;
    let max_iterations = 10;
    let (h_geo, geo_scale) = (1e-4, 0.5);
    let (step_tol, rel_energy_tol, min_grad_tol, small_energy_tol) = (1e-6, 1e-6, 1e-6, 0.0);
    let (initial_lambda, initial_up, initial_down): (f64, f64, f64) = (1e-4, 2.0, 3.0);
    let (min_diag, max_diag, max_lambda) = (1e-6, 1e32, 1e32);

    let rows = src.len() * 2;
    let mut current = *h;
    let mut probe = current;
    let mut jac = Vec::new();
    // calcFunc(energy, true, true)
    let mut b = h_residuals(src, dst, &probe, Some(&mut jac));
    // mulTransposed(J, JtJ, true): MulTransposedR, the upper triangle (columns i.. in NEON pairs, unfused, while
    // 4 remain; the rest one by one, contracted), mirrored down (completeSymm)
    let jtj_of = |jac: &[f64]| {
        let mut m = [0.0f64; N * N];
        for i in 0..N {
            let mut j = i;
            while j + 4 <= N {
                for jj in j..j + 4 {
                    let mut s = 0.0f64;
                    for r in 0..rows {
                        s += jac[r * N + i] * jac[r * N + jj];
                    }
                    m[i * N + jj] = s;
                }
                j += 4;
            }
            for jj in j..N {
                let mut s = 0.0f64;
                for r in 0..rows {
                    s = jac[r * N + i].mul_add(jac[r * N + jj], s);
                }
                m[i * N + jj] = s;
            }
        }
        for i in 0..N {
            for j in 0..i {
                m[i * N + j] = m[j * N + i];
            }
        }
        m
    };
    // gemm(J, v, 1, noArray(), 0, out, GEMM_1_T): GEMMSingleMul's simdDotProduct of each column of J with v
    let jtv = |jac: &[f64], v: &[f64]| {
        let mut out = [0.0f64; N];
        let mut col = vec![0.0f64; rows];
        for (i, o) in out.iter_mut().enumerate() {
            for r in 0..rows {
                col[r] = jac[r * N + i];
            }
            *o = simd_dot(&col, v);
        }
        out
    };
    let sq = |v: &[f64]| norm_l2sqr(v);
    let mut jtj = jtj_of(&jac);
    let mut jtb = jtv(&jac, &b);
    let mut energy = sq(&b);
    if energy < 0.0 {
        return;
    }
    let mut old_energy = energy;
    let (mut small_gradient, mut small_step, mut small_energy_delta, mut small_energy) =
        (false, false, false, false);
    let mut lm_up = initial_up;
    let mut lambda: f64 = initial_lambda;
    let mut iter = 0;
    let mut done = false;
    while !done {
        let gradient_max = jtb.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let diag: [f64; N] = std::array::from_fn(|i| jtj[i * N + i]);
        let mut enough_lm = false;
        while !enough_lm && !done {
            let mut lm_diag = [0.0f64; N];
            for i in 0..N {
                lm_diag[i] = (diag[i] * lambda).max(min_diag).min(max_diag);
                jtj[i * N + i] = lm_diag[i] + diag[i];
            }
            let neg_jtb: Vec<f64> = jtb.iter().map(|x| -x).collect();
            // solveDecomposed: cv::solve(jtj, -jtb, x, DECOMP_SVD), which always succeeds
            let mut x = cvcore::solve_svd(&jtj, N, &neg_jtb);
            let cost_change;
            let x_norm;
            let step_quality;
            {
                // calcJacCostChangeLm: -0.5 * cv::sum(x.mul(jtb - lmDiag.mul(x)))
                let terms: [f64; N] = std::array::from_fn(|i| x[i] * (jtb[i] - lm_diag[i] * x[i]));
                let jac_cost_change = -0.5 * sum_unrolled4(&terms);
                x_norm = sq(&x);
                // geodesic acceleration
                let geo_x: [f64; N] = std::array::from_fn(|i| current[i] + x[i] * h_geo);
                let b_v = h_residuals(src, dst, &geo_x, None);
                let jtbv = jtv(&jac, &b_v);
                // calcJtrvv, as the MatExpr evaluates it: scaleAdd(jtb, h - 1, jtbv), multiply(lmDiag, x, h),
                // addWeighted(.., 1 / h^2, .., 1 / h^2, 0) (NEON fused); negated for the solve
                let inv_h2 = 1.0 / (h_geo * h_geo);
                let jtrvv: Vec<f64> = (0..N)
                    .map(|i| {
                        let m1 = jtb[i].mul_add(h_geo - 1.0, jtbv[i]);
                        let m2 = lm_diag[i] * h_geo * x[i];
                        -m1.mul_add(inv_h2, m2 * inv_h2)
                    })
                    .collect();
                {
                    let xgeo = cvcore::solve_svd(&jtj, N, &jtrvv);
                    let truncerr = (dot_prod(&xgeo, &xgeo) / dot_prod(&x, &x)).sqrt();
                    if truncerr < 1.0 {
                        for i in 0..N {
                            x[i] += xgeo[i] * geo_scale;
                        }
                    }
                }
                probe = std::array::from_fn(|i| current[i] + x[i]);
                b = h_residuals(src, dst, &probe, None);
                energy = sq(&b);
                if energy < 0.0 || energy.is_nan() {
                    *h = current;
                    return;
                }
                cost_change = old_energy - energy;
                step_quality = cost_change / jac_cost_change;
            }
            if cost_change < 0.0 {
                lambda *= lm_up;
                lm_up *= 2.0;
            } else {
                enough_lm = true;
                lambda *= (1.0 / initial_down).max(1.0 - (2.0 * step_quality - 1.0).powf(3.0));
                lm_up = initial_up;
                small_gradient = gradient_max < min_grad_tol;
                small_step = x_norm < step_tol;
                small_energy_delta = cost_change / energy < rel_energy_tol;
                small_energy = energy < small_energy_tol;
                current = probe;
                old_energy = energy;
            }
            iter += 1;
            done = iter >= max_iterations
                || lambda >= max_lambda
                || small_gradient
                || small_step
                || small_energy_delta
                || small_energy;
        }
        if !done {
            // the Jacobian at the accepted point
            b = h_residuals(src, dst, &probe, Some(&mut jac));
            jtj = jtj_of(&jac);
            jtb = jtv(&jac, &b);
        }
    }
    *h = current;
}

/// cv2.findHomography(a, b, cv2.RANSAC, thr) (maxIters 2000, confidence 0.995): (H, inlier mask), or None.
pub fn find_homography_ransac(a: &[[f64; 2]], b: &[[f64; 2]], thr: f64) -> Option<(M3, Vec<bool>)> {
    assert_eq!(a.len(), b.len(), "find_homography_ransac: point counts differ");
    let npoints = a.len();
    if npoints < 4 {
        // OpenCV raises (CV_CheckGE)
        return None;
    }
    let src: Vec<[f32; 2]> = a.iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
    let dst: Vec<[f32; 2]> = b.iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
    let thr = if thr <= 0.0 { 3.0 } else { thr };
    let cb = HCallback;
    if npoints == 4 {
        return dlt(&src, &dst).map(|h| (h, vec![true; 4]));
    }
    let (mut h, mask) = run_ransac(&cb, &src, &dst, 4, thr, 0.995, 2000)?;
    let s_in: Vec<[f32; 2]> = src
        .iter()
        .zip(&mask)
        .filter(|(_, &m)| m)
        .map(|(p, _)| *p)
        .collect();
    let d_in: Vec<[f32; 2]> = dst
        .iter()
        .zip(&mask)
        .filter(|(_, &m)| m)
        .map(|(p, _)| *p)
        .collect();
    if s_in.is_empty() {
        return Some((h, mask));
    }
    if let Some(h2) = dlt(&s_in, &d_in) {
        h = h2;
    }
    let mut h8: [f64; 9] = std::array::from_fn(|i| h[i / 3][i % 3]);
    refine_levmarq(&s_in, &d_in, &mut h8);
    let s = scale_for(h8[8]);
    let h: M3 = std::array::from_fn(|i| std::array::from_fn(|j| h8[i * 3 + j] * s));
    let thr_sqr = (thr * thr) as f32;
    let mask = reprojection_errors(&src, &dst, &h)
        .iter()
        .map(|&e| e <= thr_sqr)
        .collect();
    Some((h, mask))
}

fn signd(x: f64) -> f64 {
    if x >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

fn opposite_of_minor(m: &M3, row: usize, col: usize) -> f64 {
    let x1 = if col == 0 { 1 } else { 0 };
    let x2 = if col == 2 { 1 } else { 2 };
    let y1 = if row == 0 { 1 } else { 0 };
    let y2 = if row == 2 { 1 } else { 2 };
    m[y1][x2].mul_add(m[y2][x1], -(m[y1][x1] * m[y2][x2]))
}

fn norm3(v: &[f64; 3]) -> f64 {
    // cv::norm(Vec3d): normL2Sqr's tail loop, s += v * v from 0, contracted
    v[2].mul_add(v[2], v[1].mul_add(v[1], v[0] * v[0])).sqrt()
}

fn mul3v(m: &M3, v: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| m[i][2].mul_add(v[2], m[i][1].mul_add(v[1], m[i][0] * v[0])))
}

/// R = Hnorm (I - (2 / v) t* n^T), its sign flipped when det(R) < 0.
fn r_from_tstar_n(hnorm: &M3, tstar: &[f64; 3], n: &[f64; 3], v: f64) -> M3 {
    let mut a: M3 = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            a[i][j] = (if i == j { 1.0 } else { 0.0 }) - (2.0 / v) * tstar[i] * n[j];
        }
    }
    let mut r = mul3(hnorm, &a);
    if det3(&r) < 0.0 {
        for row in r.iter_mut() {
            for x in row.iter_mut() {
                *x *= -1.0;
            }
        }
    }
    r
}

/// cv2.decomposeHomographyMat(H, K): the (R, t, n) solutions in OpenCV's order.
pub fn decompose_homography(h: &M3, k: &M3) -> Vec<(M3, [f64; 3], [f64; 3])> {
    // normalise with K, remove the scale (the middle singular value)
    let mut hn = mul3(&mul3(&inv3(k), h), k);
    let flat: Vec<f64> = hn.iter().flatten().copied().collect();
    let w = cvcore::singular_values(&flat, 3, 3);
    let sc = 1.0 / w[1];
    for row in hn.iter_mut() {
        for x in row.iter_mut() {
            *x *= sc;
        }
    }
    let epsilon = 0.001;
    let mut s = mul3(&transpose3(&hn), &hn);
    for (i, row) in s.iter_mut().enumerate() {
        row[i] -= 1.0;
    }
    let norm_inf = s.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
    if norm_inf < epsilon {
        return vec![(hn, [0.0; 3], [0.0; 3])];
    }
    let m00 = opposite_of_minor(&s, 0, 0);
    let m11 = opposite_of_minor(&s, 1, 1);
    let m22 = opposite_of_minor(&s, 2, 2);
    let rt_m00 = m00.sqrt();
    let rt_m11 = m11.sqrt();
    let rt_m22 = m22.sqrt();
    let m01 = opposite_of_minor(&s, 0, 1);
    let m12 = opposite_of_minor(&s, 1, 2);
    let m02 = opposite_of_minor(&s, 0, 2);
    let e12 = signd(m12);
    let e02 = signd(m02);
    let e01 = signd(m01);
    let ns00 = s[0][0].abs();
    let ns11 = s[1][1].abs();
    let ns22 = s[2][2].abs();
    let mut indx = 0;
    if ns00 < ns11 {
        indx = 1;
        if ns11 < ns22 {
            indx = 2;
        }
    } else if ns00 < ns22 {
        indx = 2;
    }
    let (npa, npb) = match indx {
        0 => (
            [s[0][0], s[0][1] + rt_m22, e12.mul_add(rt_m11, s[0][2])],
            [s[0][0], s[0][1] - rt_m22, (-e12).mul_add(rt_m11, s[0][2])],
        ),
        1 => (
            [s[0][1] + rt_m22, s[1][1], (-e02).mul_add(rt_m00, s[1][2])],
            [s[0][1] - rt_m22, s[1][1], e02.mul_add(rt_m00, s[1][2])],
        ),
        _ => (
            [e01.mul_add(rt_m11, s[0][2]), s[1][2] + rt_m00, s[2][2]],
            [(-e01).mul_add(rt_m11, s[0][2]), s[1][2] - rt_m00, s[2][2]],
        ),
    };
    let trace_s = s[0][0] + s[1][1] + s[2][2];
    let v = 2.0 * (1.0 + trace_s - m00 - m11 - m22).sqrt();
    let esii = signd(s[indx][indx]);
    let r_2 = 2.0 + trace_s + v;
    let nt_2 = 2.0 + trace_s - v;
    let r = r_2.sqrt();
    let n_t = nt_2.sqrt();
    let (na_n, nb_n) = (norm3(&npa), norm3(&npb));
    // Vec3d / double multiplies by the reciprocal
    let (na_s, nb_s) = (1.0 / na_n, 1.0 / nb_n);
    let na: [f64; 3] = std::array::from_fn(|i| npa[i] * na_s);
    let nb: [f64; 3] = std::array::from_fn(|i| npb[i] * nb_s);
    let half_nt = 0.5 * n_t;
    let esii_t_r = esii * r;
    let ta_star: [f64; 3] = std::array::from_fn(|i| half_nt * (esii_t_r * nb[i] - n_t * na[i]));
    let tb_star: [f64; 3] = std::array::from_fn(|i| half_nt * (esii_t_r * na[i] - n_t * nb[i]));
    let ra = r_from_tstar_n(&hn, &ta_star, &na, v);
    let ta = mul3v(&ra, &ta_star);
    let rb = r_from_tstar_n(&hn, &tb_star, &nb, v);
    let tb = mul3v(&rb, &tb_star);
    let neg = |x: [f64; 3]| x.map(|c| -c);
    vec![
        (ra, ta, na),
        (ra, neg(ta), neg(na)),
        (rb, tb, nb),
        (rb, neg(tb), neg(nb)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rot_y(a: f64) -> M3 {
        [[a.cos(), 0.0, a.sin()], [0.0, 1.0, 0.0], [-a.sin(), 0.0, a.cos()]]
    }

    #[test]
    fn decompose_recovers_the_motion() {
        // plane n . X = d in camera 1, camera 2: X2 = R X1 + t; H = R + t n^T / d
        let r = rot_y(0.2);
        let t = [0.1, 0.0, 0.05];
        let n = [0.0, 1.0, 0.0];
        let d = 1.5;
        let mut h = r;
        for i in 0..3 {
            for j in 0..3 {
                h[i][j] += t[i] * n[j] / d;
            }
        }
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let sols = decompose_homography(&h, &eye);
        assert_eq!(sols.len(), 4);
        let best = sols
            .iter()
            .max_by(|a, b| a.2[1].partial_cmp(&b.2[1]).unwrap())
            .unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!((best.0[i][j] - r[i][j]).abs() < 1e-9);
            }
            assert!((best.1[i] - t[i] / d).abs() < 1e-9);
        }
    }

    #[test]
    fn ransac_fits_a_plane() {
        let mut rng = cvcore::Rng::new(5);
        let hgt: M3 = [[1.1, 0.05, 0.02], [-0.03, 0.95, 0.01], [0.05, -0.02, 1.0]];
        let (mut a, mut b) = (vec![], vec![]);
        for i in 0..80 {
            let p = [rng.uniform_f64(-0.5, 0.5), rng.uniform_f64(-0.4, 0.4)];
            let w = hgt[2][0] * p[0] + hgt[2][1] * p[1] + hgt[2][2];
            let mut q = [
                (hgt[0][0] * p[0] + hgt[0][1] * p[1] + hgt[0][2]) / w,
                (hgt[1][0] * p[0] + hgt[1][1] * p[1] + hgt[1][2]) / w,
            ];
            if i < 20 {
                q[0] += 0.1;
            }
            a.push(p);
            b.push(q);
        }
        let (h, mask) = find_homography_ransac(&a, &b, 0.003).unwrap();
        assert_eq!(mask.iter().filter(|&&m| m).count(), 60);
        for i in 0..3 {
            for j in 0..3 {
                assert!((h[i][j] - hgt[i][j]).abs() < 1e-6);
            }
        }
    }
}
