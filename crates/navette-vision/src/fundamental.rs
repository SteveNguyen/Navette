//! cv::findFundamentalMat(FM_RANSAC): 7-point RANSAC, as OpenCV 5.1.0 (modules/geometry/src/fundam.cpp).
//!
//! FM_RANSAC (8) is not a USAC flag, so OpenCV runs its classic registrator (ptsetreg.cpp): samples of 7 drawn
//! with cv::RNG((uint64)-1), only the last point of a sample checked for collinearity, the 7-point kernel (null
//! space of the 7 x 9 system by OpenCV's SVD, the cubic det(F) = 0 by cv::solveCubic, each root a model), the
//! error max(d1^2, d2^2) of the point-to-epipolar-line distances in both images, inliers err <= thr^2 (float),
//! the iteration count updated after each better model. No refit on the inliers: the returned F is the best
//! sample's. Fewer than 15 points: LMeDS instead (as OpenCV does whatever the flag). Exactly 7: the kernel's
//! first solution, every point an inlier.

// Index loops and negated float comparisons on purpose: the code follows OpenCV's statement for statement (the
// same operations in the same order, NaN handled as OpenCV's comparisons handle it).
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

use crate::cvcore::{self, gemm3, solve_cubic, transpose3};
use crate::ptsetreg::{have_collinear_points, run_lmeds, run_ransac, Callback};

/// A 3 x 3 matrix, row-major.
pub type M3 = [[f64; 3]; 3];

/// run7Point: up to 3 fundamental matrices (F(2,2) normalised to 1 when possible).
fn run_7point(m1: &[[f32; 2]], m2: &[[f32; 2]]) -> Vec<M3> {
    let count = 7;
    let (mut m1c, mut m2c) = ([0.0f64; 2], [0.0f64; 2]);
    for i in 0..count {
        m1c[0] += m1[i][0] as f64;
        m1c[1] += m1[i][1] as f64;
        m2c[0] += m2[i][0] as f64;
        m2c[1] += m2[i][1] as f64;
    }
    let t = 1.0 / count as f64;
    for c in [&mut m1c, &mut m2c] {
        c[0] *= t;
        c[1] *= t;
    }
    let (mut scale1, mut scale2) = (0.0, 0.0);
    for i in 0..count {
        let (dx, dy) = (m1[i][0] as f64 - m1c[0], m1[i][1] as f64 - m1c[1]);
        scale1 += dx.mul_add(dx, dy * dy).sqrt();
        let (dx, dy) = (m2[i][0] as f64 - m2c[0], m2[i][1] as f64 - m2c[1]);
        scale2 += dx.mul_add(dx, dy * dy).sqrt();
    }
    scale1 *= t;
    scale2 *= t;
    if scale1 < f32::EPSILON as f64 || scale2 < f32::EPSILON as f64 {
        return vec![];
    }
    scale1 = 2f64.sqrt() / scale1;
    scale2 = 2f64.sqrt() / scale2;

    let mut a = [0.0f64; 63];
    for i in 0..7 {
        let x0 = (m1[i][0] as f64 - m1c[0]) * scale1;
        let y0 = (m1[i][1] as f64 - m1c[1]) * scale1;
        let x1 = (m2[i][0] as f64 - m2c[0]) * scale2;
        let y1 = (m2[i][1] as f64 - m2c[1]) * scale2;
        a[i * 9..i * 9 + 9].copy_from_slice(&[x1 * x0, x1 * y0, x1, y1 * x0, y1 * y0, y1, x0, y0, 1.0]);
    }
    // the null space of A (7 x 9): the last two rows of Vt (SVD::FULL_UV)
    let s = cvcore::svd(&a, 7, 9, true);
    let mut f1 = [0.0f64; 9];
    let mut f2 = [0.0f64; 9];
    f1.copy_from_slice(&s.vt[7 * 9..8 * 9]);
    f2.copy_from_slice(&s.vt[8 * 9..9 * 9]);
    for i in 0..9 {
        f1[i] -= f2[i];
    }
    let mut c = [0.0f64; 4];
    // (clang contracts each `a * b - c * d` and each product added to a running sum into a fused multiply-add)
    let m2 = |p: &[f64], i: usize, j: usize, k: usize, l: usize| p[i].mul_add(p[j], -(p[k] * p[l]));
    let det_like = |p: &[f64], t0: f64, t1: f64, t2: f64| p[2].mul_add(t2, p[0].mul_add(t0, -(p[1] * t1)));
    let cross_terms = |p: &[f64], q: &[f64], t0: f64, t1: f64, t2: f64| {
        let mut v = det_like(p, t0, t1, t2);
        v = (-p[3]).mul_add(m2(q, 1, 8, 2, 7), v);
        v = p[4].mul_add(m2(q, 0, 8, 2, 6), v);
        v = (-p[5]).mul_add(m2(q, 0, 7, 1, 6), v);
        v = p[6].mul_add(m2(q, 1, 5, 2, 4), v);
        v = (-p[7]).mul_add(m2(q, 0, 5, 2, 3), v);
        p[8].mul_add(m2(q, 0, 4, 1, 3), v)
    };
    let (t0, t1, t2) = (m2(&f2, 4, 8, 5, 7), m2(&f2, 3, 8, 5, 6), m2(&f2, 3, 7, 4, 6));
    c[3] = det_like(&f2, t0, t1, t2);
    c[2] = cross_terms(&f1, &f2, t0, t1, t2);
    let (t0, t1, t2) = (m2(&f1, 4, 8, 5, 7), m2(&f1, 3, 8, 5, 6), m2(&f1, 3, 7, 4, 6));
    c[1] = cross_terms(&f2, &f1, t0, t1, t2);
    c[0] = det_like(&f1, t0, t1, t2);

    let (n, r) = solve_cubic(c);
    if !(1..=3).contains(&n) {
        return vec![];
    }
    let t1m: M3 = [
        [scale1, 0.0, -scale1 * m1c[0]],
        [0.0, scale1, -scale1 * m1c[1]],
        [0.0, 0.0, 1.0],
    ];
    let t2m: M3 = [
        [scale2, 0.0, -scale2 * m2c[0]],
        [0.0, scale2, -scale2 * m2c[1]],
        [0.0, 0.0, 1.0],
    ];
    let mut out = Vec::with_capacity(n as usize);
    for &root in r.iter().take(n as usize) {
        let mut lambda = root;
        let mut mu = 1.0;
        let s = f1[8].mul_add(root, f2[8]);
        let mut f = [0.0f64; 9];
        if s.abs() > f64::EPSILON {
            mu = 1.0 / s;
            lambda *= mu;
            f[8] = 1.0;
        } else {
            f[8] = 0.0;
        }
        for i in 0..8 {
            f[i] = f1[i].mul_add(lambda, f2[i] * mu);
        }
        let fm: M3 = [[f[0], f[1], f[2]], [f[3], f[4], f[5]], [f[6], f[7], f[8]]];
        // F = T2.t() * F * T1: Mat products
        let mut fm = gemm3(&gemm3(&transpose3(&t2m), &fm), &t1m);
        if fm[2][2].abs() > f32::EPSILON as f64 {
            let k = 1.0 / fm[2][2];
            for row in fm.iter_mut() {
                for v in row.iter_mut() {
                    *v *= k;
                }
            }
        }
        out.push(fm);
    }
    out
}

struct FmCallback;

impl Callback for FmCallback {
    fn run_kernel(&self, m1: &[[f32; 2]], m2: &[[f32; 2]]) -> Vec<M3> {
        // the registrators only call it on 7-point samples (FM_8POINT is not ported)
        run_7point(m1, m2)
    }

    fn compute_error(&self, m1: &[[f32; 2]], m2: &[[f32; 2]], f: &M3) -> Vec<f32> {
        let f = [
            f[0][0], f[0][1], f[0][2], f[1][0], f[1][1], f[1][2], f[2][0], f[2][1], f[2][2],
        ];
        m1.iter()
            .zip(m2)
            .map(|(p1, p2)| {
                let (x1, y1, x2, y2) = (p1[0] as f64, p1[1] as f64, p2[0] as f64, p2[1] as f64);
                let mut a = f[0].mul_add(x1, f[1] * y1) + f[2];
                let mut b = f[3].mul_add(x1, f[4] * y1) + f[5];
                let mut c = f[6].mul_add(x1, f[7] * y1) + f[8];
                let s2 = 1.0 / a.mul_add(a, b * b);
                let d2 = x2.mul_add(a, y2 * b) + c;
                a = f[0].mul_add(x2, f[3] * y2) + f[6];
                b = f[1].mul_add(x2, f[4] * y2) + f[7];
                c = f[2].mul_add(x2, f[5] * y2) + f[8];
                let s1 = 1.0 / a.mul_add(a, b * b);
                let d1 = x1.mul_add(a, y1 * b) + c;
                (d1 * d1 * s1).max(d2 * d2 * s2) as f32
            })
            .collect()
    }

    fn check_subset(&self, ms1: &[[f32; 2]], ms2: &[[f32; 2]]) -> bool {
        !have_collinear_points(ms1) && !have_collinear_points(ms2)
    }
}

/// cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, thr, conf) (maxIters 1000): (F, inlier mask), or None when OpenCV
/// returns no matrix. With exactly 7 points OpenCV may return up to 3 stacked matrices: the first is given.
pub fn find_fundamental_ransac(
    a: &[[f32; 2]],
    b: &[[f32; 2]],
    thr: f64,
    conf: f64,
) -> Option<(M3, Vec<bool>)> {
    assert_eq!(a.len(), b.len(), "find_fundamental_ransac: point counts differ");
    let npoints = a.len();
    if npoints < 7 {
        return None;
    }
    let cb = FmCallback;
    if npoints == 7 {
        return cb.run_kernel(a, b).first().map(|f| (*f, vec![true; 7]));
    }
    let thr = if thr <= 0.0 { 3.0 } else { thr };
    let conf = if !(f64::EPSILON..=1.0 - f64::EPSILON).contains(&conf) {
        0.99
    } else {
        conf
    };
    if npoints >= 15 {
        run_ransac(&cb, a, b, 7, thr, conf, 1000)
    } else {
        run_lmeds(&cb, a, b, 7, conf, 1000)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Points of a random 3D cloud seen by two cameras (focal 500 px).
    fn scene(n: usize, seed: u64) -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
        let mut rng = cvcore::Rng::new(seed);
        let (mut a, mut b) = (vec![], vec![]);
        let (ang, tx, tz): (f64, f64, f64) = (0.1, 0.3, 0.05);
        for _ in 0..n {
            let x = rng.uniform_f64(-2.0, 2.0);
            let y = rng.uniform_f64(-1.5, 1.5);
            let z = rng.uniform_f64(3.0, 8.0);
            a.push([(320.0 + 500.0 * x / z) as f32, (240.0 + 500.0 * y / z) as f32]);
            let x2 = ang.cos() * x + ang.sin() * z - tx;
            let z2 = -ang.sin() * x + ang.cos() * z - tz;
            b.push([(320.0 + 500.0 * x2 / z2) as f32, (240.0 + 500.0 * y / z2) as f32]);
        }
        (a, b)
    }

    #[test]
    fn seven_point_satisfies_the_epipolar_constraint() {
        let (a, b) = scene(7, 3);
        let fs = run_7point(&a, &b);
        assert!(!fs.is_empty());
        for f in fs {
            for (p, q) in a.iter().zip(&b) {
                let x1 = [p[0] as f64, p[1] as f64, 1.0];
                let x2 = [q[0] as f64, q[1] as f64, 1.0];
                let mut r = 0.0;
                for i in 0..3 {
                    for j in 0..3 {
                        r += x2[i] * f[i][j] * x1[j];
                    }
                }
                assert!(r.abs() < 1e-3, "{r}");
            }
        }
    }

    #[test]
    fn ransac_finds_the_inliers() {
        let (mut a, b) = scene(60, 7);
        // 10 outliers
        for (i, p) in a.iter_mut().enumerate().take(10) {
            p[0] += 40.0 + i as f32;
            p[1] -= 25.0;
        }
        let (_, mask) = find_fundamental_ransac(&a, &b, 2.0, 0.99).unwrap();
        assert!(mask[10..].iter().filter(|&&m| m).count() >= 48);
        assert!(mask[..10].iter().filter(|&&m| m).count() <= 2);
        // LMeDS below 15 points (its threshold comes from the median error: tiny on exact points)
        let (_, mask) = find_fundamental_ransac(&a[20..32], &b[20..32], 2.0, 0.99).unwrap();
        assert!(mask.iter().filter(|&&m| m).count() >= 7);
    }
}
