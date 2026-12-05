//! Ports of the OpenCV core routines the geometry estimators lean on: cv::RNG, the Jacobi eigen solver
//! (cv::eigen), the one-sided Jacobi SVD (cv::SVD / cv::SVDecomp), cv::solveCubic and the
//! LU solver (cv::solve(DECOMP_LU)). Written after OpenCV 5.1.0 (modules/core/src/lapack.cpp, matrix_decomp.cpp,
//! mathfuncs.cpp, include/opencv2/core/operations.hpp), statement for statement, so that the summation order
//! matches.
//!
//! The LAPACK HAL (the macOS wheels: Accelerate) only takes LU from 100 rows and SVD from 25, so these are what
//! OpenCV runs at our sizes. Products summed inside one C++ expression are written as fused multiply-adds, in
//! clang's order, as the wheels are compiled (-ffp-contract=on): see DIFFERENCES.md.

// Index loops and negated float comparisons on purpose: the code follows OpenCV's statement for statement (the
// same operations in the same order, NaN handled as OpenCV's comparisons handle it).
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

/// cv::RNG: the multiply-with-carry generator (a = 4164903690), 64-bit state.
#[derive(Clone, Debug)]
pub struct Rng {
    pub state: u64,
}

impl Rng {
    /// cv::RNG(seed): a zero seed becomes 0xffffffff.
    pub fn new(seed: u64) -> Rng {
        Rng {
            state: if seed != 0 { seed } else { 0xffff_ffff },
        }
    }

    /// RNG::next()
    pub fn next_u32(&mut self) -> u32 {
        self.state = (self.state as u32 as u64)
            .wrapping_mul(4_164_903_690)
            .wrapping_add(self.state >> 32);
        self.state as u32
    }

    /// RNG::uniform(int a, int b): a + next() % (b - a) (a when a == b).
    pub fn uniform_i32(&mut self, a: i32, b: i32) -> i32 {
        if a == b {
            a
        } else {
            (self.next_u32() % ((b - a) as u32)).wrapping_add(a as u32) as i32
        }
    }

    /// (double)rng: two draws, ((t << 32) | next) * 2^-64.
    pub fn next_f64(&mut self) -> f64 {
        let t = self.next_u32() as u64;
        let u = self.next_u32() as u64;
        ((t << 32) | u) as f64 * 5.421_010_862_427_522e-20
    }

    /// (float)rng: next * 2^-32 (in float).
    pub fn next_f32(&mut self) -> f32 {
        self.next_u32() as f32 * 2.328_306_4e-10_f32
    }

    /// RNG::uniform(double a, double b)
    pub fn uniform_f64(&mut self, a: f64, b: f64) -> f64 {
        self.next_f64() * (b - a) + a
    }
}

/// OpenCV's hypot (lapack.cpp), not libm's.
#[inline]
pub fn hypot(a: f64, b: f64) -> f64 {
    let a = a.abs();
    let b = b.abs();
    if a > b {
        let r = b / a;
        return a * r.mul_add(r, 1.0).sqrt();
    }
    if b > 0.0 {
        let r = a / b;
        return b * r.mul_add(r, 1.0).sqrt();
    }
    0.0
}

/// cvRound(double): round half to even (lrint in the default rounding mode).
#[inline]
pub fn cv_round(x: f64) -> i32 {
    x.round_ties_even() as i32
}

/// cv::eigen of a symmetric n x n matrix (row-major), OpenCV's Jacobi rotation method (JacobiImpl_): the
/// eigenvalues in descending order and the eigenvectors as the rows of the second result.
pub fn eigen_sym(src: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = src.to_vec();
    let mut w = vec![0.0; n];
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let eps = f64::EPSILON;
    let max_iters = n * n * 30;
    let mut ind_r = vec![0usize; n];
    let mut ind_c = vec![0usize; n];
    for k in 0..n {
        w[k] = a[(n + 1) * k];
        if k + 1 < n {
            let mut m = k + 1;
            let mut mv = a[n * k + m].abs();
            for i in k + 2..n {
                let val = a[n * k + i].abs();
                if mv < val {
                    mv = val;
                    m = i;
                }
            }
            ind_r[k] = m;
        }
        if k > 0 {
            let mut m = 0;
            let mut mv = a[k].abs();
            for i in 1..k {
                let val = a[n * i + k].abs();
                if mv < val {
                    mv = val;
                    m = i;
                }
            }
            ind_c[k] = m;
        }
    }
    if n > 1 {
        for _ in 0..max_iters {
            // find the index (k, l) of the pivot p
            let mut k = 0;
            let mut mv = a[ind_r[0]].abs();
            for i in 1..n - 1 {
                let val = a[n * i + ind_r[i]].abs();
                if mv < val {
                    mv = val;
                    k = i;
                }
            }
            let mut l = ind_r[k];
            for i in 1..n {
                let val = a[n * ind_c[i] + i].abs();
                if mv < val {
                    mv = val;
                    k = ind_c[i];
                    l = i;
                }
            }
            let p = a[n * k + l];
            if p.abs() <= eps {
                break;
            }
            let y = (w[l] - w[k]) * 0.5;
            let mut t = y.abs() + hypot(p, y);
            let mut s = hypot(p, t);
            let c = t / s;
            s = p / s;
            t = (p / t) * p;
            if y < 0.0 {
                s = -s;
                t = -t;
            }
            a[n * k + l] = 0.0;
            w[k] -= t;
            w[l] += t;
            let rot = |x: &mut [f64], i0: usize, i1: usize| {
                let a0 = x[i0];
                let b0 = x[i1];
                x[i0] = a0.mul_add(c, -(b0 * s));
                x[i1] = a0.mul_add(s, b0 * c);
            };
            for i in 0..k {
                rot(&mut a, n * i + k, n * i + l);
            }
            for i in k + 1..l {
                rot(&mut a, n * k + i, n * i + l);
            }
            for i in l + 1..n {
                rot(&mut a, n * k + i, n * l + i);
            }
            for i in 0..n {
                rot(&mut v, n * k + i, n * l + i);
            }
            for idx in [k, l] {
                if idx + 1 < n {
                    let mut m = idx + 1;
                    let mut mv = a[n * idx + m].abs();
                    for i in idx + 2..n {
                        let val = a[n * idx + i].abs();
                        if mv < val {
                            mv = val;
                            m = i;
                        }
                    }
                    ind_r[idx] = m;
                }
                if idx > 0 {
                    let mut m = 0;
                    let mut mv = a[idx].abs();
                    for i in 1..idx {
                        let val = a[n * i + idx].abs();
                        if mv < val {
                            mv = val;
                            m = i;
                        }
                    }
                    ind_c[idx] = m;
                }
            }
        }
    }
    // sort the eigenvalues and eigenvectors (descending)
    for k in 0..n.saturating_sub(1) {
        let mut m = k;
        for i in k + 1..n {
            if w[m] < w[i] {
                m = i;
            }
        }
        if k != m {
            w.swap(m, k);
            for i in 0..n {
                v.swap(n * m + i, n * k + i);
            }
        }
    }
    (w, v)
}

/// JacobiSVDImpl_ for double (minval DBL_MIN, eps 10 DBL_EPSILON). `at`: `rows` rows of length m (row-major,
/// rows >= max(n, n1)); its first n rows are the input (A transposed). On return the rows of `at` are the left
/// singular vectors (completed to n1 with random orthogonal ones, as OpenCV), `vt` (n x n) the right ones.
fn jacobi_svd(at: &mut [f64], m: usize, n: usize, n1: usize, mut vt: Option<&mut [f64]>) -> Vec<f64> {
    let minval = f64::MIN_POSITIVE;
    let eps = f64::EPSILON * 10.0;
    let mut w = vec![0.0f64; n];
    let max_iter = m.max(30);
    for i in 0..n {
        let mut sd = 0.0;
        for k in 0..m {
            let t = at[i * m + k];
            sd = t.mul_add(t, sd);
        }
        w[i] = sd;
        if let Some(vt) = vt.as_deref_mut() {
            for k in 0..n {
                vt[i * n + k] = 0.0;
            }
            vt[i * n + i] = 1.0;
        }
    }
    for _ in 0..max_iter {
        let mut changed = false;
        for i in 0..n.saturating_sub(1) {
            for j in i + 1..n {
                let (mut a, mut b) = (w[i], w[j]);
                let mut p = 0.0;
                for k in 0..m {
                    p = at[i * m + k].mul_add(at[j * m + k], p);
                }
                if p.abs() <= eps * (a * b).sqrt() {
                    continue;
                }
                p *= 2.0;
                let beta = a - b;
                let gamma = hypot(p, beta);
                let (c, s);
                if beta < 0.0 {
                    let delta = (gamma - beta) * 0.5;
                    s = (delta / gamma).sqrt();
                    c = p / (gamma * s * 2.0);
                } else {
                    c = ((gamma + beta) / (gamma * 2.0)).sqrt();
                    s = p / (gamma * c * 2.0);
                }
                a = 0.0;
                b = 0.0;
                for k in 0..m {
                    let ai = at[i * m + k];
                    let aj = at[j * m + k];
                    let t0 = c.mul_add(ai, s * aj);
                    let t1 = (-s).mul_add(ai, c * aj);
                    at[i * m + k] = t0;
                    at[j * m + k] = t1;
                    a = t0.mul_add(t0, a);
                    b = t1.mul_add(t1, b);
                }
                w[i] = a;
                w[j] = b;
                changed = true;
                if let Some(vt) = vt.as_deref_mut() {
                    for k in 0..n {
                        let vi = vt[i * n + k];
                        let vj = vt[j * n + k];
                        vt[i * n + k] = vi.mul_add(c, vj * s);
                        vt[j * n + k] = vi.mul_add(-s, vj * c);
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    for i in 0..n {
        let mut sd = 0.0;
        for k in 0..m {
            let t = at[i * m + k];
            sd = t.mul_add(t, sd);
        }
        w[i] = sd.sqrt();
    }
    for i in 0..n.saturating_sub(1) {
        let mut j = i;
        for k in i + 1..n {
            if w[j] < w[k] {
                j = k;
            }
        }
        if i != j {
            w.swap(i, j);
            if let Some(vt) = vt.as_deref_mut() {
                for k in 0..m {
                    at.swap(i * m + k, j * m + k);
                }
                for k in 0..n {
                    vt.swap(i * n + k, j * n + k);
                }
            }
        }
    }
    if vt.is_none() {
        return w;
    }
    let mut rng = Rng::new(0x1234_5678);
    for i in 0..n1 {
        let mut sd = if i < n { w[i] } else { 0.0 };
        let mut ii = 0;
        while ii < 100 && sd <= minval {
            // a zero singular value: a random vector, orthogonalised against the previous left singular
            // vectors, then normalised
            let val0 = 1.0 / m as f64;
            for k in 0..m {
                at[i * m + k] = if rng.next_u32() & 256 != 0 { val0 } else { -val0 };
            }
            for _ in 0..2 {
                for j in 0..i {
                    sd = 0.0;
                    for k in 0..m {
                        sd = at[i * m + k].mul_add(at[j * m + k], sd);
                    }
                    let mut asum = 0.0;
                    for k in 0..m {
                        let t = (-sd).mul_add(at[j * m + k], at[i * m + k]);
                        at[i * m + k] = t;
                        asum += t.abs();
                    }
                    asum = if asum > eps * 100.0 { 1.0 / asum } else { 0.0 };
                    for k in 0..m {
                        at[i * m + k] *= asum;
                    }
                }
            }
            sd = 0.0;
            for k in 0..m {
                let t = at[i * m + k];
                sd = t.mul_add(t, sd);
            }
            sd = sd.sqrt();
            ii += 1;
        }
        let s = if sd > minval { 1.0 / sd } else { 0.0 };
        for k in 0..m {
            at[i * m + k] *= s;
        }
    }
    w
}

/// The result of [`svd`]: singular values (descending), U (rows x ucols, row-major), Vt (vrows x cols).
pub struct Svd {
    pub w: Vec<f64>,
    pub u: Vec<f64>,
    pub ucols: usize,
    pub vt: Vec<f64>,
    pub vrows: usize,
}

/// cv::SVD::compute / cv::SVDecomp of an m x n matrix (row-major), OpenCV's own Jacobi path; `full_uv`:
/// SVD::FULL_UV.
pub fn svd(src: &[f64], m0: usize, n0: usize, full_uv: bool) -> Svd {
    let (mut m, mut n) = (m0, n0);
    let at_ = m < n;
    if at_ {
        std::mem::swap(&mut m, &mut n);
    }
    let urows = if full_uv { m } else { n };
    // temp_a (n x m) and temp_u (urows x m) share their buffer
    let mut buf = vec![0.0; urows.max(n) * m];
    if !at_ {
        // transpose src (m x n) into n x m
        for i in 0..m {
            for j in 0..n {
                buf[j * m + i] = src[i * n + j];
            }
        }
    } else {
        buf[..n * m].copy_from_slice(&src[..n * m]);
    }
    let mut tv = vec![0.0; n * n];
    let w = jacobi_svd(&mut buf, m, n, urows, Some(&mut tv));
    let temp_u = &buf[..urows * m];
    if !at_ {
        // U = temp_u^T (m x urows), Vt = temp_v (n x n)
        let mut u = vec![0.0; m * urows];
        for i in 0..urows {
            for j in 0..m {
                u[j * urows + i] = temp_u[i * m + j];
            }
        }
        Svd {
            w,
            u,
            ucols: urows,
            vt: tv,
            vrows: n,
        }
    } else {
        // U = temp_v^T (n x n), Vt = temp_u (urows x m)
        let mut u = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                u[j * n + i] = tv[i * n + j];
            }
        }
        Svd {
            w,
            u,
            ucols: n,
            vt: temp_u.to_vec(),
            vrows: urows,
        }
    }
}

/// The singular values only (SVD::compute(a, w)).
pub fn singular_values(src: &[f64], m0: usize, n0: usize) -> Vec<f64> {
    let (mut m, mut n) = (m0, n0);
    let at_ = m < n;
    if at_ {
        std::mem::swap(&mut m, &mut n);
    }
    let mut buf = vec![0.0; n * m];
    if !at_ {
        for i in 0..m {
            for j in 0..n {
                buf[j * m + i] = src[i * n + j];
            }
        }
    } else {
        buf.copy_from_slice(&src[..n * m]);
    }
    jacobi_svd(&mut buf, m, n, 0, None)
}

/// cv::solve(A, b, x, DECOMP_SVD) for a square n x n A and one right-hand side (OpenCV's solve always succeeds
/// on this path: a singular A gives the least-norm solution).
pub fn solve_svd(a: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let s = svd(a, n, n, false);
    // SVBkSb: x = V diag(1/w) U^T b, singular values <= sum(w) * 2 DBL_EPSILON dropped
    let mut threshold = 0.0;
    for i in 0..n {
        threshold += s.w[i];
    }
    threshold *= f64::EPSILON * 2.0;
    let mut x = vec![0.0; n];
    for i in 0..n {
        let wi = s.w[i];
        if wi.abs() <= threshold {
            continue;
        }
        let wi = 1.0 / wi;
        let mut sum = 0.0;
        for j in 0..n {
            sum = s.u[j * s.ucols + i].mul_add(b[j], sum);
        }
        sum *= wi;
        for j in 0..n {
            x[j] = sum.mul_add(s.vt[i * n + j], x[j]);
        }
    }
    x
}

/// cv::solve(A, B, X, DECOMP_LU): A n x n, B n x nb (row-major); None when singular (LUImpl, eps 100 DBL_EPSILON).
pub fn solve_lu(a: &[f64], n: usize, b: &[f64], nb: usize) -> Option<Vec<f64>> {
    let mut a = a.to_vec();
    let mut b = b.to_vec();
    let eps = f64::EPSILON * 100.0;
    for i in 0..n {
        let mut k = i;
        for j in i + 1..n {
            if a[j * n + i].abs() > a[k * n + i].abs() {
                k = j;
            }
        }
        if a[k * n + i].abs() < eps {
            return None;
        }
        if k != i {
            for j in i..n {
                a.swap(i * n + j, k * n + j);
            }
            for j in 0..nb {
                b.swap(i * nb + j, k * nb + j);
            }
        }
        let d = -1.0 / a[i * n + i];
        for j in i + 1..n {
            let alpha = a[j * n + i] * d;
            for k in i + 1..n {
                a[j * n + k] = alpha.mul_add(a[i * n + k], a[j * n + k]);
            }
            for k in 0..nb {
                b[j * nb + k] = alpha.mul_add(b[i * nb + k], b[j * nb + k]);
            }
        }
    }
    for i in (0..n).rev() {
        for j in 0..nb {
            let mut s = b[i * nb + j];
            for k in i + 1..n {
                s = (-a[i * n + k]).mul_add(b[k * nb + j], s);
            }
            b[i * nb + j] = s / a[i * n + i];
        }
    }
    Some(b)
}

/// cv::solveCubic with 4 coefficients (a0 x^3 + a1 x^2 + a2 x + a3): (number of roots, roots); -1: every x.
pub fn solve_cubic(c: [f64; 4]) -> (i32, [f64; 3]) {
    let (mut a0, mut a1, mut a2, mut a3) = (c[0], c[1], c[2], c[3]);
    let (mut x0, mut x1, mut x2) = (0.0, 0.0, 0.0);
    let mut n = 0;
    let max_coeff = a0.abs().max(a1.abs()).max(a2.abs()).max(a3.abs());
    let eps = f64::EPSILON;
    if max_coeff < eps {
        return (-1, [0.0; 3]);
    }
    if a0.abs() < eps * max_coeff {
        if a1.abs() < eps * max_coeff {
            if a2.abs() < eps * max_coeff {
                n = if a3.abs() < eps * max_coeff { -1 } else { 0 };
            } else {
                x0 = -a3 / a2;
                n = 1;
            }
        } else {
            let mut d = a2.mul_add(a2, -(4.0 * a1 * a3));
            if d >= 0.0 {
                d = d.sqrt();
                let q1 = (-a2 + d) * 0.5;
                let q2 = (a2 + d) * -0.5;
                if q1.abs() > q2.abs() {
                    x0 = q1 / a1;
                    x1 = a3 / q1;
                } else {
                    x0 = q2 / a1;
                    x1 = a3 / q2;
                }
                n = if d > 0.0 { 2 } else { 1 };
            }
        }
    } else {
        let scale = 1.0 / max_coeff;
        a0 *= scale;
        a1 *= scale;
        a2 *= scale;
        a3 *= scale;
        a0 = 1.0 / a0;
        a1 *= a0;
        a2 *= a0;
        a3 *= a0;
        let q = a1.mul_add(a1, -(3.0 * a2)) * (1.0 / 9.0);
        let r = a1.mul_add((2.0 * a1).mul_add(a1, -(9.0 * a2)), 27.0 * a3) * (1.0 / 54.0);
        let qcubed = q * q * q;
        let in1 = a2.mul_add(a2, -(4.0 * a1 * a3));
        let in2 = (9.0 * a1).mul_add(a3, -(2.0 * a2 * a2));
        let mut d = (-(27.0 * a3)).mul_add(a3, (a1 * a1).mul_add(in1, 2.0 * a2 * in2)) * (1.0 / 108.0);
        if d > 0.0 {
            let theta = (r / qcubed.sqrt()).acos();
            let sqrt_q = q.sqrt();
            let t0 = -2.0 * sqrt_q;
            let t1 = theta * (1.0 / 3.0);
            let t2 = a1 * (1.0 / 3.0);
            x0 = t0.mul_add(t1.cos(), -t2);
            x1 = t0.mul_add((t1 + (2.0 * std::f64::consts::PI / 3.0)).cos(), -t2);
            x2 = t0.mul_add((t1 + (4.0 * std::f64::consts::PI / 3.0)).cos(), -t2);
            n = 3;
        } else if d == 0.0 {
            x0 = (-2.0f64).mul_add(r.cbrt(), -(a1 / 3.0));
            x1 = r.cbrt() - a1 / 3.0;
            x2 = 0.0;
            n = if x0 == x1 { 1 } else { 2 };
            x1 = if x0 == x1 { 0.0 } else { x1 };
        } else {
            d = (-d).sqrt();
            let mut e = (d + r.abs()).cbrt();
            if r > 0.0 {
                e = -e;
            }
            x0 = (-a1).mul_add(1.0 / 3.0, e + q / e);
            n = 1;
        }
    }
    (n, [x0, x1, x2])
}

/// 3 x 3 helpers (row-major [[f64; 3]; 3]). `mul3` is Matx's product (`s += a * b` from 0, contracted); Mat
/// products go through [`gemm3`].
pub type M3 = [[f64; 3]; 3];

pub fn mul3(a: &M3, b: &M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s = a[i][k].mul_add(b[k][j], s);
            }
            c[i][j] = s;
        }
    }
    c
}

/// cv::gemm(A, B) of two 3 x 3 Mat (MatExpr `a * b`): gemmImpl's unrolled 3 x 3 case,
/// `a0 * b0 + a1 * b1 + a2 * b2` contracted (not Matx's order).
pub fn gemm3(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| a[i][2].mul_add(b[2][j], a[i][0].mul_add(b[0][j], a[i][1] * b[1][j])))
    })
}

/// cv::gemm(A, B, GEMM_2_T) of two 3 x 3 Mat (MatExpr `a * b.t()`): GEMMSingleMul's NEON dot product (two
/// lanes, added, then a contracted tail).
pub fn gemm3_bt(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| a[i][2].mul_add(b[j][2], a[i][0] * b[j][0] + a[i][1] * b[j][1]))
    })
}

pub fn transpose3(a: &M3) -> M3 {
    let mut t = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            t[i][j] = a[j][i];
        }
    }
    t
}

pub fn det3(a: &M3) -> f64 {
    // cv::determinant(Matx33d): Matx_DetOp for 3 x 3
    let m0 = a[1][1].mul_add(a[2][2], -(a[2][1] * a[1][2]));
    let m1 = a[1][0].mul_add(a[2][2], -(a[2][0] * a[1][2]));
    let m2 = a[1][0].mul_add(a[2][1], -(a[2][0] * a[1][1]));
    a[0][2].mul_add(m2, a[0][0].mul_add(m0, -(a[0][1] * m1)))
}

/// Matx33d::inv() (DECOMP_LU, the explicit 3 x 3 formula); the zero matrix when singular, as OpenCV.
pub fn inv3(a: &M3) -> M3 {
    let mut d = det3(a);
    if d == 0.0 {
        return [[0.0; 3]; 3];
    }
    d = 1.0 / d;
    [
        [
            a[1][1].mul_add(a[2][2], -(a[1][2] * a[2][1])) * d,
            a[0][2].mul_add(a[2][1], -(a[0][1] * a[2][2])) * d,
            a[0][1].mul_add(a[1][2], -(a[0][2] * a[1][1])) * d,
        ],
        [
            a[1][2].mul_add(a[2][0], -(a[1][0] * a[2][2])) * d,
            a[0][0].mul_add(a[2][2], -(a[0][2] * a[2][0])) * d,
            a[0][2].mul_add(a[1][0], -(a[0][0] * a[1][2])) * d,
        ],
        [
            a[1][0].mul_add(a[2][1], -(a[1][1] * a[2][0])) * d,
            a[0][1].mul_add(a[2][0], -(a[0][0] * a[2][1])) * d,
            a[0][0].mul_add(a[1][1], -(a[0][1] * a[1][0])) * d,
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_matches_opencv() {
        // cv2.setRNGSeed(0); then theRNG() starts at 0xffffffff
        let mut r = Rng::new(0);
        assert_eq!(r.state, 0xffff_ffff);
        let a = r.next_u32();
        // state = 0xffffffff * 4164903690 + 0
        assert_eq!(a as u64, (0xffff_ffffu64 * 4_164_903_690) & 0xffff_ffff);
        let mut r = Rng::new(u64::MAX);
        let x = r.uniform_i32(0, 10);
        assert!((0..10).contains(&x));
    }

    #[test]
    fn eigen_and_svd_reconstruct() {
        let a = [4.0, 1.0, 2.0, 1.0, 3.0, 0.5, 2.0, 0.5, 5.0];
        let (w, v) = eigen_sym(&a, 3);
        assert!(w[0] >= w[1] && w[1] >= w[2]);
        for k in 0..3 {
            for i in 0..3 {
                let mut av = 0.0;
                for j in 0..3 {
                    av += a[i * 3 + j] * v[k * 3 + j];
                }
                assert!((av - w[k] * v[k * 3 + i]).abs() < 1e-12);
            }
        }
        let m = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 1.0, 0.0, 2.0];
        let s = svd(&m, 4, 3, false);
        for i in 0..4 {
            for j in 0..3 {
                let mut r = 0.0;
                for k in 0..3 {
                    r += s.u[i * s.ucols + k] * s.w[k] * s.vt[k * 3 + j];
                }
                assert!((r - m[i * 3 + j]).abs() < 1e-12);
            }
        }
        // a wide matrix, full V: the completed rows are orthonormal
        let s = svd(&m, 3, 4, true);
        assert_eq!(s.vrows, 4);
        for i in 0..4 {
            for j in 0..4 {
                let d: f64 = (0..4).map(|k| s.vt[i * 4 + k] * s.vt[j * 4 + k]).sum();
                assert!((d - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn cubic_roots() {
        // (x - 1)(x - 2)(x - 3) = x^3 - 6x^2 + 11x - 6
        let (n, r) = solve_cubic([1.0, -6.0, 11.0, -6.0]);
        assert_eq!(n, 3);
        let mut r = r.to_vec();
        r.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (x, e) in r.iter().zip([1.0, 2.0, 3.0]) {
            assert!((x - e).abs() < 1e-9);
        }
    }

    #[test]
    fn lu_solves() {
        let a = [2.0, 1.0, 1.0, 3.0];
        let x = solve_lu(&a, 2, &[3.0, 5.0], 1).unwrap();
        assert!((x[0] - 0.8).abs() < 1e-12 && (x[1] - 1.4).abs() < 1e-12);
        let x = solve_svd(&a, 2, &[3.0, 5.0]);
        assert!((x[0] - 0.8).abs() < 1e-12 && (x[1] - 1.4).abs() < 1e-12);
    }
}
