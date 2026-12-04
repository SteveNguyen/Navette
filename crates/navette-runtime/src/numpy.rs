//! The few numpy / Python math functions the runtime uses, with their semantics (ties, NaN, clamping), so
//! that the port computes what the Python computes.

/// `np.linalg.norm` of a 3-vector: sqrt(x . x), summed left to right.
pub fn norm3(x: &[f64; 3]) -> f64 {
    (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
}

/// `np.median` of finite values: the middle one, or the mean of the two middle ones ((a + b) / 2).
pub fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite values"));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// `np.interp(x, xp, fp)` for increasing xp (numpy's compiled_base.c, arr_interp): clamped at the ends, the
/// left sample's value at an exact sample time, else slope * (x - xp[j]) + fp[j] (and its NaN fallbacks).
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    assert!(n > 0 && fp.len() == n, "interp: empty or mismatched samples");
    let (lval, rval) = (fp[0], fp[n - 1]);
    if n == 1 {
        // numpy: x < xp[0] -> left, x > xp[0] -> right, else fp[0] (left == right here)
        return if x.is_nan() { x } else { fp[0] };
    }
    if x.is_nan() {
        return x;
    }
    // binary search: j such that xp[j] <= x < xp[j + 1]; -1 below, n above
    if x < xp[0] {
        return lval;
    }
    if x > xp[n - 1] {
        return rval;
    }
    let j = xp.partition_point(|&a| a <= x) - 1; // last index with xp[j] <= x
    if j == n - 1 {
        return fp[j];
    }
    if xp[j] == x {
        // avoid potential non-finite interpolation
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let mut r = slope * (x - xp[j]) + fp[j];
    if r.is_nan() {
        // if we get nan in one direction, try the other
        r = slope * (x - xp[j + 1]) + fp[j + 1];
        if r.is_nan() && fp[j] == fp[j + 1] {
            r = fp[j];
        }
    }
    r
}

/// Python's `math.remainder(x, y)`: x - n y, n the integer nearest x / y, ties to even. Exact.
pub fn remainder(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() || x.is_infinite() || y == 0.0 {
        return f64::NAN;
    }
    if y.is_infinite() {
        return x;
    }
    let y = y.abs();
    let r = x % y; // exact, sign of x, |r| < y
    let half = y / 2.0;
    let odd = || ((x - r) / y).round() % 2.0 != 0.0;
    if r.abs() > half || (r.abs() == half && odd()) {
        r - y.copysign(r)
    } else {
        r
    }
}

/// Python's `a % b` for floats (the result has the sign of b).
pub fn py_mod(a: f64, b: f64) -> f64 {
    let r = a % b;
    if r == 0.0 {
        0.0f64.copysign(b)
    } else if (r < 0.0) != (b < 0.0) {
        r + b
    } else {
        r
    }
}

/// (cos x, sin x) as Python's `math.cos` / `math.sin` (and numpy's) compute them: two separate libm calls.
/// Written plainly, LLVM merges a cos and a sin of the same angle into one sincos call (macOS:
/// `__sincos_stret`), which differs from the separate calls in the last bit for ~0.4% of angles (measured on
/// 8208 angles in [-3, 3]); the opaque copies of x keep the calls apart.
pub fn cos_sin(x: f64) -> (f64, f64) {
    (std::hint::black_box(x).cos(), std::hint::black_box(x).sin())
}

/// Python's `math.hypot(x, y)` (CPython 3.12+ `vector_norm`): not libm's hypot (`np.hypot`, Rust's
/// `f64::hypot`), which can differ in the last bit. Scaled by a power of two, the squares summed exactly
/// (double-length products and sums), then one Newton correction of the square root: correctly rounded in
/// practice.
pub fn py_hypot(x: f64, y: f64) -> f64 {
    let v = [x.abs(), y.abs()];
    let max = if v[1] > v[0] { v[1] } else { v[0] };
    if max.is_infinite() {
        return max;
    }
    if v[0].is_nan() || v[1].is_nan() {
        return f64::NAN;
    }
    if max == 0.0 {
        return max;
    }
    vector_norm(v, max)
}

fn vector_norm(mut v: [f64; 2], max: f64) -> f64 {
    // frexp(max): max = m 2^e, m in [0.5, 1)
    let max_e = frexp_exp(max);
    if max_e < -1023 {
        // ldexp(1.0, -max_e) would overflow: subnormals to normals first
        for x in v.iter_mut() {
            *x /= f64::MIN_POSITIVE;
        }
        return f64::MIN_POSITIVE * vector_norm(v, max / f64::MIN_POSITIVE);
    }
    let scale = ldexp1(-max_e);
    let (mut csum, mut frac1, mut frac2) = (1.0f64, 0.0f64, 0.0f64);
    // dl_mul: (x y, fma(x, y, -x y)); dl_fast_sum(a, b): (a + b, b - ((a + b) - a))
    for x in v {
        let x = x * scale;
        let (hi, lo) = (x * x, x.mul_add(x, -(x * x)));
        let s = csum + hi;
        let slo = hi - (s - csum);
        csum = s;
        frac1 += lo;
        frac2 += slo;
    }
    let mut h = (csum - 1.0 + (frac1 + frac2)).sqrt();
    let (hi, lo) = (-h * h, (-h).mul_add(h, -(-h * h)));
    let s = csum + hi;
    let slo = hi - (s - csum);
    csum = s;
    frac1 += lo;
    frac2 += slo;
    let x = csum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);
    h / scale
}

/// ldexp(1.0, k) for k in [-1074, 1023], exactly.
fn ldexp1(k: i32) -> f64 {
    if k >= -1022 {
        f64::from_bits(((k + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (k + 1074))
    }
}

/// The exponent e of frexp(x) = m 2^e, m in [0.5, 1), for x > 0 finite.
fn frexp_exp(x: f64) -> i32 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32;
    if e == 0 {
        // subnormal: normalise
        let m = bits & ((1u64 << 52) - 1);
        -1022 - (m.leading_zeros() as i32 - 12)
    } else {
        e - 1022
    }
}

/// `np.clip(x, lo, hi)` of a scalar.
pub fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// `R @ v` of a 3x3 (row-major) and a 3-vector, each row summed left to right.
pub fn matvec3(r: &[[f64; 3]; 3], v: &[f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

/// a . b of 3-vectors, left to right.
pub fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interp_clamps_and_hits_samples() {
        let xp = [0.0, 1.0, 2.0];
        let fp = [0.0, 10.0, 0.0];
        assert_eq!(interp(-1.0, &xp, &fp), 0.0);
        assert_eq!(interp(3.0, &xp, &fp), 0.0);
        assert_eq!(interp(1.0, &xp, &fp), 10.0);
        assert_eq!(interp(2.0, &xp, &fp), 0.0);
        assert_eq!(interp(0.5, &xp, &fp), 5.0);
        assert_eq!(interp(1.5, &xp, &fp), 5.0);
    }

    #[test]
    fn remainder_and_mod_as_python() {
        assert_eq!(remainder(3.0, 2.0), -1.0); // 1.5 -> 2 (even)
        assert_eq!(remainder(5.0, 2.0), 1.0); // 2.5 -> 2
        assert_eq!(remainder(-0.25, std::f64::consts::TAU), -0.25);
        assert_eq!(py_mod(-1.0, 360.0), 359.0);
        assert_eq!(py_mod(370.0, 360.0), 10.0);
        assert_eq!(median(&[3.0, 1.0, 2.0, 4.0]), 2.5);
    }

    #[test]
    fn hypot_as_python() {
        // values from CPython 3.12's math.hypot
        assert_eq!(py_hypot(3.0, 4.0), 5.0);
        assert_eq!(py_hypot(-0.0, 0.0), 0.0);
        assert_eq!(py_hypot(f64::INFINITY, f64::NAN), f64::INFINITY);
        assert!(py_hypot(1.0, f64::NAN).is_nan());
        assert_eq!(py_hypot(1e-310, 1e-310), 1.4142135623731e-310);
        assert_eq!(py_hypot(0.1, 0.2), 0.223606797749979);
        assert_eq!(py_hypot(1e308, 1e308), 1.4142135623730951e308);
    }
}
