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
}
