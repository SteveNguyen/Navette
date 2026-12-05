//! cv2.distanceTransform(src, DIST_L2, 5): the 5x5 chamfer distance, as OpenCV (distanceTransform_5x5: 16-bit
//! fixed-point weights 1, 1.4, 2.1969, a forward and a backward pass, then x 2^-16 to float).

/// cv2.distanceTransform(src, cv2.DIST_L2, 5) of a u8 image (rows x cols, row-major): per pixel, the distance
/// (pixels) to the nearest zero pixel.
pub fn distance_transform_l2_5(src: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(
        src.len(),
        rows * cols,
        "distance_transform: data is not rows x cols"
    );
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    // CV_FLT_TO_FIX(metric, 16) = cvRound(metric * 65536) in float
    let fix = |m: f32| (m * 65536.0).round_ties_even() as u32;
    let hv = fix(1.0);
    let diag = fix(1.4);
    let long = fix(2.1969);
    let dmax = u32::MAX - long;
    const B: usize = 2;
    let step = cols + 2 * B;
    let mut t = vec![dmax; (rows + 2 * B) * step];
    let at = |i: usize, j: usize| (i + B) * step + j + B;
    // forward pass
    for i in 0..rows {
        let r = at(i, 0);
        t[r - 1] = dmax;
        t[r - 2] = dmax;
        t[r + cols] = dmax;
        t[r + cols + 1] = dmax;
        let mut left = dmax;
        for j in 0..cols {
            let c = r + j;
            if src[i * cols + j] == 0 {
                t[c] = 0;
                left = 0;
                continue;
            }
            let (t1, t2) = (c - step, c - 2 * step);
            let m = [
                t[t2 - 1] + long,
                t[t2 + 1] + long,
                t[t1 - 2] + long,
                t[t1 - 1] + diag,
                t[t1] + hv,
                t[t1 + 1] + diag,
                t[t1 + 2] + long,
                left + hv,
            ]
            .into_iter()
            .min()
            .unwrap()
            .min(dmax);
            t[c] = m;
            left = m;
        }
    }
    // backward pass
    let scale = 1.0f32 / 65536.0;
    let mut out = vec![0f32; rows * cols];
    for i in (0..rows).rev() {
        let mut right = dmax;
        for j in (0..cols).rev() {
            let c = at(i, j);
            let mut t0 = t[c];
            if t0 > hv {
                let (b1, b2) = (c + step, c + 2 * step);
                for v in [
                    t[b2 + 1] + long,
                    t[b2 - 1] + long,
                    t[b1 + 2] + long,
                    t[b1 + 1] + diag,
                    t[b1] + hv,
                    t[b1 - 1] + diag,
                    t[b1 - 2] + long,
                    right + hv,
                ] {
                    t0 = t0.min(v);
                }
                t[c] = t0;
            }
            right = t[c];
        }
        for j in 0..cols {
            out[i * cols + j] = to_float(t[at(i, j)]) * scale;
        }
    }
    out
}

/// The fixed-point distance to float as OpenCV's vector path converts it (v_cvt_f32 of the u32 lanes).
fn to_float(v: u32) -> f32 {
    v as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_from_one_zero() {
        let (r, c) = (7, 9);
        let mut s = vec![1u8; r * c];
        s[3 * c + 4] = 0;
        let d = distance_transform_l2_5(&s, r, c);
        assert_eq!(d[3 * c + 4], 0.0);
        assert_eq!(d[3 * c + 5], 1.0);
        assert!((d[4 * c + 5] - 1.4).abs() < 1e-4);
        assert!((d[5 * c + 5] - 2.1969).abs() < 1e-4);
        assert_eq!(d[3 * c + 6], 2.0);
    }
}
