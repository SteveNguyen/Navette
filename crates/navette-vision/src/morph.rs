//! cv2.dilate of f32 images with a rectangular kernel (XFeat's NMS).

/// cv2.dilate(src, np.ones((k, k), np.uint8)) of an f32 image (w x h, row-major), default border (the
/// default border value of a dilation is -inf: pixels outside the image do not count), anchor at the centre.
/// The maximum is exact whatever the order (no NaN in the input: OpenCV's vector max would differ there).
pub fn dilate_f32(src: &[f32], w: usize, h: usize, k: usize) -> Vec<f32> {
    assert_eq!(src.len(), w * h, "dilate_f32: data is not w x h");
    assert!(k >= 1);
    let a = (k / 2) as isize;
    let (wi, hi) = (w as isize, h as isize);
    // separable: rows, then columns
    let mut rows = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..wi {
            let (lo, hi_) = ((x - a).max(0), (x - a + k as isize - 1).min(wi - 1));
            let r = &src[y * w..(y + 1) * w];
            rows[y * w + x as usize] = r[lo as usize..=hi_ as usize]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, max);
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..hi {
        let (lo, hi_) = ((y - a).max(0), (y - a + k as isize - 1).min(hi - 1));
        for x in 0..w {
            out[y as usize * w + x] = (lo..=hi_)
                .map(|yy| rows[yy as usize * w + x])
                .fold(f32::NEG_INFINITY, max);
        }
    }
    out
}

fn max(a: f32, b: f32) -> f32 {
    if b > a {
        b
    } else {
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_peak_spreads_5x5() {
        let (w, h) = (9, 7);
        let mut s = vec![0f32; w * h];
        s[3 * w + 4] = 1.0;
        let d = dilate_f32(&s, w, h, 5);
        for y in 0..h {
            for x in 0..w {
                let inside = (1..=5).contains(&y) && (2..=6).contains(&x);
                assert_eq!(d[y * w + x], if inside { 1.0 } else { 0.0 });
            }
        }
    }

    #[test]
    fn borders_do_not_count() {
        let d = dilate_f32(&[-3.0, -2.0, -1.0], 3, 1, 5);
        assert_eq!(d, vec![-1.0, -1.0, -1.0]);
    }
}
