//! FAST-9 (16-pixel circle) with non-max suppression, as OpenCV's FAST_t<16> (features/src/fast.cpp) with its
//! NEON score (fast_score.cpp: the largest threshold for which the pixel is still a corner, minus one).

use crate::image::Gray;

/// A FAST corner: position (pixels) and score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Corner {
    pub x: f32,
    pub y: f32,
    pub response: f32,
}

/// The circle of radius 3 (offsets16), (dx, dy).
const CIRCLE: [(i32, i32); 16] = [
    (0, 3),
    (1, 3),
    (2, 2),
    (3, 1),
    (3, 0),
    (3, -1),
    (2, -2),
    (1, -3),
    (0, -3),
    (-1, -3),
    (-2, -2),
    (-3, -1),
    (-3, 0),
    (-3, 1),
    (-2, 2),
    (-1, 3),
];

/// cv::FAST(img, threshold, nonmaxSuppression=true, TYPE_9_16): corners in OpenCV's order (rows, then columns).
pub fn fast9(img: &Gray, threshold: i32) -> Vec<Corner> {
    let (w, h) = (img.w, img.h);
    let t = threshold.clamp(0, 255);
    let mut out = Vec::new();
    if w < 7 || h < 7 {
        return out;
    }
    let px = |x: usize, y: usize, k: usize| -> i32 {
        let (dx, dy) = CIRCLE[k % 16];
        img.data[(y as i32 + dy) as usize * w + (x as i32 + dx) as usize] as i32
    };
    // score rows (0: not a corner), computed for rows 3..h-3
    let mut score = vec![0u8; w * h];
    let mut corners: Vec<Vec<usize>> = vec![Vec::new(); h];
    for y in 3..h - 3 {
        for x in 3..w - 3 {
            let v = img.data[y * w + x] as i32;
            // runs of 9 contiguous (circularly) pixels all brighter than v + t, or all darker than v - t
            let (mut cb, mut cd, mut corner) = (0, 0, false);
            for k in 0..25 {
                let p = px(x, y, k);
                cb = if p > v + t { cb + 1 } else { 0 };
                cd = if p < v - t { cd + 1 } else { 0 };
                if cb > 8 || cd > 8 {
                    corner = true;
                    break;
                }
            }
            if !corner {
                continue;
            }
            let d: [i32; 25] = std::array::from_fn(|k| v - px(x, y, k));
            let (mut q0, mut q1) = (-1000, 1000);
            for s in 0..16 {
                let run = &d[s..s + 9];
                q0 = q0.max(*run.iter().min().unwrap());
                q1 = q1.min(*run.iter().max().unwrap());
            }
            score[y * w + x] = (q0.max(-q1) - 1) as u8;
            corners[y].push(x);
        }
    }
    for y in 3..h - 3 {
        for &x in &corners[y] {
            let s = score[y * w + x];
            let keep = [
                (x - 1, y - 1),
                (x, y - 1),
                (x + 1, y - 1),
                (x - 1, y),
                (x + 1, y),
                (x - 1, y + 1),
                (x, y + 1),
                (x + 1, y + 1),
            ]
            .iter()
            .all(|&(nx, ny)| s > score[ny * w + nx]);
            if keep {
                out.push(Corner {
                    x: x as f32,
                    y: y as f32,
                    response: s as f32,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_isolated_bright_pixel_is_a_corner() {
        let (w, h) = (30, 30);
        let mut d = vec![20u8; w * h];
        d[12 * w + 17] = 200;
        let c = fast9(&Gray::new(w, h, d), 20);
        assert_eq!(
            c,
            vec![Corner {
                x: 17.0,
                y: 12.0,
                response: 179.0
            }]
        );
    }

    #[test]
    fn flat_image_has_no_corner() {
        assert!(fast9(&Gray::new(20, 20, vec![9; 400]), 10).is_empty());
    }
}
