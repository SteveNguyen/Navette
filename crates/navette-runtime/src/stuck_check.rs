//! Stuck: the wheels turn but the robot does not move. Port of `python/navette/runtime/stuck_check.py` (read
//! it for the measurements behind the thresholds).
//!
//! StuckCheck: while the base drives, the wheels' distance over the last WIN_S against the camera image
//! change over the same WIN_S (mean absolute difference of SIZE grey images, 0-255). Stuck when, of the last
//! N such checks with the wheels over MIN_M, at least N_OF changed less than THR. update_turn: a commanded
//! turn that does not happen.

use std::collections::VecDeque;

use crate::interfaces::Image;

pub const WIN_S: f64 = 1.0;
pub const MIN_M: f64 = 0.15;
pub const THR: f64 = 4.0;
pub const N: usize = 6;
pub const N_OF: usize = 5;
/// the grey image compared (w, h)
pub const SIZE: (usize, usize) = (32, 24);
pub const COOLDOWN_S: f64 = 3.0;
pub const TURN_CMD: f64 = 0.3;
pub const TURN_MEAS: f64 = 0.05;
pub const TURN_S: f64 = 3.0;

/// A small grey image (float32, SIZE), row-major.
pub type SmallGray = Vec<f32>;

/// OpenCV's BGR -> grey for 8-bit pictures (cv2.cvtColor COLOR_BGR2GRAY): fixed point, 15 bits,
/// Y = (B * 3735 + G * 19235 + R * 9798 + 16384) >> 15. These are the coefficients of the OpenCV the Python
/// runs with (opencv-python 5.1.0 in uv.lock: found to match it bit for bit on random pictures). OpenCV 4
/// used 14 bits (1868, 9617, 4899): about 0.3 % of the pixels one grey level apart.
pub fn bgr_to_gray(image: &Image) -> Vec<u8> {
    if image.channels == 1 {
        return image.data.clone();
    }
    image
        .data
        .chunks_exact(image.channels)
        .map(|p| ((p[0] as u32 * 3735 + p[1] as u32 * 19235 + p[2] as u32 * 9798 + (1 << 14)) >> 15) as u8)
        .collect()
}

/// cv2.resize(..., INTER_AREA) of an 8-bit grey picture to (dw, dh), shrinking: each output pixel the
/// area-weighted mean of the input pixels it covers, rounded to the nearest integer (OpenCV's general area
/// resize, which its integer-ratio fast path gives too up to its own rounding: within one grey level).
pub fn resize_area(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw.is_multiple_of(dw) && sh.is_multiple_of(dh) {
        // OpenCV's integer-ratio path (resizeAreaFast_): the block's integer sum times 1.f / area, in float
        // (f32), rounded half to even (saturate_cast). The general path below is a grey level off on a few
        // pixels of the 640x240 / 640x480 pictures (checked against opencv-python 5.1).
        let (kx, ky) = (sw / dw, sh / dh);
        let scale = 1.0f32 / (kx * ky) as f32;
        let mut out = Vec::with_capacity(dw * dh);
        for oy in 0..dh {
            for ox in 0..dw {
                let mut sum = 0u32;
                for r in oy * ky..(oy + 1) * ky {
                    for c in ox * kx..(ox + 1) * kx {
                        sum += src[r * sw + c] as u32;
                    }
                }
                out.push((sum as f32 * scale).round_ties_even().clamp(0.0, 255.0) as u8);
            }
        }
        return out;
    }
    let (sx, sy) = (sw as f64 / dw as f64, sh as f64 / dh as f64);
    // per output index, the (input index, weight) pairs along one axis
    let tab = |n_out: usize, scale: f64, n_in: usize| -> Vec<Vec<(usize, f64)>> {
        (0..n_out)
            .map(|o| {
                let f0 = o as f64 * scale;
                let f1 = f0 + scale;
                let mut v = Vec::new();
                let mut i = f0.floor() as usize;
                while (i as f64) < f1 && i < n_in {
                    let w = (f1.min(i as f64 + 1.0) - f0.max(i as f64)) / scale;
                    if w > 0.0 {
                        v.push((i, w));
                    }
                    i += 1;
                }
                v
            })
            .collect()
    };
    let (tx, ty) = (tab(dw, sx, sw), tab(dh, sy, sh));
    let mut out = Vec::with_capacity(dw * dh);
    for row in &ty {
        for col in &tx {
            let mut acc = 0.0;
            for &(r, wr) in row {
                for &(c, wc) in col {
                    acc += src[r * sw + c] as f64 * wr * wc;
                }
            }
            out.push(acc.round_ties_even().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

/// The SIZE grey image (float32) of a BGR frame, or None.
pub fn small_gray(image: Option<&Image>) -> Option<SmallGray> {
    let image = image?;
    let g = bgr_to_gray(image);
    let r = resize_area(&g, image.width, image.height, SIZE.0, SIZE.1);
    Some(r.into_iter().map(f32::from).collect())
}

#[derive(Clone, Debug)]
pub struct StuckCheck {
    /// (t, small grey image, wheel distance so far) of the last WIN_S + margin
    frames: VecDeque<(f64, SmallGray, f64)>,
    /// the last checks: image change below THR?
    checks: VecDeque<bool>,
    /// wheel distance driven (m)
    pub dist: f64,
    t_prev: Option<f64>,
    last_fire: f64,
    /// the last check's image change
    pub change: Option<f64>,
    turn_since: Option<f64>,
}

impl Default for StuckCheck {
    fn default() -> Self {
        Self::new()
    }
}

impl StuckCheck {
    pub fn new() -> Self {
        Self {
            frames: VecDeque::new(),
            checks: VecDeque::new(),
            dist: 0.0,
            t_prev: None,
            last_fire: f64::NEG_INFINITY,
            change: None,
            turn_since: None,
        }
    }

    /// One step: t (s), the wheels' speed (m/s, the odometry's v), this frame's small_gray (or None), whether
    /// the base drives. True when it fires.
    pub fn update(&mut self, t: f64, wheel_v: f64, image_small: Option<SmallGray>, driving: bool) -> bool {
        let image_small = match image_small {
            Some(i) if driving => i,
            _ => {
                self.frames.clear();
                self.checks.clear();
                self.t_prev = None;
                return false;
            }
        };
        if let Some(t_prev) = self.t_prev {
            self.dist += wheel_v.abs() * (t - t_prev).max(0.0);
        }
        self.t_prev = Some(t);
        self.frames.push_back((t, image_small, self.dist));
        while self.frames.len() > 1 && self.frames[1].0 <= t - WIN_S {
            self.frames.pop_front();
        }
        let (t0, img0, d0) = &self.frames[0];
        let (t0, d0) = (*t0, *d0);
        if t - t0 < WIN_S || t - t0 > WIN_S + 0.5 || self.dist - d0 < MIN_M {
            return false;
        }
        let cur = &self.frames.back().expect("pushed").1;
        // np.abs(image_small - img0).mean(): float32 differences, numpy's float32 mean (pairwise sum in
        // float32 blocks; the values are small integers, every partial sum is exact in f32 here)
        let sum: f32 = cur.iter().zip(img0).map(|(a, b)| (a - b).abs()).sum();
        let change = (sum / cur.len() as f32) as f64;
        self.change = Some(change);
        self.checks.push_back(change < THR);
        if self.checks.len() > N {
            self.checks.pop_front();
        }
        if self.checks.len() == N
            && self.checks.iter().filter(|c| **c).count() >= N_OF
            && t - self.last_fire >= COOLDOWN_S
        {
            self.last_fire = t;
            self.checks.clear();
            return true;
        }
        false
    }

    /// A turn that does not happen: commanded |w_cmd| >= TURN_CMD while the measured yaw rate stays under
    /// TURN_MEAS for TURN_S. True when it fires.
    pub fn update_turn(&mut self, t: f64, w_cmd: f64, w_meas: f64, driving: bool) -> bool {
        let turning = driving && w_cmd.abs() >= TURN_CMD;
        if !turning || w_meas.abs() >= TURN_MEAS {
            self.turn_since = None;
            return false;
        }
        let since = *self.turn_since.get_or_insert(t);
        if t - since >= TURN_S && t - self.last_fire >= COOLDOWN_S {
            self.last_fire = t;
            self.turn_since = None;
            return true;
        }
        false
    }
}
