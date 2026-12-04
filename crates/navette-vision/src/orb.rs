//! cv2.ORB_create(...).detectAndCompute: FAST + Harris + intensity-centroid orientation + rotated BRIEF, per
//! pyramid level, ported from OpenCV 5.1's features/src/orb.cpp step by step:
//!
//! - the pyramid: level 0 is the image, level k the previous level resized (INTER_LINEAR_EXACT) to
//!   round(size / scale_factor^k), each with a 32-pixel BORDER_REFLECT_101 border;
//! - per level: FAST-9 with non-max suppression, KeyPointsFilter::runByImageBorder(edge_threshold),
//!   retainBest(2 n_level) by FAST score; then the Harris response (7 x 7, k 0.04) of all, retainBest(n_level)
//!   per level by Harris; the intensity-centroid angle (fastAtan2); positions scaled to level 0;
//! - descriptors on the pyramid blurred by GaussianBlur(7 x 7, sigma 2) (in place on the pyramid's sub-images:
//!   OpenCV's float separable filter, not its fixed-point one), 256 point pairs of bit_pattern_31_ rotated by the
//!   angle.
//!
//! The output order is OpenCV's: per level, the order std::nth_element leaves (libc++ on macOS, libstdc++ on
//! Linux: `stl::Stl::native()`). The floating-point expressions follow what the compilers of the opencv-python
//! wheels emit (fused multiply-adds where clang / GCC contract them); see DIFFERENCES.md.

mod fast;
mod pattern;
pub mod stl;

use crate::image::Gray;
pub use fast::{fast9, Corner};
use stl::Stl;

/// A keypoint position (x, y), image pixels (cv2.KeyPoint.pt).
pub type Kp = [f32; 2];
/// An ORB descriptor (32 bytes, WTA_K 2).
pub type Desc = [u8; 32];

/// cv2.ORB_create's parameters (OpenCV's defaults by Default).
#[derive(Clone, Debug, PartialEq)]
pub struct OrbParams {
    pub n_features: usize,
    pub scale_factor: f32,
    pub n_levels: usize,
    pub edge_threshold: i32,
    pub first_level: i32,
    pub wta_k: i32,
    pub patch_size: i32,
    pub fast_threshold: i32,
}

impl Default for OrbParams {
    fn default() -> Self {
        Self {
            n_features: 500,
            scale_factor: 1.2,
            n_levels: 8,
            edge_threshold: 31,
            first_level: 0,
            wta_k: 2,
            patch_size: 31,
            fast_threshold: 20,
        }
    }
}

/// A keypoint with everything cv2.KeyPoint carries, and its descriptor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyPoint {
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub angle: f32,
    pub response: f32,
    pub octave: i32,
    pub desc: Desc,
}

/// orb.detectAndCompute(img, None) (Harris score): keypoints in OpenCV's output order and their descriptors.
pub fn detect_and_compute(img: &Gray, p: &OrbParams) -> (Vec<Kp>, Vec<Desc>) {
    let kps = detect_and_compute_full(img, p);
    (
        kps.iter().map(|k| [k.x, k.y]).collect(),
        kps.iter().map(|k| k.desc).collect(),
    )
}

/// detect_and_compute with the keypoints' size, angle, response and octave (cv2.KeyPoint).
pub fn detect_and_compute_full(img: &Gray, p: &OrbParams) -> Vec<KeyPoint> {
    detect_and_compute_with(img, p, Stl::native())
}

/// detect_and_compute_full following a given C++ standard library's nth_element (the keypoints' order).
pub fn detect_and_compute_with(img: &Gray, p: &OrbParams, stl: Stl) -> Vec<KeyPoint> {
    assert!(p.wta_k == 2, "ORB: only WTA_K 2 is ported");
    assert!(
        p.patch_size == 31,
        "ORB: only patch size 31 (bit_pattern_31_) is ported"
    );
    assert!(p.first_level == 0, "ORB: only first_level 0 is ported");
    assert!(p.scale_factor > 1.0 && p.n_levels > 0);
    if img.w == 0 || img.h == 0 {
        return Vec::new();
    }
    const HARRIS_BLOCK_SIZE: i32 = 9;
    let half_patch = p.patch_size / 2;
    let desc_patch = (half_patch as f64 * 2f64.sqrt()).ceil() as i32;
    let border = p.edge_threshold.max(desc_patch.max(HARRIS_BLOCK_SIZE / 2)) + 1;

    // the pyramid (unblurred), with the level scales; ORB stores scaleFactor (a float) as a double
    let sf = p.scale_factor as f64;
    let mut levels: Vec<Level> = Vec::with_capacity(p.n_levels);
    let mut scales = Vec::with_capacity(p.n_levels);
    for level in 0..p.n_levels {
        let scale = sf.powf(level as f64) as f32;
        scales.push(scale);
        let inv = 1.0f32 / scale;
        let w = (img.w as f32 * inv).round_ties_even() as usize;
        let h = (img.h as f32 * inv).round_ties_even() as usize;
        let data = if level == 0 {
            img.data.clone()
        } else {
            let prev = &levels[level - 1];
            if w == 0 || h == 0 || prev.w == 0 || prev.h == 0 {
                vec![0; w * h]
            } else {
                crate::resize::linear_exact(&prev.data, prev.w, prev.h, 1, w, h)
            }
        };
        levels.push(Level::new(w, h, data, border as usize));
    }

    let mut kps = compute_keypoints(&levels, &scales, p, stl);
    if kps.is_empty() {
        return kps;
    }
    // descriptors on the blurred pyramid
    let blurred: Vec<Level> = levels
        .iter()
        .map(|l| Level::new(l.w, l.h, gaussian_blur_7x7_s2_raw(l), l.border))
        .collect();
    for k in kps.iter_mut() {
        let lvl = &blurred[k.octave as usize];
        k.desc = descriptor(lvl, scales[k.octave as usize], k);
    }
    kps
}

/// A pyramid level and its BORDER_REFLECT_101 border (so that reads around a pixel need no bound checks).
struct Level {
    w: usize,
    h: usize,
    border: usize,
    /// the level's pixels (w x h)
    data: Vec<u8>,
    /// with the border: (w + 2 border) x (h + 2 border)
    ext: Vec<u8>,
}

impl Level {
    fn new(w: usize, h: usize, data: Vec<u8>, border: usize) -> Self {
        let (ew, eh) = (w + 2 * border, h + 2 * border);
        let mut ext = vec![0u8; ew * eh];
        if w > 0 && h > 0 {
            for ey in 0..eh {
                let y = reflect101(ey as i64 - border as i64, h);
                for ex in 0..ew {
                    let x = reflect101(ex as i64 - border as i64, w);
                    ext[ey * ew + ex] = data[y * w + x];
                }
            }
        }
        Self {
            w,
            h,
            border,
            data,
            ext,
        }
    }
    fn stride(&self) -> usize {
        self.w + 2 * self.border
    }
    /// index in `ext` of the level pixel (x, y) (may lie in the border)
    fn at(&self, x: i32, y: i32) -> usize {
        ((y + self.border as i32) as usize) * self.stride() + (x + self.border as i32) as usize
    }
}

/// OpenCV's borderInterpolate for BORDER_REFLECT_101.
fn reflect101(mut p: i64, len: usize) -> usize {
    let len = len as i64;
    if len == 1 {
        return 0;
    }
    while p < 0 || p >= len {
        if p < 0 {
            p = -p;
        } else {
            p = 2 * len - 2 - p;
        }
    }
    p as usize
}

fn compute_keypoints(levels: &[Level], scales: &[f32], p: &OrbParams, stl: Stl) -> Vec<KeyPoint> {
    let nlevels = levels.len();
    // features per level
    let factor = (1.0 / p.scale_factor as f64) as f32;
    let mut ndesired =
        p.n_features as f32 * (1.0 - factor) / (1.0 - (factor as f64).powf(nlevels as f64) as f32);
    let mut per_level = vec![0usize; nlevels];
    let mut sum = 0usize;
    for n in per_level.iter_mut().take(nlevels - 1) {
        *n = ndesired.round_ties_even().max(0.0) as usize;
        sum += *n;
        ndesired *= factor;
    }
    per_level[nlevels - 1] = p.n_features.saturating_sub(sum);

    // the circular patch's row ends
    let half_patch = p.patch_size / 2;
    let mut umax = vec![0i32; half_patch as usize + 2];
    let vmax = (half_patch as f32 * 2f32.sqrt() / 2.0 + 1.0).floor() as i32;
    let vmin = (half_patch as f32 * 2f32.sqrt() / 2.0).ceil() as i32;
    for v in 0..=vmax {
        umax[v as usize] =
            ((half_patch as f64 * half_patch as f64 - (v * v) as f64).sqrt()).round_ties_even() as i32;
    }
    let mut v0 = 0usize;
    let mut v = half_patch;
    while v >= vmin {
        while umax[v0] == umax[v0 + 1] {
            v0 += 1;
        }
        umax[v as usize] = v0 as i32;
        v0 += 1;
        v -= 1;
    }

    let greater = |a: &KeyPoint, b: &KeyPoint| a.response > b.response;
    let mut all: Vec<KeyPoint> = Vec::new();
    let mut counters = vec![0usize; nlevels];
    for (level, lvl) in levels.iter().enumerate() {
        let n = per_level[level];
        let g = Gray {
            w: lvl.w,
            h: lvl.h,
            data: lvl.data.clone(),
        };
        let mut kps: Vec<KeyPoint> = fast9(&g, p.fast_threshold)
            .into_iter()
            .map(|c| KeyPoint {
                x: c.x,
                y: c.y,
                size: 7.0,
                angle: -1.0,
                response: c.response,
                octave: 0,
                desc: [0; 32],
            })
            .collect();
        // runByImageBorder
        let b = p.edge_threshold;
        if b > 0 {
            if lvl.h as i32 <= 2 * b || lvl.w as i32 <= 2 * b {
                kps.clear();
            } else {
                let (x1, y1) = (lvl.w as i32 - b, lvl.h as i32 - b);
                kps.retain(|k| {
                    let (x, y) = (k.x as i32, k.y as i32);
                    b <= x && x < x1 && b <= y && y < y1
                });
            }
        }
        retain_best(&mut kps, 2 * n, stl, &greater);
        counters[level] = kps.len();
        let size = p.patch_size as f32 * scales[level];
        for k in kps.iter_mut() {
            k.octave = level as i32;
            k.size = size;
        }
        all.extend(kps);
    }
    if all.is_empty() {
        return all;
    }
    for k in all.iter_mut() {
        k.response = harris(&levels[k.octave as usize], k);
    }
    let mut out = Vec::with_capacity(all.len());
    let mut offset = 0;
    for level in 0..nlevels {
        let mut kps = all[offset..offset + counters[level]].to_vec();
        offset += counters[level];
        retain_best(&mut kps, per_level[level], stl, &greater);
        out.extend(kps);
    }
    for k in out.iter_mut() {
        k.angle = ic_angle(&levels[k.octave as usize], k, &umax, half_patch);
    }
    for k in out.iter_mut() {
        let s = scales[k.octave as usize];
        k.x *= s;
        k.y *= s;
    }
    out
}

/// KeyPointsFilter::retainBest: nth_element by response, then the ties of the n-th kept (std::partition).
fn retain_best<F: Fn(&KeyPoint, &KeyPoint) -> bool>(
    kps: &mut Vec<KeyPoint>,
    n: usize,
    stl: Stl,
    greater: &F,
) {
    if kps.len() <= n {
        return;
    }
    if n == 0 {
        kps.clear();
        return;
    }
    stl::nth_element(stl, kps, n - 1, greater);
    let ambiguous = kps[n - 1].response;
    let end = n + stl::partition(&mut kps[n..], |k| k.response >= ambiguous);
    kps.truncate(end);
}

/// The fused multiply-adds the opencv-python wheels' compilers form (clang -ffp-contract=on on macOS, GCC
/// -ffp-contract=fast on Linux, both aarch64): `a * b + c` as one rounding.
fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

/// HarrisResponses: 7 x 7 block of Sobel-like gradients, response = (a b - c^2 - k (a + b)^2) scale^4.
fn harris(lvl: &Level, k: &KeyPoint) -> f32 {
    const BLOCK: i32 = 7;
    const HARRIS_K: f32 = 0.04;
    let r = BLOCK / 2;
    let scale = 1.0f32 / ((1 << 2) as f32 * BLOCK as f32 * 255.0);
    let scale_sq_sq = scale * scale * scale * scale;
    let (x0, y0) = (k.x.round_ties_even() as i32, k.y.round_ties_even() as i32);
    let s = lvl.stride() as isize;
    let e = &lvl.ext;
    let (mut a, mut b, mut c) = (0i32, 0i32, 0i32);
    for i in 0..BLOCK {
        for j in 0..BLOCK {
            let o = lvl.at(x0 - r + j, y0 - r + i) as isize;
            let px = |d: isize| e[(o + d) as usize] as i32;
            let ix = (px(1) - px(-1)) * 2 + (px(-s + 1) - px(-s - 1)) + (px(s + 1) - px(s - 1));
            let iy = (px(s) - px(-s)) * 2 + (px(s - 1) - px(-s - 1)) + (px(s + 1) - px(-s + 1));
            a += ix * ix;
            b += iy * iy;
            c += ix * iy;
        }
    }
    let (fa, fb, fc) = (a as f32, b as f32, c as f32);
    // ((float)a * b - (float)c * c - harris_k * ((float)a + b) * ((float)a + b)) * scale_sq_sq, contracted as
    // fma(-(k (a + b)), a + b, fma(a, b, -(c c)))
    let sum = fa + fb;
    let ab_cc = fma(fa, fb, -(fc * fc));
    fma(-(HARRIS_K * sum), sum, ab_cc) * scale_sq_sq
}

/// ICAngles: the intensity centroid's angle (degrees, fastAtan2) in the circular patch.
fn ic_angle(lvl: &Level, k: &KeyPoint, umax: &[i32], half_k: i32) -> f32 {
    let c = lvl.at(k.x.round_ties_even() as i32, k.y.round_ties_even() as i32) as isize;
    let step = lvl.stride() as isize;
    let e = &lvl.ext;
    let px = |d: isize| e[(c + d) as usize] as i32;
    let (mut m01, mut m10) = (0i32, 0i32);
    for u in -half_k..=half_k {
        m10 += u * px(u as isize);
    }
    for v in 1..=half_k {
        let mut v_sum = 0;
        let d = umax[v as usize];
        for u in -d..=d {
            let (plus, minus) = (
                px(u as isize + v as isize * step),
                px(u as isize - v as isize * step),
            );
            v_sum += plus - minus;
            m10 += u * (plus + minus);
        }
        m01 += v * v_sum;
    }
    fast_atan2(m01 as f32, m10 as f32)
}

/// cv::fastAtan2 (degrees in [0, 360)), its polynomial as the compilers contract it.
#[allow(clippy::excessive_precision)]
pub fn fast_atan2(y: f32, x: f32) -> f32 {
    let r2d = (180.0 / std::f64::consts::PI) as f32;
    // the source's float literals, parsed as floats
    let p1 = 0.9997878412794807_f32 * r2d;
    let p3 = -0.3258083974640975_f32 * r2d;
    let p5 = 0.1555786518463281_f32 * r2d;
    let p7 = -0.04432655554792128_f32 * r2d;
    let eps = f64::EPSILON as f32;
    let (ax, ay) = (x.abs(), y.abs());
    let mut a = if ax >= ay {
        let c = ay / (ax + eps);
        let c2 = c * c;
        fma(fma(fma(p7, c2, p5), c2, p3), c2, p1) * c
    } else {
        let c = ax / (ay + eps);
        let c2 = c * c;
        let poly = fma(fma(fma(p7, c2, p5), c2, p3), c2, p1);
        fma(-poly, c, 90.0)
    };
    if x < 0.0 {
        a = 180.0 - a;
    }
    if y < 0.0 {
        a = 360.0 - a;
    }
    a
}

/// The rotated BRIEF descriptor (WTA_K 2) on the blurred level.
fn descriptor(lvl: &Level, layer_scale: f32, k: &KeyPoint) -> Desc {
    let scale = 1.0f32 / layer_scale;
    let angle = k.angle * (std::f64::consts::PI / 180.0) as f32;
    let (a, b) = cos_sin(angle);
    let c = lvl.at(
        (k.x * scale).round_ties_even() as i32,
        (k.y * scale).round_ties_even() as i32,
    ) as isize;
    let step = lvl.stride() as isize;
    let e = &lvl.ext;
    let value = |i: usize| -> i32 {
        let (px, py) = (
            pattern::BIT_PATTERN_31[2 * i] as f32,
            pattern::BIT_PATTERN_31[2 * i + 1] as f32,
        );
        // x = px a - py b, y = px b + py a (contracted: fma(px, a, -(py b)), fma(px, b, py a))
        let x = fma(px, a, -(py * b));
        let y = fma(px, b, py * a);
        let (ix, iy) = (x.round_ties_even() as isize, y.round_ties_even() as isize);
        e[(c + iy * step + ix) as usize] as i32
    };
    let mut d = [0u8; 32];
    for (i, byte) in d.iter_mut().enumerate() {
        let mut val = 0u8;
        for bit in 0..8 {
            let p = i * 16 + bit * 2;
            if value(p) < value(p + 1) {
                val |= 1 << bit;
            }
        }
        *byte = val;
    }
    d
}

/// (float)cos(angle), (float)sin(angle) of a float angle: libc++ (macOS) calls cosf / sinf, libstdc++ (Linux)
/// promotes to double (::cos(double)) and rounds back.
fn cos_sin(angle: f32) -> (f32, f32) {
    if cfg!(target_vendor = "apple") {
        (angle.cos(), angle.sin())
    } else {
        ((angle as f64).cos() as f32, (angle as f64).sin() as f32)
    }
}

/// The Gaussian kernel of GaussianBlur((7, 7), sigma 2) as float (cv2.getGaussianKernel(7, 2, CV_32F)).
const GAUSS7: [u32; 7] = [
    0x3d8fafb1, 0x3e06387e, 0x3e434a39, 0x3e5d4ae0, 0x3e434a39, 0x3e06387e, 0x3d8fafb1,
];

/// GaussianBlur(img, (7, 7), 2, 2, BORDER_REFLECT_101) as ORB runs it (in place on a sub-image, so OpenCV's float
/// separable filter: per row, s = fma(src[x + k], kx[k], s) for k = 0..7; per column, s = ky0 c +
/// sum fma(ky[k], up + down, s); rounded half to even).
pub fn gaussian_blur_7x7_s2(img: &Gray) -> Gray {
    let lvl = Level::new(img.w, img.h, img.data.clone(), 3);
    Gray::new(img.w, img.h, gaussian_blur_7x7_s2_raw(&lvl))
}

fn gaussian_blur_7x7_s2_raw(lvl: &Level) -> Vec<u8> {
    let k: [f32; 7] = GAUSS7.map(f32::from_bits);
    let (w, h) = (lvl.w, lvl.h);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    // rows -3..h+3 filtered horizontally (the border rows come from the reflected border)
    let rw = w;
    let mut rows = vec![0f32; rw * (h + 6)];
    for ry in 0..h + 6 {
        let y = ry as i32 - 3;
        for x in 0..w {
            let base = lvl.at(x as i32 - 3, y);
            let mut s = 0.0f32;
            for (j, kj) in k.iter().enumerate() {
                s = fma(lvl.ext[base + j] as f32, *kj, s);
            }
            rows[ry * rw + x] = s;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let at = |dy: i32| rows[((y as i32 + 3 + dy) as usize) * rw + x];
            let mut s = k[3] * at(0);
            for j in 1..=3 {
                s = fma(k[3 + j], at(j as i32) + at(-(j as i32)), s);
            }
            out[y * w + x] = s.round_ties_even().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(w: usize, h: usize, seed: u64) -> Gray {
        let mut s = seed;
        let mut d = Vec::with_capacity(w * h);
        for _ in 0..w * h {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            d.push((s >> 56) as u8);
        }
        Gray::new(w, h, d)
    }

    #[test]
    fn fast_atan2_quadrants() {
        assert!((fast_atan2(0.0, 1.0) - 0.0).abs() < 0.01);
        assert!((fast_atan2(1.0, 0.0) - 90.0).abs() < 0.01);
        assert!((fast_atan2(0.0, -1.0) - 180.0).abs() < 0.01);
        assert!((fast_atan2(-1.0, 0.0) - 270.0).abs() < 0.01);
        assert!((fast_atan2(1.0, 1.0) - 45.0).abs() < 0.01);
    }

    #[test]
    fn reflect101_indices() {
        let r: Vec<usize> = (-3..8).map(|p| reflect101(p, 5)).collect();
        assert_eq!(r, vec![3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1]);
    }

    #[test]
    fn orb_on_noise_finds_n_features_in_the_image() {
        let g = noise(320, 240, 7);
        let p = OrbParams {
            fast_threshold: 10,
            ..Default::default()
        };
        let (kp, d) = detect_and_compute(&g, &p);
        assert!(!kp.is_empty() && kp.len() <= 520 && kp.len() == d.len());
        assert!(kp
            .iter()
            .all(|k| k[0] >= 0.0 && k[0] < 320.0 && k[1] >= 0.0 && k[1] < 240.0));
        // both orders hold the same keypoints
        let a = detect_and_compute_with(&g, &p, Stl::LibCxx);
        let b = detect_and_compute_with(&g, &p, Stl::LibStdCxx);
        let key = |k: &KeyPoint| (k.octave, k.x.to_bits(), k.y.to_bits());
        let mut ka: Vec<_> = a.iter().map(key).collect();
        let mut kb: Vec<_> = b.iter().map(key).collect();
        ka.sort();
        kb.sort();
        assert_eq!(ka, kb);
    }

    #[test]
    fn tiny_or_flat_images_have_no_keypoints() {
        let p = OrbParams::default();
        assert!(detect_and_compute(&noise(40, 40, 1), &p).0.is_empty());
        assert!(detect_and_compute(&Gray::new(200, 200, vec![50; 40000]), &p)
            .0
            .is_empty());
    }
}
