//! cv2.resize on u8 images: INTER_AREA, INTER_LINEAR, INTER_NEAREST, as OpenCV 5.1 computes them (fixed point),
//! including the HAL routes its aarch64 wheels take (KleidiCV's 2x2 average and generic linear resize). Also
//! INTER_LINEAR_EXACT (ORB's pyramid).
//!
//! Each function works on interleaved `cn`-channel rows; the `Gray` / `Bgr` wrappers fix `cn`.

mod carotene;
mod kleidicv;

use crate::image::{Bgr, Gray};

/// cv2.resize(src, (w, h), interpolation=INTER_AREA).
pub fn resize_area(src: &Gray, w: usize, h: usize) -> Gray {
    Gray::new(w, h, area(&src.data, src.w, src.h, 1, w, h))
}

/// cv2.resize(src, (w, h), interpolation=INTER_LINEAR).
pub fn resize_linear(src: &Gray, w: usize, h: usize) -> Gray {
    Gray::new(w, h, linear(&src.data, src.w, src.h, 1, w, h))
}

/// cv2.resize(src, (w, h), interpolation=INTER_NEAREST).
pub fn resize_nearest(src: &Gray, w: usize, h: usize) -> Gray {
    Gray::new(w, h, nearest(&src.data, src.w, src.h, 1, w, h))
}

/// cv2.resize(src, (w, h), interpolation=INTER_LINEAR_EXACT) (ORB's pyramid).
pub fn resize_linear_exact(src: &Gray, w: usize, h: usize) -> Gray {
    Gray::new(w, h, linear_exact(&src.data, src.w, src.h, 1, w, h))
}

/// cv2.resize of a BGR image, INTER_AREA.
pub fn resize_area_bgr(src: &Bgr, w: usize, h: usize) -> Bgr {
    Bgr::new(w, h, area(&src.data, src.w, src.h, 3, w, h))
}

/// cv2.resize of a BGR image, INTER_LINEAR.
pub fn resize_linear_bgr(src: &Bgr, w: usize, h: usize) -> Bgr {
    Bgr::new(w, h, linear(&src.data, src.w, src.h, 3, w, h))
}

/// cv2.resize of a BGR image, INTER_NEAREST.
pub fn resize_nearest_bgr(src: &Bgr, w: usize, h: usize) -> Bgr {
    Bgr::new(w, h, nearest(&src.data, src.w, src.h, 3, w, h))
}

fn check(src: &[u8], sw: usize, sh: usize, cn: usize, dw: usize, dh: usize) {
    assert_eq!(src.len(), sw * sh * cn, "resize: data is not w x h x cn");
    assert!(sw > 0 && sh > 0 && dw > 0 && dh > 0, "resize: empty image");
}

/// cvRound of a float (round half to even, as lrintf / the vector conversions).
fn round_f32(x: f32) -> i32 {
    x.round_ties_even() as i32
}

fn sat_u8(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

fn sat_i16(x: i32) -> i32 {
    x.clamp(i16::MIN as i32, i16::MAX as i32)
}

/// (scale, is the scale an integer on both axes, its integer value) as OpenCV's hal::resize computes them.
fn area_fast_scale(sw: usize, sh: usize, dw: usize, dh: usize) -> (f64, f64, bool, i32, i32) {
    let scale_x = 1.0 / (dw as f64 / sw as f64);
    let scale_y = 1.0 / (dh as f64 / sh as f64);
    // saturate_cast<int>(double) rounds to nearest even
    let ix = scale_x.round_ties_even() as i32;
    let iy = scale_y.round_ties_even() as i32;
    let fast = (scale_x - ix as f64).abs() < f64::EPSILON && (scale_y - iy as f64).abs() < f64::EPSILON;
    (scale_x, scale_y, fast, ix, iy)
}

/// INTER_NEAREST: OpenCV's resizeNN (the HALs decline it).
pub fn nearest(src: &[u8], sw: usize, sh: usize, cn: usize, dw: usize, dh: usize) -> Vec<u8> {
    check(src, sw, sh, cn, dw, dh);
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let ifx = 1.0 / (dw as f64 / sw as f64);
    let ify = 1.0 / (dh as f64 / sh as f64);
    let xofs: Vec<usize> = (0..dw)
        .map(|x| ((x as f64 * ifx).floor() as i64).min(sw as i64 - 1) as usize)
        .collect();
    let mut out = vec![0u8; dw * dh * cn];
    for y in 0..dh {
        let sy = ((y as f64 * ify).floor() as i64).min(sh as i64 - 1) as usize;
        let srow = &src[sy * sw * cn..(sy + 1) * sw * cn];
        let drow = &mut out[y * dw * cn..(y + 1) * dw * cn];
        for (x, &sx) in xofs.iter().enumerate() {
            drow[x * cn..(x + 1) * cn].copy_from_slice(&srow[sx * cn..(sx + 1) * cn]);
        }
    }
    out
}

/// The 2x2 average (KleidiCV's resize to quarter, OpenCV's area-fast 2x2): (a + b + c + d + 2) >> 2.
fn quarter(src: &[u8], sw: usize, cn: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * cn];
    for y in 0..dh {
        let r0 = &src[2 * y * sw * cn..];
        let r1 = &src[(2 * y + 1) * sw * cn..];
        for x in 0..dw {
            for c in 0..cn {
                let i = 2 * x * cn + c;
                let s = r0[i] as u32 + r0[i + cn] as u32 + r1[i] as u32 + r1[i + cn] as u32;
                out[(y * dw + x) * cn + c] = ((s + 2) >> 2) as u8;
            }
        }
    }
    out
}

/// INTER_AREA.
pub fn area(src: &[u8], sw: usize, sh: usize, cn: usize, dw: usize, dh: usize) -> Vec<u8> {
    check(src, sw, sh, cn, dw, dh);
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    // KleidiCV HAL: exactly half size, 1..4 channels -> the 2x2 average
    if sw == 2 * dw && sh == 2 * dh && cn <= 4 {
        return quarter(src, sw, cn, dw, dh);
    }
    let (scale_x, scale_y, fast, ix, iy) = area_fast_scale(sw, sh, dw, dh);
    if scale_x >= 1.0 && scale_y >= 1.0 {
        if fast {
            return area_fast(src, sw, sh, cn, dw, dh, ix as usize, iy as usize);
        }
        return area_generic(src, sw, sh, cn, dw, dh, scale_x, scale_y);
    }
    // an enlargement: OpenCV's bilinear with area coefficients
    linear_generic(src, sw, sh, cn, dw, dh, true)
}

/// OpenCV's resizeAreaFast_ (integer scale on both axes).
#[allow(clippy::too_many_arguments)]
fn area_fast(
    src: &[u8],
    sw: usize,
    sh: usize,
    cn: usize,
    dw: usize,
    dh: usize,
    kx: usize,
    ky: usize,
) -> Vec<u8> {
    if kx == 2 && ky == 2 && (cn == 1 || cn == 3 || cn == 4) {
        return quarter(src, sw, cn, dw, dh);
    }
    let area = kx * ky;
    let scale = 1.0f32 / area as f32;
    let mut out = vec![0u8; dw * dh * cn];
    let dwidth1 = (sw / kx) * cn;
    for dy in 0..dh {
        let sy0 = dy * ky;
        let w = if sy0 + ky <= sh { dwidth1 } else { 0 };
        for dx in 0..dw * cn {
            let sx0 = (dx / cn) * kx * cn + dx % cn;
            let v = if dx < w {
                let mut sum = 0i32;
                for sy in 0..ky {
                    for sx in 0..kx {
                        sum += src[(sy0 + sy) * sw * cn + sx0 + sx * cn] as i32;
                    }
                }
                round_f32(sum as f32 * scale)
            } else {
                let (mut sum, mut count) = (0i32, 0i32);
                for sy in 0..ky {
                    if sy0 + sy >= sh {
                        break;
                    }
                    for sx in 0..kx {
                        if sx0 + sx * cn >= sw * cn {
                            break;
                        }
                        sum += src[(sy0 + sy) * sw * cn + sx0 + sx * cn] as i32;
                        count += 1;
                    }
                }
                round_f32(sum as f32 / count as f32)
            };
            out[dy * dw * cn + dx] = sat_u8(v);
        }
    }
    out
}

struct Decimate {
    di: usize,
    si: usize,
    alpha: f32,
}

/// OpenCV's computeResizeAreaTab.
fn area_tab(ssize: usize, dsize: usize, cn: usize, scale: f64) -> Vec<Decimate> {
    let mut tab = Vec::new();
    for dx in 0..dsize {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell_width = scale.min(ssize as f64 - fsx1);
        let mut sx1 = fsx1.ceil() as i32;
        let mut sx2 = fsx2.floor() as i32;
        sx2 = sx2.min(ssize as i32 - 1);
        sx1 = sx1.min(sx2);
        let mut emit = |si: i32, alpha: f32| {
            tab.push(Decimate {
                di: dx * cn,
                si: si as usize * cn,
                alpha,
            })
        };
        if sx1 as f64 - fsx1 > 1e-3 {
            emit(sx1 - 1, ((sx1 as f64 - fsx1) / cell_width) as f32);
        }
        for sx in sx1..sx2 {
            emit(sx, (1.0 / cell_width) as f32);
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            emit(
                sx2,
                ((fsx2 - sx2 as f64).min(1.0).min(cell_width) / cell_width) as f32,
            );
        }
    }
    tab
}

/// OpenCV's inter_area::muladd works on 4-lane float vectors while `dx + 4 < width`, then a scalar tail. The
/// compilers contract the scalar `sum += beta * buf` (and the row accumulation `buf += S * alpha`) into fused
/// multiply-adds; clang (macOS wheels) leaves the vector intrinsics separate, GCC (Linux wheels, where NEON
/// intrinsics are plain vector arithmetic) contracts them too.
const AREA_VEC_LANES: usize = 4;
const AREA_FUSE_VECTOR: bool = cfg!(not(target_os = "macos"));

/// OpenCV's ResizeArea_Invoker (u8 in, float accumulation).
#[allow(clippy::too_many_arguments)]
fn area_generic(
    src: &[u8],
    sw: usize,
    sh: usize,
    cn: usize,
    dw: usize,
    dh: usize,
    sx: f64,
    sy: f64,
) -> Vec<u8> {
    let xtab = area_tab(sw, dw, cn, sx);
    let ytab = area_tab(sh, dh, 1, sy);
    let width = dw * cn;
    let mut out = vec![0u8; width * dh];
    let mut buf = vec![0f32; width];
    let mut sum = vec![0f32; width];
    let store = |sum: &[f32], out: &mut [u8], dy: usize| {
        for (o, &s) in out[dy * width..(dy + 1) * width].iter_mut().zip(sum) {
            *o = sat_u8(round_f32(s));
        }
    };
    let mut prev_dy = ytab[0].di;
    for t in &ytab {
        let (beta, dy, row) = (t.alpha, t.di, t.si);
        let s = &src[row * sw * cn..(row + 1) * sw * cn];
        buf.iter_mut().for_each(|b| *b = 0.0);
        for k in &xtab {
            for c in 0..cn {
                buf[k.di + c] = (s[k.si + c] as f32).mul_add(k.alpha, buf[k.di + c]);
            }
        }
        if dy != prev_dy {
            store(&sum, &mut out, prev_dy);
            for (s, &b) in sum.iter_mut().zip(&buf) {
                *s = beta * b;
            }
            prev_dy = dy;
        } else {
            let mut dx = 0;
            while dx + AREA_VEC_LANES < width {
                for i in dx..dx + AREA_VEC_LANES {
                    sum[i] = if AREA_FUSE_VECTOR {
                        beta.mul_add(buf[i], sum[i])
                    } else {
                        sum[i] + beta * buf[i]
                    };
                }
                dx += AREA_VEC_LANES;
            }
            for i in dx..width {
                sum[i] = beta.mul_add(buf[i], sum[i]);
            }
        }
    }
    store(&sum, &mut out, prev_dy);
    out
}

/// INTER_LINEAR (8-bit), following the aarch64 HAL chain: the 2x2 average at exactly half size, KleidiCV's linear
/// resize where it takes the call, else carotene's (one or four channels), else OpenCV's fixed-point bilinear
/// (11-bit coefficients).
pub fn linear(src: &[u8], sw: usize, sh: usize, cn: usize, dw: usize, dh: usize) -> Vec<u8> {
    check(src, sw, sh, cn, dw, dh);
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    if sw == 2 * dw && sh == 2 * dh && cn <= 4 {
        return quarter(src, sw, cn, dw, dh);
    }
    if let Some(out) = kleidicv::linear_u8(src, sw, sh, cn, dw, dh) {
        return out;
    }
    if let Some(out) = carotene::linear_u8(src, sw, sh, cn, dw, dh) {
        return out;
    }
    let (_, _, fast, ix, iy) = area_fast_scale(sw, sh, dw, dh);
    if fast && ix == 2 && iy == 2 {
        return area_fast(src, sw, sh, cn, dw, dh, 2, 2);
    }
    linear_generic(src, sw, sh, cn, dw, dh, false)
}

/// OpenCV's resizeGeneric_ with HResizeLinear / VResizeLinear on 8 bits (INTER_RESIZE_COEF_BITS = 11).
fn linear_generic(
    src: &[u8],
    sw: usize,
    sh: usize,
    cn: usize,
    dw: usize,
    dh: usize,
    area_mode: bool,
) -> Vec<u8> {
    const ONE: i32 = 2048;
    let inv_x = dw as f64 / sw as f64;
    let inv_y = dh as f64 / sh as f64;
    let scale_x = 1.0 / inv_x;
    let scale_y = 1.0 / inv_y;
    // (source index, fraction) of a destination coordinate
    let coord = |d: usize, scale: f64, inv: f64| -> (i32, f32) {
        if !area_mode {
            let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let s = f.floor() as i32;
            (s, f - s as f32)
        } else {
            let s = (d as f64 * scale).floor() as i32;
            let f = ((d + 1) as f64 - (s + 1) as f64 * inv) as f32;
            (s, if f <= 0.0 { 0.0 } else { f - f.floor() })
        }
    };
    let mut xmax = dw;
    let mut xofs = vec![0usize; dw];
    let mut alpha = vec![[0i32; 2]; dw];
    for dx in 0..dw {
        let (mut sx, mut fx) = coord(dx, scale_x, inv_x);
        if sx < 0 {
            fx = 0.0;
            sx = 0;
        }
        if sx + 1 >= sw as i32 {
            xmax = xmax.min(dx);
            if sx >= sw as i32 - 1 {
                fx = 0.0;
                sx = sw as i32 - 1;
            }
        }
        xofs[dx] = sx as usize;
        alpha[dx] = [
            sat_i16(round_f32((1.0 - fx) * ONE as f32)),
            sat_i16(round_f32(fx * ONE as f32)),
        ];
    }
    let hrow = |sy: usize| -> Vec<i32> {
        let s = &src[sy * sw * cn..(sy + 1) * sw * cn];
        let mut d = vec![0i32; dw * cn];
        for dx in 0..dw {
            let sx = xofs[dx] * cn;
            for c in 0..cn {
                d[dx * cn + c] = if dx < xmax {
                    s[sx + c] as i32 * alpha[dx][0] + s[sx + c + cn] as i32 * alpha[dx][1]
                } else {
                    s[sx + c] as i32 * ONE
                };
            }
        }
        d
    };
    let mut out = vec![0u8; dw * dh * cn];
    let mut rows = RowCache::default();
    for dy in 0..dh {
        let (sy, fy) = coord(dy, scale_y, inv_y);
        let b0 = sat_i16(round_f32((1.0 - fy) * ONE as f32));
        let b1 = sat_i16(round_f32(fy * ONE as f32));
        let r0 = sy.clamp(0, sh as i32 - 1) as usize;
        let r1 = (sy + 1).clamp(0, sh as i32 - 1) as usize;
        let (s0, s1) = rows.pair(r0, r1, &hrow);
        let d = &mut out[dy * dw * cn..(dy + 1) * dw * cn];
        for x in 0..dw * cn {
            d[x] = sat_u8((((b0 * (s0[x] >> 4)) >> 16) + ((b1 * (s1[x] >> 4)) >> 16) + 2) >> 2);
        }
    }
    out
}

/// The two horizontally resized source rows a destination row needs, each computed once.
struct RowCache<T> {
    rows: Vec<(usize, Vec<T>)>,
}

impl<T> Default for RowCache<T> {
    fn default() -> Self {
        Self { rows: Vec::new() }
    }
}

impl<T> RowCache<T> {
    fn pair(&mut self, r0: usize, r1: usize, make: &dyn Fn(usize) -> Vec<T>) -> (&[T], &[T]) {
        self.rows.retain(|(r, _)| *r == r0 || *r == r1);
        for r in [r0, r1] {
            if !self.rows.iter().any(|(k, _)| *k == r) {
                self.rows.push((r, make(r)));
            }
        }
        let a = &self.rows.iter().find(|(k, _)| *k == r0).unwrap().1;
        let b = &self.rows.iter().find(|(k, _)| *k == r1).unwrap().1;
        (a, b)
    }
}

/// INTER_LINEAR_EXACT on 8 bits: resize_bitExact with interpolationLinear (ufixedpoint16 coefficients and rows,
/// 8 fractional bits; the vertical sum in ufixedpoint32, 16). Exactly half size is the 2x2 average.
pub fn linear_exact(src: &[u8], sw: usize, sh: usize, cn: usize, dw: usize, dh: usize) -> Vec<u8> {
    check(src, sw, sh, cn, dw, dh);
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    if sw == 2 * dw && sh == 2 * dh && cn <= 4 && cn != 2 {
        return quarter(src, sw, cn, dw, dh);
    }
    let (xofs, xc, min_x, max_x) = exact_coeffs(dw as f64 / sw as f64, sw, dw);
    let (yofs, yc, min_y, max_y) = exact_coeffs(dh as f64 / sh as f64, sh, dh);
    let last = xofs[dw - 1];
    let hrow = |sy: usize| -> Vec<u16> {
        let s = &src[sy * sw * cn..(sy + 1) * sw * cn];
        let mut d = vec![0u16; dw * cn];
        for dx in 0..dw {
            for c in 0..cn {
                d[dx * cn + c] = if dx < min_x {
                    (s[c] as u16) << 8
                } else if dx < max_x {
                    let o = xofs[dx] * cn + c;
                    let a = (xc[dx][0] as u32 * s[o] as u32).min(0xFFFF);
                    let b = (xc[dx][1] as u32 * s[o + cn] as u32).min(0xFFFF);
                    (a + b).min(0xFFFF) as u16
                } else {
                    (s[last * cn + c] as u16) << 8
                };
            }
        }
        d
    };
    let set = |row: &[u16], d: &mut [u8]| {
        for (o, &v) in d.iter_mut().zip(row) {
            *o = ((v as u32 + 128) >> 8).min(255) as u8;
        }
    };
    let mut out = vec![0u8; dw * dh * cn];
    let mut rows = RowCache::default();
    for dy in 0..dh {
        let d = &mut out[dy * dw * cn..(dy + 1) * dw * cn];
        if dy < min_y {
            set(&hrow(0), d);
        } else if dy < max_y {
            let iy = yofs[dy];
            let (s0, s1) = rows.pair(iy, iy + 1, &hrow);
            let (m0, m1) = (yc[dy][0] as u32, yc[dy][1] as u32);
            for x in 0..dw * cn {
                let r = (s0[x] as u32 * m0).saturating_add(s1[x] as u32 * m1);
                d[x] = ((r as u64 + 32768) >> 16).min(255) as u8;
            }
        } else {
            set(&hrow(sh - 1), d);
        }
    }
    out
}

/// interpolationLinear::getCoeffs over an axis: offsets, ufixedpoint16 coefficients (raw), and the range
/// [min, max) of destination indices that interpolate.
fn exact_coeffs(inv_scale: f64, srcsize: usize, dstsize: usize) -> (Vec<usize>, Vec<[u16; 2]>, usize, usize) {
    let scale = 1.0 / inv_scale;
    let (mut minofst, mut maxofst) = (0usize, dstsize);
    let mut ofs = vec![0usize; dstsize];
    let mut c = vec![[0u16; 2]; dstsize];
    for val in 0..dstsize {
        let fval = scale * (val as f64 + 0.5) - 0.5;
        let ival = fval.floor() as i64;
        if ival >= 0 && srcsize > 1 {
            if ival < srcsize as i64 - 1 {
                ofs[val] = ival as usize;
                let f = fval - ival as f64;
                let c1 = (f * 256.0).round_ties_even() as u16;
                c[val] = [256 - c1, c1];
            } else {
                ofs[val] = srcsize - 1;
                maxofst = maxofst.min(val);
            }
        } else {
            minofst = minofst.max(val + 1);
        }
    }
    (ofs, c, minofst, maxofst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_size_is_a_copy() {
        let g = Gray::new(3, 2, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(resize_area(&g, 3, 2), g);
        assert_eq!(resize_linear(&g, 3, 2), g);
        assert_eq!(resize_nearest(&g, 3, 2), g);
    }

    #[test]
    fn half_is_the_rounded_2x2_mean() {
        let g = Gray::new(2, 2, vec![0, 1, 1, 1]);
        assert_eq!(resize_area(&g, 1, 1).data, vec![1]); // (3 + 2) >> 2
        assert_eq!(resize_linear(&g, 1, 1).data, vec![1]);
    }

    #[test]
    fn nearest_doubles_pixels() {
        let g = Gray::new(2, 1, vec![10, 20]);
        assert_eq!(
            resize_nearest(&g, 4, 2).data,
            vec![10, 10, 20, 20, 10, 10, 20, 20]
        );
    }

    #[test]
    fn constant_image_stays_constant() {
        let g = Gray::new(37, 23, vec![77; 37 * 23]);
        for (w, h) in [(30, 20), (50, 40), (13, 7), (37, 11)] {
            assert!(resize_area(&g, w, h).data.iter().all(|&v| v == 77));
            assert!(resize_linear(&g, w, h).data.iter().all(|&v| v == 77));
            assert!(resize_linear_exact(&g, w, h).data.iter().all(|&v| v == 77));
        }
    }
}
