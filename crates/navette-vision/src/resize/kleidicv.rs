//! KleidiCV 26.09's u8 linear resize, the HAL `cv2.resize(INTER_LINEAR)` takes on aarch64 (macOS and Linux
//! wheels, NEON; no SVE/SME on the targets): the exact 2x and 4x single-channel upsizes
//! (`kleidicv_resize_{2x2,4x4}_stripe_u8`) and the generic resize (`resize_linear_generic_u8_neon.h`).
//!
//! The generic resize is emulated scalarly but lane for lane: it precomputes, per destination element, two
//! table indices into a loaded window of the source row and a Q15 fraction, from fixed-point coordinates that
//! differ between the full-vector part of the row (a Q32 accumulator plus per-lane offsets) and the half-vector
//! tail (per-pixel `aligned_scale`, pulled back so the last 8 bytes stay inside the row). The interpolation is
//! `a + vqrdmulh(b - a, frac)`, horizontally then vertically.
//!
//! Assumes `cv::getNumThreads() > 1` (OpenCV's default): with one thread the HAL declines single-channel
//! upsizes above 1.4x (except 2x and 4x) and four-channel ones above 1.5x.

const FIXP: i64 = 16;
const FIXP_HALF: i64 = 1 << (FIXP - 1);
const COORD: i64 = 32;
const STEP: usize = 16;
const HALF: usize = 8;

fn rounding_div(nom: u64, denom: u64) -> u64 {
    (nom + denom / 2) / denom
}

fn aligned_scale(x: usize, nom: usize, denom: usize) -> i64 {
    rounding_div(
        (((x as u64) << FIXP) + FIXP_HALF as u64) * nom as u64,
        denom as u64,
    ) as i64
        - FIXP_HALF
        + 1
}

fn initial_coordinate(nom: usize, denom: usize) -> i64 {
    let bias = 3i64 << (COORD - FIXP - 1);
    rounding_div((nom as u64) << (COORD - 1), denom as u64) as i64 - (1i64 << (COORD - 1)) + bias
}

fn coordinate_step(pixels: usize, nom: usize, denom: usize) -> i64 {
    rounding_div(((nom * pixels) as u64) << COORD, denom as u64) as i64
}

fn narrow(c: i64) -> i64 {
    c >> (COORD - FIXP)
}

fn frac(c: i64) -> u16 {
    (c as u16) >> 1
}

/// `vqrdmulh` on (b - a, w), narrowed and added back to a, as `lerp` in the NEON source.
fn lerp(a: u8, b: u8, w: u16) -> u8 {
    let d = b as i32 - a as i32;
    let q = ((2 * d * w as i16 as i32 + (1 << 15)) >> 16).clamp(-32768, 32767);
    a.wrapping_add(q as i16 as u8)
}

/// One destination element: where its two horizontal neighbours are read (a window of the row starting at
/// `base`, `len` bytes long, indexed by `i0`/`i1`; TBL yields 0 outside it), and its Q15 fraction.
#[derive(Clone, Copy, Default)]
struct Tap {
    base: usize,
    len: usize,
    i0: u8,
    i1: u8,
    /// Index read directly from the row, bypassing the window (`kSetRightmostLanes`).
    direct1: Option<usize>,
    w: u16,
}

impl Tap {
    fn read(&self, row: &[u8]) -> u8 {
        let at = |i: u8| -> u8 {
            if (i as usize) < self.len {
                row[self.base + i as usize]
            } else {
                0
            }
        };
        let a = at(self.i0);
        let b = match self.direct1 {
            Some(j) => row[j],
            None => at(self.i1),
        };
        lerp(a, b, self.w)
    }
}

fn scale_x(dx: usize, sw: usize, dw: usize) -> u32 {
    rounding_div(((dx * sw) as u64) << FIXP, dw as u64) as u32
}

/// `RowInterpolationConstantsGenerator<kRatio, cn, kUpsize>` for cn in {1, 2, 4}: one tap per element.
fn taps_generic(sw: usize, dw: usize, cn: usize, ratio: usize, up: bool) -> Vec<Tap> {
    let full_read = STEP * ratio;
    let load_two = (ratio == 3 || cn == 3) && !up;
    let half_read = if load_two { 2 * STEP } else { STEP };
    let mut taps = vec![Tap::default(); dw * cn];
    let two_x = if sw * cn >= full_read {
        dw * cn / (2 * STEP)
    } else {
        0
    };
    let rest = dw * cn - two_x * 2 * STEP;
    let half = rest.div_ceil(HALF);
    let vsx: Vec<u32> = (0..STEP).map(|l| scale_x(l / cn, sw, dw)).collect();
    let fill = |taps: &mut [Tap], d0: usize, lanes: usize, base_px: i64, sx_fixp: i64, read: usize| {
        let xfrac0 = (sx_fixp - (base_px << FIXP)) as i32;
        for l in 0..lanes {
            let c = (vsx[l] as i32).wrapping_add(xfrac0);
            let mut r0 = (c >> 16) as i8;
            let mut r1 = r0.wrapping_add(1);
            if up {
                let hi = ((read - 1) / cn) as i8;
                r0 = r0.clamp(0, hi);
                r1 = r1.clamp(0, hi);
            }
            let off = (l % cn) as u8;
            let shift = cn / 2;
            taps[d0 + l] = Tap {
                base: base_px as usize * cn,
                len: read,
                i0: ((r0 as u8) << shift).wrapping_add(off),
                i1: ((r1 as u8) << shift).wrapping_add(off),
                direct1: None,
                w: (c as u16) >> 1,
            };
        }
    };
    // full vectors
    let max_sx_full = (sw * cn).saturating_sub(full_read) / cn;
    let step = coordinate_step(STEP / cn, sw, dw);
    let mut coord = initial_coordinate(sw, dw);
    let mut dx = 0usize;
    for v in 0..two_x * 2 {
        let sx_fixp = narrow(coord);
        let base = (sx_fixp >> FIXP).clamp(0, max_sx_full as i64);
        fill(&mut taps, v * STEP, STEP, base, sx_fixp, full_read);
        coord += step;
        dx += STEP / cn;
    }
    // half vectors, the last pulled back inside the row
    let mut sx_fixp = aligned_scale(dx, sw, dw);
    let one = rounding_div((sw as u64) << FIXP, dw as u64) as i64;
    let max_sx_half = (sw * cn - half_read) / cn;
    let max_dx_half = dw - HALF / cn;
    let half_step = rounding_div(((sw * HALF / cn) as u64) << FIXP, dw as u64) as i64;
    for _ in 0..half {
        let pulled = dx.min(max_dx_half);
        sx_fixp -= (dx - pulled) as i64 * one;
        dx = pulled;
        let base = (sx_fixp >> FIXP).clamp(0, max_sx_half as i64);
        fill(&mut taps, dx * cn, HALF, base, sx_fixp, half_read);
        dx += HALF / cn;
        sx_fixp += half_step;
    }
    taps
}

/// The three-channel generator (`RowInterpolationConstantsGenerator<kRatio, 3, kUpsize>`).
fn taps_rgb(sw: usize, dw: usize, ratio: usize, up: bool, rightmost: bool) -> Vec<Tap> {
    let full_read = STEP * ratio;
    let half_read = if up { STEP } else { 2 * STEP };
    let mut taps = vec![Tap::default(); dw * 3];
    let two_x = if sw * 3 >= full_read {
        dw * 3 / (2 * STEP)
    } else {
        0
    };
    let rest = dw * 3 - two_x * 2 * STEP;
    let half = rest.div_ceil(HALF);
    let mut dei = 0usize;
    // full vectors: triplets of 16 lanes sharing one coordinate
    let max_base = (sw * 3).saturating_sub(full_read) as i64;
    let tstep = coordinate_step(STEP, sw, dw);
    let mut coord = initial_coordinate(sw, dw);
    for v in 0..two_x * 2 {
        let k = v % 3;
        let sx_fixp = narrow(coord);
        let sx_base = sx_fixp >> FIXP;
        let elem_base = sx_base * 3;
        let xfrac0 = (sx_fixp & ((1 << FIXP) - 1)) as i32;
        let sat = |x: i64| x.clamp(-128, 127) as i8;
        let mut lanes = [(0i8, 0i8, 0u16); STEP];
        for (l, lane) in lanes.iter_mut().enumerate() {
            let e = STEP * k + l;
            let c = (scale_x(e / 3, sw, dw) as i32).wrapping_add(xfrac0);
            let mut r0 = (c >> 16) as i8;
            let mut r1 = r0.wrapping_add(1);
            if up {
                let (lo, hi) = (sat(-sx_base), sat(sw as i64 - 1 - sx_base));
                r0 = r0.max(lo).min(hi);
                r1 = r1.max(lo).min(hi);
            }
            let off = (e % 3) as i8;
            *lane = (
                r0.wrapping_mul(3).wrapping_add(off),
                r1.wrapping_mul(3).wrapping_add(off),
                (c as u16) >> 1,
            );
        }
        let min_idx = lanes[0].0.min(lanes[1].0).min(lanes[2].0) as i64;
        let fin = (elem_base + min_idx).clamp(0, max_base);
        let adj = (fin - elem_base) as i8;
        for (l, &(i0, i1, w)) in lanes.iter().enumerate() {
            let i1 = (i1 as u8).wrapping_sub(adj as u8);
            let direct1 = (rightmost && l == STEP - 1).then(|| fin as usize + i1 as usize);
            taps[v * STEP + l] = Tap {
                base: fin as usize,
                len: full_read,
                i0: (i0 as u8).wrapping_sub(adj as u8),
                i1,
                direct1,
                w,
            };
        }
        dei += STEP;
        if k == 2 {
            coord += tstep;
        }
    }
    // half vectors
    let max_base = (sw * 3).saturating_sub(half_read) as i64;
    let max_dei = dw * 3 - HALF;
    let one = rounding_div((sw as u64) << FIXP, dw as u64) as i64;
    let idx = |f: i64| -> (i64, i64) {
        let mut x0 = f >> FIXP;
        let mut x1 = x0 + 1;
        if up {
            x0 = x0.clamp(0, sw as i64 - 1);
            x1 = x1.clamp(0, sw as i64 - 1);
        }
        (x0 * 3, x1 * 3)
    };
    for _ in 0..half {
        dei = dei.min(max_dei);
        let (dx, ip) = (dei / 3, (dei % 3) as i64);
        let s0 = aligned_scale(dx, sw, dw);
        let s1 = aligned_scale(dx + 1, sw, dw);
        let p0 = (s0 >> FIXP) * 3 + ip;
        let p1 = (s1 >> FIXP) * 3;
        let base = p0.min(p1).clamp(0, max_base);
        let mut f = s0;
        let (mut a, mut b) = idx(f);
        let mut w = if p0 < base { 0 } else { frac(f) };
        let mut j = 0usize;
        let mut k = ip;
        while j < HALF {
            taps[dei + j] = Tap {
                base: base as usize,
                len: half_read,
                i0: (a + k - base) as u8,
                i1: (b + k - base) as u8,
                direct1: None,
                w,
            };
            j += 1;
            k += 1;
            if k == 3 {
                k = 0;
                f += one;
                (a, b) = idx(f);
                w = frac(f);
            }
        }
        dei += HALF;
    }
    taps
}

fn generic(src: &[u8], sw: usize, sh: usize, cn: usize, dw: usize, dh: usize) -> Vec<u8> {
    let up = dw >= sw;
    let ratio = match cn {
        1 if dw * 14 > sw * 15 => 1,
        2 if dw * 6 > sw * 7 => 1,
        3 | 4 if dw * 2 > sw * 3 => 1,
        _ if up => 2,
        3 if (sw as f64 / dw as f64) < 1.8 => 2,
        1 | 2 | 4 if dw * 2 >= sw => 2,
        _ => 3,
    };
    let taps = if cn == 3 {
        let rightmost = ratio == 3 && !up && sw as f64 / dw as f64 >= 2.8;
        taps_rgb(sw, dw, ratio, up, rightmost)
    } else {
        taps_generic(sw, dw, cn, ratio, up)
    };
    let row = sw * cn;
    let mut out = vec![0u8; dw * dh * cn];
    for dy in 0..dh {
        let sy_fixp = aligned_scale(dy, sh, dh);
        let sy = sy_fixp >> FIXP;
        let top = sy.clamp(0, sh as i64 - 1) as usize;
        let bot = (sy + 1).clamp(0, sh as i64 - 1) as usize;
        let (t, b) = (&src[top * row..(top + 1) * row], &src[bot * row..(bot + 1) * row]);
        let yf = frac(sy_fixp);
        let o = &mut out[dy * dw * cn..(dy + 1) * dw * cn];
        for (d, tap) in o.iter_mut().zip(&taps) {
            *d = lerp(tap.read(t), tap.read(b), yf);
        }
    }
    out
}

fn up2(src: &[u8], sw: usize, sh: usize) -> Vec<u8> {
    let (dw, dh) = (sw * 2, sh * 2);
    let mut out = vec![0u8; dw * dh];
    let l1 = |n: u8, f: u8| ((n as u32 * 3 + f as u32 + 2) >> 2) as u8;
    let l2 =
        |n: u8, a: u8, b: u8, f: u8| ((n as u32 * 9 + (a as u32 + b as u32) * 3 + f as u32 + 8) >> 4) as u8;
    let edge = |s: &[u8], d: &mut [u8]| {
        d[0] = s[0];
        d[dw - 1] = s[sw - 1];
        for x in 0..sw - 1 {
            d[2 * x + 1] = l1(s[x], s[x + 1]);
            d[2 * x + 2] = l1(s[x + 1], s[x]);
        }
    };
    edge(&src[..sw], &mut out[..dw]);
    edge(&src[(sh - 1) * sw..], &mut out[(dh - 1) * dw..]);
    for y in 0..sh - 1 {
        let (s0, s1) = (&src[y * sw..(y + 1) * sw], &src[(y + 1) * sw..(y + 2) * sw]);
        let (r0, r1) = out[(2 * y + 1) * dw..(2 * y + 3) * dw].split_at_mut(dw);
        r0[0] = l1(s0[0], s1[0]);
        r1[0] = l1(s1[0], s0[0]);
        r0[dw - 1] = l1(s0[sw - 1], s1[sw - 1]);
        r1[dw - 1] = l1(s1[sw - 1], s0[sw - 1]);
        for x in 0..sw - 1 {
            let (tl, tr, bl, br) = (s0[x], s0[x + 1], s1[x], s1[x + 1]);
            r0[2 * x + 1] = l2(tl, tr, bl, br);
            r0[2 * x + 2] = l2(tr, tl, br, bl);
            r1[2 * x + 1] = l2(bl, tl, br, tr);
            r1[2 * x + 2] = l2(br, tr, bl, tl);
        }
    }
    out
}

fn up4(src: &[u8], sw: usize, sh: usize) -> Vec<u8> {
    let (dw, dh) = (sw * 4, sh * 4);
    let mut out = vec![0u8; dw * dh];
    let l1 = |ca: u32, a: u8, cb: u32, b: u8| ((ca * a as u32 + cb * b as u32 + 4) >> 3) as u8;
    let l2 = |k: [u32; 4], a: u8, b: u8, c: u8, d: u8| {
        ((k[0] * a as u32 + k[1] * b as u32 + k[2] * c as u32 + k[3] * d as u32 + 32) >> 6) as u8
    };
    let edge = |s: &[u8], d: &mut [u8]| {
        d[0] = s[0];
        d[1] = s[0];
        d[dw - 1] = s[sw - 1];
        d[dw - 2] = s[sw - 1];
        for x in 0..sw - 1 {
            let (a, b) = (s[x], s[x + 1]);
            for (i, (ca, cb)) in [(7, 1), (5, 3), (3, 5), (1, 7)].into_iter().enumerate() {
                d[4 * x + 2 + i] = l1(ca, a, cb, b);
            }
        }
    };
    let (top, rest) = out.split_at_mut(dw);
    edge(&src[..sw], top);
    rest[..dw].copy_from_slice(top);
    let (body, last) = out.split_at_mut((dh - 1) * dw);
    edge(&src[(sh - 1) * sw..], &mut body[(dh - 2) * dw..]);
    last.copy_from_slice(&body[(dh - 2) * dw..]);
    const K: [[[u32; 4]; 4]; 4] = [
        [[49, 7, 7, 1], [35, 21, 5, 3], [21, 35, 3, 5], [7, 49, 1, 7]],
        [[35, 5, 21, 3], [25, 15, 15, 9], [15, 25, 9, 15], [5, 35, 3, 21]],
        [[21, 3, 35, 5], [15, 9, 25, 15], [9, 15, 15, 25], [3, 21, 5, 35]],
        [[7, 1, 49, 7], [5, 3, 35, 21], [3, 5, 21, 35], [1, 7, 7, 49]],
    ];
    const V: [(u32, u32); 4] = [(7, 1), (5, 3), (3, 5), (1, 7)];
    for y in 0..sh - 1 {
        let (s0, s1) = (&src[y * sw..(y + 1) * sw], &src[(y + 1) * sw..(y + 2) * sw]);
        for (r, &(ca, cb)) in V.iter().enumerate() {
            let d = &mut out[(4 * y + 2 + r) * dw..(4 * y + 3 + r) * dw];
            let l = l1(ca, s0[0], cb, s1[0]);
            d[0] = l;
            d[1] = l;
            let rr = l1(ca, s0[sw - 1], cb, s1[sw - 1]);
            d[dw - 2] = rr;
            d[dw - 1] = rr;
            for x in 0..sw - 1 {
                let (a, b, c, e) = (s0[x], s0[x + 1], s1[x], s1[x + 1]);
                for (i, k) in K[r].iter().enumerate() {
                    d[4 * x + 2 + i] = l2(*k, a, b, c, e);
                }
            }
        }
    }
    out
}

/// `resize_linear_u8_is_implemented` plus the OpenCV HAL adapter's own conditions.
fn takes(sw: usize, sh: usize, cn: usize, dw: usize, dh: usize) -> bool {
    let (ix, iy) = (dw as f64 / sw as f64, dh as f64 / sh as f64);
    if (ix * sw as f64 - dw as f64).abs() > f32::EPSILON as f64
        || (iy * sh as f64 - dh as f64).abs() > f32::EPSILON as f64
    {
        return false;
    }
    // (with one OpenCV thread the adapter would also decline cn 1 above 1.4x but 2x/4x, and cn 4 above 1.5x)
    if cn == 0 || cn > 4 {
        return false;
    }
    if cn == 1 && [2, 4].iter().any(|&r| sw * r == dw && sh * r == dh) {
        return true;
    }
    if dw >= sw {
        return sw * cn >= 16;
    }
    if dw * 3 >= sw {
        if dw * cn < 8 {
            return false;
        }
        if dw * 2 >= sw && cn != 3 {
            return sw * cn >= 16;
        }
        return sw * cn >= 32;
    }
    false
}

/// None where KleidiCV declines the call (the next HAL, or OpenCV's own bilinear, runs). The exact half size is
/// handled by the caller.
pub(super) fn linear_u8(
    src: &[u8],
    sw: usize,
    sh: usize,
    cn: usize,
    dw: usize,
    dh: usize,
) -> Option<Vec<u8>> {
    if sw == 0 || sh == 0 || !takes(sw, sh, cn, dw, dh) {
        return None;
    }
    if cn == 1 && sw * 2 == dw && sh * 2 == dh {
        return Some(up2(src, sw, sh));
    }
    if cn == 1 && sw * 4 == dw && sh * 4 == dh {
        return Some(up4(src, sw, sh));
    }
    Some(generic(src, sw, sh, cn, dw, dh))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lerp_endpoints() {
        assert_eq!(lerp(10, 200, 0), 10);
        assert_eq!(lerp(200, 10, 16384), 105);
    }

    #[test]
    fn constant_stays_constant() {
        for (sw, dw) in [(320, 320), (320, 400), (320, 200), (320, 110)] {
            for cn in 1..=4 {
                let src = vec![77u8; sw * 30 * cn];
                if let Some(o) = linear_u8(&src, sw, 30, cn, dw, 20) {
                    assert!(o.iter().all(|&v| v == 77), "{sw}->{dw} cn{cn}");
                }
            }
        }
    }
}
