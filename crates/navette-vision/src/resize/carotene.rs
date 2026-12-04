//! Carotene's `resizeLinearOpenCV` (hal/carotene/src/resize.cpp), the HAL `cv2.resize(INTER_LINEAR)` falls
//! to on aarch64 when KleidiCV declines (one or four channels): 7-bit weights, rows first then columns,
//! `(a * w + b * (128 - w) + 64) >> 7` on each pass.
//!
//! Not ported: `downsample_bilinear_8uc1`, which carotene uses for one channel at horizontal ratios in (1, 2]
//! — reachable only when KleidiCV declines those, i.e. never with OpenCV's default thread count.

/// Whether `vmlaq_f32` (the column coordinates) is one fma: clang's header writes it as an expression that
/// `-ffp-contract=on` fuses (macOS); GCC's builtin stays a multiply then an add (Linux). Measured both ways.
const FUSE_VMLA: bool = !cfg!(target_os = "linux");

/// The TEGRA_RESIZE guard for INTER_LINEAR plus `isResizeLinearOpenCVSupported`.
fn takes(sw: usize, sh: usize, cn: usize, dw: usize, dh: usize) -> bool {
    let (ix, iy) = (dw as f64 / sw as f64, dh as f64 / sh as f64);
    let (sw_, sh_, dw_, dh_) = (sw as f64, sh as f64, dw as f64, dh as f64);
    let fits = (dw_ - 0.5) / ix - 0.5 < sw_
        && (dh_ - 0.5) / iy - 0.5 < sh_
        && (dw_ + 0.5) / ix + 0.5 >= sw_
        && (dh_ + 0.5) / iy + 0.5 >= sh_
        && (dw_ / ix - sw_).abs() < 0.1
        && (dh_ / iy - sh_).abs() < 0.1;
    let supported = match cn {
        1 => sw >= 8 && dw >= 8 && dh >= 8,
        4 => sw >= 2 && dw >= 2 && dh >= 8 && (2 * dw != sw || 2 * dh != sh),
        _ => false,
    };
    fits && supported
}

pub(super) fn linear_u8(
    src: &[u8],
    sw: usize,
    sh: usize,
    cn: usize,
    dw: usize,
    dh: usize,
) -> Option<Vec<u8>> {
    if !takes(sw, sh, cn, dw, dh) {
        return None;
    }
    let wr = (1.0 / (dw as f64 / sw as f64)) as f32;
    let hr = (1.0 / (dh as f64 / sh as f64)) as f32;
    if cn == 1 && !(wr <= 1.0 && hr <= 1.0) && wr <= 2.0 && hr <= 2.0 && sw >= 16 {
        return None; // downsample_bilinear_8uc1, not ported
    }
    // columns: per destination pixel, the clamped low/high source pixels and the 7-bit weight of the low one
    let xoff = 0.5f32 * wr - 0.5;
    let cols: Vec<(usize, usize, u16)> = (0..dw)
        .map(|i| {
            let w = if FUSE_VMLA {
                wr.mul_add(i as f32, xoff)
            } else {
                wr * i as f32 + xoff
            };
            let wi = w as i32; // vcvtq_s32_f32 truncates
            let hi = if (wi as f32) < w { wi + 1 } else { wi };
            let lo = hi - 1;
            let wt = (((hi as f32 - w) * 128.0) as u32) as u16 as u8 as u16;
            let hi_c = hi.min(sw as i32 - 1);
            let lo_c = lo.clamp(0, sw as i32 - 1); // cn 4 clamps only below; the index never passes the row
            (lo_c as usize, hi_c as usize, wt)
        })
        .collect();
    let yoff = 0.5f32 * hr - 0.5;
    let row = sw * cn;
    let mut out = vec![0u8; dw * dh * cn];
    let mut v = vec![0u8; row];
    for r in 0..dh {
        let w = (r as f32).mul_add(hr, yoff); // `(i + r) * hr + scale_y_offset`, contracted by both compilers
        let r0 = w.floor() as isize;
        let r1 = r0 + 1;
        let rw = ((r1 as f32 - w) * 128.0) as u8 as u16;
        let (a, b) = (
            r0.clamp(0, sh as isize - 1) as usize,
            r1.min(sh as isize - 1) as usize,
        );
        let (ta, tb) = (&src[a * row..(a + 1) * row], &src[b * row..(b + 1) * row]);
        for (o, (&p, &q)) in v.iter_mut().zip(ta.iter().zip(tb)) {
            *o = ((p as u16 * rw + q as u16 * (128 - rw) + 64) >> 7) as u8;
        }
        let d = &mut out[r * dw * cn..(r + 1) * dw * cn];
        for (x, &(lo, hi, cw)) in cols.iter().enumerate() {
            for c in 0..cn {
                let (p, q) = (v[lo * cn + c] as u16, v[hi * cn + c] as u16);
                d[x * cn + c] = ((p * cw + q * (128 - cw) + 64) >> 7) as u8;
            }
        }
    }
    Some(out)
}
