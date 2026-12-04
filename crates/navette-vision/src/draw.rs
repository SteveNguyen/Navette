//! The drawing the page pictures use, ported from OpenCV 5.1's drawing.cpp (circles, lines, polylines; LINE_8
//! and LINE_AA), text (see `text`), and the blending around them.

use crate::image::{Bgr, Gray};

/// cv2.LINE_8 / cv2.LINE_AA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineType {
    Line8,
    Aa,
}

const XY_SHIFT: i64 = 16;
const XY_ONE: i64 = 1 << XY_SHIFT;

/// OpenCV's cvRound on a double (round half to even).
fn round_even(v: f64) -> i64 {
    v.round_ties_even() as i64
}

fn put(img: &mut Bgr, x: i64, y: i64, c: [u8; 3]) {
    if x >= 0 && y >= 0 && (x as usize) < img.w && (y as usize) < img.h {
        let i = (y as usize * img.w + x as usize) * 3;
        img.data[i..i + 3].copy_from_slice(&c);
    }
}

/// ICV_HLINE: pixels xl..=xr of row y (already clipped by the callers).
fn hline(img: &mut Bgr, y: i64, xl: i64, xr: i64, c: [u8; 3]) {
    if y < 0 || y as usize >= img.h {
        return;
    }
    for x in xl.max(0)..=xr.min(img.w as i64 - 1) {
        let i = (y as usize * img.w + x as usize) * 3;
        img.data[i..i + 3].copy_from_slice(&c);
    }
}

/// clipLine(Size2l, ...): Cohen-Sutherland with OpenCV's integer/double arithmetic.
fn clip_line(w: i64, h: i64, p1: &mut (i64, i64), p2: &mut (i64, i64)) -> bool {
    let (right, bottom) = (w - 1, h - 1);
    if w <= 0 || h <= 0 {
        return false;
    }
    let (x1, y1) = (&mut p1.0, &mut p1.1);
    let (x2, y2) = (&mut p2.0, &mut p2.1);
    let code = |x: i64, y: i64| {
        (x < 0) as i32 + (x > right) as i32 * 2 + (y < 0) as i32 * 4 + (y > bottom) as i32 * 8
    };
    let mut c1 = code(*x1, *y1);
    let mut c2 = code(*x2, *y2);
    if (c1 & c2) == 0 && (c1 | c2) != 0 {
        if c1 & 12 != 0 {
            let a = if c1 < 8 { 0 } else { bottom };
            *x1 += ((a - *y1) as f64 * (*x2 - *x1) as f64 / (*y2 - *y1) as f64) as i64;
            *y1 = a;
            c1 = (*x1 < 0) as i32 + (*x1 > right) as i32 * 2;
        }
        if c2 & 12 != 0 {
            let a = if c2 < 8 { 0 } else { bottom };
            *x2 += ((a - *y2) as f64 * (*x2 - *x1) as f64 / (*y2 - *y1) as f64) as i64;
            *y2 = a;
            c2 = (*x2 < 0) as i32 + (*x2 > right) as i32 * 2;
        }
        if (c1 & c2) == 0 && (c1 | c2) != 0 {
            if c1 != 0 {
                let a = if c1 == 1 { 0 } else { right };
                *y1 += ((a - *x1) as f64 * (*y2 - *y1) as f64 / (*x2 - *x1) as f64) as i64;
                *x1 = a;
                c1 = 0;
            }
            if c2 != 0 {
                let a = if c2 == 1 { 0 } else { right };
                *y2 += ((a - *x2) as f64 * (*y2 - *y1) as f64 / (*x2 - *x1) as f64) as i64;
                *x2 = a;
                c2 = 0;
            }
        }
    }
    (c1 | c2) == 0
}

/// Line (LineIterator, 8-connected, left to right) on integer points; clipLine'd through i32 as OpenCV does.
fn line8(img: &mut Bgr, p1: (i64, i64), p2: (i64, i64), c: [u8; 3]) {
    let (w, h) = (img.w as i64, img.h as i64);
    let (mut p1, mut p2) = (
        (p1.0 as i32 as i64, p1.1 as i32 as i64),
        (p2.0 as i32 as i64, p2.1 as i32 as i64),
    );
    let out = |p: (i64, i64)| (p.0 as i32 as u32) >= w as u32 || (p.1 as i32 as u32) >= h as u32;
    if (out(p1) || out(p2)) && !clip_line(w, h, &mut p1, &mut p2) {
        return;
    }
    let (mut dx, mut dy) = (p2.0 - p1.0, p2.1 - p1.1);
    let (mut sx, mut sy) = (1i64, 1i64);
    if dx < 0 {
        dx = -dx;
        dy = -dy;
        p1 = p2;
    }
    if dy < 0 {
        dy = -dy;
        sy = -1;
    }
    let vert = dy > dx;
    if vert {
        std::mem::swap(&mut dx, &mut dy);
        std::mem::swap(&mut sx, &mut sy);
    }
    let mut err = dx - (dy + dy);
    let (plus_delta, minus_delta) = (dx + dx, -(dy + dy));
    let (mut minus_shift, mut plus_shift, mut minus_step, mut plus_step) = (sx, 0i64, 0i64, sy);
    if vert {
        std::mem::swap(&mut plus_step, &mut plus_shift);
        std::mem::swap(&mut minus_step, &mut minus_shift);
    }
    let mut p = p1;
    for _ in 0..dx + 1 {
        put(img, p.0, p.1, c);
        let mask = if err < 0 { -1 } else { 0 };
        err += minus_delta + (plus_delta & mask);
        p.0 += minus_shift + (plus_shift & mask);
        p.1 += minus_step + (plus_step & mask);
    }
}

/// Line2: the 8-connected line on XY_SHIFT fixed-point ends (edges of filled polygons).
fn line2(img: &mut Bgr, mut p1: (i64, i64), mut p2: (i64, i64), c: [u8; 3]) {
    if !clip_line(
        (img.w as i64) << XY_SHIFT,
        (img.h as i64) << XY_SHIFT,
        &mut p1,
        &mut p2,
    ) {
        return;
    }
    let (mut dx, mut dy) = (p2.0 - p1.0, p2.1 - p1.1);
    let j = if dx < 0 { -1 } else { 0 };
    let ax = (dx ^ j) - j;
    let i = if dy < 0 { -1 } else { 0 };
    let ay = (dy ^ i) - i;
    let (x_step, y_step, ecount);
    if ax > ay {
        dy = (dy ^ j) - j;
        if j != 0 {
            std::mem::swap(&mut p1, &mut p2);
        }
        x_step = XY_ONE;
        y_step = dy * XY_ONE / (ax | 1);
        ecount = (p2.0 - p1.0) >> XY_SHIFT;
    } else {
        dx = (dx ^ i) - i;
        if i != 0 {
            std::mem::swap(&mut p1, &mut p2);
        }
        x_step = dx * XY_ONE / (ay | 1);
        y_step = XY_ONE;
        ecount = (p2.1 - p1.1) >> XY_SHIFT;
    }
    p1.0 += XY_ONE >> 1;
    p1.1 += XY_ONE >> 1;
    put(
        img,
        (p2.0 + (XY_ONE >> 1)) >> XY_SHIFT,
        (p2.1 + (XY_ONE >> 1)) >> XY_SHIFT,
        c,
    );
    if ax > ay {
        p1.0 >>= XY_SHIFT;
        for _ in 0..=ecount.max(-1) {
            put(img, p1.0, p1.1 >> XY_SHIFT, c);
            p1.0 += 1;
            p1.1 += y_step;
        }
    } else {
        p1.1 >>= XY_SHIFT;
        for _ in 0..=ecount.max(-1) {
            put(img, p1.0 >> XY_SHIFT, p1.1, c);
            p1.0 += x_step;
            p1.1 += 1;
        }
    }
    let _ = x_step;
}

const SLOPE_CORR: [i64; 32] = [
    181, 181, 181, 182, 182, 183, 184, 185, 187, 188, 190, 192, 194, 196, 198, 201, 203, 206, 209, 211, 214,
    218, 221, 224, 227, 231, 235, 238, 242, 246, 250, 254,
];
const FILTER: [i64; 64] = [
    168, 177, 185, 194, 202, 210, 218, 224, 231, 236, 241, 246, 249, 252, 254, 254, 254, 254, 252, 249, 246,
    241, 236, 231, 224, 218, 210, 202, 194, 185, 177, 168, 158, 149, 140, 131, 122, 114, 105, 97, 89, 82, 75,
    68, 62, 56, 50, 45, 40, 36, 32, 28, 25, 22, 19, 16, 14, 12, 11, 9, 8, 7, 5, 5,
];

/// LineAA on XY_SHIFT fixed-point ends (BGR).
fn line_aa(img: &mut Bgr, mut p1: (i64, i64), mut p2: (i64, i64), c: [u8; 3]) {
    let (w0, h0) = (img.w as i64, img.h as i64);
    if !clip_line(w0 << XY_SHIFT, h0 << XY_SHIFT, &mut p1, &mut p2) {
        return;
    }
    let (mut dx, mut dy) = (p2.0 - p1.0, p2.1 - p1.1);
    let mut j = if dx < 0 { -1 } else { 0 };
    let ax = (dx ^ j) - j;
    let mut i = if dy < 0 { -1 } else { 0 };
    let ay = (dy ^ i) - i;
    let (x_step, y_step, mut ecount, mut slope);
    let horiz = ax > ay;
    if horiz {
        dy = (dy ^ j) - j;
        if j != 0 {
            std::mem::swap(&mut p1, &mut p2);
        }
        x_step = XY_ONE;
        y_step = ((dy as u64) << XY_SHIFT) as i64 / (ax | 1);
        p2.0 += XY_ONE;
        ecount = (p2.0 >> XY_SHIFT) - (p1.0 >> XY_SHIFT);
        j = -(p1.0 & (XY_ONE - 1));
        p1.1 += ((y_step * j) >> XY_SHIFT) + (XY_ONE >> 1);
        slope = (y_step >> (XY_SHIFT - 5)) & 0x3f;
        slope ^= if y_step < 0 { 0x3f } else { 0 };
        i = (p1.0 >> (XY_SHIFT - 7)) & 0x78;
        j = (p2.0 >> (XY_SHIFT - 7)) & 0x78;
    } else {
        dx = (dx ^ i) - i;
        if i != 0 {
            std::mem::swap(&mut p1, &mut p2);
        }
        x_step = ((dx as u64) << XY_SHIFT) as i64 / (ay | 1);
        y_step = XY_ONE;
        p2.1 += XY_ONE;
        ecount = (p2.1 >> XY_SHIFT) - (p1.1 >> XY_SHIFT);
        j = -(p1.1 & (XY_ONE - 1));
        p1.0 += ((x_step * j) >> XY_SHIFT) + (XY_ONE >> 1);
        slope = (x_step >> (XY_SHIFT - 5)) & 0x3f;
        slope ^= if x_step < 0 { 0x3f } else { 0 };
        i = (p1.1 >> (XY_SHIFT - 7)) & 0x78;
        j = (p2.1 >> (XY_SHIFT - 7)) & 0x78;
    }
    let slope = if slope & 0x20 != 0 {
        0x100
    } else {
        SLOPE_CORR[slope as usize]
    };
    let mut ep = [0i64; 9];
    {
        let t0 = slope << 7;
        let t1 = ((0x78 - i) | 4) * slope;
        let t2 = (j | 4) * slope;
        ep[8] = slope;
        ep[1] = (((((j - i) & 0x78) | 4) * slope) >> 8) & 0x1ff;
        ep[3] = ep[1];
        ep[2] = (t1 >> 8) & 0x1ff;
        ep[4] = (((((j - i) + 0x80) | 4) * slope) >> 8) & 0x1ff;
        ep[5] = ((t1 + t0) >> 8) & 0x1ff;
        ep[6] = (t2 >> 8) & 0x1ff;
        ep[7] = ((t2 + t0) >> 8) & 0x1ff;
    }
    let blend = |img: &mut Bgr, x: i64, y: i64, a: i64| {
        let k = (y as usize * img.w + x as usize) * 3;
        for (ch, &cc) in c.iter().enumerate() {
            let mut v = img.data[k + ch] as i64;
            v += ((cc as i64 - v) * a + 127) >> 8;
            v += ((cc as i64 - v) * a + 127) >> 8;
            img.data[k + ch] = v as u8;
        }
    };
    let corr = |s: i64, e: i64| {
        ep[((((s >= 2) as i64 + 1) & (s | 2)) * 3 + (((e >= 2) as i64 + 1) & (e | 2))) as usize]
    };
    let mut scount = 0i64;
    if horiz {
        let mut x = p1.0 >> XY_SHIFT;
        while ecount >= 0 {
            if (x as u64) < w0 as u64 {
                let y = (p1.1 >> XY_SHIFT) - 1;
                let ec = corr(scount, ecount);
                let dist = ((p1.1 >> (XY_SHIFT - 5)) & 31) as usize;
                for (k, f) in [FILTER[dist + 32], FILTER[dist], FILTER[63 - dist]]
                    .into_iter()
                    .enumerate()
                {
                    let yy = y + k as i64;
                    if (yy as u64) < h0 as u64 {
                        blend(img, x, yy, ((ec * f) >> 8) & 0xff);
                    }
                }
            }
            x += 1;
            p1.1 += y_step;
            scount += 1;
            ecount -= 1;
        }
    } else {
        let mut y = p1.1 >> XY_SHIFT;
        while ecount >= 0 {
            if (y as u64) < h0 as u64 {
                let x = (p1.0 >> XY_SHIFT) - 1;
                let ec = corr(scount, ecount);
                let dist = ((p1.0 >> (XY_SHIFT - 5)) & 31) as usize;
                for (k, f) in [FILTER[dist + 32], FILTER[dist], FILTER[63 - dist]]
                    .into_iter()
                    .enumerate()
                {
                    let xx = x + k as i64;
                    if (xx as u64) < w0 as u64 {
                        blend(img, xx, y, ((ec * f) >> 8) & 0xff);
                    }
                }
            }
            y += 1;
            p1.0 += x_step;
            scount += 1;
            ecount -= 1;
        }
    }
}

/// Circle: the integer midpoint circle (thin or filled), LINE_8 thickness 1 / filled.
fn circle_int(img: &mut Bgr, center: (i64, i64), radius: i64, c: [u8; 3], fill: bool) {
    let (w, h) = (img.w as i64, img.h as i64);
    let (mut err, mut dx, mut dy, mut plus, mut minus) = (0i64, radius, 0i64, 1i64, (radius << 1) - 1);
    let inside = center.0 >= radius && center.0 < w - radius && center.1 >= radius && center.1 < h - radius;
    while dx >= dy {
        let (y11, y12, y21, y22) = (center.1 - dy, center.1 + dy, center.1 - dx, center.1 + dx);
        let (mut x11, mut x12, mut x21, mut x22) =
            (center.0 - dx, center.0 + dx, center.0 - dy, center.0 + dy);
        if inside {
            for (y, xa, xb) in [(y11, x11, x12), (y12, x11, x12), (y21, x21, x22), (y22, x21, x22)] {
                if fill {
                    hline(img, y, xa, xb, c);
                } else {
                    put(img, xa, y, c);
                    put(img, xb, y, c);
                }
            }
        } else if x11 < w && x12 >= 0 && y21 < h && y22 >= 0 {
            if fill {
                x11 = x11.max(0);
                x12 = x12.min(w - 1);
            }
            for y in [y11, y12] {
                if y >= 0 && y < h {
                    if fill {
                        hline(img, y, x11, x12, c);
                    } else {
                        if x11 >= 0 {
                            put(img, x11, y, c);
                        }
                        if x12 < w {
                            put(img, x12, y, c);
                        }
                    }
                }
            }
            if x21 < w && x22 >= 0 {
                if fill {
                    x21 = x21.max(0);
                    x22 = x22.min(w - 1);
                }
                for y in [y21, y22] {
                    if y >= 0 && y < h {
                        if fill {
                            hline(img, y, x21, x22, c);
                        } else {
                            if x21 >= 0 {
                                put(img, x21, y, c);
                            }
                            if x22 < w {
                                put(img, x22, y, c);
                            }
                        }
                    }
                }
            }
        }
        dy += 1;
        err += plus;
        plus += 2;
        let mask = if err <= 0 { 0 } else { -1 };
        err -= minus & mask;
        dx += mask;
        minus -= mask & 2;
    }
}

/// FillConvexPoly on points with `shift` fractional bits; `aa` selects LineAA edges and AA rounding.
fn fill_convex(img: &mut Bgr, v: &[(i64, i64)], c: [u8; 3], aa: bool, shift: i64) {
    let npts = v.len();
    let delta = (1i64 << shift) >> 1;
    let (delta1, delta2) = if aa {
        (XY_ONE - 1, 0)
    } else {
        (XY_ONE >> 1, XY_ONE >> 1)
    };
    let up = |p: (i64, i64)| (p.0 << (XY_SHIFT - shift), p.1 << (XY_SHIFT - shift));
    let mut p0 = up(v[npts - 1]);
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (v[0].0, v[0].0, v[0].1, v[0].1);
    let mut imin = 0usize;
    for (i, &pv) in v.iter().enumerate() {
        if pv.1 < ymin {
            ymin = pv.1;
            imin = i;
        }
        ymax = ymax.max(pv.1);
        xmax = xmax.max(pv.0);
        xmin = xmin.min(pv.0);
        let p = up(pv);
        if !aa {
            if shift == 0 {
                line8(
                    img,
                    (p0.0 >> XY_SHIFT, p0.1 >> XY_SHIFT),
                    (p.0 >> XY_SHIFT, p.1 >> XY_SHIFT),
                    c,
                );
            } else {
                line2(img, p0, p, c);
            }
        } else {
            line_aa(img, p0, p, c);
        }
        p0 = p;
    }
    let (xmin, xmax) = ((xmin + delta) >> shift, (xmax + delta) >> shift);
    let (ymin, ymax) = ((ymin + delta) >> shift, (ymax + delta) >> shift);
    let (w, h) = (img.w as i64, img.h as i64);
    if npts < 3
        || (xmax as i32) < 0
        || (ymax as i32) < 0
        || xmin as i32 as i64 >= w
        || ymin as i32 as i64 >= h
    {
        return;
    }
    let ymax = ymax.min(h - 1) as i32 as i64;
    #[derive(Clone, Copy)]
    struct Edge {
        idx: usize,
        di: usize,
        x: i64,
        dx: i64,
        ye: i64,
    }
    let mut y = ymin as i32 as i64;
    let mut edge = [
        Edge {
            idx: imin,
            di: 1,
            x: -XY_ONE,
            dx: 0,
            ye: y,
        },
        Edge {
            idx: imin,
            di: npts - 1,
            x: -XY_ONE,
            dx: 0,
            ye: y,
        },
    ];
    let mut edges = npts as i64;
    loop {
        if !aa || y < ymax || y == ymin as i32 as i64 {
            for e in edge.iter_mut() {
                if y >= e.ye {
                    let mut idx0 = e.idx;
                    let mut idx = idx0 + e.di;
                    if idx >= npts {
                        idx -= npts;
                    }
                    loop {
                        let go = edges > 0;
                        edges -= 1;
                        if !go {
                            break;
                        }
                        let ty = ((v[idx].1 + delta) >> shift) as i32 as i64;
                        if ty > y {
                            let (mut xs, mut xe) = (v[idx0].0, v[idx].0);
                            if shift != XY_SHIFT {
                                xs <<= XY_SHIFT - shift;
                                xe <<= XY_SHIFT - shift;
                            }
                            e.ye = ty;
                            e.dx = ((xe - xs) * 2 + (ty - y)) / (2 * (ty - y));
                            e.x = xs;
                            e.idx = idx;
                            break;
                        }
                        idx0 = idx;
                        idx += e.di;
                        if idx >= npts {
                            idx -= npts;
                        }
                    }
                }
            }
        }
        if edges < 0 {
            break;
        }
        if y >= 0 {
            let (l, r) = if edge[0].x > edge[1].x { (1, 0) } else { (0, 1) };
            let xx1 = ((edge[l].x + delta1) >> XY_SHIFT) as i32 as i64;
            let xx2 = ((edge[r].x + delta2) >> XY_SHIFT) as i32 as i64;
            if xx2 >= 0 && xx1 < w {
                hline(img, y, xx1.max(0), xx2.min(w - 1), c);
            }
        }
        edge[0].x += edge[0].dx;
        edge[1].x += edge[1].dx;
        y += 1;
        if y > ymax {
            break;
        }
    }
}

/// OpenCV's SinTable (drawing.cpp): sin of 0..=450 degrees, as written there (f32).
#[allow(clippy::approx_constant, clippy::excessive_precision)]
const SIN: [f32; 451] = [
    0.0000000, 0.0174524, 0.0348995, 0.0523360, 0.0697565, 0.0871557, 0.1045285, 0.1218693, 0.1391731,
    0.1564345, 0.1736482, 0.1908090, 0.2079117, 0.2249511, 0.2419219, 0.2588190, 0.2756374, 0.2923717,
    0.3090170, 0.3255682, 0.3420201, 0.3583679, 0.3746066, 0.3907311, 0.4067366, 0.4226183, 0.4383711,
    0.4539905, 0.4694716, 0.4848096, 0.5000000, 0.5150381, 0.5299193, 0.5446390, 0.5591929, 0.5735764,
    0.5877853, 0.6018150, 0.6156615, 0.6293204, 0.6427876, 0.6560590, 0.6691306, 0.6819984, 0.6946584,
    0.7071068, 0.7193398, 0.7313537, 0.7431448, 0.7547096, 0.7660444, 0.7771460, 0.7880108, 0.7986355,
    0.8090170, 0.8191520, 0.8290376, 0.8386706, 0.8480481, 0.8571673, 0.8660254, 0.8746197, 0.8829476,
    0.8910065, 0.8987940, 0.9063078, 0.9135455, 0.9205049, 0.9271839, 0.9335804, 0.9396926, 0.9455186,
    0.9510565, 0.9563048, 0.9612617, 0.9659258, 0.9702957, 0.9743701, 0.9781476, 0.9816272, 0.9848078,
    0.9876883, 0.9902681, 0.9925462, 0.9945219, 0.9961947, 0.9975641, 0.9986295, 0.9993908, 0.9998477,
    1.0000000, 0.9998477, 0.9993908, 0.9986295, 0.9975641, 0.9961947, 0.9945219, 0.9925462, 0.9902681,
    0.9876883, 0.9848078, 0.9816272, 0.9781476, 0.9743701, 0.9702957, 0.9659258, 0.9612617, 0.9563048,
    0.9510565, 0.9455186, 0.9396926, 0.9335804, 0.9271839, 0.9205049, 0.9135455, 0.9063078, 0.8987940,
    0.8910065, 0.8829476, 0.8746197, 0.8660254, 0.8571673, 0.8480481, 0.8386706, 0.8290376, 0.8191520,
    0.8090170, 0.7986355, 0.7880108, 0.7771460, 0.7660444, 0.7547096, 0.7431448, 0.7313537, 0.7193398,
    0.7071068, 0.6946584, 0.6819984, 0.6691306, 0.6560590, 0.6427876, 0.6293204, 0.6156615, 0.6018150,
    0.5877853, 0.5735764, 0.5591929, 0.5446390, 0.5299193, 0.5150381, 0.5000000, 0.4848096, 0.4694716,
    0.4539905, 0.4383711, 0.4226183, 0.4067366, 0.3907311, 0.3746066, 0.3583679, 0.3420201, 0.3255682,
    0.3090170, 0.2923717, 0.2756374, 0.2588190, 0.2419219, 0.2249511, 0.2079117, 0.1908090, 0.1736482,
    0.1564345, 0.1391731, 0.1218693, 0.1045285, 0.0871557, 0.0697565, 0.0523360, 0.0348995, 0.0174524,
    0.0000000, -0.0174524, -0.0348995, -0.0523360, -0.0697565, -0.0871557, -0.1045285, -0.1218693,
    -0.1391731, -0.1564345, -0.1736482, -0.1908090, -0.2079117, -0.2249511, -0.2419219, -0.2588190,
    -0.2756374, -0.2923717, -0.3090170, -0.3255682, -0.3420201, -0.3583679, -0.3746066, -0.3907311,
    -0.4067366, -0.4226183, -0.4383711, -0.4539905, -0.4694716, -0.4848096, -0.5000000, -0.5150381,
    -0.5299193, -0.5446390, -0.5591929, -0.5735764, -0.5877853, -0.6018150, -0.6156615, -0.6293204,
    -0.6427876, -0.6560590, -0.6691306, -0.6819984, -0.6946584, -0.7071068, -0.7193398, -0.7313537,
    -0.7431448, -0.7547096, -0.7660444, -0.7771460, -0.7880108, -0.7986355, -0.8090170, -0.8191520,
    -0.8290376, -0.8386706, -0.8480481, -0.8571673, -0.8660254, -0.8746197, -0.8829476, -0.8910065,
    -0.8987940, -0.9063078, -0.9135455, -0.9205049, -0.9271839, -0.9335804, -0.9396926, -0.9455186,
    -0.9510565, -0.9563048, -0.9612617, -0.9659258, -0.9702957, -0.9743701, -0.9781476, -0.9816272,
    -0.9848078, -0.9876883, -0.9902681, -0.9925462, -0.9945219, -0.9961947, -0.9975641, -0.9986295,
    -0.9993908, -0.9998477, -1.0000000, -0.9998477, -0.9993908, -0.9986295, -0.9975641, -0.9961947,
    -0.9945219, -0.9925462, -0.9902681, -0.9876883, -0.9848078, -0.9816272, -0.9781476, -0.9743701,
    -0.9702957, -0.9659258, -0.9612617, -0.9563048, -0.9510565, -0.9455186, -0.9396926, -0.9335804,
    -0.9271839, -0.9205049, -0.9135455, -0.9063078, -0.8987940, -0.8910065, -0.8829476, -0.8746197,
    -0.8660254, -0.8571673, -0.8480481, -0.8386706, -0.8290376, -0.8191520, -0.8090170, -0.7986355,
    -0.7880108, -0.7771460, -0.7660444, -0.7547096, -0.7431448, -0.7313537, -0.7193398, -0.7071068,
    -0.6946584, -0.6819984, -0.6691306, -0.6560590, -0.6427876, -0.6293204, -0.6156615, -0.6018150,
    -0.5877853, -0.5735764, -0.5591929, -0.5446390, -0.5299193, -0.5150381, -0.5000000, -0.4848096,
    -0.4694716, -0.4539905, -0.4383711, -0.4226183, -0.4067366, -0.3907311, -0.3746066, -0.3583679,
    -0.3420201, -0.3255682, -0.3090170, -0.2923717, -0.2756374, -0.2588190, -0.2419219, -0.2249511,
    -0.2079117, -0.1908090, -0.1736482, -0.1564345, -0.1391731, -0.1218693, -0.1045285, -0.0871557,
    -0.0697565, -0.0523360, -0.0348995, -0.0174524, -0.0000000, 0.0174524, 0.0348995, 0.0523360, 0.0697565,
    0.0871557, 0.1045285, 0.1218693, 0.1391731, 0.1564345, 0.1736482, 0.1908090, 0.2079117, 0.2249511,
    0.2419219, 0.2588190, 0.2756374, 0.2923717, 0.3090170, 0.3255682, 0.3420201, 0.3583679, 0.3746066,
    0.3907311, 0.4067366, 0.4226183, 0.4383711, 0.4539905, 0.4694716, 0.4848096, 0.5000000, 0.5150381,
    0.5299193, 0.5446390, 0.5591929, 0.5735764, 0.5877853, 0.6018150, 0.6156615, 0.6293204, 0.6427876,
    0.6560590, 0.6691306, 0.6819984, 0.6946584, 0.7071068, 0.7193398, 0.7313537, 0.7431448, 0.7547096,
    0.7660444, 0.7771460, 0.7880108, 0.7986355, 0.8090170, 0.8191520, 0.8290376, 0.8386706, 0.8480481,
    0.8571673, 0.8660254, 0.8746197, 0.8829476, 0.8910065, 0.8987940, 0.9063078, 0.9135455, 0.9205049,
    0.9271839, 0.9335804, 0.9396926, 0.9455186, 0.9510565, 0.9563048, 0.9612617, 0.9659258, 0.9702957,
    0.9743701, 0.9781476, 0.9816272, 0.9848078, 0.9876883, 0.9902681, 0.9925462, 0.9945219, 0.9961947,
    0.9975641, 0.9986295, 0.9993908, 0.9998477, 1.0000000,
];

/// SinTable[angle] (degrees 0..=450) as OpenCV's float table; only multiples used by circles.
fn sin_table(angle: i32) -> f32 {
    SIN[angle as usize]
}

/// EllipseEx for a circle (axes equal, angle 0, full arc).
fn ellipse_ex(img: &mut Bgr, center: (i64, i64), r: i64, c: [u8; 3], thickness: i32, aa: bool) {
    let r = r.abs();
    let d = (r + (XY_ONE >> 1)) >> XY_SHIFT;
    let delta = if d < 3 {
        90
    } else if d < 10 {
        30
    } else if d < 15 {
        18
    } else {
        5
    };
    // ellipse2Poly (double), alpha = cos 0 = 1, beta = sin 0 = 0
    let mut pts: Vec<(f64, f64)> = Vec::new();
    let mut i = 0;
    while i < 360 + delta {
        let a = i.min(360);
        let x = r as f64 * sin_table(450 - a) as f64;
        let y = r as f64 * sin_table(a) as f64;
        pts.push((
            center.0 as f64 + x * 1.0 - y * 0.0,
            center.1 as f64 + x * 0.0 + y * 1.0,
        ));
        i += delta;
    }
    if pts.len() == 1 {
        pts = vec![(center.0 as f64, center.1 as f64); 2];
    }
    let mut v: Vec<(i64, i64)> = Vec::new();
    let mut prev = (-1i64, -1i64);
    for &(x, y) in &pts {
        let mut p = (
            round_even(x / XY_ONE as f64) << XY_SHIFT,
            round_even(y / XY_ONE as f64) << XY_SHIFT,
        );
        p.0 += round_even(x - p.0 as f64);
        p.1 += round_even(y - p.1 as f64);
        if p != prev {
            v.push(p);
            prev = p;
        }
    }
    if v.len() <= 1 {
        v = vec![center; 2];
    }
    if thickness >= 0 {
        poly_line(img, &v, false, c, thickness, aa, XY_SHIFT);
    } else {
        fill_convex(img, &v, c, aa, XY_SHIFT);
    }
}

/// ThickLine; `flags` bit 0/1: round cap at p0/p1.
#[allow(clippy::too_many_arguments)]
fn thick_line(
    img: &mut Bgr,
    mut p0: (i64, i64),
    mut p1: (i64, i64),
    c: [u8; 3],
    thickness: i32,
    aa: bool,
    flags: i32,
    shift: i64,
) {
    let (w, h) = (img.w as i64, img.h as i64);
    let inside = |p: (i64, i64)| p.0 >= 0 && p.1 >= 0 && p.0 < w && p.1 < h;
    if thickness > 1 && shift == 0 && (!inside(p0) || !inside(p1)) {
        let m = thickness as i64;
        p0 = (p0.0 + m, p0.1 + m);
        p1 = (p1.0 + m, p1.1 + m);
        clip_line(w + 2 * m, h + 2 * m, &mut p0, &mut p1);
        p0 = (p0.0 - m, p0.1 - m);
        p1 = (p1.0 - m, p1.1 - m);
    }
    let s = XY_SHIFT - shift;
    p0 = (p0.0 << s, p0.1 << s);
    p1 = (p1.0 << s, p1.1 << s);
    if thickness <= 1 {
        if !aa {
            let rd = |v: i64| (v + (XY_ONE >> 1)) >> XY_SHIFT;
            line8(img, (rd(p0.0), rd(p0.1)), (rd(p1.0), rd(p1.1)), c);
        } else {
            line_aa(img, p0, p1, c);
        }
        return;
    }
    let inv = 1.0 / XY_ONE as f64;
    let dx = (p0.0 - p1.0) as f64 * inv;
    let dy = (p1.1 - p0.1) as f64 * inv;
    let r = dx * dx + dy * dy;
    let odd = (thickness & 1) as f64;
    let t = (thickness as i64) << (XY_SHIFT - 1);
    if r.abs() > f64::EPSILON {
        let r = (t as f64 + odd * XY_ONE as f64 * 0.5) / r.sqrt();
        let dp = (round_even(dy * r), round_even(dx * r));
        let pt = [
            (p0.0 + dp.0, p0.1 + dp.1),
            (p0.0 - dp.0, p0.1 - dp.1),
            (p1.0 - dp.0, p1.1 - dp.1),
            (p1.0 + dp.0, p1.1 + dp.1),
        ];
        fill_convex(img, &pt, c, aa, XY_SHIFT);
    }
    for i in 0..2 {
        if flags & (i + 1) != 0 {
            if !aa {
                let center = (
                    (p0.0 + (XY_ONE >> 1)) >> XY_SHIFT,
                    (p0.1 + (XY_ONE >> 1)) >> XY_SHIFT,
                );
                circle_int(img, center, (t + (XY_ONE >> 1)) >> XY_SHIFT, c, true);
            } else {
                ellipse_ex(img, p0, t, c, -1, aa);
            }
        }
        p0 = p1;
    }
}

fn poly_line(
    img: &mut Bgr,
    v: &[(i64, i64)],
    closed: bool,
    c: [u8; 3],
    thickness: i32,
    aa: bool,
    shift: i64,
) {
    if v.is_empty() {
        return;
    }
    let start = if closed { v.len() - 1 } else { 0 };
    let mut flags = 2 + !closed as i32;
    let mut p0 = v[start];
    for &p in &v[!closed as usize..] {
        thick_line(img, p0, p, c, thickness, aa, flags, shift);
        p0 = p;
        flags = 2;
    }
}

/// cv2.circle (thickness < 0 fills).
pub fn circle(img: &mut Bgr, center: (i32, i32), radius: i32, color: [u8; 3], thickness: i32, lt: LineType) {
    assert!(radius >= 0, "circle: negative radius");
    let aa = lt == LineType::Aa;
    if thickness > 1 || aa {
        let c = ((center.0 as i64) << XY_SHIFT, (center.1 as i64) << XY_SHIFT);
        ellipse_ex(img, c, (radius as i64) << XY_SHIFT, color, thickness, aa);
    } else {
        circle_int(
            img,
            (center.0 as i64, center.1 as i64),
            radius as i64,
            color,
            thickness < 0,
        );
    }
}

/// cv2.line (thickness >= 1).
pub fn line(img: &mut Bgr, p0: (i32, i32), p1: (i32, i32), color: [u8; 3], thickness: i32, lt: LineType) {
    assert!(thickness > 0, "line: thickness must be positive");
    let p = |q: (i32, i32)| (q.0 as i64, q.1 as i64);
    thick_line(img, p(p0), p(p1), color, thickness, lt == LineType::Aa, 3, 0);
}

/// cv2.polylines with one contour.
pub fn polylines(
    img: &mut Bgr,
    pts: &[(i32, i32)],
    closed: bool,
    color: [u8; 3],
    thickness: i32,
    lt: LineType,
) {
    assert!(thickness >= 0, "polylines: negative thickness");
    let v: Vec<(i64, i64)> = pts.iter().map(|&(x, y)| (x as i64, y as i64)).collect();
    poly_line(img, &v, closed, color, thickness, lt == LineType::Aa, 0);
}
pub fn put_text(
    img: &mut Bgr,
    text: &str,
    org: (i32, i32),
    scale: f64,
    color: [u8; 3],
    thickness: i32,
    lt: LineType,
) {
    let _ = lt; // OpenCV 5 ignores the line type for text
    crate::text::put_text(img, text, org, scale, color, thickness)
}
pub fn get_text_size(text: &str, scale: f64, thickness: i32) -> ((i32, i32), i32) {
    crate::text::get_text_size(text, scale, thickness)
}
/// cv2.addWeighted on u8 (same shapes): OpenCV 5's kernel works in f32 as `fma(a, alpha, fma(b, beta,
/// gamma))`, rounded half to even and saturated; arrays shorter than 16 elements take its scalar tail
/// (`a*alpha + b*beta + gamma`, contracted by the compiler to `fma(a, alpha, b*beta) + gamma` here).
pub fn add_weighted_u8(a: &[u8], alpha: f64, b: &[u8], beta: f64, gamma: f64) -> Vec<u8> {
    assert_eq!(a.len(), b.len(), "add_weighted: sizes differ");
    let (al, be, ga) = (alpha as f32, beta as f32, gamma as f32);
    let sat = |v: f32| v.round_ties_even().clamp(0.0, 255.0) as u8;
    if a.len() < 16 {
        return a
            .iter()
            .zip(b)
            .map(|(&x, &y)| sat((x as f32).mul_add(al, y as f32 * be) + ga))
            .collect();
    }
    a.iter()
        .zip(b)
        .map(|(&x, &y)| sat((x as f32).mul_add(al, (y as f32).mul_add(be, ga))))
        .collect()
}

/// cv2.copyTo(src, mask, dst): pixels where the mask is non-zero.
pub fn copy_to_masked(src: &Bgr, mask: &Gray, dst: &mut Bgr) {
    assert!(
        src.w == dst.w && src.h == dst.h && mask.w == src.w && mask.h == src.h,
        "copy_to: sizes differ"
    );
    for (i, &m) in mask.data.iter().enumerate() {
        if m != 0 {
            dst.data[i * 3..i * 3 + 3].copy_from_slice(&src.data[i * 3..i * 3 + 3]);
        }
    }
}

/// `lut[cells]` (numpy fancy indexing of a colour table).
pub fn lut_bgr(cells: &Gray, lut: &[[u8; 3]]) -> Bgr {
    let data = cells.data.iter().flat_map(|&c| lut[c as usize]).collect();
    Bgr::new(cells.w, cells.h, data)
}

/// cv2.cvtColor(GRAY2BGR).
pub fn gray_to_bgr(g: &Gray) -> Bgr {
    Bgr::new(g.w, g.h, g.data.iter().flat_map(|&v| [v, v, v]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn horizontal_line_covers_its_ends() {
        let mut img = Bgr::filled(10, 5, [0, 0, 0]);
        line(&mut img, (2, 2), (6, 2), [1, 2, 3], 1, LineType::Line8);
        let lit: Vec<usize> = (0..10).filter(|&x| img.data[(2 * 10 + x) * 3] == 1).collect();
        assert_eq!(lit, vec![2, 3, 4, 5, 6]);
    }

    #[test]
    fn filled_circle_is_symmetric() {
        let mut img = Bgr::filled(21, 21, [0, 0, 0]);
        circle(&mut img, (10, 10), 6, [255, 255, 255], -1, LineType::Line8);
        for y in 0..21 {
            for x in 0..21 {
                assert_eq!(img.data[(y * 21 + x) * 3], img.data[(x * 21 + y) * 3]);
                assert_eq!(img.data[(y * 21 + x) * 3], img.data[(y * 21 + 20 - x) * 3]);
            }
        }
        assert_eq!(img.data[(10 * 21 + 10) * 3], 255);
    }

    #[test]
    fn add_weighted_rounds_half_to_even() {
        assert_eq!(add_weighted_u8(&[1; 16], 0.5, &[0; 16], 0.0, 0.0), vec![0; 16]);
        assert_eq!(add_weighted_u8(&[3; 16], 0.5, &[0; 16], 0.0, 0.0), vec![2; 16]);
    }
}
