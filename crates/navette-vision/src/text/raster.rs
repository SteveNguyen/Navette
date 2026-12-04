//! HarfBuzz 14.2.1's outline rasteriser (hb-raster-draw.cc) as OpenCV 5.1 drives it: identity transform, scale
//! factor 64 (outlines arrive in 26.6), fixed extents from the glyph extents, A8 coverage, rows bottom-up.

use super::font::{hb_roundf, Pen};

const PIXEL_BITS: i32 = 8;
const ONE_PIXEL: i32 = 1 << PIXEL_BITS;
const PIXEL_MASK: i32 = ONE_PIXEL - 1;
const FULL_COVERAGE: i32 = 2 * ONE_PIXEL * ONE_PIXEL;

#[derive(Clone, Copy)]
struct Edge {
    xl: i32,
    yl: i32,
    xh: i32,
    yh: i32,
    slope: i64,
    wind: i32,
}

/// A rendered glyph: extents in pixels (y up) and `w * h` coverage bytes, row 0 = bottom row (y = y0).
pub(crate) struct Image {
    pub x0: i32,
    pub y0: i32,
    pub w: usize,
    pub h: usize,
    pub buf: Vec<u8>,
}

pub(crate) struct Raster {
    edges: Vec<Edge>,
    extents: Option<(i32, i32, u32, u32)>,
    // hb_draw_state_t
    path_open: bool,
    start: (f32, f32),
    cur: (f32, f32),
}

impl Raster {
    pub fn new() -> Self {
        Raster {
            edges: Vec::new(),
            extents: None,
            path_open: false,
            start: (0.0, 0.0),
            cur: (0.0, 0.0),
        }
    }

    /// `hb_raster_draw_set_extents(zero)` followed, when the glyph has extents, by
    /// `hb_raster_draw_set_glyph_extents` (which drops back to auto extents when they are empty).
    pub fn set_glyph_extents(&mut self, ext: Option<(i32, i32, i32, i32)>) {
        self.extents = Some((0, 0, 0, 0));
        let Some((xb, yb, w, h)) = ext else { return };
        let x0 = xb as f32;
        let y0 = yb as f32;
        let x1 = xb as f32 + w as f32;
        let y1 = yb as f32 + h as f32;
        let (xmin, xmax, ymin, ymax) = (x0.min(x1), x0.max(x1), y0.min(y1), y0.max(y1));
        let (tx0, tx1, ty0, ty1) = (xmin / 64.0, xmax / 64.0, ymin / 64.0, ymax / 64.0);
        let ex0 = tx0.floor() as i32;
        let ey0 = ty0.floor() as i32;
        let ex1 = tx1.ceil() as i32;
        let ey1 = ty1.ceil() as i32;
        self.extents = if ex1 <= ex0 || ey1 <= ey0 {
            None
        } else {
            Some((ex0, ey0, (ex1 - ex0) as u32, (ey1 - ey0) as u32))
        };
    }

    fn emit_segment(&mut self, x0: f32, y0: f32, x1: f32, y1: f32) {
        let one = ONE_PIXEL as f32;
        let xa = hb_roundf(x0 * one) as i32;
        let ya = hb_roundf(y0 * one) as i32;
        let xb = hb_roundf(x1 * one) as i32;
        let yb = hb_roundf(y1 * one) as i32;
        if ya == yb {
            return;
        }
        let (xl, yl, xh, yh, wind) = if ya < yb {
            (xa, ya, xb, yb, 1)
        } else {
            (xb, yb, xa, ya, -1)
        };
        let slope = ((xh as i64 - xl as i64) * 65536) / (yh as i64 - yl as i64);
        self.edges.push(Edge {
            xl,
            yl,
            xh,
            yh,
            slope,
            wind,
        });
    }

    fn flatten_quadratic(&mut self, p: [f32; 6]) {
        let [mut x0, mut y0, mut x1, mut y1, mut x2, mut y2] = p;
        let mut depth = 0;
        let mut stack: Vec<([f32; 6], i32)> = Vec::new();
        loop {
            let mut dx = x0 + x2 - 2.0 * x1;
            let mut dy = y0 + y2 - 2.0 * y1;
            dx = dx.abs();
            dy = dy.abs();
            let flat = dx <= 0.25 && dy <= 0.25;
            if depth >= 16 || flat {
                self.emit_segment(x0, y0, x2, y2);
                let Some((n, d)) = stack.pop() else { return };
                [x0, y0, x1, y1, x2, y2] = n;
                depth = d;
                continue;
            }
            let (x01, y01) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
            let (x12, y12) = ((x1 + x2) * 0.5, (y1 + y2) * 0.5);
            let (xm, ym) = ((x01 + x12) * 0.5, (y01 + y12) * 0.5);
            stack.push(([xm, ym, x12, y12, x2, y2], depth + 1));
            x2 = xm;
            y2 = ym;
            x1 = x01;
            y1 = y01;
            depth += 1;
        }
    }

    fn flatten_cubic(&mut self, p: [f32; 8]) {
        let [mut x0, mut y0, mut x1, mut y1, mut x2, mut y2, mut x3, mut y3] = p;
        let mut depth = 0;
        let mut stack: Vec<([f32; 8], i32)> = Vec::new();
        loop {
            // Unused by Rubik (quadratic outlines); FMA placement here is unverified.
            let d10x = (2.0 * x0 - 3.0 * x1 + x3).abs();
            let d10y = (2.0 * y0 - 3.0 * y1 + y3).abs();
            let d20x = (x0 - 3.0 * x2 + 2.0 * x3).abs();
            let d20y = (y0 - 3.0 * y2 + 2.0 * y3).abs();
            let flat = d10x <= 0.5 && d10y <= 0.5 && d20x <= 0.5 && d20y <= 0.5;
            if depth >= 16 || flat {
                self.emit_segment(x0, y0, x3, y3);
                let Some((n, d)) = stack.pop() else { return };
                [x0, y0, x1, y1, x2, y2, x3, y3] = n;
                depth = d;
                continue;
            }
            let (x01, y01) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
            let (x12, y12) = ((x1 + x2) * 0.5, (y1 + y2) * 0.5);
            let (x23, y23) = ((x2 + x3) * 0.5, (y2 + y3) * 0.5);
            let (x012, y012) = ((x01 + x12) * 0.5, (y01 + y12) * 0.5);
            let (x123, y123) = ((x12 + x23) * 0.5, (y12 + y23) * 0.5);
            let (xm, ym) = ((x012 + x123) * 0.5, (y012 + y123) * 0.5);
            stack.push(([xm, ym, x123, y123, x23, y23, x3, y3], depth + 1));
            x3 = xm;
            y3 = ym;
            x2 = x012;
            y2 = y012;
            x1 = x01;
            y1 = y01;
            depth += 1;
        }
    }

    fn start_path(&mut self) {
        self.path_open = true;
        self.start = self.cur;
    }

    /// hb_raster_draw_render.
    pub fn render(&mut self) -> Image {
        let (x0, y0, w, h) = match self.extents {
            Some(e) => e,
            None if self.edges.is_empty() => (0, 0, 0, 0),
            None => {
                let e0 = self.edges[0];
                let (mut xmin, mut xmax, mut ymin, mut ymax) = (e0.xl, e0.xl, e0.yl, e0.yh);
                for e in &self.edges {
                    xmin = xmin.min(e.xl.min(e.xh));
                    xmax = xmax.max(e.xl.max(e.xh));
                    ymin = ymin.min(e.yl);
                    ymax = ymax.max(e.yh);
                }
                let x0 = xmin >> PIXEL_BITS;
                let y0 = ymin >> PIXEL_BITS;
                let x1 = (xmax + PIXEL_MASK) >> PIXEL_BITS;
                let y1 = (ymax + PIXEL_MASK) >> PIXEL_BITS;
                (x0, y0, (x1 - x0).max(0) as u32, (y1 - y0).max(0) as u32)
            }
        };
        let (w, h) = (w as usize, h as usize);
        let mut buf = vec![0u8; w * h];
        if !self.edges.is_empty() && w > 0 && h > 0 {
            let mut area = vec![0i32; w];
            let mut cover = vec![0i16; w];
            for row in 0..h {
                let y_top = ((y0 as i64 + row as i64) * ONE_PIXEL as i64)
                    .clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                let (mut x_min, mut x_max) = (w as u32, 0u32);
                for e in &self.edges {
                    // The active-edge list: an edge joins at its first row (clamped to row 0) and leaves once
                    // its top is at or below y_top; edges starting past the last row never join.
                    let start_row = ((e.yl >> PIXEL_BITS) - y0).max(0);
                    if start_row as usize >= h || start_row as usize > row || e.yh <= y_top {
                        continue;
                    }
                    sweep_edge_row(
                        &mut area, &mut cover, w as u32, x0, y_top, e, &mut x_min, &mut x_max,
                    );
                }
                if x_min <= x_max {
                    let rb = &mut buf[row * w..(row + 1) * w];
                    let mut acc = 0i32;
                    for x in x_min as usize..=x_max as usize {
                        acc += cover[x] as i32;
                        rb[x] = alpha(acc * (2 * ONE_PIXEL) - area[x]);
                        area[x] = 0;
                        cover[x] = 0;
                    }
                    if acc != 0 {
                        let b = alpha(acc * (2 * ONE_PIXEL));
                        rb[x_max as usize + 1..].iter_mut().for_each(|v| *v = b);
                    }
                }
            }
        }
        self.edges.clear();
        self.extents = None;
        Image { x0, y0, w, h, buf }
    }
}

fn alpha(val: i32) -> u8 {
    let a = val.unsigned_abs().min(FULL_COVERAGE as u32);
    ((a * 255 + (FULL_COVERAGE / 2) as u32) >> (2 * PIXEL_BITS + 1)) as u8
}

#[allow(clippy::too_many_arguments)]
fn cell_add(
    area: &mut [i32],
    cover: &mut [i16],
    width: u32,
    col: i32,
    fx0: i32,
    fy0: i32,
    fx1: i32,
    fy1: i32,
    wind: i32,
    x_min: &mut u32,
    x_max: &mut u32,
) {
    if col as u32 >= width {
        if col < 0 {
            let dy = fy1 - fy0;
            cover[0] = cover[0].wrapping_add((dy * wind) as i16);
            // x_max = max(x_max, 0) is a no-op on unsigned.
            *x_min = 0;
        }
        return;
    }
    let c = col as usize;
    let dy = fy1 - fy0;
    area[c] = area[c].wrapping_add((fx0 + fx1).wrapping_mul(dy).wrapping_mul(wind));
    cover[c] = cover[c].wrapping_add((dy * wind) as i16);
    *x_min = (*x_min).min(col as u32);
    *x_max = (*x_max).max(col as u32);
}

#[allow(clippy::too_many_arguments)]
fn sweep_edge_row(
    area: &mut [i32],
    cover: &mut [i16],
    width: u32,
    x_org: i32,
    y_top: i32,
    e: &Edge,
    x_min: &mut u32,
    x_max: &mut u32,
) {
    let y_bot = y_top + ONE_PIXEL;
    let ey0 = e.yl.max(y_top);
    let ey1 = e.yh.min(y_bot);
    if ey0 >= ey1 {
        return;
    }
    let clamp = |v: i64| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    let x0 = clamp(e.xl as i64 + (((ey0 as i64 - e.yl as i64) * e.slope) >> 16));
    let x1 = clamp(e.xl as i64 + (((ey1 as i64 - e.yl as i64) * e.slope) >> 16));
    let fy0 = ey0 - y_top;
    let fy1 = ey1 - y_top;
    let cx0 = x0 >> PIXEL_BITS;
    let fx0 = x0 & PIXEL_MASK;
    let cx1 = x1 >> PIXEL_BITS;
    let fx1 = x1 & PIXEL_MASK;
    let wind = e.wind;
    if cx0 == cx1 {
        cell_add(
            area,
            cover,
            width,
            cx0 - x_org,
            fx0,
            fy0,
            fx1,
            fy1,
            wind,
            x_min,
            x_max,
        );
        return;
    }
    let total_dx = x1 as i64 - x0 as i64;
    let total_dy = fy1 as i64 - fy0 as i64;
    let delta_fy = (ONE_PIXEL as i64 * total_dy / total_dx) as i32;
    if total_dx > 0 {
        let x_b = clamp((cx0 as i64 + 1) * ONE_PIXEL as i64);
        let mut fy_b = fy0 + (((x_b as i64 - x0 as i64) * total_dy) / total_dx) as i32;
        cell_add(
            area,
            cover,
            width,
            cx0 - x_org,
            fx0,
            fy0,
            ONE_PIXEL,
            fy_b,
            wind,
            x_min,
            x_max,
        );
        let mut fy_prev = fy_b;
        for cx in cx0 + 1..cx1 {
            fy_b = fy_prev + delta_fy;
            cell_add(
                area,
                cover,
                width,
                cx - x_org,
                0,
                fy_prev,
                ONE_PIXEL,
                fy_b,
                wind,
                x_min,
                x_max,
            );
            fy_prev = fy_b;
        }
        cell_add(
            area,
            cover,
            width,
            cx1 - x_org,
            0,
            fy_prev,
            fx1,
            fy1,
            wind,
            x_min,
            x_max,
        );
    } else {
        let x_b = clamp(cx0 as i64 * ONE_PIXEL as i64);
        let mut fy_b = fy0 + (((x_b as i64 - x0 as i64) * total_dy) / total_dx) as i32;
        cell_add(
            area,
            cover,
            width,
            cx0 - x_org,
            fx0,
            fy0,
            0,
            fy_b,
            wind,
            x_min,
            x_max,
        );
        let mut fy_prev = fy_b;
        let mut cx = cx0 - 1;
        while cx > cx1 {
            fy_b = fy_prev - delta_fy;
            cell_add(
                area,
                cover,
                width,
                cx - x_org,
                ONE_PIXEL,
                fy_prev,
                0,
                fy_b,
                wind,
                x_min,
                x_max,
            );
            fy_prev = fy_b;
            cx -= 1;
        }
        cell_add(
            area,
            cover,
            width,
            cx1 - x_org,
            ONE_PIXEL,
            fy_prev,
            fx1,
            fy1,
            wind,
            x_min,
            x_max,
        );
    }
}

/// hb_draw_funcs_t wrappers + the rasteriser's draw callbacks (points divided by the scale factor 64).
impl Pen for Raster {
    fn move_to(&mut self, x: f32, y: f32) {
        if self.path_open {
            self.close_path();
        }
        self.cur = (x, y);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        if !self.path_open {
            self.start_path();
        }
        let (cx, cy) = self.cur;
        self.emit_segment(cx / 64.0, cy / 64.0, x / 64.0, y / 64.0);
        self.cur = (x, y);
    }
    fn quadratic_to(&mut self, qx: f32, qy: f32, x: f32, y: f32) {
        if !self.path_open {
            self.start_path();
        }
        let (cx, cy) = self.cur;
        self.flatten_quadratic([cx / 64.0, cy / 64.0, qx / 64.0, qy / 64.0, x / 64.0, y / 64.0]);
        self.cur = (x, y);
    }
    fn cubic_to(&mut self, ax: f32, ay: f32, bx: f32, by: f32, x: f32, y: f32) {
        if !self.path_open {
            self.start_path();
        }
        let (cx, cy) = self.cur;
        self.flatten_cubic([
            cx / 64.0,
            cy / 64.0,
            ax / 64.0,
            ay / 64.0,
            bx / 64.0,
            by / 64.0,
            x / 64.0,
            y / 64.0,
        ]);
        self.cur = (x, y);
    }
    fn close_path(&mut self) {
        if self.path_open && self.start != self.cur {
            let ((sx, sy), (cx, cy)) = (self.start, self.cur);
            self.emit_segment(cx / 64.0, cy / 64.0, sx / 64.0, sy / 64.0);
        }
        self.path_open = false;
        self.start = (0.0, 0.0);
        self.cur = (0.0, 0.0);
    }
}
