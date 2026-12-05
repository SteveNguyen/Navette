//! Port of runtime/slam_view.py: the SLAM shadow's picture for the status page (is the relocalisation right?).
//! The saved home map (light grey) with the current chunk's walls (orange) placed by its T and the robot: when
//! the place is right, the orange walls lie on the grey ones. Only these two layers (no grid, no frontier, no
//! path: the navigator's own view is the preview next to it). Map frame as the preview's map: x up, y left.
//! OpenCV's drawing is navette-vision's `draw` (circle, line, Hershey text), its JPEG `jpeg`.

use navette_core::geometry::Point2;
use navette_vision::draw::{circle, get_text_size, line, put_text, LineType};
use navette_vision::image::Bgr;
use serde_json::{json, Value};

use crate::numpy::cos_sin;

/// px, the longer side
pub const SIZE: f64 = 480.0;
/// around the saved map
pub const MARGIN_M: f64 = 1.0;
pub const GREY: [u8; 3] = [175, 175, 175];
pub const ORANGE: [u8; 3] = [0, 130, 255];
pub const ROBOT: [u8; 3] = [150, 0, 150];
pub const GOAL: [u8; 3] = [0, 160, 0];
/// px of text above the map
pub const TOP: i64 = 40;
pub const FONT: f64 = 0.45;

/// (lo, hi, k, h, w): the extent (x up, y left), the scale (px / m), the map's size in px.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Frame {
    lo: Point2,
    hi: Point2,
    k: f64,
    h: i64,
    w: i64,
}

/// map_points: obstacle points of the saved map (map frame), or empty (a new home: the view follows the
/// chunk). The background (white + the map) is drawn once per frame.
#[derive(Clone, Debug)]
pub struct SlamView {
    pub map_points: Vec<Point2>,
    frame: Option<Frame>,
    bg: Option<Bgr>,
}

fn min_max(pts: &[Point2]) -> (Point2, Point2) {
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for p in pts {
        for k in 0..2 {
            // numpy's min / max (NaN propagates)
            if p[k] < lo[k] || p[k].is_nan() {
                lo[k] = p[k];
            }
            if p[k] > hi[k] || p[k].is_nan() {
                hi[k] = p[k];
            }
        }
    }
    (lo, hi)
}

impl SlamView {
    pub fn new(map_points: Vec<Point2>) -> Self {
        let mut v = Self {
            map_points,
            frame: None,
            bg: None,
        };
        if !v.map_points.is_empty() {
            let pts = v.map_points.clone();
            v.set_frame(&pts);
        }
        v
    }

    /// Extent of pts + MARGIN_M, the scale, and the background with the saved map.
    fn set_frame(&mut self, pts: &[Point2]) {
        let (mn, mx) = min_max(pts);
        let lo = [mn[0] - MARGIN_M, mn[1] - MARGIN_M];
        let hi = [mx[0] + MARGIN_M, mx[1] + MARGIN_M];
        let (dx, dy) = (hi[0] - lo[0], hi[1] - lo[1]);
        let k = SIZE / if dy > dx { dy } else { dx }; // Python's max(a, b): the first of equal ones
        let h = (dx * k).ceil() as i64;
        let w = (dy * k).ceil() as i64;
        self.frame = Some(Frame { lo, hi, k, h, w });
        // TOP px: two text lines on top
        let mut bg = Bgr::filled(w.max(0) as usize, (h + TOP).max(0) as usize, [255; 3]);
        let pts = self.map_points.clone();
        self.dots(&mut bg, &pts, GREY);
        self.bg = Some(bg);
    }

    /// How a pixel of the picture maps to the map frame (for the page's goal): x = x_max - (row - top) / k,
    /// y = y_max - col / k; a heading h points along (col, row) = (-sin h, -cos h). None before the first
    /// picture.
    pub fn frame(&self) -> Option<Value> {
        let f = self.frame?;
        Some(json!({"x_max": f.hi[0], "y_max": f.hi[1], "k": f.k, "top": TOP}))
    }

    /// A map point -> (col, row) pixel (row 0 at x max, col 0 at y max), and whether it is inside. Panics before
    /// the first frame (Python: a TypeError).
    pub fn px(&self, p: &Point2) -> (i64, i64, bool) {
        let f = self.frame.expect("a frame");
        // numpy's astype(int): truncation toward zero
        let col = ((f.hi[1] - p[1]) * f.k) as i64;
        let row = ((f.hi[0] - p[0]) * f.k) as i64 + TOP;
        let ok = col >= 0 && col < f.w - 1 && row >= TOP && row < f.h + TOP - 1;
        (col, row, ok)
    }

    /// A circle at pose (x, y, heading; map frame) with a line along its heading.
    fn arrow(&self, img: &mut Bgr, pose: [f64; 3], color: [u8; 3], radius: f64) {
        let (col, row, ok) = self.px(&[pose[0], pose[1]]);
        if ok {
            let k = self.frame.expect("a frame").k;
            let c = (col as i32, row as i32);
            circle(img, c, 4.max((radius * k) as i32), color, 2, LineType::Line8);
            let (cs, sn) = cos_sin(pose[2]);
            let tip = (
                (c.0 as f64 - 0.35 * k * sn) as i32,
                (c.1 as f64 - 0.35 * k * cs) as i32,
            );
            line(img, c, tip, color, 2, LineType::Line8);
        }
    }

    /// 2x2 px dots.
    fn dots(&self, img: &mut Bgr, pts: &[Point2], color: [u8; 3]) {
        let w = img.w;
        for p in pts {
            let (col, row, ok) = self.px(p);
            if !ok {
                continue;
            }
            for dr in 0..2 {
                for dc in 0..2 {
                    let i = ((row + dr) as usize * w + (col + dc) as usize) * 3;
                    img.data[i..i + 3].copy_from_slice(&color);
                }
            }
        }
    }

    /// The picture (BGR): chunk_points (map frame) in orange, robot (x, y, heading) or None, goal (x, y,
    /// heading) in green or None. The frame holds everything: a new home's frames on the chunk (it is the map)
    /// every picture; with a saved map, the frame grows when the chunk or the robot leaves it (robot test
    /// 2026-11-24: a misplaced chunk and the robot were drawn off the picture).
    pub fn draw(
        &mut self,
        chunk_points: Option<&[Point2]>,
        robot: Option<[f64; 3]>,
        line1: &str,
        line2: &str,
        goal: Option<[f64; 3]>,
    ) -> Bgr {
        let mut pts: Vec<Point2> = chunk_points.map_or(Vec::new(), |c| c.to_vec());
        pts.extend(robot.map(|r| [r[0], r[1]]));
        pts.extend(goal.map(|g| [g[0], g[1]]));
        if self.map_points.is_empty() {
            let p = if pts.is_empty() { vec![[0.0, 0.0]] } else { pts };
            self.set_frame(&p);
        } else if !pts.is_empty() {
            let f = self.frame.expect("a frame");
            let (mn, mx) = min_max(&pts);
            if mn[0] < f.lo[0] || mn[1] < f.lo[1] || mx[0] > f.hi[0] || mx[1] > f.hi[1] {
                let mut all = self.map_points.clone();
                all.extend(pts);
                self.set_frame(&all);
            }
        }
        let mut img = self.bg.clone().expect("a background");
        if let Some(c) = chunk_points {
            self.dots(&mut img, c, ORANGE);
        }
        if let Some(g) = goal {
            self.arrow(&mut img, g, GOAL, 0.1);
        }
        if let Some(r) = robot {
            self.arrow(&mut img, r, ROBOT, 0.13);
        }
        for (y, text) in [(16, line1), (34, line2)] {
            if !text.is_empty() {
                let t = fit(text, img.w as i32 - 12);
                put_text(&mut img, &t, (6, y), FONT, [0, 0, 0], 1, LineType::Aa);
            }
        }
        img
    }
}

/// text cut (with '...') to fit width px at FONT.
pub fn fit(text: &str, width: i32) -> String {
    let size = |t: &str| get_text_size(t, FONT, 1).0 .0;
    if size(text) <= width {
        return text.to_string();
    }
    let mut t: Vec<char> = text.chars().collect();
    while t.len() > 1 && size(&format!("{}...", t.iter().collect::<String>())) > width {
        t.pop();
    }
    format!("{}...", t.iter().collect::<String>())
}

/// runtime/preview.py `jpeg(img, quality=70)`: JPEG bytes.
pub fn jpeg(img: &Bgr, quality: u8) -> Vec<u8> {
    navette_vision::jpeg::encode_bgr(img, quality)
}
