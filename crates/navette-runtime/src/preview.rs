//! Port of `python/navette/runtime/preview.py`: the status page's preview picture (GET /api/preview.jpg), drawn
//! from a [`View`] (what the loop keeps every page.preview_s): the camera 640x360 with the drivable floor tinted
//! green and the `under` mask orange | the map 360x360 around the robot. A frame without a picture (an adapter
//! that has the floor mask only, as the microduck's) gets the mask on grey [`NO_PICTURE`], as the microduck
//! branch's preview.py does.
//!
//! OpenCV's calls are navette-vision's: `resize` (INTER_AREA for the picture, INTER_NEAREST for the masks and
//! the map's cells), `draw` (circles, lines, putText), `jpeg`. The tints (cv2.addWeighted + copyTo) are a
//! 256-entry table per channel built with addWeighted's own f32 rounding, applied to the masked pixels only:
//! integer work per pixel, which matters on the RK3566 the microduck runs it on. The pixels match OpenCV's
//! where navette-vision's ports do; the JPEG bytes do not (navette-vision `jpeg`).

use navette_core::geometry::Point2;
use navette_vision::draw::{circle, line, put_text, LineType};
use navette_vision::image::{Bgr, Gray};
use navette_vision::{jpeg as vjpeg, resize};

use crate::interfaces::Image;
use crate::nav_loop::{GridView, ScanView, View};

/// Grey of the camera half for an adapter whose frames carry no picture (View::image None).
pub const NO_PICTURE: u8 = 60;
/// The camera half.
pub const CAM_W: usize = 640;
pub const CAM_H: usize = 360;
/// The map half: +-MAP_HALF_M around the robot in MAP_SIZE x MAP_SIZE px.
pub const MAP_HALF_M: f64 = 2.5;
pub const MAP_SIZE: usize = 360;
/// cv2.imencode quality of preview.jpeg.
pub const JPEG_QUALITY: u8 = 70;

/// The map's colours (BGR): unknown, free, obstacle cells; scan ends on an obstacle / at the end of the seen
/// floor; frontier cells; path; robot.
pub const UNKNOWN: [u8; 3] = [150, 150, 150];
pub const FREE: [u8; 3] = [235, 245, 235];
pub const OBSTACLE: [u8; 3] = [40, 40, 150];
pub const SCAN_OBSTACLE: [u8; 3] = [0, 0, 230];
pub const SCAN_FLOOR: [u8; 3] = [0, 170, 0];
pub const FRONTIER: [u8; 3] = [200, 0, 200];
pub const PATH: [u8; 3] = [0, 110, 0];
pub const ROBOT: [u8; 3] = [120, 0, 120];
/// The tints: cv2.addWeighted(cam, alpha, full(colour), 1, 0) where the mask is set.
const DRIVE: (f32, [u8; 3]) = (0.6, [0, 100, 0]);
const UNDER: (f32, [u8; 3]) = (0.4, [0, 110, 150]);

/// Python's round() to an int (half to even), saturating as a pixel coordinate.
fn py_round_i32(v: f64) -> i32 {
    v.round_ties_even() as i32
}

/// draw_map: top-down view, +-half m around the robot, `size` px square: map frame x up in the image, y left.
/// Free (light), obstacle (dark red), unknown (grey), scan ends (red: obstacle, green: end of the seen floor),
/// the planner's frontier cells (magenta) and path (dark green), robot (purple: a circle of 0.13 m and its
/// heading, 0.3 m).
pub fn draw_map(view: &View, half: f64, size: usize) -> Bgr {
    let pose = view.pose;
    let k = size as f64 / (2.0 * half);
    // map-frame point -> pixel (col, row)
    let p = |x: f64, y: f64| {
        (
            py_round_i32((pose[1] + half - y) * k),
            py_round_i32((pose[0] + half - x) * k),
        )
    };
    let mut img = match &view.grid {
        Some(g) => grid_image(g, pose, half, size),
        None => Bgr::filled(size, size, UNKNOWN),
    };
    if let Some(scan) = &view.scan {
        for (b, d, o) in scan_ends(scan) {
            let q = (
                pose[0] + d * (pose[2] + b).cos(),
                pose[1] + d * (pose[2] + b).sin(),
            );
            let c = if o.is_finite() && o <= d + 1e-6 {
                SCAN_OBSTACLE
            } else {
                SCAN_FLOOR
            };
            circle(&mut img, p(q.0, q.1), 2, c, -1, LineType::Line8);
        }
    }
    for q in &view.frontier {
        circle(&mut img, p(q[0], q[1]), 1, FRONTIER, -1, LineType::Line8);
    }
    if let Some(path) = &view.path {
        for w in path.windows(2) {
            line(
                &mut img,
                p(w[0][0], w[0][1]),
                p(w[1][0], w[1][1]),
                PATH,
                2,
                LineType::Line8,
            );
        }
    }
    let (c, s) = (pose[2].cos(), pose[2].sin());
    let r = (0.13 * k) as i32; // Python int(): truncation
    circle(&mut img, p(pose[0], pose[1]), r, ROBOT, 2, LineType::Line8);
    line(
        &mut img,
        p(pose[0], pose[1]),
        p(pose[0] + 0.3 * c, pose[1] + 0.3 * s),
        ROBOT,
        2,
        LineType::Line8,
    );
    img
}

/// The scan's ends: (bearing rad, free distance, obstacle distance) of each sector that has one (Scan::free:
/// NaN where unseen).
fn scan_ends(s: &ScanView) -> impl Iterator<Item = (f64, f64, f64)> + '_ {
    (0..s.bearing_deg.len()).filter_map(|k| {
        let (o, f) = (s.obstacle[k], s.floor[k]);
        if !s.seen[k] || o.is_nan() || f.is_nan() {
            return None;
        }
        Some((s.bearing_deg[k].to_radians(), o.min(f), o))
    })
}

/// The cells +-half around the robot (n = round(2 half / res) per side, 0 unknown, 1 free, 2 obstacle), rows:
/// decreasing x (i), columns: decreasing y (j), resized to size x size (INTER_NEAREST) through the colour
/// table.
fn grid_image(g: &GridView, pose: [f64; 3], half: f64, size: usize) -> Bgr {
    let n = (2.0 * half / g.res).round_ties_even() as usize;
    let i0 = ((pose[0] - half - g.x0) / g.res).floor() as i64;
    let j0 = ((pose[1] - half - g.y0) / g.res).floor() as i64;
    let gn = g.n as i64;
    let mut cells = vec![0u8; n * n];
    for a in 0..n {
        let i = i0 + a as i64;
        if i < 0 || i >= gn {
            continue;
        }
        let row = &mut cells[(n - 1 - a) * n..(n - a) * n];
        for b in 0..n {
            let j = j0 + b as i64;
            if j < 0 || j >= gn {
                continue;
            }
            let idx = (i * gn + j) as usize;
            row[n - 1 - b] = if g.obstacle[idx] {
                2
            } else if g.free[idx] {
                1
            } else {
                0
            };
        }
    }
    let big = resize::resize_nearest(&Gray::new(n, n, cells), size, size);
    let lut = [UNKNOWN, FREE, OBSTACLE];
    let data = big.data.iter().flat_map(|&c| lut[c as usize]).collect();
    Bgr::new(size, size, data)
}

/// The tint of one channel value: cv2.addWeighted(x, alpha, colour, 1.0, 0) as OpenCV 5 computes it in f32
/// (navette-vision draw::add_weighted_u8), for every x.
fn tint_lut(alpha: f32, colour: [u8; 3]) -> [[u8; 256]; 3] {
    let mut t = [[0u8; 256]; 3];
    for (ch, row) in t.iter_mut().enumerate() {
        for (x, v) in row.iter_mut().enumerate() {
            let y = (colour[ch] as f32).mul_add(1.0, 0.0);
            *v = (x as f32).mul_add(alpha, y).round_ties_even().clamp(0.0, 255.0) as u8;
        }
    }
    t
}

/// A row-major mask (h x w) resized to the camera half (INTER_NEAREST); None if its length is not h x w.
fn mask_at_cam(mask: &[bool], (h, w): (usize, usize)) -> Option<Vec<u8>> {
    if mask.len() != h * w || h == 0 || w == 0 {
        return None;
    }
    let m: Vec<u8> = mask.iter().map(|&b| b as u8).collect();
    Some(resize::nearest(&m, w, h, 1, CAM_W, CAM_H))
}

fn tint(cam: &mut Bgr, mask: &[u8], lut: &[[u8; 256]; 3]) {
    for (px, &m) in cam.data.as_chunks_mut::<3>().0.iter_mut().zip(mask) {
        if m != 0 {
            for (c, v) in px.iter_mut().enumerate() {
                *v = lut[c][*v as usize];
            }
        }
    }
}

/// The camera's picture resized to the camera half (INTER_AREA), or grey NO_PICTURE without one.
fn picture(image: Option<&Image>) -> Bgr {
    match image {
        Some(im) if im.width > 0 && im.height > 0 && (im.channels == 3 || im.channels == 1) => {
            let data = resize::area(&im.data, im.width, im.height, im.channels, CAM_W, CAM_H);
            if im.channels == 3 {
                Bgr::new(CAM_W, CAM_H, data)
            } else {
                Bgr::new(CAM_W, CAM_H, data.iter().flat_map(|&v| [v, v, v]).collect())
            }
        }
        _ => Bgr::filled(CAM_W, CAM_H, [NO_PICTURE; 3]),
    }
}

/// The first caption line: the navigator's output and the camera's height and pitch.
pub fn caption(view: &View) -> String {
    let o = &view.out;
    format!(
        "{} v {:.2} w {:+.2} (req {:.2} {:+.2}) h {:.3} pitch {:.1}",
        o.state, o.v, o.w, o.v_req, o.w_req, view.cam_h, view.pitch
    )
}

/// The camera half: the picture (or grey) with the floor green and `under` orange, and the caption (the
/// navigator's output; View::text below it).
pub fn camera(view: &View) -> Bgr {
    let mut cam = picture(view.image.as_ref());
    if let Some(m) = mask_at_cam(&view.floor, view.mask_shape) {
        tint(&mut cam, &m, &tint_lut(DRIVE.0, DRIVE.1));
    }
    if let Some(m) = view.under.as_ref().and_then(|u| mask_at_cam(u, view.mask_shape)) {
        tint(&mut cam, &m, &tint_lut(UNDER.0, UNDER.1));
    }
    put_text(
        &mut cam,
        &caption(view),
        (8, 22),
        0.5,
        [255, 255, 255],
        1,
        LineType::Line8,
    );
    if !view.text.is_empty() {
        put_text(
            &mut cam,
            &view.text,
            (8, 44),
            0.5,
            [255, 255, 255],
            1,
            LineType::Line8,
        );
    }
    cam
}

/// preview.view: camera 640x360 | map 360x360, side by side (1000 x 360).
pub fn render(view: &View) -> Bgr {
    let cam = camera(view);
    let map = draw_map(view, MAP_HALF_M, MAP_SIZE);
    let w = CAM_W + MAP_SIZE;
    let mut data = Vec::with_capacity(w * CAM_H * 3);
    for r in 0..CAM_H {
        data.extend_from_slice(&cam.data[r * CAM_W * 3..(r + 1) * CAM_W * 3]);
        data.extend_from_slice(&map.data[r * MAP_SIZE * 3..(r + 1) * MAP_SIZE * 3]);
    }
    Bgr::new(w, CAM_H, data)
}

/// The preview as served: render() as JPEG (quality JPEG_QUALITY).
pub fn jpeg(view: &View) -> Vec<u8> {
    vjpeg::encode_bgr(&render(view), JPEG_QUALITY)
}

/// The preview's map points of a View (used by the tests): map-frame point -> pixel (col, row) of draw_map at
/// MAP_HALF_M, MAP_SIZE, in the whole picture (the map starts at column CAM_W).
pub fn map_pixel(view: &View, q: Point2) -> (i32, i32) {
    let k = MAP_SIZE as f64 / (2.0 * MAP_HALF_M);
    (
        CAM_W as i32 + py_round_i32((view.pose[1] + MAP_HALF_M - q[1]) * k),
        py_round_i32((view.pose[0] + MAP_HALF_M - q[0]) * k),
    )
}
