//! The drawing the page pictures use: circles, lines, polylines, text (Hershey simplex), blending.

use crate::image::{Bgr, Gray};

/// cv2.LINE_8 / cv2.LINE_AA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineType {
    Line8,
    Aa,
}

pub fn circle(img: &mut Bgr, center: (i32, i32), radius: i32, color: [u8; 3], thickness: i32, lt: LineType) {
    let _ = (img, center, radius, color, thickness, lt);
    todo!()
}
pub fn line(img: &mut Bgr, p0: (i32, i32), p1: (i32, i32), color: [u8; 3], thickness: i32, lt: LineType) {
    let _ = (img, p0, p1, color, thickness, lt);
    todo!()
}
pub fn polylines(
    img: &mut Bgr,
    pts: &[(i32, i32)],
    closed: bool,
    color: [u8; 3],
    thickness: i32,
    lt: LineType,
) {
    let _ = (img, pts, closed, color, thickness, lt);
    todo!()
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
pub fn add_weighted_u8(a: &[u8], alpha: f64, b: &[u8], beta: f64, gamma: f64) -> Vec<u8> {
    let _ = (a, alpha, b, beta, gamma);
    todo!()
}
pub fn copy_to_masked(src: &Bgr, mask: &Gray, dst: &mut Bgr) {
    let _ = (src, mask, dst);
    todo!()
}
pub fn lut_bgr(cells: &Gray, lut: &[[u8; 3]]) -> Bgr {
    let _ = (cells, lut);
    todo!()
}
pub fn gray_to_bgr(g: &Gray) -> Bgr {
    let _ = g;
    todo!()
}
