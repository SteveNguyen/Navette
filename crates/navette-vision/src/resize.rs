//! cv2.resize on u8 images: INTER_AREA, INTER_LINEAR, INTER_NEAREST, as OpenCV computes them (fixed point).

use crate::image::Gray;

/// cv2.resize(src, (w, h), interpolation=INTER_AREA).
pub fn resize_area(src: &Gray, w: usize, h: usize) -> Gray {
    let _ = (src, w, h);
    todo!("navette-vision resize_area")
}

/// cv2.resize(src, (w, h), interpolation=INTER_LINEAR).
pub fn resize_linear(src: &Gray, w: usize, h: usize) -> Gray {
    let _ = (src, w, h);
    todo!("navette-vision resize_linear")
}

/// cv2.resize(src, (w, h), interpolation=INTER_NEAREST).
pub fn resize_nearest(src: &Gray, w: usize, h: usize) -> Gray {
    let _ = (src, w, h);
    todo!("navette-vision resize_nearest")
}
