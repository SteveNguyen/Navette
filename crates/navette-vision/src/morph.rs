//! cv2.dilate of f32 images with a rectangular kernel (XFeat's NMS).

/// cv2.dilate(src, np.ones((k, k), np.uint8)) of an f32 image (w x h, row-major), default border.
pub fn dilate_f32(src: &[f32], w: usize, h: usize, k: usize) -> Vec<f32> {
    let _ = (src, w, h, k);
    todo!("navette-vision dilate_f32")
}
