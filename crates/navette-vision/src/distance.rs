//! cv2.distanceTransform(src, DIST_L2, 5): the 5x5 chamfer distance, as OpenCV.

/// cv2.distanceTransform(src, cv2.DIST_L2, 5) of a u8 image (rows x cols, row-major): per pixel, the distance
/// (pixels) to the nearest zero pixel.
pub fn distance_transform_l2_5(src: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let _ = (src, rows, cols);
    todo!("navette-vision distance_transform_l2_5")
}
