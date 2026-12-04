//! cv2.findHomography(RANSAC) and cv2.decomposeHomographyMat.

use crate::fundamental::M3;

/// cv2.findHomography(a, b, cv2.RANSAC, thr): (H, inlier mask), or None.
pub fn find_homography_ransac(a: &[[f64; 2]], b: &[[f64; 2]], thr: f64) -> Option<(M3, Vec<bool>)> {
    let _ = (a, b, thr);
    todo!("navette-vision find_homography_ransac")
}

/// cv2.decomposeHomographyMat(H, K): the (R, t, n) solutions in OpenCV's order.
pub fn decompose_homography(h: &M3, k: &M3) -> Vec<(M3, [f64; 3], [f64; 3])> {
    let _ = (h, k);
    todo!("navette-vision decompose_homography")
}
