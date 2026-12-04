//! cv2.findFundamentalMat(FM_RANSAC): 7-point RANSAC, as OpenCV.

/// A 3 x 3 matrix, row-major.
pub type M3 = [[f64; 3]; 3];

/// cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, thr, conf): (F, inlier mask), or None when OpenCV returns none.
pub fn find_fundamental_ransac(
    a: &[[f32; 2]],
    b: &[[f32; 2]],
    thr: f64,
    conf: f64,
) -> Option<(M3, Vec<bool>)> {
    let _ = (a, b, thr, conf);
    todo!("navette-vision find_fundamental_ransac")
}
