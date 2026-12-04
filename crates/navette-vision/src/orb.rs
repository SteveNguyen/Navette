//! cv2.ORB_create(...).detectAndCompute: FAST + Harris + intensity-centroid orientation + rotated BRIEF, per pyramid level, as OpenCV.

use crate::image::Gray;

/// A keypoint position (x, y), image pixels (cv2.KeyPoint.pt).
pub type Kp = [f32; 2];
/// An ORB descriptor (32 bytes, WTA_K 2).
pub type Desc = [u8; 32];

/// cv2.ORB_create's parameters (OpenCV's defaults by Default).
#[derive(Clone, Debug, PartialEq)]
pub struct OrbParams {
    pub n_features: usize,
    pub scale_factor: f32,
    pub n_levels: usize,
    pub edge_threshold: i32,
    pub first_level: i32,
    pub wta_k: i32,
    pub patch_size: i32,
    pub fast_threshold: i32,
}

impl Default for OrbParams {
    fn default() -> Self {
        Self {
            n_features: 500,
            scale_factor: 1.2,
            n_levels: 8,
            edge_threshold: 31,
            first_level: 0,
            wta_k: 2,
            patch_size: 31,
            fast_threshold: 20,
        }
    }
}

/// orb.detectAndCompute(img, None) (Harris score): keypoints in OpenCV's output order and their descriptors.
pub fn detect_and_compute(img: &Gray, p: &OrbParams) -> (Vec<Kp>, Vec<Desc>) {
    let _ = (img, p);
    todo!("navette-vision orb")
}
