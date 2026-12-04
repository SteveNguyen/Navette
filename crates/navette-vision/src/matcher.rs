//! cv2.BFMatcher(NORM_HAMMING): match and knnMatch(k=2), with OpenCV's tie order.

use crate::orb::Desc;

/// cv2.DMatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DMatch {
    pub query: usize,
    pub train: usize,
    pub distance: f32,
}

pub fn hamming(a: &Desc, b: &Desc) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// BFMatcher(NORM_HAMMING).match(q, t): each query's nearest train descriptor (ties: the lowest index).
pub fn bf_match(q: &[Desc], t: &[Desc]) -> Vec<DMatch> {
    let _ = (q, t);
    todo!("navette-vision bf_match")
}

/// BFMatcher(NORM_HAMMING).knnMatch(q, t, k=2): per query, its two nearest (fewer when t is smaller).
pub fn knn_match2(q: &[Desc], t: &[Desc]) -> Vec<Vec<DMatch>> {
    let _ = (q, t);
    todo!("navette-vision knn_match2")
}
