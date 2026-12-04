//! cv2.findEssentialMat(USAC_FAST) and cv2.recoverPose.

use crate::fundamental::M3;

/// cv2.findEssentialMat(n1, n2, np.eye(3), cv2.USAC_FAST, prob, thr) on normalised points: Ok(Some((E, mask))),
/// Ok(None) when OpenCV returns none / not a 3 x 3, Err when OpenCV raises (a degenerate sample).
pub fn find_essential_usac(
    n1: &[[f64; 2]],
    n2: &[[f64; 2]],
    prob: f64,
    thr: f64,
) -> Result<Option<(M3, Vec<bool>)>, String> {
    let _ = (n1, n2, prob, thr);
    todo!("navette-vision find_essential_usac")
}

/// cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask): the rotation R.
pub fn recover_pose(e: &M3, n1: &[[f64; 2]], n2: &[[f64; 2]], mask: &[bool]) -> M3 {
    let _ = (e, n1, n2, mask);
    todo!("navette-vision recover_pose")
}
