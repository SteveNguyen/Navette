//! KleidiCV's generic u8 linear resize (the HAL cv2.resize(INTER_LINEAR) takes on aarch64): placeholder.

/// None where KleidiCV declines the call (OpenCV's own bilinear runs).
pub(super) fn linear_u8(
    src: &[u8],
    sw: usize,
    sh: usize,
    cn: usize,
    dw: usize,
    dh: usize,
) -> Option<Vec<u8>> {
    let _ = (src, sw, sh, cn, dw, dh);
    None
}
