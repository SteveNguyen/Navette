//! JPEG encode / decode of grey and BGR images (cv2.imencode / imwrite / imread).

use crate::image::{Bgr, Gray};

/// cv2.imencode(".jpg", gray, [IMWRITE_JPEG_QUALITY, q]).
pub fn encode_gray(img: &Gray, quality: u8) -> Vec<u8> {
    let _ = (img, quality);
    todo!("navette-vision encode_gray")
}

/// cv2.imencode(".jpg", bgr, [IMWRITE_JPEG_QUALITY, q]).
pub fn encode_bgr(img: &Bgr, quality: u8) -> Vec<u8> {
    let _ = (img, quality);
    todo!("navette-vision encode_bgr")
}

/// cv2.imdecode(bytes, IMREAD_GRAYSCALE).
pub fn decode_gray(bytes: &[u8]) -> Option<Gray> {
    let _ = bytes;
    todo!("navette-vision decode_gray")
}
