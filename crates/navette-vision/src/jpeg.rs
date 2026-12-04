//! JPEG encode / decode of grey and BGR images (cv2.imencode / imwrite / imread), with pure-Rust codecs:
//! `jpeg-encoder` (baseline, standard tables scaled by quality as libjpeg does, 4:2:0 chroma like OpenCV's
//! default) and `zune-jpeg`. The bytes are not OpenCV's (libjpeg-turbo's DCT, Huffman and header choices
//! differ), nor are decoded pixels bit-exact with libjpeg-turbo's (IDCT and upsampling rounding): see
//! DIFFERENCES.md for the measured sizes.

use crate::image::{Bgr, Gray};
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

fn encode(data: &[u8], w: usize, h: usize, color: ColorType, quality: u8) -> Vec<u8> {
    assert!(
        w > 0 && h > 0 && w <= u16::MAX as usize && h <= u16::MAX as usize,
        "jpeg: bad size"
    );
    let mut out = Vec::new();
    let mut enc = Encoder::new(&mut out, quality.clamp(1, 100));
    // OpenCV leaves libjpeg's default 4:2:0 at every quality (jpeg-encoder switches to 4:4:4 at 90)
    enc.set_sampling_factor(SamplingFactor::F_2_2);
    enc.encode(data, w as u16, h as u16, color)
        .expect("jpeg: encoding a well-formed image");
    out
}

/// cv2.imencode(".jpg", gray, [IMWRITE_JPEG_QUALITY, q]).
pub fn encode_gray(img: &Gray, quality: u8) -> Vec<u8> {
    encode(&img.data, img.w, img.h, ColorType::Luma, quality)
}

/// cv2.imencode(".jpg", bgr, [IMWRITE_JPEG_QUALITY, q]). The colour conversion and the 2x2 chroma
/// averaging are libjpeg's (`rgb_ycc_convert`, `h2v2_downsample` with its alternating 1/2 bias and edge
/// replication), done here because `jpeg-encoder` subsamples chroma by taking one pixel of four; the
/// averaged value is written to all four so that its point sampling picks it.
pub fn encode_bgr(img: &Bgr, quality: u8) -> Vec<u8> {
    encode(&bgr_to_ycc_420(img), img.w, img.h, ColorType::Ycbcr, quality)
}

fn bgr_to_ycc_420(img: &Bgr) -> Vec<u8> {
    let (w, h) = (img.w, img.h);
    let mut ycc = vec![0u8; w * h * 3];
    let (mut cb, mut cr) = (vec![0i32; w * h], vec![0i32; w * h]);
    const HALF: i32 = 1 << 15;
    for i in 0..w * h {
        let (b, g, r) = (
            img.data[i * 3] as i32,
            img.data[i * 3 + 1] as i32,
            img.data[i * 3 + 2] as i32,
        );
        ycc[i * 3] = ((19595 * r + 38470 * g + 7471 * b + HALF) >> 16) as u8;
        cb[i] = (-11059 * r - 21709 * g + 32768 * b + (128 << 16) + HALF - 1) >> 16;
        cr[i] = (32768 * r - 27439 * g - 5329 * b + (128 << 16) + HALF - 1) >> 16;
    }
    let at = |p: &[i32], x: usize, y: usize| p[y.min(h - 1) * w + x.min(w - 1)];
    for by in 0..h.div_ceil(2) {
        for bx in 0..w.div_ceil(2) {
            let bias = if bx % 2 == 0 { 1 } else { 2 };
            let (x, y) = (2 * bx, 2 * by);
            let avg = |p: &[i32]| {
                ((at(p, x, y) + at(p, x + 1, y) + at(p, x, y + 1) + at(p, x + 1, y + 1) + bias) >> 2) as u8
            };
            let (vb, vr) = (avg(&cb), avg(&cr));
            for yy in y..(y + 2).min(h) {
                for xx in x..(x + 2).min(w) {
                    ycc[(yy * w + xx) * 3 + 1] = vb;
                    ycc[(yy * w + xx) * 3 + 2] = vr;
                }
            }
        }
    }
    ycc
}

/// cv2.imdecode(bytes, IMREAD_GRAYSCALE): None when the bytes are not a JPEG it can decode.
pub fn decode_gray(bytes: &[u8]) -> Option<Gray> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::Luma);
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    let data = dec.decode().ok()?;
    let (w, h) = dec.dimensions()?;
    if data.len() != w * h {
        return None;
    }
    Some(Gray::new(w, h, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grey_round_trip_is_close() {
        let (w, h) = (64, 48);
        let data: Vec<u8> = (0..w * h).map(|i| ((i % w) * 2 + (i / w)) as u8).collect();
        let g = Gray::new(w, h, data);
        let bytes = encode_gray(&g, 90);
        assert_eq!(&bytes[..2], &[0xFF, 0xD8]);
        let back = decode_gray(&bytes).unwrap();
        assert_eq!((back.w, back.h), (w, h));
        let err = g
            .data
            .iter()
            .zip(&back.data)
            .map(|(a, b)| (*a as i32 - *b as i32).abs())
            .max()
            .unwrap();
        assert!(err <= 4, "max error {err}");
    }

    #[test]
    fn bgr_encodes_and_garbage_does_not_decode() {
        let b = Bgr::filled(33, 17, [10, 200, 30]);
        let bytes = encode_bgr(&b, 70);
        let g = decode_gray(&bytes).unwrap();
        assert_eq!((g.w, g.h), (33, 17));
        assert!(decode_gray(b"not a jpeg").is_none());
    }
}
