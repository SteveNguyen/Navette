//! Hidden bindings of navette-vision (Python `navette._core._vision`), for the equivalence tests against cv2
//! (`tests/equivalence/test_vision_a.py`). Not a public API: functions take and return numpy arrays shaped as
//! cv2's.

use navette_vision::image::{Bgr, Gray};
use navette_vision::{distance, draw, jpeg, matcher, morph, orb, resize};
use numpy::PyUntypedArrayMethods;
use numpy::{
    PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// (h, w, channels, data) of a contiguous uint8 image (h, w) or (h, w, c).
fn image_u8(a: &PyReadonlyArrayDyn<'_, u8>) -> PyResult<(usize, usize, usize, Vec<u8>)> {
    let shape = a.shape().to_vec();
    let (h, w, c) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => return Err(PyValueError::new_err("image: expected (h, w) or (h, w, c)")),
    };
    let data = a.as_array().iter().copied().collect();
    Ok((h, w, c, data))
}

fn out_u8<'py>(
    py: Python<'py>,
    h: usize,
    w: usize,
    c: usize,
    data: Vec<u8>,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let shape: Vec<usize> = if c == 1 { vec![h, w] } else { vec![h, w, c] };
    PyArray1::from_vec(py, data).reshape(shape)
}

fn gray(a: &PyReadonlyArrayDyn<'_, u8>) -> PyResult<Gray> {
    let (h, w, c, data) = image_u8(a)?;
    if c != 1 {
        return Err(PyValueError::new_err("expected a grey image"));
    }
    Ok(Gray::new(w, h, data))
}

fn bgr(a: &PyReadonlyArrayDyn<'_, u8>) -> PyResult<Bgr> {
    let (h, w, c, data) = image_u8(a)?;
    if c != 3 {
        return Err(PyValueError::new_err("expected a BGR image"));
    }
    Ok(Bgr::new(w, h, data))
}

/// resize(img, w, h, interpolation): "area", "linear", "nearest", "linear_exact"; 1..4 channels.
#[pyfunction]
fn resize_u8<'py>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, u8>,
    w: usize,
    h: usize,
    interpolation: &str,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let (sh, sw, c, data) = image_u8(&img)?;
    let out = match interpolation {
        "area" => resize::area(&data, sw, sh, c, w, h),
        "linear" => resize::linear(&data, sw, sh, c, w, h),
        "nearest" => resize::nearest(&data, sw, sh, c, w, h),
        "linear_exact" => resize::linear_exact(&data, sw, sh, c, w, h),
        _ => return Err(PyValueError::new_err("unknown interpolation")),
    };
    out_u8(py, h, w, c, out)
}

/// gaussian_blur7(img): GaussianBlur(img, (7, 7), 2, 2, BORDER_REFLECT_101), OpenCV's fixed-point u8 path.
#[pyfunction]
fn gaussian_blur7<'py>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, u8>,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let g = gray(&img)?;
    let out = orb::gaussian_blur_7x7_s2(&g);
    out_u8(py, out.h, out.w, 1, out.data)
}

/// fast(img, threshold): FAST-9 with non-max suppression -> (n, 3) float32 (x, y, response).
#[pyfunction]
fn fast<'py>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, u8>,
    threshold: i32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let g = gray(&img)?;
    let kps = orb::fast9(&g, threshold);
    let flat: Vec<f32> = kps.iter().flat_map(|k| [k.x, k.y, k.response]).collect();
    PyArray1::from_vec(py, flat).reshape([kps.len(), 3])
}

/// orb(img, n_features, scale_factor, n_levels, fast_threshold, edge_threshold, patch_size) -> (keypoints (n, 2)
/// float32, descriptors (n, 32) uint8, details (n, 4) float32: response, angle, octave, size).
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyo3(signature = (img, n_features=500, scale_factor=1.2, n_levels=8, fast_threshold=20, edge_threshold=31, patch_size=31, first_level=0, stl="native"))]
fn orb_detect<'py>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, u8>,
    n_features: usize,
    scale_factor: f32,
    n_levels: usize,
    fast_threshold: i32,
    edge_threshold: i32,
    patch_size: i32,
    first_level: i32,
    stl: &str,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<u8>>,
    Bound<'py, PyArray2<f32>>,
)> {
    let g = gray(&img)?;
    let p = orb::OrbParams {
        n_features,
        scale_factor,
        n_levels,
        edge_threshold,
        first_level,
        wta_k: 2,
        patch_size,
        fast_threshold,
    };
    let stl = match stl {
        "native" => orb::stl::Stl::native(),
        "libcxx" => orb::stl::Stl::LibCxx,
        "libstdcxx" => orb::stl::Stl::LibStdCxx,
        _ => return Err(PyValueError::new_err("stl: native, libcxx or libstdcxx")),
    };
    let kps = orb::detect_and_compute_with(&g, &p, stl);
    let n = kps.len();
    let pts: Vec<f32> = kps.iter().flat_map(|k| [k.x, k.y]).collect();
    let desc: Vec<u8> = kps.iter().flat_map(|k| k.desc).collect();
    let det: Vec<f32> = kps
        .iter()
        .flat_map(|k| [k.response, k.angle, k.octave as f32, k.size])
        .collect();
    Ok((
        PyArray1::from_vec(py, pts).reshape([n, 2])?,
        PyArray1::from_vec(py, desc).reshape([n, 32])?,
        PyArray1::from_vec(py, det).reshape([n, 4])?,
    ))
}

fn descs(a: &PyReadonlyArray2<'_, u8>) -> PyResult<Vec<orb::Desc>> {
    let v = a.as_array();
    if v.ncols() != 32 && v.nrows() > 0 {
        return Err(PyValueError::new_err("descriptors: expected (n, 32) uint8"));
    }
    Ok(v.rows()
        .into_iter()
        .map(|r| std::array::from_fn(|i| r[i]))
        .collect())
}

fn matches<'py>(py: Python<'py>, m: &[matcher::DMatch]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let flat: Vec<f64> = m
        .iter()
        .flat_map(|d| [d.query as f64, d.train as f64, d.distance as f64])
        .collect();
    PyArray1::from_vec(py, flat).reshape([m.len(), 3])
}

/// bf_match(q, t) -> (n, 3) float64 (query, train, distance).
#[pyfunction]
fn bf_match<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, u8>,
    t: PyReadonlyArray2<'py, u8>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    matches(py, &matcher::bf_match(&descs(&q)?, &descs(&t)?))
}

/// knn_match2(q, t) -> list per query of (k, 3) float64.
#[pyfunction]
fn knn_match2<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, u8>,
    t: PyReadonlyArray2<'py, u8>,
) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
    matcher::knn_match2(&descs(&q)?, &descs(&t)?)
        .iter()
        .map(|m| matches(py, m))
        .collect()
}

/// dilate_f32(img (h, w) float32, k) -> (h, w) float32.
#[pyfunction]
fn dilate_f32<'py>(
    py: Python<'py>,
    img: PyReadonlyArray2<'py, f32>,
    k: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (h, w) = (img.shape()[0], img.shape()[1]);
    let data: Vec<f32> = img.as_array().iter().copied().collect();
    PyArray1::from_vec(py, morph::dilate_f32(&data, w, h, k)).reshape([h, w])
}

/// distance_l2_5(img (h, w) uint8) -> (h, w) float32.
#[pyfunction]
fn distance_l2_5<'py>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, u8>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (h, w, _, data) = image_u8(&img)?;
    PyArray1::from_vec(py, distance::distance_transform_l2_5(&data, h, w)).reshape([h, w])
}

/// jpeg_encode(img, quality) -> bytes (grey or BGR).
#[pyfunction]
fn jpeg_encode<'py>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, u8>,
    quality: u8,
) -> PyResult<Bound<'py, PyBytes>> {
    let (h, w, c, data) = image_u8(&img)?;
    let bytes = match c {
        1 => jpeg::encode_gray(&Gray::new(w, h, data), quality),
        3 => jpeg::encode_bgr(&Bgr::new(w, h, data), quality),
        _ => return Err(PyValueError::new_err("jpeg: 1 or 3 channels")),
    };
    Ok(PyBytes::new(py, &bytes))
}

/// jpeg_decode_gray(bytes) -> (h, w) uint8 or None.
#[pyfunction]
fn jpeg_decode_gray<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Option<Bound<'py, PyArrayDyn<u8>>>> {
    match jpeg::decode_gray(data) {
        Some(g) => Ok(Some(out_u8(py, g.h, g.w, 1, g.data)?)),
        None => Ok(None),
    }
}

fn line_type(aa: bool) -> draw::LineType {
    if aa {
        draw::LineType::Aa
    } else {
        draw::LineType::Line8
    }
}

/// circle(img, (x, y), r, (b, g, r), thickness, aa) -> the image drawn on (a copy).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn circle<'py>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, u8>,
    center: (i32, i32),
    radius: i32,
    color: (u8, u8, u8),
    thickness: i32,
    aa: bool,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let mut b = bgr(&img)?;
    draw::circle(
        &mut b,
        center,
        radius,
        [color.0, color.1, color.2],
        thickness,
        line_type(aa),
    );
    out_u8(py, b.h, b.w, 3, b.data)
}

/// line(img, p0, p1, color, thickness, aa) -> the image drawn on (a copy).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn line<'py>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, u8>,
    p0: (i32, i32),
    p1: (i32, i32),
    color: (u8, u8, u8),
    thickness: i32,
    aa: bool,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let mut b = bgr(&img)?;
    draw::line(
        &mut b,
        p0,
        p1,
        [color.0, color.1, color.2],
        thickness,
        line_type(aa),
    );
    out_u8(py, b.h, b.w, 3, b.data)
}

/// polylines(img, pts (n, 2) int32, closed, color, thickness, aa) -> the image drawn on (a copy).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn polylines<'py>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, u8>,
    pts: PyReadonlyArray2<'py, i32>,
    closed: bool,
    color: (u8, u8, u8),
    thickness: i32,
    aa: bool,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let mut b = bgr(&img)?;
    let p: Vec<(i32, i32)> = pts.as_array().rows().into_iter().map(|r| (r[0], r[1])).collect();
    draw::polylines(
        &mut b,
        &p,
        closed,
        [color.0, color.1, color.2],
        thickness,
        line_type(aa),
    );
    out_u8(py, b.h, b.w, 3, b.data)
}

/// put_text(img, text, org, scale, color, thickness, aa) -> the image drawn on (a copy); FONT_HERSHEY_SIMPLEX.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn put_text<'py>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, u8>,
    text: &str,
    org: (i32, i32),
    scale: f64,
    color: (u8, u8, u8),
    thickness: i32,
    aa: bool,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let mut b = bgr(&img)?;
    draw::put_text(
        &mut b,
        text,
        org,
        scale,
        [color.0, color.1, color.2],
        thickness,
        line_type(aa),
    );
    out_u8(py, b.h, b.w, 3, b.data)
}

/// get_text_size(text, scale, thickness) -> ((w, h), baseline); FONT_HERSHEY_SIMPLEX.
#[pyfunction]
fn get_text_size(text: &str, scale: f64, thickness: i32) -> ((i32, i32), i32) {
    draw::get_text_size(text, scale, thickness)
}

/// add_weighted(a, alpha, b, beta, gamma) (BGR or grey, same shape).
#[pyfunction]
fn add_weighted<'py>(
    py: Python<'py>,
    a: PyReadonlyArrayDyn<'py, u8>,
    alpha: f64,
    b: PyReadonlyArrayDyn<'py, u8>,
    beta: f64,
    gamma: f64,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let (h, w, c, da) = image_u8(&a)?;
    let (_, _, _, db) = image_u8(&b)?;
    out_u8(py, h, w, c, draw::add_weighted_u8(&da, alpha, &db, beta, gamma))
}

/// copy_to(src, mask, dst) -> dst with src's pixels where mask != 0 (a copy).
#[pyfunction]
fn copy_to<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, u8>,
    mask: PyReadonlyArrayDyn<'py, u8>,
    dst: PyReadonlyArrayDyn<'py, u8>,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let s = bgr(&src)?;
    let m = gray(&mask)?;
    let mut d = bgr(&dst)?;
    draw::copy_to_masked(&s, &m, &mut d);
    out_u8(py, d.h, d.w, 3, d.data)
}

/// lut_bgr(cells (h, w) uint8, lut (n, 3) uint8) -> (h, w, 3).
#[pyfunction]
fn lut_bgr<'py>(
    py: Python<'py>,
    cells: PyReadonlyArrayDyn<'py, u8>,
    lut: PyReadonlyArray2<'py, u8>,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let g = gray(&cells)?;
    let l: Vec<[u8; 3]> = lut
        .as_array()
        .rows()
        .into_iter()
        .map(|r| [r[0], r[1], r[2]])
        .collect();
    let b = draw::lut_bgr(&g, &l);
    out_u8(py, b.h, b.w, 3, b.data)
}

/// gray_to_bgr(img) (cv2.cvtColor GRAY2BGR).
#[pyfunction]
fn gray_to_bgr<'py>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, u8>,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let b = draw::gray_to_bgr(&gray(&img)?);
    out_u8(py, b.h, b.w, 3, b.data)
}

/// hamming(a, b) of two 32-byte descriptors.
#[pyfunction]
fn hamming(a: PyReadonlyArray1<'_, u8>, b: PyReadonlyArray1<'_, u8>) -> PyResult<u32> {
    let (a, b) = (a.as_array(), b.as_array());
    if a.len() != 32 || b.len() != 32 {
        return Err(PyValueError::new_err("hamming: 32-byte descriptors"));
    }
    Ok(matcher::hamming(
        &std::array::from_fn(|i| a[i]),
        &std::array::from_fn(|i| b[i]),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(resize_u8, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_blur7, m)?)?;
    m.add_function(wrap_pyfunction!(fast, m)?)?;
    m.add_function(wrap_pyfunction!(orb_detect, m)?)?;
    m.add_function(wrap_pyfunction!(bf_match, m)?)?;
    m.add_function(wrap_pyfunction!(knn_match2, m)?)?;
    m.add_function(wrap_pyfunction!(dilate_f32, m)?)?;
    m.add_function(wrap_pyfunction!(distance_l2_5, m)?)?;
    m.add_function(wrap_pyfunction!(jpeg_encode, m)?)?;
    m.add_function(wrap_pyfunction!(jpeg_decode_gray, m)?)?;
    m.add_function(wrap_pyfunction!(circle, m)?)?;
    m.add_function(wrap_pyfunction!(line, m)?)?;
    m.add_function(wrap_pyfunction!(polylines, m)?)?;
    m.add_function(wrap_pyfunction!(put_text, m)?)?;
    m.add_function(wrap_pyfunction!(get_text_size, m)?)?;
    m.add_function(wrap_pyfunction!(add_weighted, m)?)?;
    m.add_function(wrap_pyfunction!(copy_to, m)?)?;
    m.add_function(wrap_pyfunction!(lut_bgr, m)?)?;
    m.add_function(wrap_pyfunction!(gray_to_bgr, m)?)?;
    m.add_function(wrap_pyfunction!(hamming, m)?)?;
    Ok(())
}
