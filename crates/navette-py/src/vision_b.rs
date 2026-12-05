//! Hidden bindings of navette-vision's geometry estimators (`navette._core._vision_b`), for the equivalence tests
//! against cv2 (tests/equivalence/test_vision_b.py) until the SLAM bindings use them. Not a public API.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use navette_vision::{essential, fundamental, homography, kmeans};

use crate::convert::{rows, rows_to_py};

type M3 = [[f64; 3]; 3];

fn m3(a: &PyReadonlyArray2<'_, f64>, name: &str) -> PyResult<M3> {
    let r: Vec<[f64; 3]> = rows(a, name)?;
    if r.len() != 3 {
        return Err(PyValueError::new_err(format!("{name} must be 3 x 3")));
    }
    Ok([r[0], r[1], r[2]])
}

fn m3_to_py<'py>(py: Python<'py>, m: &M3) -> PyResult<Bound<'py, PyArray2<f64>>> {
    rows_to_py(py, m)
}

fn mask_to_py<'py>(py: Python<'py>, mask: &[bool]) -> Bound<'py, PyArray1<u8>> {
    let v: Vec<u8> = mask.iter().map(|&b| b as u8).collect();
    PyArray1::from_vec(py, v)
}

fn rows_f32(a: &PyReadonlyArray2<'_, f32>, name: &str) -> PyResult<Vec<[f32; 2]>> {
    if a.shape()[1] != 2 {
        return Err(PyValueError::new_err(format!("{name} must have shape (N, 2)")));
    }
    Ok(a.as_array().rows().into_iter().map(|r| [r[0], r[1]]).collect())
}

type Fit<'py> = Option<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<u8>>)>;

fn fit_to_py<'py>(py: Python<'py>, r: Option<(M3, Vec<bool>)>) -> PyResult<Fit<'py>> {
    r.map(|(m, mask)| Ok((m3_to_py(py, &m)?, mask_to_py(py, &mask))))
        .transpose()
}

/// cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, thr, conf): (F, mask (N,) uint8) or None. a, b: (N, 2) float32.
#[pyfunction]
fn find_fundamental_ransac<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f32>,
    b: PyReadonlyArray2<'py, f32>,
    thr: f64,
    conf: f64,
) -> PyResult<Fit<'py>> {
    let (a, b) = (rows_f32(&a, "a")?, rows_f32(&b, "b")?);
    fit_to_py(py, fundamental::find_fundamental_ransac(&a, &b, thr, conf))
}

/// cv2.findHomography(a, b, cv2.RANSAC, thr): (H, mask) or None. a, b: (N, 2) float64.
#[pyfunction]
fn find_homography_ransac<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray2<'py, f64>,
    thr: f64,
) -> PyResult<Fit<'py>> {
    let (a, b): (Vec<[f64; 2]>, Vec<[f64; 2]>) = (rows(&a, "a")?, rows(&b, "b")?);
    fit_to_py(py, homography::find_homography_ransac(&a, &b, thr))
}

/// cv2.decomposeHomographyMat(H, K): [(R, t (3,), n (3,))] in OpenCV's order.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn decompose_homography<'py>(
    py: Python<'py>,
    h: PyReadonlyArray2<'py, f64>,
    k: PyReadonlyArray2<'py, f64>,
) -> PyResult<
    Vec<(
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )>,
> {
    let (h, k) = (m3(&h, "H")?, m3(&k, "K")?);
    homography::decompose_homography(&h, &k)
        .iter()
        .map(|(r, t, n)| {
            Ok((
                m3_to_py(py, r)?,
                PyArray1::from_slice(py, t),
                PyArray1::from_slice(py, n),
            ))
        })
        .collect()
}

/// cv2.findEssentialMat(n1, n2, np.eye(3), cv2.USAC_FAST, prob, thr): (E, mask) or None; ValueError where
/// OpenCV raises.
#[pyfunction]
fn find_essential_usac<'py>(
    py: Python<'py>,
    n1: PyReadonlyArray2<'py, f64>,
    n2: PyReadonlyArray2<'py, f64>,
    prob: f64,
    thr: f64,
) -> PyResult<Fit<'py>> {
    let (n1, n2): (Vec<[f64; 2]>, Vec<[f64; 2]>) = (rows(&n1, "n1")?, rows(&n2, "n2")?);
    let r = essential::find_essential_usac(&n1, &n2, prob, thr).map_err(PyValueError::new_err)?;
    fit_to_py(py, r)
}

/// cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask): R.
#[pyfunction]
fn recover_pose<'py>(
    py: Python<'py>,
    e: PyReadonlyArray2<'py, f64>,
    n1: PyReadonlyArray2<'py, f64>,
    n2: PyReadonlyArray2<'py, f64>,
    mask: Vec<bool>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let e = m3(&e, "E")?;
    let (n1, n2): (Vec<[f64; 2]>, Vec<[f64; 2]>) = (rows(&n1, "n1")?, rows(&n2, "n2")?);
    m3_to_py(py, &essential::recover_pose(&e, &n1, &n2, &mask))
}

/// cv2.setRNGSeed(seed); cv2.kmeans(x, k, None, (MAX_ITER + EPS, iters, eps), attempts, KMEANS_PP_CENTERS):
/// the centres (k, D) float32. x: (N, D) float32.
#[pyfunction]
fn kmeans_pp<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    k: usize,
    iters: usize,
    eps: f64,
    attempts: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let d = x.shape()[1];
    let rows: Vec<Vec<f32>> = x.as_array().rows().into_iter().map(|r| r.to_vec()).collect();
    let c = py.detach(|| kmeans::kmeans_pp(&rows, k, iters, eps, attempts, seed));
    let flat: Vec<f32> = c.into_iter().flatten().collect();
    let n = flat.len() / d.max(1);
    PyArray1::from_vec(py, flat).reshape([n, d])
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(find_fundamental_ransac, m)?)?;
    m.add_function(wrap_pyfunction!(find_homography_ransac, m)?)?;
    m.add_function(wrap_pyfunction!(decompose_homography, m)?)?;
    m.add_function(wrap_pyfunction!(find_essential_usac, m)?)?;
    m.add_function(wrap_pyfunction!(recover_pose, m)?)?;
    m.add_function(wrap_pyfunction!(kmeans_pp, m)?)?;
    Ok(())
}
