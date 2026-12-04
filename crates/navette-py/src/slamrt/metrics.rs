//! `navette.slam.metrics`: trajectory metrics of SE(2) poses (navette_runtime::slam::metrics). Poses are
//! (..., 3) arrays (or anything numpy takes); compose / inverse / relative / transform broadcast their
//! arguments as numpy does and return new float64 arrays of the broadcast shape; wrap keeps its argument's
//! shape (a 0-d argument gives a numpy float64, as the Python).

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use navette_runtime::slam::metrics as m;
use navette_runtime::slam::Pose3;

use super::conv::{err, rows, rows_any, to_py, vec_py};

fn asarray<'py>(o: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    o.py().import("numpy")?.call_method1("asarray", (o, "float64"))
}

fn shape_of(a: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    a.getattr("shape")?.extract()
}

/// The rows (x, y, theta) of an array whose last axis is 3.
fn poses_of(a: &Bound<'_, PyAny>, shape: &[usize]) -> PyResult<Vec<Pose3>> {
    if shape.last() != Some(&3) {
        return Err(err(format!("poses: last axis of 3 values, got shape {shape:?}")));
    }
    rows::<f64, 3>(a, "float64")
}

/// a, b broadcast against each other: (shape, rows of a, rows of b).
fn broadcast2(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<(Vec<usize>, Vec<Pose3>, Vec<Pose3>)> {
    let np = a.py().import("numpy")?;
    let ab = np.call_method1("broadcast_arrays", (asarray(a)?, asarray(b)?))?;
    let (x, y) = (ab.get_item(0)?, ab.get_item(1)?);
    let shape = shape_of(&x)?;
    Ok((shape.clone(), poses_of(&x, &shape)?, poses_of(&y, &shape)?))
}

fn out<'py>(py: Python<'py>, shape: &[usize], p: &[Pose3]) -> PyResult<Bound<'py, PyAny>> {
    Ok(to_py(py, shape, p.as_flattened())?.into_any())
}

/// Angle(s) to [-pi, pi).
#[pyfunction]
pub fn wrap<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let a = asarray(a)?;
    let shape = shape_of(&a)?;
    let v: Vec<f64> = super::conv::arr::<f64>(&a, "float64")?.1;
    let r = to_py(py, &shape, &m::wrap_all(&v))?.into_any();
    if shape.is_empty() {
        return r.get_item(PyTuple::empty(py));
    }
    Ok(r)
}

/// a o b for poses (..., 3): b expressed in a's frame, put in a's parent frame.
#[pyfunction]
pub fn compose<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, x, y) = broadcast2(a, b)?;
    out(py, &shape, &m::compose_all(&x, &y))
}

#[pyfunction]
pub fn inverse<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let a = asarray(a)?;
    let shape = shape_of(&a)?;
    out(py, &shape, &m::inverse_all(&poses_of(&a, &shape)?))
}

/// a^-1 o b: pose b in the frame of pose a.
#[pyfunction]
pub fn relative<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, x, y) = broadcast2(a, b)?;
    out(py, &shape, &m::relative_all(&x, &y))
}

/// The SE(2) transform (tx, ty, theta) minimising the position error of est moved onto ref (no scale).
#[pyfunction]
#[pyo3(signature = (est, r#ref))]
fn align<'py>(
    py: Python<'py>,
    est: &Bound<'py, PyAny>,
    r#ref: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(vec_py(py, &m::align(&rows_any(est)?, &rows_any(r#ref)?)))
}

/// Poses (N, 3) moved by T (applied on the left: T o pose).
#[pyfunction]
#[allow(non_snake_case)]
fn transform<'py>(
    py: Python<'py>,
    T: &Bound<'py, PyAny>,
    poses: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let p = asarray(poses)?;
    let shape = shape_of(&p)?;
    let np = py.import("numpy")?;
    let tb = np.call_method1("broadcast_to", (asarray(T)?, PyTuple::new(py, &shape)?))?;
    out(
        py,
        &shape,
        &m::compose_all(&poses_of(&tb, &shape)?, &poses_of(&p, &shape)?),
    )
}

/// est moved so that its first pose is ref's first pose.
#[pyfunction]
#[pyo3(signature = (est, r#ref))]
fn anchor<'py>(
    py: Python<'py>,
    est: &Bound<'py, PyAny>,
    r#ref: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let a = m::anchor(&rows_any(est)?, &rows_any(r#ref)?);
    out(py, &[a.len(), 3], &a)
}

/// Travelled distance (m).
#[pyfunction]
fn path_length(poses: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(m::path_length(&rows_any(poses)?))
}

/// Absolute trajectory error: dict(rmse, mean, max, rot_rmse, T, est_aligned).
#[pyfunction]
#[pyo3(signature = (est, r#ref, aligned=true))]
fn ate<'py>(
    py: Python<'py>,
    est: &Bound<'py, PyAny>,
    r#ref: &Bound<'py, PyAny>,
    aligned: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let a = m::ate(&rows_any(est)?, &rows_any(r#ref)?, aligned);
    let d = PyDict::new(py);
    d.set_item("rmse", a.rmse)?;
    d.set_item("mean", a.mean)?;
    d.set_item("max", a.max)?;
    d.set_item("rot_rmse", a.rot_rmse)?;
    d.set_item("T", vec_py(py, &a.t))?;
    d.set_item("est_aligned", out(py, &[a.est_aligned.len(), 3], &a.est_aligned)?)?;
    Ok(d)
}

/// (i, j) index arrays: j is the first frame at which ref's path has gone at least delta beyond frame i.
#[pyfunction]
#[pyo3(signature = (r#ref, delta))]
fn rpe_pairs<'py>(
    py: Python<'py>,
    r#ref: &Bound<'py, PyAny>,
    delta: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (i, j) = m::rpe_pairs(&rows_any(r#ref)?, delta);
    let idx = |v: Vec<usize>| vec_py(py, &v.into_iter().map(|x| x as isize).collect::<Vec<_>>());
    Ok((idx(i), idx(j)))
}

/// Relative pose error over delta metres of travel.
#[pyfunction]
#[pyo3(signature = (est, r#ref, delta))]
fn rpe<'py>(
    py: Python<'py>,
    est: &Bound<'py, PyAny>,
    r#ref: &Bound<'py, PyAny>,
    delta: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let r = m::rpe(&rows_any(est)?, &rows_any(r#ref)?, delta);
    let d = PyDict::new(py);
    d.set_item("n", r.n)?;
    d.set_item("trans_rmse", r.trans_rmse)?;
    d.set_item("trans_mean", r.trans_mean)?;
    d.set_item("trans_max", r.trans_max)?;
    d.set_item("trans_pct", r.trans_pct)?;
    d.set_item("rot_rmse", r.rot_rmse)?;
    d.set_item("rot_mean", r.rot_mean)?;
    d.set_item("rot_per_m", r.rot_per_m)?;
    Ok(d)
}

/// (translation m, |rotation| rad) of the error of the start -> end motion.
#[pyfunction]
#[pyo3(signature = (est, r#ref=None))]
fn return_to_start(est: &Bound<'_, PyAny>, r#ref: Option<&Bound<'_, PyAny>>) -> PyResult<(f64, f64)> {
    let r = super::conv::some(r#ref).map(rows_any::<3>).transpose()?;
    Ok(m::return_to_start(&rows_any(est)?, r.as_deref()))
}

/// End-point drift with est anchored on ref's start: dict(end_m, end_rot, path_m, pct).
#[pyfunction]
#[pyo3(signature = (est, r#ref))]
fn drift<'py>(
    py: Python<'py>,
    est: &Bound<'py, PyAny>,
    r#ref: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let r = m::drift(&rows_any(est)?, &rows_any(r#ref)?);
    let d = PyDict::new(py);
    d.set_item("end_m", r.end_m)?;
    d.set_item("end_rot", r.end_rot)?;
    d.set_item("path_m", r.path_m)?;
    d.set_item("pct", r.pct)?;
    Ok(d)
}

/// The usual numbers in one flat dict.
#[pyfunction]
#[pyo3(signature = (est, r#ref, delta=1.0))]
fn summary<'py>(
    py: Python<'py>,
    est: &Bound<'py, PyAny>,
    r#ref: &Bound<'py, PyAny>,
    delta: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let s = m::summary(&rows_any(est)?, &rows_any(r#ref)?, delta);
    let d = PyDict::new(py);
    d.set_item("path_m", s.path_m)?;
    d.set_item("ate_rmse", s.ate_rmse)?;
    d.set_item("ate_max", s.ate_max)?;
    d.set_item("ate_anchored_rmse", s.ate_anchored_rmse)?;
    d.set_item("ate_anchored_max", s.ate_anchored_max)?;
    d.set_item("rpe_trans_mean", s.rpe_trans_mean)?;
    d.set_item("rpe_trans_pct", s.rpe_trans_pct)?;
    d.set_item("rpe_rot_deg_per_m", s.rpe_rot_deg_per_m)?;
    d.set_item("end_m", s.end_m)?;
    d.set_item("end_pct", s.end_pct)?;
    d.set_item("end_rot_deg", s.end_rot_deg)?;
    Ok(d)
}

pub fn register(md: &Bound<'_, PyModule>) -> PyResult<()> {
    md.add_function(wrap_pyfunction!(wrap, md)?)?;
    md.add_function(wrap_pyfunction!(compose, md)?)?;
    md.add_function(wrap_pyfunction!(inverse, md)?)?;
    md.add_function(wrap_pyfunction!(relative, md)?)?;
    md.add_function(wrap_pyfunction!(align, md)?)?;
    md.add_function(wrap_pyfunction!(transform, md)?)?;
    md.add_function(wrap_pyfunction!(anchor, md)?)?;
    md.add_function(wrap_pyfunction!(path_length, md)?)?;
    md.add_function(wrap_pyfunction!(ate, md)?)?;
    md.add_function(wrap_pyfunction!(rpe_pairs, md)?)?;
    md.add_function(wrap_pyfunction!(rpe, md)?)?;
    md.add_function(wrap_pyfunction!(return_to_start, md)?)?;
    md.add_function(wrap_pyfunction!(drift, md)?)?;
    md.add_function(wrap_pyfunction!(summary, md)?)?;
    Ok(())
}
