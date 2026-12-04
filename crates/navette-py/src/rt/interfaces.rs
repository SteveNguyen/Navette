//! `navette.interfaces`: Frame, BaseStatus, Odometry, BaseError / StartRefused, the base states, camera_mount;
//! and the conversions between the Python objects of the contract and navette-runtime's types.
//!
//! Odometry (a NamedTuple) and the two exceptions are Python classes made here from Python code: a
//! NamedTuple and exception subclasses are what Python code expects of them (tuple unpacking, `except
//! BaseError`, `e.transient`).

use numpy::{PyArray2, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyType};

use navette_runtime::interfaces::{
    self as itf, BaseState, BaseStatus, Frame, Image, ImuSample, Mat4, Odometry,
};

const PY_CODE: &str = r#"
from typing import NamedTuple


class BaseError(RuntimeError):
    """A base call failed (link down, write error): the command did not reach the base. The controller
    answers with stop() and goes idle; the base's own dead-man stops it if stop() cannot reach it either."""


class StartRefused(BaseError):
    """Base.start() refused before doing anything (not ready, not calibrated...): nothing was sent, nothing
    is to be undone. The message is shown to the user. transient: a state that passes by itself in a moment (the
    base still settling on its rest, wheels still turning): the controller then retries for a short while
    before refusing."""

    def __init__(self, message, transient=False):
        super().__init__(message)
        self.transient = transient


class Odometry(NamedTuple):
    """Base.odometry(): pose in the odom frame and measured velocity."""
    t: float      # time the measurement was received
    x: float      # m
    y: float      # m
    theta: float  # rad, counter-clockwise
    v: float      # m/s, measured (not the commanded value), > 0 forward
    w: float      # rad/s, measured, > 0 counter-clockwise


for _c in (BaseError, StartRefused, Odometry):
    _c.__module__ = "navette.interfaces"
"#;

static CLASSES: PyOnceLock<(Py<PyType>, Py<PyType>, Py<PyType>)> = PyOnceLock::new();

/// (BaseError, StartRefused, Odometry).
pub fn classes(py: Python<'_>) -> &(Py<PyType>, Py<PyType>, Py<PyType>) {
    CLASSES.get_or_init(py, || {
        let m = PyModule::from_code(
            py,
            &std::ffi::CString::new(PY_CODE).expect("no NUL"),
            c"navette/interfaces.py",
            c"navette._core._rt._interfaces",
        )
        .expect("the interfaces classes compile");
        let get = |n: &str| -> Py<PyType> {
            m.getattr(n)
                .and_then(|c| c.cast_into::<PyType>().map_err(Into::into))
                .expect("defined above")
                .unbind()
        };
        (get("BaseError"), get("StartRefused"), get("Odometry"))
    })
}

/// One camera frame, as returned by Camera.read().
///   t           capture time (not arrival: the adapter subtracts its camera's lag)
///   index       frame number, increasing; the name of the frame in the adapter's own log
///   T_base_cam  4x4 pose of the camera frame in the base frame at capture (fixed mount: constant)
///   image       BGR uint8 picture for the status page preview, if the adapter has one
///   under       optional second mask (mask_shape) drawn on the preview; segment() may set it
///   ms          optional per-stage times of read() for the run log, e.g. head, save
/// Other attributes may be set (a fake camera's `truth`).
#[pyclass(
    name = "Frame",
    module = "navette.interfaces",
    subclass,
    dict,
    get_all,
    set_all
)]
pub struct PyFrame {
    pub t: f64,
    pub index: i64,
    #[pyo3(name = "T_base_cam")]
    pub t_base_cam: Py<PyAny>,
    pub image: Py<PyAny>,
    pub under: Py<PyAny>,
    pub ms: Py<PyAny>,
}

#[pymethods]
impl PyFrame {
    #[new]
    #[pyo3(signature = (t, index, T_base_cam, image=None, under=None, ms=None))]
    #[allow(non_snake_case)]
    fn new(
        py: Python<'_>,
        t: f64,
        index: i64,
        T_base_cam: Py<PyAny>,
        image: Option<Py<PyAny>>,
        under: Option<Py<PyAny>>,
        ms: Option<Py<PyAny>>,
    ) -> Self {
        Self {
            t,
            index,
            t_base_cam: T_base_cam,
            image: image.unwrap_or_else(|| py.None()),
            under: under.unwrap_or_else(|| py.None()),
            ms: ms.unwrap_or_else(|| PyDict::new(py).into_any().unbind()),
        }
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Frame(t={}, index={}, T_base_cam={}, image={}, under={}, ms={})",
            self.t.into_pyobject(py)?.repr()?,
            self.index,
            self.t_base_cam.bind(py).repr()?,
            self.image.bind(py).repr()?,
            self.under.bind(py).repr()?,
            self.ms.bind(py).repr()?
        ))
    }
}

/// Base.status().
#[pyclass(name = "BaseStatus", module = "navette.interfaces", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyBaseStatus {
    pub state: String,
    pub fault: String,
    pub low_battery: bool,
    pub notice: String,
}

#[pymethods]
impl PyBaseStatus {
    #[new]
    #[pyo3(signature = (state, fault=String::new(), low_battery=false, notice=String::new()))]
    fn new(state: String, fault: String, low_battery: bool, notice: String) -> Self {
        Self {
            state,
            fault,
            low_battery,
            notice,
        }
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "BaseStatus(state={}, fault={}, low_battery={}, notice={})",
            self.state.as_str().into_pyobject(py)?.repr()?,
            self.fault.as_str().into_pyobject(py)?.repr()?,
            if self.low_battery { "True" } else { "False" },
            self.notice.as_str().into_pyobject(py)?.repr()?
        ))
    }

    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (&self.state, &self.fault, self.low_battery, &self.notice).hash(&mut h);
        h.finish()
    }
}

impl From<&BaseStatus> for PyBaseStatus {
    fn from(s: &BaseStatus) -> Self {
        Self {
            state: s.state.as_str().into(),
            fault: s.fault.clone(),
            low_battery: s.low_battery,
            notice: s.notice.clone(),
        }
    }
}

pub fn base_state(s: &str) -> Option<BaseState> {
    Some(match s {
        "STOPPED" => BaseState::Stopped,
        "STARTING" => BaseState::Starting,
        "DRIVING" => BaseState::Driving,
        "FAULT" => BaseState::Fault,
        _ => return None,
    })
}

/// A Python BaseStatus (or any object with its attributes) -> the Rust one. An unknown state is a FAULT
/// naming it (Python's controller would neither drive nor stop on it).
pub fn base_status_from_py(o: &Bound<'_, PyAny>) -> PyResult<BaseStatus> {
    let state: String = o.getattr("state")?.extract()?;
    let get_s = |n: &str| -> PyResult<String> {
        match o.getattr_opt(n)? {
            Some(v) => Ok(v.str()?.to_string()),
            None => Ok(String::new()),
        }
    };
    let mut st = match base_state(&state) {
        Some(s) => BaseStatus::new(s),
        None => {
            let mut s = BaseStatus::new(BaseState::Fault);
            s.fault = format!("unknown base state {state:?}");
            s
        }
    };
    if base_state(&state).is_some() {
        st.fault = get_s("fault")?;
    }
    st.low_battery = match o.getattr_opt("low_battery")? {
        Some(v) => v.is_truthy()?,
        None => false,
    };
    st.notice = get_s("notice")?;
    Ok(st)
}

pub fn odometry_to_py(py: Python<'_>, o: &Odometry) -> PyResult<Py<PyAny>> {
    Ok(classes(py)
        .2
        .bind(py)
        .call1((o.t, o.x, o.y, o.theta, o.v, o.w))?
        .unbind())
}

/// Base.odometry()'s value: None, or 6 numbers (the NamedTuple, any sequence).
pub fn odometry_from_py(o: &Bound<'_, PyAny>) -> PyResult<Option<Odometry>> {
    if o.is_none() {
        return Ok(None);
    }
    let v: Vec<f64> = o.extract()?;
    if v.len() != 6 {
        return Err(PyValueError::new_err(format!(
            "odometry: expected 6 values, got {}",
            v.len()
        )));
    }
    Ok(Some(Odometry::new(v[0], v[1], v[2], v[3], v[4], v[5])))
}

/// A 4x4 transform from any array-like.
pub fn mat4(o: &Bound<'_, PyAny>) -> PyResult<Mat4> {
    let np = o.py().import("numpy")?;
    let a = np.call_method1("asarray", (o, "float64"))?;
    let a = a
        .cast_into::<PyArray2<f64>>()
        .map_err(|_| PyValueError::new_err("T_base_cam must be a 4x4 array"))?;
    let r = a.readonly();
    if r.shape() != [4, 4] {
        return Err(PyValueError::new_err(format!(
            "T_base_cam must be 4x4, got {:?}",
            r.shape()
        )));
    }
    let v = r.as_array();
    Ok(std::array::from_fn(|i| std::array::from_fn(|j| v[[i, j]])))
}

/// A BGR (h, w, 3) or grey (h, w) uint8 picture.
pub fn image_from_py(o: &Bound<'_, PyAny>) -> PyResult<Option<Image>> {
    if o.is_none() {
        return Ok(None);
    }
    let np = o.py().import("numpy")?;
    let a = np.call_method1("ascontiguousarray", (o,))?;
    let Ok(a) = a.extract::<PyReadonlyArrayDyn<'_, u8>>() else {
        return Ok(None); // not a uint8 picture: nothing the runtime can use (Python would only draw it)
    };
    let shape = a.shape().to_vec();
    let (height, width, channels) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => return Ok(None),
    };
    Ok(Some(Image {
        width,
        height,
        channels,
        data: a.as_slice()?.to_vec(),
    }))
}

/// A bool mask (any shape), flattened row-major.
pub fn mask_from_py(o: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    let np = o.py().import("numpy")?;
    let a = np.call_method1("ascontiguousarray", (o, "bool"))?;
    let a = a.extract::<PyReadonlyArrayDyn<'_, bool>>()?;
    Ok(a.as_slice()?.to_vec())
}

/// Any Python frame (the Frame class, a test's own) -> the Rust Frame.
pub fn frame_from_py(o: &Bound<'_, PyAny>) -> PyResult<Frame> {
    let t: f64 = o.getattr("t")?.extract()?;
    let index: i64 = o.getattr("index")?.extract()?;
    let tbc = match o.getattr_opt("T_base_cam")? {
        Some(m) => mat4(&m)?,
        None => itf::IDENTITY4,
    };
    let mut f = Frame::new(t, index, tbc);
    if let Some(img) = o.getattr_opt("image")? {
        f.image = image_from_py(&img)?;
    }
    if let Some(u) = o.getattr_opt("under")? {
        if !u.is_none() {
            f.under = Some(mask_from_py(&u)?);
        }
    }
    if let Some(ms) = o.getattr_opt("ms")? {
        if let Ok(d) = ms.cast::<PyDict>() {
            for (k, v) in d.iter() {
                if let (Ok(k), Ok(v)) = (k.extract::<String>(), v.extract::<f64>()) {
                    f.ms.push((k, v));
                }
            }
        }
    }
    Ok(f)
}

/// Imu.read()'s samples: [(t, gyro, acc)].
pub fn imu_samples_from_py(o: &Bound<'_, PyAny>) -> PyResult<Vec<ImuSample>> {
    let mut out = Vec::new();
    for s in o.try_iter()? {
        let s = s?;
        let (t, g, a): (f64, Bound<'_, PyAny>, Bound<'_, PyAny>) = s.extract()?;
        let g: Vec<f64> = g.extract()?;
        let a: Vec<f64> = a.extract()?;
        if g.len() != 3 || a.len() != 3 {
            return Err(PyTypeError::new_err("an IMU sample is (t, gyro (3,), acc (3,))"));
        }
        out.push(ImuSample::new(t, [g[0], g[1], g[2]], [a[0], a[1], a[2]]));
    }
    Ok(out)
}

/// (yaw of the optical axis off the base's +x, deg; horizontal distance of the camera from the base frame's
/// origin, m) of a Frame.T_base_cam: the two quantities the Camera contract limits.
#[pyfunction]
#[allow(non_snake_case)]
fn camera_mount(T_base_cam: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    Ok(itf::camera_mount(&mat4(T_base_cam)?))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let (be, sr, od) = classes(py);
    m.add("BaseError", be.bind(py))?;
    m.add("StartRefused", sr.bind(py))?;
    m.add("Odometry", od.bind(py))?;
    m.add("STOPPED", "STOPPED")?;
    m.add("STARTING", "STARTING")?;
    m.add("DRIVING", "DRIVING")?;
    m.add("FAULT", "FAULT")?;
    m.add("MAX_CAMERA_YAW_DEG", itf::MAX_CAMERA_YAW_DEG)?;
    m.add_class::<PyFrame>()?;
    m.add_class::<PyBaseStatus>()?;
    m.add_function(wrap_pyfunction!(camera_mount, m)?)?;
    Ok(())
}
