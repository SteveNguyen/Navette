//! `navette.runtime.loop`: the robot loop (`run`) and its pieces (NavOut, Status, Joystick, BaseMotion, Goto,
//! camera_pose, the steps.csv rows, the navigator factory...), over navette_runtime::nav_loop.
//!
//! `run` drives the Rust loop with the Python robot, navigators, up filter and SLAM shadow behind the Rust
//! traits (wrappers.rs). The page (`web_app`) gets its routes from the Python page module over the bound
//! Controller, Status and Joystick; the preview picture is drawn by the Python preview module from the data
//! the Rust loop hands over (RunArgs.on_view).

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyCFunction, PyDict, PyList, PyTuple};

use navette_runtime::controller::Controller;
use navette_runtime::interfaces::{Base, Camera, CameraError, Robot};
use navette_runtime::nav_loop::{self as rl, Joystick, Nav, NavOut, RunArgs, RunError, SharedStatus};
use navette_runtime::slam::{Pose3, Slam};
use navette_runtime::up::{self as ru, MakeFilter};

use super::config::PyConfig;
use super::controller::PyController;
use super::helpers::PyKeyframeSelector;
use super::interfaces::{mat4, odometry_from_py};
use super::wrappers::{
    json_from_py, make_filter_from_py, nav_from_py, nav_out_from_py, nav_py_object, Ctx, ObjNav, PyBase,
    PyCamera, PyHead, PyHooks, PyImu,
};
use super::{locked, py_clock, py_log, ErrSlot};

// ---------------------------------------------------------------------------------------------- NavOut

/// The result of one navigator step (loop.py's dataclass).
#[pyclass(name = "NavOut", module = "navette.runtime.loop", get_all, set_all, eq)]
#[derive(Clone, PartialEq)]
pub struct PyLoopNavOut {
    pub v: f64,
    pub w: f64,
    pub v_req: f64,
    pub w_req: f64,
    pub state: String,
    pub finished: bool,
    pub blind_stop: bool,
}

impl From<&NavOut> for PyLoopNavOut {
    fn from(o: &NavOut) -> Self {
        Self {
            v: o.v,
            w: o.w,
            v_req: o.v_req,
            w_req: o.w_req,
            state: o.state.clone(),
            finished: o.finished,
            blind_stop: o.blind_stop,
        }
    }
}

#[pymethods]
impl PyLoopNavOut {
    #[new]
    #[pyo3(signature = (v, w, v_req, w_req, state, finished, blind_stop=false))]
    fn new(v: f64, w: f64, v_req: f64, w_req: f64, state: String, finished: bool, blind_stop: bool) -> Self {
        Self {
            v,
            w,
            v_req,
            w_req,
            state,
            finished,
            blind_stop,
        }
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let b = |x: bool| if x { "True" } else { "False" };
        Ok(format!(
            "NavOut(v={}, w={}, v_req={}, w_req={}, state={}, finished={}, blind_stop={})",
            self.v.into_pyobject(py)?.repr()?,
            self.w.into_pyobject(py)?.repr()?,
            self.v_req.into_pyobject(py)?.repr()?,
            self.w_req.into_pyobject(py)?.repr()?,
            self.state.as_str().into_pyobject(py)?.repr()?,
            b(self.finished),
            b(self.blind_stop)
        ))
    }
}

/// A navigator output from any Python object (this NavOut, the core's, a test double's).
pub fn nav_out_any(o: &Bound<'_, PyAny>) -> PyResult<NavOut> {
    nav_out_from_py(o)
}

// ---------------------------------------------------------------------------------------------- Status

/// What the perception loop shows on the page (written by the loop, read by the page). Over the run's
/// shared status; `preview` (the JPEG of the preview picture) is kept here, drawn by Python.
#[pyclass(name = "Status", module = "navette.runtime.loop", dict)]
pub struct PyStatus {
    pub inner: SharedStatus,
    preview: Mutex<Py<PyAny>>,
}

impl PyStatus {
    pub fn wrap(py: Python<'_>, inner: SharedStatus) -> Self {
        Self {
            inner,
            preview: Mutex::new(py.None()),
        }
    }
    fn with<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut rl::Status) -> R + Send) -> R {
        py.detach(|| f(&mut locked(&self.inner)))
    }
}

#[pymethods]
impl PyStatus {
    #[getter]
    fn hz(&self, py: Python<'_>) -> f64 {
        self.with(py, |s| s.hz)
    }
    #[setter]
    fn set_hz(&self, py: Python<'_>, v: f64) {
        self.with(py, move |s| s.hz = v)
    }
    #[getter]
    fn frames(&self, py: Python<'_>) -> i64 {
        self.with(py, |s| s.frames)
    }
    #[setter]
    fn set_frames(&self, py: Python<'_>, v: i64) {
        self.with(py, move |s| s.frames = v)
    }
    #[getter]
    fn imu(&self, py: Python<'_>) -> String {
        self.with(py, |s| s.imu.clone())
    }
    #[setter]
    fn set_imu(&self, py: Python<'_>, v: String) {
        self.with(py, move |s| s.imu = v)
    }
    #[getter]
    fn cam_h(&self, py: Python<'_>) -> Option<f64> {
        self.with(py, |s| s.cam_h)
    }
    #[setter]
    fn set_cam_h(&self, py: Python<'_>, v: Option<f64>) {
        self.with(py, move |s| s.cam_h = v)
    }
    #[getter]
    fn pitch(&self, py: Python<'_>) -> Option<f64> {
        self.with(py, |s| s.pitch)
    }
    #[setter]
    fn set_pitch(&self, py: Python<'_>, v: Option<f64>) {
        self.with(py, move |s| s.pitch = v)
    }
    #[getter]
    fn nav_state(&self, py: Python<'_>) -> String {
        self.with(py, |s| s.nav_state.clone())
    }
    #[setter]
    fn set_nav_state(&self, py: Python<'_>, v: String) {
        self.with(py, move |s| s.nav_state = v)
    }
    #[getter]
    fn message(&self, py: Python<'_>) -> String {
        self.with(py, |s| s.message.clone())
    }
    #[setter]
    fn set_message(&self, py: Python<'_>, v: String) {
        self.with(py, move |s| s.message = v)
    }
    #[getter]
    fn behaviour(&self, py: Python<'_>) -> String {
        self.with(py, |s| s.behaviour.clone())
    }
    #[setter]
    fn set_behaviour(&self, py: Python<'_>, v: String) {
        self.with(py, move |s| s.behaviour = v)
    }
    #[getter]
    fn v_req(&self, py: Python<'_>) -> f64 {
        self.with(py, |s| s.v_req)
    }
    #[setter]
    fn set_v_req(&self, py: Python<'_>, v: f64) {
        self.with(py, move |s| s.v_req = v)
    }
    #[getter]
    fn w_req(&self, py: Python<'_>) -> f64 {
        self.with(py, |s| s.w_req)
    }
    #[setter]
    fn set_w_req(&self, py: Python<'_>, v: f64) {
        self.with(py, move |s| s.w_req = v)
    }
    #[getter]
    fn v_ok(&self, py: Python<'_>) -> f64 {
        self.with(py, |s| s.v_ok)
    }
    #[setter]
    fn set_v_ok(&self, py: Python<'_>, v: f64) {
        self.with(py, move |s| s.v_ok = v)
    }
    #[getter]
    fn w_ok(&self, py: Python<'_>) -> f64 {
        self.with(py, |s| s.w_ok)
    }
    #[setter]
    fn set_w_ok(&self, py: Python<'_>, v: f64) {
        self.with(py, move |s| s.w_ok = v)
    }
    #[getter]
    fn goal_state(&self, py: Python<'_>) -> String {
        self.with(py, |s| s.goal_state.clone())
    }
    #[setter]
    fn set_goal_state(&self, py: Python<'_>, v: String) {
        self.with(py, move |s| s.goal_state = v)
    }
    #[getter]
    fn goal_path(&self, py: Python<'_>) -> Option<Vec<[f64; 2]>> {
        self.with(py, |s| s.goal_path.clone())
    }
    #[setter]
    fn set_goal_path(&self, py: Python<'_>, v: Option<Vec<[f64; 2]>>) {
        self.with(py, move |s| s.goal_path = v)
    }

    #[new]
    #[pyo3(signature = (behaviour="", modes=None))]
    fn new(py: Python<'_>, behaviour: &str, modes: Option<Vec<String>>) -> Self {
        let s = rl::Status::new(behaviour, modes.unwrap_or_default());
        Self::wrap(py, Arc::new(Mutex::new(s)))
    }

    /// What the page may choose for a START.
    #[getter]
    fn modes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.with(py, |s| s.modes.clone()))
    }
    #[setter]
    fn set_modes(&self, py: Python<'_>, v: Vec<String>) {
        self.with(py, move |s| s.modes = v)
    }
    /// The preview picture (JPEG bytes), or None.
    #[getter]
    fn preview(&self, py: Python<'_>) -> Py<PyAny> {
        locked(&self.preview).clone_ref(py)
    }
    #[setter]
    fn set_preview(&self, v: Py<PyAny>) {
        *locked(&self.preview) = v;
    }
    /// The SLAM shadow's picture (JPEG bytes), or None.
    #[getter]
    fn slam_map(&self, py: Python<'_>) -> Py<PyAny> {
        match self.with(py, |s| s.slam_map.clone()) {
            Some(b) => PyBytes::new(py, &b).into_any().unbind(),
            None => py.None(),
        }
    }
    #[setter]
    fn set_slam_map(&self, py: Python<'_>, v: Option<Vec<u8>>) {
        let v = v.map(Arc::new);
        self.with(py, move |s| s.slam_map = v)
    }
    /// Its pixels -> map frame (SlamView.frame), for the page's goal.
    #[getter]
    fn slam_frame<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.with(py, |s| s.slam_frame.clone()) {
            Some(v) => py.import("json")?.call_method1("loads", (v.to_string(),)),
            None => Ok(py.None().into_bound(py)),
        }
    }
    #[setter]
    fn set_slam_frame(&self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let j = if v.is_none() { None } else { Some(json_from_py(v)?) };
        self.with(py, move |s| s.slam_frame = j);
        Ok(())
    }
    /// The page's goal (x, y, heading; the saved map's frame), for the goto mode.
    #[getter]
    fn goal(&self, py: Python<'_>) -> Option<(f64, f64, f64)> {
        self.with(py, |s| s.goal.map(|g| (g[0], g[1], g[2])))
    }
    #[setter]
    fn set_goal(&self, py: Python<'_>, v: Option<Vec<f64>>) -> PyResult<()> {
        let g = match v {
            None => None,
            Some(v) if v.len() == 3 => Some([v[0], v[1], v[2]]),
            Some(_) => return Err(PyValueError::new_err("goal: (x, y, theta)")),
        };
        self.with(py, move |s| s.goal = g);
        Ok(())
    }

    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.with(py, |s| s.snapshot());
        let d = PyDict::new(py);
        d.set_item("hz", s.hz)?;
        d.set_item("frames", s.frames)?;
        d.set_item("imu", s.imu)?;
        d.set_item("nav_state", s.nav_state)?;
        d.set_item("cam_h", s.cam_h)?;
        d.set_item("pitch", s.pitch)?;
        d.set_item("message", s.message)?;
        d.set_item("behaviour", s.behaviour)?;
        d.set_item("modes", s.modes)?;
        d.set_item("slam_frame", self.slam_frame(py)?)?;
        d.set_item("goal", s.goal.map(|g| g.to_vec()))?;
        d.set_item("goal_state", s.goal_state)?;
        d.set_item("goal_path", s.goal_path)?;
        d.set_item("v_req", s.v_req)?;
        d.set_item("w_req", s.w_req)?;
        d.set_item("v_ok", s.v_ok)?;
        d.set_item("w_ok", s.w_ok)?;
        d.set_item("slam_map", s.slam_map)?;
        Ok(d)
    }
}

// ---------------------------------------------------------------------------------------------- Joystick

/// The operator's request of the teleop behaviour: set(v, w) by the page (any thread), get() -> (v, w, t of
/// the set) or None.
#[pyclass(name = "Joystick", module = "navette.runtime.loop", frozen)]
pub struct PyJoystick {
    pub inner: Arc<Joystick>,
    #[pyo3(get)]
    clock: Py<PyAny>,
}

#[pymethods]
impl PyJoystick {
    #[new]
    #[pyo3(signature = (clock=None))]
    fn new(py: Python<'_>, clock: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let c = match clock {
            Some(c) => c.clone(),
            None => py.import("time")?.getattr("monotonic")?,
        };
        Ok(Self {
            inner: Arc::new(Joystick::new(py_clock(&c)?)),
            clock: c.unbind(),
        })
    }
    fn set(&self, py: Python<'_>, v: f64, w: f64) {
        py.detach(|| self.inner.set(v, w))
    }
    fn get(&self, py: Python<'_>) -> Option<(f64, f64, f64)> {
        py.detach(|| self.inner.get())
    }
}

impl PyJoystick {
    fn wrap(py: Python<'_>, inner: Arc<Joystick>) -> PyResult<Self> {
        Ok(Self {
            inner,
            clock: py.import("time")?.getattr("monotonic")?.unbind(),
        })
    }
}

// ---------------------------------------------------------------------------------------------- BaseMotion

/// The base's measured motion for the navigator: (a, v, w), a low-passed over tau_s.
#[pyclass(name = "BaseMotion", module = "navette.runtime.loop")]
pub struct PyBaseMotion {
    inner: rl::BaseMotion,
}

#[pymethods]
impl PyBaseMotion {
    #[new]
    #[pyo3(signature = (tau_s=0.2))]
    fn new(tau_s: f64) -> Self {
        Self {
            inner: rl::BaseMotion::new(tau_s),
        }
    }
    fn update(&mut self, odom: &Bound<'_, PyAny>, dt: f64) -> PyResult<(f64, f64, f64)> {
        let o = odometry_from_py(odom)?;
        Ok(self.inner.update(o.as_ref(), dt))
    }
    #[getter]
    fn a(&self) -> f64 {
        self.inner.a
    }
    #[getter]
    fn tau_s(&self) -> f64 {
        self.inner.tau_s
    }
}

// ---------------------------------------------------------------------------------------------- Goto

/// The goto mode of one START: the goal (map frame) given to the navigator in its odometry frame through the
/// current chunk's placement, and the saved map's walls as the grid's prior (loop.py's Goto). slam: the SLAM
/// shadow (chunk.T, correction, chunks, prior_points()); held: [slam] live, a function giving the loop
/// correction the navigator's poses hold.
#[pyclass(name = "Goto", module = "navette.runtime.loop")]
pub struct PyGoto {
    inner: rl::Goto,
    errs: ErrSlot,
    #[pyo3(get)]
    slam: Py<PyAny>,
    #[pyo3(get)]
    log: Py<PyAny>,
    #[pyo3(get)]
    held: Py<PyAny>,
}

impl PyGoto {
    /// The goto's SLAM: the bound SlamShadow's own, or a wrapper of the Python object.
    fn slam(&self, py: Python<'_>) -> Box<dyn Slam> {
        let ctx = Ctx {
            errs: self.errs.clone(),
            ..Default::default()
        };
        crate::slamrt::shadow::slam_of(self.slam.bind(py), self.log.bind(py), ctx)
    }
    fn held_value(&self, py: Python<'_>) -> PyResult<Option<Pose3>> {
        let h = self.held.bind(py);
        if h.is_none() {
            return Ok(None);
        }
        let v: Vec<f64> = h.call0()?.extract()?;
        Ok(Some([v[0], v[1], v[2]]))
    }
    fn raise(&self) -> PyResult<()> {
        match self.errs.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

#[pymethods]
impl PyGoto {
    #[new]
    #[pyo3(signature = (goal, slam, log, out_dir=None, held=None))]
    fn new(
        py: Python<'_>,
        goal: Vec<f64>,
        slam: &Bound<'_, PyAny>,
        log: &Bound<'_, PyAny>,
        out_dir: Option<&Bound<'_, PyAny>>,
        held: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        if goal.len() != 3 {
            return Err(PyValueError::new_err("goal: (x, y, theta)"));
        }
        let errs = ErrSlot::default();
        let rlog: navette_runtime::controller::Log = if log.is_none() {
            Arc::new(|_: &str| {})
        } else {
            py_log(log, Some(errs.clone()))
        };
        let out_dir = match out_dir {
            Some(d) if !d.is_none() && d.is_truthy()? => Some(PathBuf::from(
                py.import("os")?
                    .call_method1("fspath", (d,))?
                    .extract::<String>()?,
            )),
            _ => None,
        };
        Ok(Self {
            inner: rl::Goto::new([goal[0], goal[1], goal[2]], rlog, out_dir),
            errs,
            slam: slam.clone().unbind(),
            log: log.clone().unbind(),
            held: held.unwrap_or_else(|| py.None()),
        })
    }

    #[getter]
    fn goal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.goal)
    }
    #[getter]
    fn state(&self) -> &str {
        &self.inner.state
    }
    #[getter(prior_T)]
    fn prior_t<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.prior_t.map(|p| PyArray1::from_slice(py, &p))
    }
    #[getter]
    fn n_unreachable(&self) -> u32 {
        self.inner.n_unreachable
    }
    #[getter]
    fn out_dir(&self) -> Option<String> {
        self.inner.out_dir.as_ref().map(|p| p.display().to_string())
    }

    /// map <- the navigator's frame (x, y, theta), or None before the chunk is placed.
    fn map_from_nav<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let held = self.held_value(py)?;
        let s = self.slam(py);
        let inner = &self.inner;
        // without the GIL: a bound shadow's locks are taken (its worker may be calling Python)
        let r = py.detach(move || inner.map_from_nav(s.as_ref(), held));
        self.raise()?;
        Ok(r.map(|t| PyArray1::from_slice(py, &t)))
    }

    /// Before a navigator step (pose: the one given to it, for unreachable()). Returns None, or the reason to
    /// stop.
    #[pyo3(signature = (nav, relocalising, pose=None))]
    fn update(
        &mut self,
        py: Python<'_>,
        nav: &Bound<'_, PyAny>,
        relocalising: bool,
        pose: Option<(f64, f64, f64)>,
    ) -> PyResult<Option<String>> {
        let held = self.held_value(py)?;
        let s = self.slam(py);
        let mut n = nav_from_py(nav, self.errs.clone());
        let inner = &mut self.inner;
        let r = py.detach(move || {
            inner.update(
                n.as_mut(),
                s.as_ref(),
                relocalising,
                pose.map(|p| [p.0, p.1, p.2]),
                held,
            )
        });
        self.raise()?;
        Ok(r)
    }

    /// Why no path: the obstacle cells near the robot and the goal, logged; the grid saved in out_dir.
    fn unreachable(
        &mut self,
        _py: Python<'_>,
        nav: &Bound<'_, PyAny>,
        pose: (f64, f64, f64),
        g: Vec<f64>,
    ) -> PyResult<()> {
        let n = nav_from_py(nav, self.errs.clone());
        self.inner
            .unreachable(n.as_ref(), [pose.0, pose.1, pose.2], [g[0], g[1], g[2]]);
        self.raise()
    }

    /// The navigator's current path in the map frame (list of [x, y], at most max_points), or None.
    #[pyo3(signature = (nav, max_points=100))]
    fn path_map(
        &self,
        py: Python<'_>,
        nav: &Bound<'_, PyAny>,
        max_points: usize,
    ) -> PyResult<Option<Vec<[f64; 2]>>> {
        let held = self.held_value(py)?;
        let s = self.slam(py);
        let n = nav_from_py(nav, self.errs.clone());
        let inner = &self.inner;
        let r = py.detach(move || inner.path_map(n.as_ref(), s.as_ref(), held, max_points));
        self.raise()?;
        Ok(r)
    }
}

// ---------------------------------------------------------------------------------------------- functions

fn arr3(o: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
    let v: Vec<f64> = o
        .py()
        .import("numpy")?
        .call_method1("asarray", (o, "float64"))?
        .call_method0("ravel")?
        .extract()?;
    if v.len() != 3 {
        return Err(PyValueError::new_err("expected 3 values"));
    }
    Ok([v[0], v[1], v[2]])
}

/// Grayscale (h, w) uint8 of a BGR frame image (cv2.cvtColor's COLOR_BGR2GRAY, the loop's own for the SLAM
/// shadow), or None.
#[pyfunction]
#[pyo3(name = "_gray")]
fn gray<'py>(py: Python<'py>, image: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(img) = super::interfaces::image_from_py(image)? else {
        return Ok(None);
    };
    let g = navette_runtime::stuck_check::bgr_to_gray(&img);
    Ok(Some(
        numpy::PyArray1::from_vec(py, g)
            .reshape([img.height, img.width])?
            .into_any(),
    ))
}

/// (camera height m, camera heading rad in the base frame) from the camera pose in the base frame.
#[pyfunction]
#[allow(non_snake_case)]
fn camera_pose(T_base_cam: &Bound<'_, PyAny>, up_c: &Bound<'_, PyAny>, body_z: f64) -> PyResult<(f64, f64)> {
    Ok(rl::camera_pose(&mat4(T_base_cam)?, &arr3(up_c)?, body_z))
}

/// The odometry if all its values are finite, else None.
#[pyfunction]
fn finite_odometry<'py>(py: Python<'py>, odom: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let o = odometry_from_py(odom)?;
    match rl::finite_odometry(o) {
        Some(_) => Ok(odom.clone()),
        None => Ok(py.None().into_bound(py)),
    }
}

#[pyfunction]
fn usable_camera_pose(cam_h: f64, cam_heading: f64) -> bool {
    rl::usable_camera_pose(cam_h, cam_heading)
}

#[pyfunction]
#[allow(non_snake_case)]
fn camera_mount_warning(T_base_cam: &Bound<'_, PyAny>, radius: f64) -> PyResult<Option<String>> {
    Ok(rl::camera_mount_warning(&mat4(T_base_cam)?, radius))
}

#[pyfunction]
fn pitch_down_deg(up_c: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(rl::pitch_down_deg(&arr3(up_c)?))
}

#[pyfunction]
fn roll_deg(up_c: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(rl::roll_deg(&arr3(up_c)?))
}

#[pyfunction]
fn attitude_row(up_c: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    Ok(rl::attitude_row(&arr3(up_c)?))
}

/// One steps.csv row (STEP_COLS); pose (x, y, heading) as passed to the navigator, ms (seg, scan, nav).
#[pyfunction]
fn step_row(
    t_rel: f64,
    idx: i64,
    pose: (f64, f64, f64),
    cam_h: f64,
    pitch: f64,
    out: &Bound<'_, PyAny>,
    ms: (f64, f64, f64),
) -> PyResult<Vec<String>> {
    let o = nav_out_from_py(out)?;
    Ok(rl::step_row(
        t_rel,
        idx,
        [pose.0, pose.1, pose.2],
        cam_h,
        pitch,
        &o,
        ms,
    ))
}

/// The TARGET_COLS of a steps.csv row from the navigator (a test double may have no planner).
#[pyfunction]
fn target_row(nav: &Bound<'_, PyAny>) -> Vec<String> {
    let n = nav_from_py(nav, ErrSlot::default());
    rl::target_row(n.as_ref())
}

/// The core's parameter objects for a robot config: {"safety": SafetyParams, "grid": OccupancyGrid's keyword
/// arguments, "frontier": FrontierParams, "explore": ExploreParams} (loop.py's navigator_params).
#[pyfunction]
fn navigator_params<'py>(py: Python<'py>, cfg: &Bound<'py, PyConfig>) -> PyResult<Bound<'py, PyDict>> {
    let c = cfg.get().to_rust(py)?;
    let p = rl::navigator_params(&c);
    let nv = py.import("navette")?;
    let d = PyDict::new(py);
    d.set_item(
        "safety",
        nv.getattr("SafetyParams")?.call(
            (),
            Some(&cfg.call_method0("safety_params")?.cast_into::<PyDict>()?),
        )?,
    )?;
    let grid = PyDict::new(py);
    grid.set_item("robot_radius", p.grid.robot_radius)?;
    grid.set_item("size_m", p.grid.size_m)?;
    if c.slam.enabled && c.slam.live {
        grid.set_item("max_keyframes", rl::LIVE_MAX_KEYFRAMES)?;
    }
    d.set_item("grid", grid)?;
    let fk = PyDict::new(py);
    fk.set_item("clear", p.frontier.clear)?;
    fk.set_item("blind", p.frontier.blind)?;
    fk.set_item("gain_k", rl::FRONTIER_GAIN_K)?;
    fk.set_item("near_m", rl::NEAR_M)?;
    fk.set_item("near_timeout_s", rl::NEAR_TIMEOUT_S)?;
    fk.set_item("give_up_bans", rl::GIVE_UP_BANS)?;
    d.set_item("frontier", nv.getattr("FrontierParams")?.call((), Some(&fk))?)?;
    let ek = PyDict::new(py);
    ek.set_item("v_set", p.explore.v_set.clone())?;
    ek.set_item("moving_v", p.explore.moving_v)?;
    ek.set_item("rotate_in_place", true)?;
    let ex = cfg.getattr("explore")?;
    let fields: Vec<String> = ex.getattr("_fields")?.extract()?;
    for f in fields.iter().filter(|f| *f != "v_set") {
        ek.set_item(f, ex.getattr(f.as_str())?)?;
    }
    d.set_item("explore", nv.getattr("ExploreParams")?.call((), Some(&ek))?)?;
    Ok(d)
}

/// A navette.Navigator for a robot config (loop.py's new_navigator).
#[pyfunction]
fn new_navigator<'py>(
    py: Python<'py>,
    cfg: &Bound<'py, PyConfig>,
    behaviour: &str,
    forward_v: f64,
    odometry: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let p = navigator_params(py, cfg)?;
    let c = &cfg.get().inner;
    let nv = py.import("navette")?;
    let grid_kw = p.get_item("grid")?.expect("set").cast_into::<PyDict>()?;
    let kw = PyDict::new(py);
    kw.set_item("behaviour", behaviour)?;
    kw.set_item("odometry", odometry)?;
    kw.set_item("resume_n", c.behaviour.resume_n)?;
    kw.set_item("forward_v", forward_v)?;
    kw.set_item("grid", nv.getattr("OccupancyGrid")?.call((), Some(&grid_kw))?)?;
    kw.set_item("frontier", p.get_item("frontier")?.expect("set"))?;
    kw.set_item("explore", p.get_item("explore")?.expect("set"))?;
    kw.set_item("resume_margin", c.behaviour.resume_margin)?;
    kw.set_item("near_k", c.perception.near_k)?;
    kw.set_item("near_n", c.perception.near_n)?;
    kw.set_item("teleop_timeout_s", c.teleop.timeout_s)?;
    nv.getattr("Navigator")?
        .call((p.get_item("safety")?.expect("set"),), Some(&kw))
}

/// run()'s make_navigator: (odometry, behaviour) -> new_navigator. A bad parameter fails here.
#[pyfunction]
fn default_navigator<'py>(
    py: Python<'py>,
    cfg: &Bound<'py, PyConfig>,
    behaviour: String,
    forward_v: f64,
) -> PyResult<Bound<'py, PyCFunction>> {
    new_navigator(py, cfg, &behaviour, forward_v, true)?;
    let cfg = cfg.clone().unbind();
    PyCFunction::new_closure(
        py,
        Some(c"make_navigator"),
        None,
        move |args, kw| -> PyResult<Py<PyAny>> {
            let py = args.py();
            let odometry: bool = args.get_item(0)?.is_truthy()?;
            let b: String = if args.len() > 1 {
                args.get_item(1)?.extract()?
            } else {
                match kw.and_then(|k| k.get_item("b").ok().flatten()) {
                    Some(b) => b.extract()?,
                    None => behaviour.clone(),
                }
            };
            Ok(new_navigator(py, cfg.bind(py), &b, forward_v, odometry)?.unbind())
        },
    )
}

/// The modes the page offers in a run launched with behaviour (relocalise and goto only with a SLAM shadow).
#[pyfunction]
fn run_modes(behaviour: &str, slam: &Bound<'_, PyAny>) -> Vec<String> {
    rl::run_modes_with(behaviour, !slam.is_none(), false)
}

/// The navigator behaviour of a mode (relocalise, goto: an explorer's).
#[pyfunction]
fn nav_behaviour(mode: &str) -> String {
    rl::nav_behaviour(mode).to_owned()
}

/// Goto or explore START: the new navigator's grid takes the previous one's map.
#[pyfunction]
fn keep_map(prev: &Bound<'_, PyAny>, nav: &Bound<'_, PyAny>, log: &Bound<'_, PyAny>) -> PyResult<()> {
    let errs = ErrSlot::default();
    let p = nav_from_py(prev, errs.clone());
    let mut n = nav_from_py(nav, errs.clone());
    rl::keep_map(p.as_ref(), n.as_mut(), &py_log(log, Some(errs.clone())));
    errs.take().map_or(Ok(()), Err)
}

/// keep_map with [slam] live: the new navigator's grid takes the previous one's whole content.
#[pyfunction]
fn keep_live_map(prev: &Bound<'_, PyAny>, nav: &Bound<'_, PyAny>, log: &Bound<'_, PyAny>) -> PyResult<()> {
    let errs = ErrSlot::default();
    let mut p = nav_from_py(prev, errs.clone());
    let mut n = nav_from_py(nav, errs.clone());
    rl::keep_live_map(p.as_mut(), n.as_mut(), &py_log(log, Some(errs.clone())));
    errs.take().map_or(Ok(()), Err)
}

/// The up filter of a run: the core's UpFilter with g (its other parameters the defaults).
#[pyfunction]
fn default_up_filter<'py>(py: Python<'py>, g: f64) -> PyResult<Bound<'py, PyAny>> {
    let kw = PyDict::new(py);
    kw.set_item("g", g)?;
    py.import("navette")?.getattr("UpFilter")?.call((), Some(&kw))
}

/// The core's FreeSpace on the camera's rays (navette.FreeSpace).
#[pyfunction]
fn free_space<'py>(py: Python<'py>, camera: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let ctx = Ctx::default();
    let cam = PyCamera::new(camera, ctx, false)?;
    // the Rust checks (and their messages) first
    rl::free_space(&cam).map_err(PyValueError::new_err)?;
    // the Python object: built by the core binding from the same rays and shape (FreeSpace(rays, rays_low,
    // mask_shape), as loop.py)
    let np = py.import("numpy")?;
    let f64s = |n: &str| -> PyResult<Bound<'py, PyAny>> {
        np.call_method1("asarray", (camera.getattr(n)?, "float64"))
    };
    let shape = PyTuple::new(py, [cam.mask_shape().0, cam.mask_shape().1])?;
    py.import("navette")?
        .getattr("FreeSpace")?
        .call1((f64s("rays")?, f64s("rays_low")?, shape))
}

#[pyfunction]
fn write_meta(py: Python<'_>, out_dir: &Bound<'_, PyAny>, meta: &Bound<'_, PyAny>) -> PyResult<()> {
    let d: String = py.import("os")?.call_method1("fspath", (out_dir,))?.extract()?;
    let v = json_from_py(meta)?;
    rl::write_meta(std::path::Path::new(&d), &v).map_err(|e| PyOSError::new_err(e.to_string()))
}

// ---------------------------------------------------------------------------------------------- run

pub fn run_err(py: Python<'_>, e: RunError) -> PyErr {
    let _ = py;
    match e {
        RunError::Camera(CameraError::Eof) => pyo3::exceptions::PyEOFError::new_err(""),
        RunError::Camera(CameraError::Failed(m)) => PyRuntimeError::new_err(m),
        RunError::Io(e) => PyOSError::new_err(e.to_string()),
        RunError::Setup(m) => PyValueError::new_err(m),
        RunError::Panic(m) => PyRuntimeError::new_err(format!("panic in the loop: {m}")),
    }
}

/// The Python make_up_filter as a Rust one: the bound default_up_filter runs in Rust.
pub fn make_up_filter(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    errs: ErrSlot,
    made: Arc<Mutex<Option<Py<PyAny>>>>,
) -> PyResult<MakeFilter> {
    let ours = py
        .import("navette._core")?
        .getattr("_rt")?
        .getattr("default_up_filter")?;
    if f.is(&ours) {
        return Ok(Box::new(ru::default_up_filter));
    }
    Ok(make_filter_from_py(f, errs, made))
}

/// The Python robot behind the Rust traits.
pub fn robot_from_py(
    robot: &Bound<'_, PyAny>,
    ctx: &Ctx,
    replay: bool,
) -> PyResult<(Robot, Option<Arc<PyBase>>)> {
    let errs = ctx.errs.clone();
    let camera = PyCamera::new(&robot.getattr("camera")?, ctx.clone(), replay)?;
    let imu = PyImu::new(&robot.getattr("imu")?, errs.clone());
    let base = robot.getattr("base")?;
    let base = if base.is_none() {
        None
    } else {
        Some(Arc::new(PyBase::new(&base, errs.clone())))
    };
    let head = match robot.getattr_opt("head")? {
        Some(h) if !h.is_none() => {
            Some(Box::new(PyHead::new(&h, errs.clone())) as Box<dyn navette_runtime::interfaces::Head>)
        }
        _ => None,
    };
    let r = Robot {
        camera: Box::new(camera),
        imu: Box::new(imu),
        base: base.clone().map(|b| b as Arc<dyn Base>),
        head,
        hooks: Box::new(PyHooks::new(robot, errs)),
    };
    Ok((r, base))
}

/// The robot loop until stop_event (loop.py's run): see its documentation. make_navigator(odometry,
/// behaviour) -> a navigator (a core navette.Navigator, or any object with its step / observe / set_request);
/// make_up_filter(g) -> an up filter; slam: a SlamShadow or None.
#[pyfunction]
#[pyo3(signature = (robot, cfg, out_dir, stop_event, make_navigator, make_up_filter=None, behaviour=None,
                    forward_v=None, dry_run=false, web_app=None, on_controller=None, log=None, session=None,
                    on_joystick=None, keyframes=None, slam=None))]
#[allow(clippy::too_many_arguments)]
fn run(
    py: Python<'_>,
    robot: &Bound<'_, PyAny>,
    cfg: &Bound<'_, PyConfig>,
    out_dir: &Bound<'_, PyAny>,
    stop_event: &Bound<'_, PyAny>,
    make_navigator: &Bound<'_, PyAny>,
    make_up_filter: Option<&Bound<'_, PyAny>>,
    behaviour: Option<String>,
    forward_v: Option<f64>,
    dry_run: bool,
    web_app: Option<&Bound<'_, PyAny>>,
    on_controller: Option<&Bound<'_, PyAny>>,
    log: Option<&Bound<'_, PyAny>>,
    session: Option<String>,
    on_joystick: Option<&Bound<'_, PyAny>>,
    keyframes: Option<&Bound<'_, PyAny>>,
    slam: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let ctx = Ctx {
        stop_event: Some(Arc::new(stop_event.clone().unbind())),
        ..Default::default()
    };
    let errs = ctx.errs.clone();
    let print = py.import("builtins")?.getattr("print")?;
    let log_obj = log.cloned().unwrap_or(print);
    let rlog = py_log(&log_obj, Some(errs.clone()));
    let rcfg = cfg.get().to_rust(py)?;
    let out: String = py.import("os")?.call_method1("fspath", (out_dir,))?.extract()?;
    let (mut robot_r, pybase) = robot_from_py(robot, &ctx, false)?;
    let base_obj = robot.getattr("base")?.unbind();

    let mn = make_navigator.clone().unbind();
    let nerrs = errs.clone();
    let make_nav: rl::MakeNavigator = Box::new(move |odometry: bool, b: &str| -> Box<dyn Nav> {
        Python::attach(|py| match mn.call1(py, (odometry, b)) {
            Ok(n) => nav_from_py(n.bind(py), nerrs.clone()),
            Err(e) => {
                nerrs.set(e);
                Box::new(ObjNav::new(&py.None().into_bound(py), nerrs.clone()))
            }
        })
    });
    let default_uf = py
        .import("navette._core")?
        .getattr("_rt")?
        .getattr("default_up_filter")?;
    let muf = make_up_filter.cloned().unwrap_or(default_uf);
    let make_uf = make_up_filter_fn(py, &muf, errs.clone())?;

    // the bound controller, status and joystick (the page's routes and the preview use them)
    let pyctrl: Arc<Mutex<Option<Py<PyController>>>> = Arc::new(Mutex::new(None));
    let pystatus: Arc<Mutex<Option<Py<PyStatus>>>> = Arc::new(Mutex::new(None));
    let on_controller_cb: Box<dyn FnOnce(Arc<Controller>) + Send> = {
        let f = on_controller.map(|f| f.clone().unbind());
        let pyctrl = pyctrl.clone();
        let errs = errs.clone();
        Box::new(move |c: Arc<Controller>| {
            Python::attach(|py| {
                let r = (|| -> PyResult<()> {
                    let pc = Py::new(py, PyController::wrap(py, c, pybase, base_obj)?)?;
                    *locked(&pyctrl) = Some(pc.clone_ref(py));
                    if let Some(f) = &f {
                        f.call1(py, (pc,))?;
                    }
                    Ok(())
                })();
                if let Err(e) = r {
                    errs.set(e);
                }
            })
        })
    };
    let page_cfg = (rcfg.page.timeout_s, rcfg.page.preview_s);
    let on_page: rl::OnPage = {
        let app = web_app.map(|a| a.clone().unbind());
        let pyctrl = pyctrl.clone();
        let pystatus = pystatus.clone();
        let errs = errs.clone();
        Box::new(move |_c: Arc<Controller>, st: SharedStatus, j: Arc<Joystick>| {
            Python::attach(|py| {
                let r = (|| -> PyResult<()> {
                    let ps = Py::new(py, PyStatus::wrap(py, st))?;
                    *locked(&pystatus) = Some(ps.clone_ref(py));
                    if let Some(app) = &app {
                        let pj = Py::new(py, PyJoystick::wrap(py, j)?)?;
                        let pc = locked(&pyctrl).as_ref().map(|c| c.clone_ref(py));
                        py.import("navette.runtime.page")?.getattr("add_routes")?.call1((
                            app.bind(py),
                            pc,
                            ps,
                            page_cfg.0,
                            page_cfg.1,
                            pj,
                        ))?;
                    }
                    Ok(())
                })();
                if let Err(e) = r {
                    errs.set(e);
                }
            })
        })
    };
    let on_joystick_cb = on_joystick.map(|f| {
        let f = f.clone().unbind();
        let errs = errs.clone();
        Box::new(move |j: Arc<Joystick>| {
            Python::attach(|py| {
                let r = PyJoystick::wrap(py, j).and_then(|pj| f.call1(py, (pj,)).map(|_| ()));
                if let Err(e) = r {
                    errs.set(e);
                }
            })
        }) as Box<dyn FnOnce(Arc<Joystick>) + Send>
    });
    let keyframes_shared = match keyframes {
        Some(k) if !k.is_none() => Some(k.cast::<PyKeyframeSelector>()?.borrow().inner.clone()),
        _ => None,
    };
    // the bound SlamShadow: its Rust shadow (the loop hands it the grey picture, [slam] live is the Rust Live);
    // any other object: wrapped (PySlam)
    let slam_shared = match slam {
        Some(s) if !s.is_none() => Some(Arc::new(Mutex::new(crate::slamrt::shadow::slam_of(
            s,
            &log_obj,
            ctx.clone(),
        )))),
        _ => None,
    };
    // the preview picture, drawn by Python's preview module (OpenCV) when the frame has a picture
    let preview = match py.import("navette.runtime.preview") {
        Ok(m) => Some(m.unbind()),
        Err(e) => {
            log_obj.call1((format!("no preview on the page: {}", e.value(py).str()?),))?;
            None
        }
    };
    let on_view: Option<rl::OnView> = preview.map(|pm| {
        let ctx = ctx.clone();
        let pystatus = pystatus.clone();
        Box::new(
            move |v: &rl::View, nav: &dyn Nav, scan: &navette_core::scan::Scan| {
                Python::attach(|py| {
                    let r = (|| -> PyResult<()> {
                        let Some((_, f)) = locked(&ctx.last_frame)
                            .as_ref()
                            .map(|(i, f)| (*i, f.clone_ref(py)))
                        else {
                            return Ok(());
                        };
                        let f = f.bind(py);
                        let image = match f.getattr_opt("image")? {
                            Some(i) if !i.is_none() => i,
                            _ => return Ok(()),
                        };
                        let Some(ps) = locked(&pystatus).as_ref().map(|s| s.clone_ref(py)) else {
                            return Ok(());
                        };
                        let under = f
                            .getattr_opt("under")?
                            .unwrap_or_else(|| py.None().into_bound(py));
                        let floor =
                            PyArray1::from_slice(py, &v.floor).reshape([v.mask_shape.0, v.mask_shape.1])?;
                        let out = Py::new(py, PyLoopNavOut::from(&v.out))?;
                        let navo = nav_py_object(py, nav).unwrap_or_else(|| py.None());
                        let scan = Py::new(py, crate::scan::PyScan::from_core(py, scan))?;
                        let pose = PyTuple::new(py, v.pose)?;
                        let pm = pm.bind(py);
                        let img = pm.call_method1(
                            "view",
                            (
                                image,
                                floor,
                                under,
                                out,
                                v.cam_h,
                                v.pitch,
                                navo,
                                pose,
                                scan,
                                v.text.as_str(),
                            ),
                        )?;
                        let jpg = pm.call_method1("jpeg", (img,))?;
                        if jpg.is_truthy()? {
                            ps.bind(py).borrow().set_preview(jpg.unbind());
                        }
                        Ok(())
                    })();
                    if let Err(e) = r {
                        ctx.errs.set(e);
                    }
                })
            },
        ) as rl::OnView
    });
    // the shim module's IDLE_SAVE_S, read now: a test monkeypatches it
    let idle_save_s = match py
        .import("navette.runtime.loop")
        .and_then(|m| m.getattr("IDLE_SAVE_S"))
    {
        Ok(v) => v.extract::<f64>()?,
        Err(_) => rl::IDLE_SAVE_S,
    };
    let args = RunArgs {
        behaviour,
        idle_save_s,
        forward_v,
        dry_run,
        on_controller: Some(on_controller_cb),
        on_page: Some(on_page),
        log: rlog,
        session,
        on_joystick: on_joystick_cb,
        keyframes: None,
        slam: slam_shared,
        on_view,
        keyframes_shared,
        goto_without_slam: false,
        ..Default::default()
    };
    let stop = ctx.stop.clone();
    let r = py.detach(move || {
        let stop_ref: &AtomicBool = &stop;
        rl::run(
            &mut robot_r,
            &rcfg,
            std::path::Path::new(&out),
            stop_ref,
            make_nav,
            make_uf,
            args,
        )
    });
    if let Some(e) = errs.take() {
        return Err(e);
    }
    r.map_err(|e| run_err(py, e))
}

fn make_up_filter_fn(py: Python<'_>, f: &Bound<'_, PyAny>, errs: ErrSlot) -> PyResult<MakeFilter> {
    make_up_filter(py, f, errs, Arc::new(Mutex::new(None)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<PyLoopNavOut>()?;
    m.add_function(wrap_pyfunction!(gray, m)?)?;
    m.add_class::<PyStatus>()?;
    m.add_class::<PyJoystick>()?;
    m.add_class::<PyBaseMotion>()?;
    m.add_class::<PyGoto>()?;
    for f in [
        wrap_pyfunction!(camera_pose, m)?,
        wrap_pyfunction!(finite_odometry, m)?,
        wrap_pyfunction!(usable_camera_pose, m)?,
        wrap_pyfunction!(camera_mount_warning, m)?,
        wrap_pyfunction!(pitch_down_deg, m)?,
        wrap_pyfunction!(roll_deg, m)?,
        wrap_pyfunction!(attitude_row, m)?,
        wrap_pyfunction!(step_row, m)?,
        wrap_pyfunction!(target_row, m)?,
        wrap_pyfunction!(navigator_params, m)?,
        wrap_pyfunction!(new_navigator, m)?,
        wrap_pyfunction!(default_navigator, m)?,
        wrap_pyfunction!(run_modes, m)?,
        wrap_pyfunction!(nav_behaviour, m)?,
        wrap_pyfunction!(keep_map, m)?,
        wrap_pyfunction!(keep_live_map, m)?,
        wrap_pyfunction!(default_up_filter, m)?,
        wrap_pyfunction!(free_space, m)?,
        wrap_pyfunction!(write_meta, m)?,
        wrap_pyfunction!(run, m)?,
    ] {
        m.add_function(f)?;
    }
    m.add("STEP_COLS", PyList::new(py, rl::STEP_COLS)?)?;
    m.add("LIVE_COLS", PyList::new(py, rl::LIVE_COLS)?)?;
    m.add("ATT_COLS", PyList::new(py, rl::ATT_COLS)?)?;
    m.add("MODE_COLS", PyList::new(py, rl::MODE_COLS)?)?;
    m.add("TARGET_COLS", PyList::new(py, rl::TARGET_COLS)?)?;
    m.add("MODES", PyTuple::new(py, rl::MODES)?)?;
    m.add("SLAM_MODES", PyTuple::new(py, rl::SLAM_MODES)?)?;
    m.add("GOTO_PRIOR_M", rl::GOTO_PRIOR_M)?;
    m.add("GOTO_PRIOR_DEG", rl::GOTO_PRIOR_DEG)?;
    m.add("STOP_WAIT_S", rl::STOP_WAIT_S)?;
    m.add("IDLE_SAVE_S", rl::IDLE_SAVE_S)?;
    m.add("MOVING_V", rl::MOVING_V)?;
    m.add("LIVE_MAX_KEYFRAMES", rl::LIVE_MAX_KEYFRAMES)?;
    m.add("FRONTIER_GAIN_K", rl::FRONTIER_GAIN_K)?;
    m.add("NEAR_M", rl::NEAR_M)?;
    m.add("NEAR_TIMEOUT_S", rl::NEAR_TIMEOUT_S)?;
    m.add("GIVE_UP_BANS", rl::GIVE_UP_BANS)?;
    Ok(())
}
