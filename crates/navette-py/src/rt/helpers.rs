//! The runtime's helpers: `navette.rays`, `runtime.{handling, glance, keyframes, localization, pitch_check,
//! stuck_check, up}` over navette-runtime.

use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use navette_runtime::{
    glance as rg, handling as rh, keyframes as rk, localization as rl, page as rpage, pitch_check as rp,
    rays as rr, stuck_check as rs, up as ru,
};

use super::interfaces::{image_from_py, imu_samples_from_py, odometry_from_py};
use super::wrappers::{make_filter_from_py, py_rows, PyHead};
use super::{locked, ErrSlot};

// ---------------------------------------------------------------------------------------------- rays

/// Undistorted viewing rays (h*w, 3), z = 1, of every pixel of a w x h mask resized from the calibrated image.
/// calib_path: json with "image_resolution" [W, H], "K" (3x3) and "D" (OpenCV distortion coefficients). dv:
/// offset in mask pixels from the pixel centre (+0.5 = the pixel's lower edge).
#[pyfunction]
#[pyo3(signature = (calib_path, w=rr::MASK_W, h=rr::MASK_H, dv=0.0))]
fn mask_rays<'py>(
    py: Python<'py>,
    calib_path: &Bound<'py, PyAny>,
    w: usize,
    h: usize,
    dv: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    // the file through Python first: a missing one raises what Python's open raises
    py.import("builtins")?
        .call_method1("open", (calib_path,))?
        .call_method0("close")?;
    let p: String = py
        .import("os")?
        .call_method1("fspath", (calib_path,))?
        .extract()?;
    let r = py
        .detach(|| rr::mask_rays(&p, w, h, dv))
        .map_err(|e| PyValueError::new_err(e.0))?;
    crate::convert::rows_to_py(py, &r)
}

/// Undistorted viewing rays (N, 3) in the camera frame, z component = 1, of pixels uv (N, 2).
#[pyfunction]
#[allow(non_snake_case)]
fn pixel_rays<'py>(
    py: Python<'py>,
    uv: &Bound<'py, PyAny>,
    K: &Bound<'py, PyAny>,
    D: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let uv = py_rows::<2>(uv, "uv")?;
    let k = py_rows::<3>(K, "K")?;
    if k.len() != 3 {
        return Err(PyValueError::new_err("K must be 3x3"));
    }
    let d: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (D, "float64"))?
        .call_method0("ravel")?
        .extract()?;
    let r = rr::pixel_rays(&uv, &[k[0], k[1], k[2]], &d).map_err(|e| PyValueError::new_err(e.0))?;
    crate::convert::rows_to_py(py, &r)
}

// ---------------------------------------------------------------------------------------------- handling

/// Picked up / put down / carried: see handling.py. Use: add_accel(t, norm) per head IMU sample,
/// add_tilt(t, deg) per base tilt reading, set_balancing(on, t); handled / events / active.
#[pyclass(name = "HandlingDetector", module = "navette.runtime.handling")]
pub struct PyHandlingDetector {
    pub inner: rh::HandlingDetector,
}

#[pymethods]
impl PyHandlingDetector {
    #[new]
    #[pyo3(signature = (window_s=rh::WINDOW_S, acc_dev=rh::ACC_DEV, tilt_dev=rh::TILT_DEV, quiet_s=rh::QUIET_S,
                        settle_s=rh::SETTLE_S, learn_tc_s=rh::LEARN_TC_S, handled=false, events=None, g=rh::G0,
                        rest_tilt=None, balancing=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        window_s: f64,
        acc_dev: f64,
        tilt_dev: f64,
        quiet_s: f64,
        settle_s: f64,
        learn_tc_s: f64,
        handled: bool,
        events: Option<Vec<(f64, Option<f64>)>>,
        g: f64,
        rest_tilt: Option<f64>,
        balancing: bool,
    ) -> Self {
        let mut d = rh::HandlingDetector::default();
        d.window_s = window_s;
        d.acc_dev = acc_dev;
        d.tilt_dev = tilt_dev;
        d.quiet_s = quiet_s;
        d.settle_s = settle_s;
        d.learn_tc_s = learn_tc_s;
        d.handled = handled;
        d.events = events.unwrap_or_default();
        d.g = g;
        d.rest_tilt = rest_tilt;
        d.balancing = balancing;
        Self { inner: d }
    }

    #[pyo3(signature = (on, t=None))]
    fn set_balancing(&mut self, on: bool, t: Option<f64>) {
        self.inner.set_balancing(on, t)
    }
    fn add_accel(&mut self, t: f64, norm: f64) {
        self.inner.add_accel(t, norm)
    }
    fn add_tilt(&mut self, t: f64, deg: f64) {
        self.inner.add_tilt(t, deg)
    }
    fn clear(&mut self) {
        self.inner.clear()
    }
    /// An event is under way.
    #[getter]
    fn active(&self) -> bool {
        self.inner.active()
    }
    #[getter]
    fn handled(&self) -> bool {
        self.inner.handled
    }
    #[setter]
    fn set_handled(&mut self, v: bool) {
        self.inner.handled = v
    }
    /// [(t_start, t_end or None)]
    #[getter]
    fn events<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.inner.events.iter().map(|e| (e.0, e.1)))
    }
    #[getter]
    fn g(&self) -> f64 {
        self.inner.g
    }
    #[setter]
    fn set_g(&mut self, v: f64) {
        self.inner.g = v
    }
    #[getter]
    fn rest_tilt(&self) -> Option<f64> {
        self.inner.rest_tilt
    }
    #[setter]
    fn set_rest_tilt(&mut self, v: Option<f64>) {
        self.inner.rest_tilt = v
    }
    #[getter]
    fn balancing(&self) -> bool {
        self.inner.balancing
    }
    #[getter]
    fn window_s(&self) -> f64 {
        self.inner.window_s
    }
    #[getter]
    fn acc_dev(&self) -> f64 {
        self.inner.acc_dev
    }
    #[getter]
    fn tilt_dev(&self) -> f64 {
        self.inner.tilt_dev
    }
    #[getter]
    fn quiet_s(&self) -> f64 {
        self.inner.quiet_s
    }
    #[getter]
    fn settle_s(&self) -> f64 {
        self.inner.settle_s
    }
    #[getter]
    fn learn_tc_s(&self) -> f64 {
        self.inner.learn_tc_s
    }
}

// ---------------------------------------------------------------------------------------------- glance

/// Head glance down at the camera's blind zone, robot holding still (see glance.py). frame(t, pose) tells
/// the loop what to do with each frame while active: 'move', 'look'; None when not active.
#[pyclass(name = "Glance", module = "navette.runtime.glance")]
pub struct PyGlance {
    pub inner: rg::Glance,
    #[pyo3(get)]
    head: Py<PyAny>,
}

impl PyGlance {
    fn with_head<R>(
        &mut self,
        py: Python<'_>,
        f: impl FnOnce(&mut rg::Glance, &mut PyHead) -> R,
    ) -> PyResult<R> {
        let errs = ErrSlot::default();
        let mut h = PyHead::new(self.head.bind(py), errs.clone());
        let r = f(&mut self.inner, &mut h);
        match errs.take() {
            Some(e) => Err(e),
            None => Ok(r),
        }
    }
}

#[pymethods]
impl PyGlance {
    #[new]
    #[pyo3(signature = (head, n_frames=2, settle_s=0.3, cooldown_s=5.0, moved_m=0.1, turned_deg=20.0, retries=2))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        head: &Bound<'_, PyAny>,
        n_frames: i64,
        settle_s: f64,
        cooldown_s: f64,
        moved_m: f64,
        turned_deg: f64,
        retries: i64,
    ) -> PyResult<Self> {
        let errs = ErrSlot::default();
        let h = PyHead::new(head, errs.clone());
        let inner = rg::Glance::new(&h, n_frames, settle_s, cooldown_s, moved_m, turned_deg, retries);
        if let Some(e) = errs.take() {
            return Err(e);
        }
        Ok(Self {
            inner,
            head: head.clone().unbind(),
        })
    }

    #[getter]
    fn active(&self) -> bool {
        self.inner.active()
    }

    /// Start a glance unless one is under way, or (without force) one ended less than cooldown_s ago and the
    /// robot has not moved since. Returns True if started.
    #[pyo3(signature = (t, pose, force=false))]
    fn begin(&mut self, py: Python<'_>, t: f64, pose: (f64, f64, f64), force: bool) -> PyResult<bool> {
        self.with_head(py, |g, h| g.begin(h, t, [pose.0, pose.1, pose.2], force))
    }

    #[pyo3(signature = (t, pose=None))]
    fn frame(
        &mut self,
        py: Python<'_>,
        t: f64,
        pose: Option<(f64, f64, f64)>,
    ) -> PyResult<Option<&'static str>> {
        let r = self.with_head(py, |g, h| g.frame(h, t, pose.map(|p| [p.0, p.1, p.2])))?;
        Ok(r.map(|f| match f {
            rg::GlanceFrame::Move => "move",
            rg::GlanceFrame::Look => "look",
        }))
    }

    #[getter]
    fn failed(&self) -> bool {
        self.inner.failed
    }
    #[getter]
    fn count(&self) -> u64 {
        self.inner.count
    }
    #[getter]
    fn retries(&self) -> i64 {
        self.inner.retries
    }
    #[getter]
    fn n_frames(&self) -> i64 {
        self.inner.n_frames
    }
    #[getter]
    fn cooldown_s(&self) -> f64 {
        self.inner.cooldown_s
    }
    #[getter]
    fn moved_m(&self) -> f64 {
        self.inner.moved_m
    }
}

// ---------------------------------------------------------------------------------------------- keyframes

#[pyfunction]
fn heading_diff_deg(a: f64, b: f64) -> f64 {
    rk::heading_diff_deg(a, b)
}

/// Which frames of a run to keep (keyframes.py): want(t, pose) per navigation step.
#[pyclass(name = "KeyframeSelector", module = "navette.runtime.keyframes")]
pub struct PyKeyframeSelector {
    /// shared with a running loop (RunArgs.keyframes_shared): `n` follows it
    pub inner: Arc<Mutex<rk::KeyframeSelector>>,
}

#[pymethods]
impl PyKeyframeSelector {
    #[new]
    #[pyo3(signature = (min_move_m=rk::MIN_MOVE_M, min_turn_deg=rk::MIN_TURN_DEG, min_gap_s=rk::MIN_GAP_S,
                        max_turn_dps=rk::MAX_TURN_DPS))]
    fn new(min_move_m: f64, min_turn_deg: f64, min_gap_s: f64, max_turn_dps: f64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(rk::KeyframeSelector::new(
                min_move_m,
                min_turn_deg,
                min_gap_s,
                max_turn_dps,
            ))),
        }
    }
    /// Keep this step's frame? pose: (x, y, heading rad) of the camera.
    fn want(&self, py: Python<'_>, t: f64, pose: (f64, f64, f64)) -> bool {
        py.detach(|| locked(&self.inner).want(t, [pose.0, pose.1, pose.2]))
    }
    #[getter]
    fn n(&self, py: Python<'_>) -> u64 {
        py.detach(|| locked(&self.inner).n)
    }
    #[getter]
    fn min_move_m(&self, py: Python<'_>) -> f64 {
        py.detach(|| locked(&self.inner).min_move_m)
    }
    #[getter]
    fn min_turn_deg(&self, py: Python<'_>) -> f64 {
        py.detach(|| locked(&self.inner).min_turn_deg)
    }
    #[getter]
    fn min_gap_s(&self, py: Python<'_>) -> f64 {
        py.detach(|| locked(&self.inner).min_gap_s)
    }
    #[getter]
    fn max_turn_dps(&self, py: Python<'_>) -> f64 {
        py.detach(|| locked(&self.inner).max_turn_dps)
    }
}

// ---------------------------------------------------------------------------------------------- localization

/// The robot's pose from the base odometry alone (localization.py): update(odom, t_capture) per frame,
/// pose() -> (x, y, theta) or None.
#[pyclass(name = "OdometryLocalization", module = "navette.runtime.localization")]
pub struct PyOdometryLocalization {
    pub inner: rl::OdometryLocalization,
}

#[pymethods]
impl PyOdometryLocalization {
    #[new]
    #[pyo3(signature = (at_capture=false))]
    fn new(at_capture: bool) -> Self {
        Self {
            inner: rl::OdometryLocalization::new(at_capture),
        }
    }
    #[pyo3(signature = (odom, t_capture=None))]
    fn update(&mut self, odom: &Bound<'_, PyAny>, t_capture: Option<f64>) -> PyResult<()> {
        let o = odometry_from_py(odom)?;
        self.inner.update(o.as_ref(), t_capture);
        Ok(())
    }
    fn pose(&self) -> Option<(f64, f64, f64)> {
        self.inner.pose()
    }
    #[getter]
    fn at_capture(&self) -> bool {
        self.inner.at_capture
    }
}

// ---------------------------------------------------------------------------------------------- pitch check

/// A step the base cannot climb (pitch_check.py): update(t, pitch_deg, driving) -> fired.
#[pyclass(name = "PitchCheck", module = "navette.runtime.pitch_check")]
pub struct PyPitchCheck {
    pub inner: rp::PitchCheck,
}

#[pymethods]
impl PyPitchCheck {
    #[new]
    fn new() -> Self {
        Self {
            inner: rp::PitchCheck::new(),
        }
    }
    fn update(&mut self, t: f64, pitch_deg: f64, driving: bool) -> bool {
        self.inner.update(t, pitch_deg, driving)
    }
    #[getter]
    fn excess(&self) -> f64 {
        self.inner.excess
    }
}

/// The strip just ahead of the footprint (cell centres, (N, 2)) that a firing PitchCheck makes costly.
#[pyfunction]
#[pyo3(signature = (x, y, heading, radius, res=rp::ZONE_RES))]
fn zone_ahead(
    py: Python<'_>,
    x: f64,
    y: f64,
    heading: f64,
    radius: f64,
    res: f64,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    crate::convert::rows_to_py(py, &rp::zone_ahead(x, y, heading, radius, res))
}

// ---------------------------------------------------------------------------------------------- stuck check

/// The SIZE grey image (float32) of a BGR frame, or None.
#[pyfunction]
fn small_gray<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
    let Some(img) = image_from_py(image)? else {
        return Ok(None);
    };
    let g = rs::small_gray(Some(&img)).expect("an image");
    Ok(Some(PyArray1::from_vec(py, g).reshape([rs::SIZE.1, rs::SIZE.0])?))
}

/// Wheels driving while the view does not move (stuck_check.py): update(t, wheel_v, image_small, driving),
/// update_turn(t, w_cmd, w_meas, driving) -> fired.
#[pyclass(name = "StuckCheck", module = "navette.runtime.stuck_check")]
pub struct PyStuckCheck {
    pub inner: rs::StuckCheck,
}

#[pymethods]
impl PyStuckCheck {
    #[new]
    fn new() -> Self {
        Self {
            inner: rs::StuckCheck::new(),
        }
    }
    fn update(
        &mut self,
        t: f64,
        wheel_v: f64,
        image_small: &Bound<'_, PyAny>,
        driving: bool,
    ) -> PyResult<bool> {
        let img = if image_small.is_none() {
            None
        } else {
            let a = image_small
                .py()
                .import("numpy")?
                .call_method1("ascontiguousarray", (image_small, "float32"))?;
            let a: PyReadonlyArrayDyn<'_, f32> = a.extract()?;
            Some(a.as_slice()?.to_vec())
        };
        Ok(self.inner.update(t, wheel_v, img, driving))
    }
    fn update_turn(&mut self, t: f64, w_cmd: f64, w_meas: f64, driving: bool) -> bool {
        self.inner.update_turn(t, w_cmd, w_meas, driving)
    }
    #[getter]
    fn change(&self) -> Option<f64> {
        self.inner.change
    }
    #[getter]
    fn dist(&self) -> f64 {
        self.inner.dist
    }
}

// ---------------------------------------------------------------------------------------------- up

/// 'up' in the camera frame from the IMU (up.py): add(samples) per Imu.read(), up_at(t) -> (3,) or None.
/// make_filter(g) -> an object with update(t, gyro, acc) -> up, once |g| is measured (or given).
#[pyclass(name = "LiveUp", module = "navette.runtime.up")]
pub struct PyLiveUp {
    inner: Mutex<ru::LiveUp>,
    errs: ErrSlot,
    made: Arc<Mutex<Option<Py<PyAny>>>>,
    #[pyo3(get)]
    make_filter: Py<PyAny>,
}

impl PyLiveUp {
    fn raise(&self) -> PyResult<()> {
        match self.errs.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

#[pymethods]
impl PyLiveUp {
    #[new]
    #[pyo3(signature = (make_filter, g_window_s=1.0, max_age_s=0.1, g=None))]
    fn new(
        make_filter: &Bound<'_, PyAny>,
        g_window_s: f64,
        max_age_s: f64,
        g: Option<f64>,
    ) -> PyResult<Self> {
        let errs = ErrSlot::default();
        let made = Arc::new(Mutex::new(None));
        let mf = make_filter_from_py(make_filter, errs.clone(), made.clone());
        let s = Self {
            inner: Mutex::new(ru::LiveUp::new(mf, g_window_s, max_age_s, g)),
            errs,
            made,
            make_filter: make_filter.clone().unbind(),
        };
        s.raise()?;
        Ok(s)
    }
    /// samples: from Imu.read().
    fn add(&mut self, samples: &Bound<'_, PyAny>) -> PyResult<()> {
        let s = imu_samples_from_py(samples)?;
        locked(&self.inner).add(s);
        self.raise()
    }
    fn up_at<'py>(&self, py: Python<'py>, t: f64) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let u = locked(&self.inner).up_at(t);
        self.raise()?;
        Ok(u.map(|u| PyArray1::from_slice(py, &u)))
    }
    /// The filter make_filter made (None before |g| is known).
    #[getter]
    fn upf(&self, py: Python<'_>) -> Py<PyAny> {
        match &*locked(&self.made) {
            Some(o) => o.clone_ref(py),
            None => py.None(),
        }
    }
    #[getter]
    fn g_window_s(&self) -> f64 {
        locked(&self.inner).g_window_s
    }
    #[getter]
    fn max_age_s(&self) -> f64 {
        locked(&self.inner).max_age_s
    }
}

// ---------------------------------------------------------------------------------------------- page

/// The status page for a config's page.timeout_s and page.preview_s, as served (navette-runtime `page`: the
/// one source of the page, assets/page.html).
#[pyfunction]
#[pyo3(signature = (timeout_s=2.0, preview_s=2.0))]
fn page_html(timeout_s: f64, preview_s: f64) -> String {
    rpage::page_html(timeout_s, preview_s)
}

/// Poll period (s) of the page for a page dead-man of timeout_s.
#[pyfunction]
fn page_poll_period(timeout_s: f64) -> f64 {
    rpage::poll_period(timeout_s)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(page_html, m)?)?;
    m.add_function(wrap_pyfunction!(page_poll_period, m)?)?;
    m.add("page_TEMPLATE", rpage::TEMPLATE)?;
    m.add("page_POLL_S", rpage::POLL_S)?;
    m.add("page_JOY_MS", rpage::JOY_MS)?;
    m.add("page_STOP_RETRY_MS", rpage::STOP_RETRY_MS)?;
    m.add("page_STOP_TRY_MS", rpage::STOP_TRY_MS)?;
    m.add("MASK_W", rr::MASK_W)?;
    m.add("MASK_H", rr::MASK_H)?;
    m.add_function(wrap_pyfunction!(mask_rays, m)?)?;
    m.add_function(wrap_pyfunction!(pixel_rays, m)?)?;
    m.add_class::<PyHandlingDetector>()?;
    for (k, v) in [
        ("WINDOW_S", rh::WINDOW_S),
        ("ACC_DEV", rh::ACC_DEV),
        ("TILT_DEV", rh::TILT_DEV),
        ("QUIET_S", rh::QUIET_S),
        ("SETTLE_S", rh::SETTLE_S),
        ("LEARN_TC_S", rh::LEARN_TC_S),
        ("G0", rh::G0),
    ] {
        m.add(format!("handling_{k}"), v)?;
    }
    m.add_class::<PyGlance>()?;
    m.add_function(wrap_pyfunction!(heading_diff_deg, m)?)?;
    m.add_class::<PyKeyframeSelector>()?;
    for (k, v) in [
        ("MIN_MOVE_M", rk::MIN_MOVE_M),
        ("MIN_TURN_DEG", rk::MIN_TURN_DEG),
        ("MIN_GAP_S", rk::MIN_GAP_S),
        ("MAX_TURN_DPS", rk::MAX_TURN_DPS),
    ] {
        m.add(format!("keyframes_{k}"), v)?;
    }
    m.add_class::<PyOdometryLocalization>()?;
    m.add_class::<PyPitchCheck>()?;
    m.add_function(wrap_pyfunction!(zone_ahead, m)?)?;
    for (k, v) in [
        ("THR_DEG", rp::THR_DEG),
        ("HOLD_S", rp::HOLD_S),
        ("BASE_S", rp::BASE_S),
        ("BASE_MIN_S", rp::BASE_MIN_S),
        ("COOLDOWN_S", rp::COOLDOWN_S),
        ("ZONE_DEPTH_M", rp::ZONE_DEPTH_M),
        ("ZONE_MARGIN_M", rp::ZONE_MARGIN_M),
    ] {
        m.add(format!("pitch_check_{k}"), v)?;
    }
    m.add_class::<PyStuckCheck>()?;
    m.add_function(wrap_pyfunction!(small_gray, m)?)?;
    for (k, v) in [
        ("WIN_S", rs::WIN_S),
        ("MIN_M", rs::MIN_M),
        ("THR", rs::THR),
        ("COOLDOWN_S", rs::COOLDOWN_S),
        ("TURN_CMD", rs::TURN_CMD),
        ("TURN_MEAS", rs::TURN_MEAS),
        ("TURN_S", rs::TURN_S),
    ] {
        m.add(format!("stuck_check_{k}"), v)?;
    }
    m.add("stuck_check_N", rs::N)?;
    m.add("stuck_check_N_OF", rs::N_OF)?;
    m.add("stuck_check_SIZE", rs::SIZE)?;
    m.add_class::<PyLiveUp>()?;
    m.add("up_HISTORY_S", ru::HISTORY_S)?;
    Ok(())
}
