//! `navette.testing.fakes` over navette_runtime::testing::fakes: the fake world, base, camera and IMU, and
//! the test doubles of the core's navigator and up filter. Every attribute Python's fakes have is an
//! attribute here, read and written through to the Rust state (tests move the robot, script the base,
//! patch the camera's mount). The classes take attributes (instance patches) and subclasses (the shim's
//! thin subclasses give them a Python `__init__`).

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyAttributeError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use navette_runtime::interfaces::{Base, BaseError, Camera, Imu};
use navette_runtime::testing::fakes::{
    self as rf, CameraOptions, FakeBase, FakeCamera, FakeImu, FakeWorld, ManualClock,
};

use super::interfaces::{classes, mat4, odometry_to_py, PyBaseStatus, PyFrame};
use super::wrappers::py_rows;
use super::{is_monotonic, py_clock};
use crate::scan::PyScan;

/// A clock tests move by hand: clock.t += dt, or clock.sleep(dt).
#[pyclass(name = "ManualClock", module = "navette.testing.fakes", subclass, dict)]
pub struct PyManualClock {
    pub inner: ManualClock,
}

#[pymethods]
impl PyManualClock {
    #[new]
    #[pyo3(signature = (t=100.0, *_args, **_kw))]
    fn new(t: f64, _args: &Bound<'_, PyTuple>, _kw: Option<&Bound<'_, pyo3::types::PyDict>>) -> Self {
        Self {
            inner: ManualClock::new(t),
        }
    }
    #[getter]
    fn t(&self) -> f64 {
        self.inner.now()
    }
    #[setter]
    fn set_t(&self, t: f64) {
        self.inner.set(t)
    }
    fn __call__(&self) -> f64 {
        self.inner.now()
    }
    fn sleep(&self, dt: f64) {
        self.inner.sleep(dt)
    }
}

/// Wall segments (4, 4) [xa, ya, xb, yb] of an axis-aligned rectangle.
#[pyfunction(name = "box")]
fn box_(py: Python<'_>, x0: f64, y0: f64, x1: f64, y1: f64) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let b = rf::box_(x0, y0, x1, y1);
    PyArray1::from_slice(py, b.as_flattened()).reshape([4, 4])
}

/// (h*w, 3) viewing rays (z = 1) of an ideal lens with focal length f_px (mask pixels) centred on the mask.
#[pyfunction]
#[pyo3(signature = (mask_shape, f_px, dv=0.0))]
fn pinhole_rays(
    py: Python<'_>,
    mask_shape: (usize, usize),
    f_px: f64,
    dv: f64,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    crate::convert::rows_to_py(py, &rf::pinhole_rays(mask_shape, f_px, dv))
}

/// R_base_cam of a camera looking forward, pitched down.
#[pyfunction]
fn camera_rotation(py: Python<'_>, pitch_down_deg: f64) -> PyResult<Bound<'_, PyArray2<f64>>> {
    crate::convert::rows_to_py(py, &rf::camera_rotation(pitch_down_deg))
}

fn walls_from_py(o: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<rf::Segment>>> {
    match o {
        Some(w) if !w.is_none() => Ok(Some(py_rows::<4>(w, "walls")?)),
        _ => Ok(None),
    }
}

// ---------------------------------------------------------------------------------------------- world

/// Truth: the base pose (x, y, theta) in the world frame, moved by the velocity (v, w) the FakeBase applies;
/// integrated when read (advance()). wall_x: a wall along the y axis at this x; walls: (N, 4) segments.
#[pyclass(name = "FakeWorld", module = "navette.testing.fakes", subclass, dict)]
pub struct PyFakeWorld {
    pub inner: FakeWorld,
    clock: Py<PyAny>,
}

#[pymethods]
impl PyFakeWorld {
    #[new]
    #[pyo3(signature = (clock=None, wall_x=None, walls=None, pose=(0.0, 0.0, 0.0), *_args, **_kw))]
    fn new(
        py: Python<'_>,
        clock: Option<&Bound<'_, PyAny>>,
        wall_x: Option<f64>,
        walls: Option<&Bound<'_, PyAny>>,
        pose: (f64, f64, f64),
        _args: &Bound<'_, PyTuple>,
        _kw: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<Self> {
        let clock = match clock {
            Some(c) => c.clone(),
            None => py.import("time")?.getattr("monotonic")?,
        };
        let walls = walls_from_py(walls)?;
        let inner = if is_monotonic(py, &clock)? {
            FakeWorld::realtime(wall_x, walls, pose)
        } else {
            FakeWorld::new(py_clock(&clock)?, wall_x, walls, pose)
        };
        Ok(Self {
            inner,
            clock: clock.unbind(),
        })
    }

    #[getter]
    fn clock(&self, py: Python<'_>) -> Py<PyAny> {
        self.clock.clone_ref(py)
    }

    /// Integrate the pose up to now (exact arcs), the velocity dropping to 0 at t_zero. Returns now.
    fn advance(&self) -> f64 {
        self.inner.advance()
    }
    /// Distance from the base's centre to the nearest wall segment (m); inf without walls.
    fn clearance(&self) -> f64 {
        self.inner.clearance()
    }
    /// Distance from (x, y) to the nearest wall segment along each world-frame direction (rad); inf if none.
    fn wall_ranges<'py>(
        &self,
        py: Python<'py>,
        x: f64,
        y: f64,
        angles: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let a: Vec<f64> = py
            .import("numpy")?
            .call_method1("asarray", (angles, "float64"))?
            .call_method0("ravel")?
            .extract()?;
        Ok(PyArray1::from_vec(py, self.inner.wall_ranges(x, y, &a)))
    }

    #[getter]
    fn x(&self) -> f64 {
        self.inner.get().x
    }
    #[setter]
    fn set_x(&self, v: f64) {
        self.inner.with(|s| s.x = v)
    }
    #[getter]
    fn y(&self) -> f64 {
        self.inner.get().y
    }
    #[setter]
    fn set_y(&self, v: f64) {
        self.inner.with(|s| s.y = v)
    }
    #[getter]
    fn theta(&self) -> f64 {
        self.inner.get().theta
    }
    #[setter]
    fn set_theta(&self, v: f64) {
        self.inner.with(|s| s.theta = v)
    }
    #[getter]
    fn v(&self) -> f64 {
        self.inner.get().v
    }
    #[setter]
    fn set_v(&self, v: f64) {
        self.inner.with(|s| s.v = v)
    }
    #[getter]
    fn w(&self) -> f64 {
        self.inner.get().w
    }
    #[setter]
    fn set_w(&self, v: f64) {
        self.inner.with(|s| s.w = v)
    }
    #[getter]
    fn t(&self) -> f64 {
        self.inner.get().t
    }
    #[setter]
    fn set_t(&self, v: f64) {
        self.inner.with(|s| s.t = v)
    }
    #[getter]
    fn t_zero(&self) -> f64 {
        self.inner.get().t_zero
    }
    #[setter]
    fn set_t_zero(&self, v: f64) {
        self.inner.with(|s| s.t_zero = v)
    }
    #[getter]
    fn min_clearance(&self) -> f64 {
        self.inner.get().min_clearance
    }
    #[setter]
    fn set_min_clearance(&self, v: f64) {
        self.inner.with(|s| s.min_clearance = v)
    }
    #[getter]
    fn wall_x(&self) -> Option<f64> {
        self.inner.get().wall_x
    }
    #[setter]
    fn set_wall_x(&self, v: Option<f64>) {
        self.inner.with(|s| s.wall_x = v)
    }
    #[getter]
    fn walls<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match self.inner.get().walls {
            None => Ok(None),
            Some(w) => Ok(Some(
                PyArray1::from_slice(py, w.as_flattened()).reshape([w.len(), 4])?,
            )),
        }
    }
    #[setter]
    fn set_walls(&self, v: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let w = walls_from_py(v)?;
        self.inner.with(|s| s.walls = w);
        Ok(())
    }
}

fn world_of(w: &Bound<'_, PyAny>) -> PyResult<FakeWorld> {
    Ok(w.cast::<PyFakeWorld>()?.borrow().inner.clone())
}

// ---------------------------------------------------------------------------------------------- base

/// Base contract on the FakeWorld (see fakes.py). calls: ("start",), ("command", v, w), ("stop",), ("park",).
#[pyclass(name = "FakeBase", module = "navette.testing.fakes", subclass, dict)]
pub struct PyFakeBase {
    inner: FakeBase,
    #[pyo3(get)]
    world: Py<PyAny>,
    #[pyo3(get, set)]
    calls: Py<PyList>,
}

fn base_err(py: Python<'_>, e: BaseError) -> PyErr {
    let (be, sr, _) = classes(py);
    match e {
        BaseError::Refused { message, transient } => match sr.bind(py).call1((message, transient)) {
            Ok(v) => PyErr::from_value(v),
            Err(e) => e,
        },
        BaseError::Failed(m) | BaseError::Other(m) => match be.bind(py).call1((m,)) {
            Ok(v) => PyErr::from_value(v),
            Err(e) => e,
        },
    }
}

#[pymethods]
impl PyFakeBase {
    #[new]
    #[pyo3(signature = (world, deadman_s=0.5, start_s=0.2, balancing=false, v_sign=1.0, w_sign=1.0, deadman=true, *_args, **_kw))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        world: &Bound<'_, PyAny>,
        deadman_s: f64,
        start_s: f64,
        balancing: bool,
        v_sign: f64,
        w_sign: f64,
        deadman: bool,
        _args: &Bound<'_, PyTuple>,
        _kw: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<Self> {
        let w = world_of(world)?;
        Ok(Self {
            inner: FakeBase::with(&w, deadman_s, start_s, balancing, v_sign, w_sign, deadman),
            world: world.clone().unbind(),
            calls: PyList::empty(py).unbind(),
        })
    }

    fn fault(&self, text: &str) {
        self.inner.fault(text)
    }
    fn odometry(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.inner.odometry() {
            Some(o) => odometry_to_py(py, &o),
            None => Ok(py.None()),
        }
    }
    fn start(&self, py: Python<'_>) -> PyResult<()> {
        if let Some(r) = self.inner.refuse() {
            return Err(base_err(py, BaseError::refused(r)));
        }
        self.calls.bind(py).append(("start",))?;
        self.inner.start().map_err(|e| base_err(py, e))
    }
    fn command(&self, py: Python<'_>, v: f64, w: f64) -> PyResult<Option<usize>> {
        let calls = self.calls.bind(py);
        calls.append(("command", v, w))?;
        match self.inner.command(v, w).map_err(|e| base_err(py, e))? {
            Some(_) => Ok(Some(calls.len())),
            None => Ok(None),
        }
    }
    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        self.calls.bind(py).append(("stop",))?;
        self.inner.stop().map_err(|e| base_err(py, e))
    }
    fn park(&self, py: Python<'_>) -> PyResult<bool> {
        self.calls.bind(py).append(("park",))?;
        self.inner.park().map_err(|e| base_err(py, e))
    }
    fn status_now(&self) -> &'static str {
        self.inner.status_now().as_str()
    }
    fn status(&self, py: Python<'_>) -> PyResult<PyBaseStatus> {
        let s = self.inner.status().map_err(|e| base_err(py, e))?;
        Ok(PyBaseStatus::from(&s))
    }

    #[getter]
    fn refuse(&self) -> Option<String> {
        self.inner.refuse()
    }
    #[setter]
    fn set_refuse(&self, v: Option<String>) {
        // Python: `if self.refuse:` (an empty text does not refuse)
        self.inner.set_refuse(v.as_deref().filter(|s| !s.is_empty()));
    }
    #[getter]
    fn low_battery(&self) -> bool {
        self.inner.low_battery()
    }
    #[setter]
    fn set_low_battery(&self, v: bool) {
        self.inner.set_low_battery(v)
    }
    #[getter]
    fn deadman_s(&self) -> f64 {
        self.inner.deadman_s
    }
    #[setter]
    fn set_deadman_s(&mut self, v: f64) {
        self.inner.deadman_s = v
    }
    #[getter]
    fn start_s(&self) -> f64 {
        self.inner.start_s
    }
    #[setter]
    fn set_start_s(&mut self, v: f64) {
        self.inner.start_s = v
    }
    #[getter]
    fn balancing(&self) -> bool {
        self.inner.balancing
    }
    #[setter]
    fn set_balancing(&mut self, v: bool) {
        self.inner.balancing = v
    }
    #[getter]
    fn v_sign(&self) -> f64 {
        self.inner.v_sign
    }
    #[setter]
    fn set_v_sign(&mut self, v: f64) {
        self.inner.v_sign = v
    }
    #[getter]
    fn w_sign(&self) -> f64 {
        self.inner.w_sign
    }
    #[setter]
    fn set_w_sign(&mut self, v: f64) {
        self.inner.w_sign = v
    }
    #[getter]
    fn deadman(&self) -> bool {
        self.inner.deadman
    }
    #[setter]
    fn set_deadman(&mut self, v: bool) {
        self.inner.deadman = v
    }
    #[getter(_session)]
    fn session(&self) -> bool {
        self.inner.session()
    }
    #[setter(_session)]
    fn set_session(&self, v: bool) {
        self.inner.set_session(v)
    }
    #[getter(_t_start)]
    fn t_start(&self) -> f64 {
        self.inner.t_start()
    }
    #[setter(_t_start)]
    fn set_t_start(&self, v: f64) {
        self.inner.set_t_start(v)
    }
    #[getter(_fault)]
    fn fault_text(&self) -> Option<String> {
        self.inner.fault_text()
    }
    #[setter(_fault)]
    fn set_fault_text(&self, v: Option<String>) {
        self.inner.set_fault_text(v.as_deref())
    }
}

// ---------------------------------------------------------------------------------------------- camera

/// Camera contract: an ideal pinhole pitched down at the base frame's origin, `height` above the floor; a
/// frame every period_s on the world's clock; floor mask up to the walls. The frames carry `truth` (the
/// pose they were taken at).
#[pyclass(name = "FakeCamera", module = "navette.testing.fakes", subclass, dict)]
pub struct PyFakeCamera {
    inner: FakeCamera,
    #[pyo3(get)]
    world: Py<PyAny>,
    rays: Py<PyAny>,
    rays_low: Py<PyAny>,
    /// T_base_cam: an array tests change in place; copied into the fake at each read / segment
    #[pyo3(get, set, name = "T_base_cam")]
    t_base_cam: Py<PyAny>,
}

impl PyFakeCamera {
    fn sync_mount(&self, py: Python<'_>) -> PyResult<()> {
        let m = mat4(self.t_base_cam.bind(py))?;
        self.inner.set_t_base_cam(|t| *t = m);
        Ok(())
    }
}

#[pymethods]
impl PyFakeCamera {
    #[new]
    #[pyo3(signature = (world, mask_shape=(96, 160), f_px=104.0, pitch_down_deg=20.0, height=0.35, period_s=0.05,
                        latency_s=0.0, *_args, **_kw))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        world: &Bound<'_, PyAny>,
        mask_shape: (usize, usize),
        f_px: f64,
        pitch_down_deg: f64,
        height: f64,
        period_s: f64,
        latency_s: f64,
        _args: &Bound<'_, PyTuple>,
        _kw: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<Self> {
        let w = world_of(world)?;
        let inner = FakeCamera::new(
            &w,
            CameraOptions {
                mask_shape,
                f_px,
                pitch_down_deg,
                height,
                period_s,
                latency_s,
            },
        );
        let rays = crate::convert::rows_to_py(py, inner.rays())?.into_any().unbind();
        let rays_low = crate::convert::rows_to_py(py, inner.rays_low())?
            .into_any()
            .unbind();
        let t = inner.t_base_cam();
        let tb = PyArray1::from_slice(py, t.as_flattened())
            .reshape([4, 4])?
            .into_any()
            .unbind();
        Ok(Self {
            inner,
            world: world.clone().unbind(),
            rays,
            rays_low,
            t_base_cam: tb,
        })
    }

    #[getter]
    fn rays(&self, py: Python<'_>) -> Py<PyAny> {
        self.rays.clone_ref(py)
    }
    #[setter]
    fn set_rays(&mut self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let r = py_rows::<3>(v, "rays")?;
        let low = py_rows::<3>(self.rays_low.bind(py), "rays_low")?;
        self.inner.set_rays(r, low);
        self.rays = v.clone().unbind();
        Ok(())
    }
    #[getter]
    fn rays_low(&self, py: Python<'_>) -> Py<PyAny> {
        self.rays_low.clone_ref(py)
    }
    #[setter]
    fn set_rays_low(&mut self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let r = py_rows::<3>(self.rays.bind(py), "rays")?;
        let low = py_rows::<3>(v, "rays_low")?;
        self.inner.set_rays(r, low);
        self.rays_low = v.clone().unbind();
        Ok(())
    }
    #[getter]
    fn mask_shape(&self) -> (usize, usize) {
        self.inner.mask_shape
    }
    #[setter]
    fn set_mask_shape(&mut self, v: (usize, usize)) {
        self.inner.mask_shape = v
    }
    #[getter]
    fn height(&self) -> f64 {
        self.inner.height
    }
    #[setter]
    fn set_height(&mut self, v: f64) {
        self.inner.height = v
    }
    #[getter]
    fn period_s(&self) -> f64 {
        self.inner.period_s
    }
    #[setter]
    fn set_period_s(&mut self, v: f64) {
        self.inner.period_s = v
    }
    #[getter]
    fn latency_s(&self) -> f64 {
        self.inner.latency_s
    }
    #[setter]
    fn set_latency_s(&mut self, v: f64) {
        self.inner.latency_s = v
    }
    #[getter]
    fn index(&self) -> i64 {
        self.inner.index()
    }
    #[setter]
    fn set_index(&self, v: i64) {
        self.inner.set_index(v)
    }
    #[getter]
    fn t_next(&self) -> f64 {
        self.inner.t_next()
    }
    #[setter]
    fn set_t_next(&self, v: f64) {
        self.inner.set_t_next(v)
    }

    fn read(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.sync_mount(py)?;
        // a handle on the same camera: read without the GIL and without holding this object (another thread
        // may set an attribute meanwhile, as with Python's)
        let mut inner = self.inner.clone();
        let f = py
            .detach(move || inner.read())
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let Some(f) = f else {
            return Ok(py.None());
        };
        let truth = self
            .inner
            .truth(f.index)
            .unwrap_or((f64::NAN, f64::NAN, f64::NAN));
        let t = PyArray1::from_slice(py, f.t_base_cam.as_flattened()).reshape([4, 4])?;
        let frame = Py::new(
            py,
            PyFrame {
                t: f.t,
                index: f.index,
                t_base_cam: t.into_any().unbind(),
                image: py.None(),
                under: py.None(),
                ms: pyo3::types::PyDict::new(py).into_any().unbind(),
            },
        )?;
        frame.bind(py).setattr("truth", truth)?;
        Ok(frame.into_any())
    }

    fn segment<'py>(
        &self,
        py: Python<'py>,
        frame: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<bool>>> {
        self.sync_mount(py)?;
        let (x, y, th): (f64, f64, f64) = frame
            .getattr("truth")
            .map_err(|_| PyAttributeError::new_err("the frame has no truth: not read from a FakeCamera"))?
            .extract()?;
        let f = self.inner.floor_at(x, y, th);
        let (h, w) = self.inner.mask_shape;
        PyArray1::from_vec(py, f).reshape([h, w])
    }
}

// ---------------------------------------------------------------------------------------------- imu

/// Imu contract: samples at rate_hz up to now, in the camera frame of a FakeCamera (still head: g along
/// 'up', gyro = the base's yaw rate about 'up').
#[pyclass(name = "FakeImu", module = "navette.testing.fakes", subclass, dict)]
pub struct PyFakeImu {
    inner: FakeImu,
    #[pyo3(get)]
    world: Py<PyAny>,
}

#[pymethods]
impl PyFakeImu {
    #[new]
    #[pyo3(signature = (world, pitch_down_deg=20.0, rate_hz=200.0, *_args, **_kw))]
    fn new(
        world: &Bound<'_, PyAny>,
        pitch_down_deg: f64,
        rate_hz: f64,
        _args: &Bound<'_, PyTuple>,
        _kw: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<Self> {
        let w = world_of(world)?;
        Ok(Self {
            inner: FakeImu::new(&w, pitch_down_deg, rate_hz),
            world: world.clone().unbind(),
        })
    }

    #[classattr]
    fn name() -> &'static str {
        "fake"
    }

    fn read<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let s = self.inner.read();
        let items: PyResult<Vec<Bound<'py, PyTuple>>> = s
            .iter()
            .map(|s| {
                PyTuple::new(
                    py,
                    [
                        s.t.into_pyobject(py)?.into_any(),
                        PyArray1::from_slice(py, &s.gyro).into_any(),
                        PyArray1::from_slice(py, &s.acc).into_any(),
                    ],
                )
            })
            .collect();
        PyList::new(py, items?)
    }

    #[getter]
    fn up_c<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.up_c)
    }
    #[setter]
    fn set_up_c(&mut self, v: Vec<f64>) {
        self.inner.up_c = [v[0], v[1], v[2]];
    }
    #[getter]
    fn dt(&self) -> f64 {
        self.inner.dt
    }
}

// ---------------------------------------------------------------------------------------------- doubles

/// A test double's navigator output.
#[pyclass(
    name = "FakeNavOut",
    module = "navette.testing.fakes",
    get_all,
    set_all,
    subclass,
    dict
)]
pub struct PyFakeNavOut {
    v: f64,
    w: f64,
    v_req: f64,
    w_req: f64,
    state: String,
    finished: bool,
    blind_stop: bool,
}

#[pymethods]
impl PyFakeNavOut {
    #[new]
    #[pyo3(signature = (v, w, state, finished=false, blind_stop=false))]
    fn new(v: f64, w: f64, state: String, finished: bool, blind_stop: bool) -> Self {
        Self {
            v,
            w,
            v_req: v,
            w_req: w,
            state,
            finished,
            blind_stop,
        }
    }
}

/// TEST DOUBLE of navette.Navigator (same step / observe signature). Drives straight at `v` and stops when
/// the scan's free distance within +-10 deg is under stop_m. Records every call (steps, observed,
/// requests: Python lists).
#[pyclass(name = "FakeNavigator", module = "navette.testing.fakes", subclass, dict)]
pub struct PyFakeNavigator {
    #[pyo3(get, set)]
    odometry: bool,
    #[pyo3(get, set)]
    v: f64,
    #[pyo3(get, set)]
    stop_m: f64,
    #[pyo3(get, set)]
    steps: Py<PyList>,
    #[pyo3(get, set)]
    observed: Py<PyList>,
    #[pyo3(get, set)]
    requests: Py<PyList>,
}

#[pymethods]
impl PyFakeNavigator {
    #[new]
    #[pyo3(signature = (odometry=true, v=0.1, stop_m=0.6, *_args, **_kw))]
    fn new(
        py: Python<'_>,
        odometry: bool,
        v: f64,
        stop_m: f64,
        _args: &Bound<'_, PyTuple>,
        _kw: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> Self {
        Self {
            odometry,
            v,
            stop_m,
            steps: PyList::empty(py).unbind(),
            observed: PyList::empty(py).unbind(),
            requests: PyList::empty(py).unbind(),
        }
    }

    /// What the preview draws: no map, no plan.
    #[classattr]
    fn grid() -> Option<f64> {
        None
    }
    #[classattr]
    fn frontier(py: Python<'_>) -> Py<PyTuple> {
        PyTuple::empty(py).unbind()
    }
    #[classattr]
    fn path() -> Option<f64> {
        None
    }

    fn set_request(&self, py: Python<'_>, v: f64, w: f64, t: f64) -> PyResult<()> {
        self.requests.bind(py).append((v, w, t))
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        py: Python<'_>,
        t: f64,
        dt: f64,
        pose: &Bound<'_, PyAny>,
        scan: &Bound<'_, PyAny>,
        cam_h: f64,
        a: f64,
        v: f64,
        w: f64,
        v_prev: f64,
    ) -> PyResult<PyFakeNavOut> {
        self.steps.bind(py).append(PyTuple::new(
            py,
            [
                t.into_pyobject(py)?.into_any(),
                dt.into_pyobject(py)?.into_any(),
                pose.clone(),
                scan.clone(),
                cam_h.into_pyobject(py)?.into_any(),
                a.into_pyobject(py)?.into_any(),
                v.into_pyobject(py)?.into_any(),
                w.into_pyobject(py)?.into_any(),
                v_prev.into_pyobject(py)?.into_any(),
            ],
        )?)?;
        let ahead = Self::ahead(py, scan)?;
        Ok(PyFakeNavOut::new(
            if ahead > self.stop_m { self.v } else { 0.0 },
            0.0,
            "FORWARD".into(),
            false,
            false,
        ))
    }

    fn observe(
        &self,
        py: Python<'_>,
        t: f64,
        pose: &Bound<'_, PyAny>,
        scan: &Bound<'_, PyAny>,
        cam_h: f64,
    ) -> PyResult<()> {
        self.observed.bind(py).append((t, pose, scan, cam_h))
    }

    /// Smallest free distance within +-10 deg of straight ahead (0 if nothing is seen there).
    #[staticmethod]
    fn ahead(py: Python<'_>, scan: &Bound<'_, PyAny>) -> PyResult<f64> {
        let s = scan.cast::<PyScan>()?.borrow().to_core(py)?;
        Ok(rf::FakeNavigator::ahead(&s))
    }
}

/// TEST DOUBLE of navette.UpFilter (same update signature): 'up' is the direction of the accelerometer,
/// unfiltered.
#[pyclass(name = "FakeUpFilter", module = "navette.testing.fakes", subclass, dict)]
pub struct PyFakeUpFilter {
    #[pyo3(get, set)]
    g: f64,
}

#[pymethods]
impl PyFakeUpFilter {
    #[new]
    #[pyo3(signature = (g=rf::G, *_args, **_kw))]
    fn new(g: f64, _args: &Bound<'_, PyTuple>, _kw: Option<&Bound<'_, pyo3::types::PyDict>>) -> Self {
        Self { g }
    }
    fn update<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        gyro: &Bound<'py, PyAny>,
        acc: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let _ = (t, gyro);
        let a: Vec<f64> = py
            .import("numpy")?
            .call_method1("asarray", (acc, "float64"))?
            .extract()?;
        let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        Ok(PyArray1::from_vec(py, a.iter().map(|x| x / n).collect()))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("G", rf::G)?;
    m.add_class::<PyManualClock>()?;
    m.add_function(wrap_pyfunction!(box_, m)?)?;
    m.add_function(wrap_pyfunction!(pinhole_rays, m)?)?;
    m.add_function(wrap_pyfunction!(camera_rotation, m)?)?;
    m.add_class::<PyFakeWorld>()?;
    m.add_class::<PyFakeBase>()?;
    m.add_class::<PyFakeCamera>()?;
    m.add_class::<PyFakeImu>()?;
    m.add_class::<PyFakeNavOut>()?;
    m.add_class::<PyFakeNavigator>()?;
    m.add_class::<PyFakeUpFilter>()?;
    Ok(())
}
