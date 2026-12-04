//! Python objects behind navette-runtime's traits: a Python robot adapter (anything that satisfies
//! `navette.interfaces`: the reachy_poussah robot, the fakes, a test's own doubles and monkeypatches) as a
//! Camera / Imu / Base / Head / RobotHooks; Python navigators, up filters and SLAM objects as Nav / UpFilter /
//! Slam / SlamLive.
//!
//! Every call goes through the Python attribute (an instance's monkeypatch and a subclass's override apply)
//! with the GIL taken for the call only. The one exception is a core `navette.Navigator`: its step runs in
//! Rust directly, its map lent to the loop (it cannot be subclassed or patched).
//!
//! A Python exception in a callback is kept in the run's ErrSlot (the first one): the camera then reports a
//! failure at its next read, the loop ends through its finally (the base stopped), and the binding raises the
//! exception. Python ends the loop at the exception itself: the step it was raised in still completes here
//! (with a zero output where the value is missing).

use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::{PyEOFError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyTuple};

use navette_core::geometry::Point2;
use navette_core::occupancy_grid::OccupancyGrid;
use navette_core::scan::Scan;
use navette_runtime::interfaces::{
    Base, BaseError, BaseStatus, Camera, CameraError, Frame, Head, Imu, ImuSample, Odometry, RobotHooks,
    StopFn,
};
use navette_runtime::nav_loop::{Nav, NavOut};
use navette_runtime::slam::{Pose3, Slam, SlamLive};
use navette_runtime::up::UpFilter;

use super::interfaces::{
    base_status_from_py, classes, frame_from_py, imu_samples_from_py, odometry_from_py, PyFrame,
};
use super::{locked, ErrSlot};
use crate::navigator::PyNavigator;
use crate::occupancy_grid::PyOccupancyGrid;
use crate::scan::PyScan;

/// The Python object of the last frame read, and its index.
pub type LastFrame = Arc<Mutex<Option<(i64, Py<PyAny>)>>>;

/// What the wrappers of one run share.
#[derive(Clone, Default)]
pub struct Ctx {
    pub errs: ErrSlot,
    /// The Python object of the last frame read (segment, save, the preview and the SLAM's grey image take
    /// it, with what the adapter attached to it)
    pub last_frame: LastFrame,
    /// The caller's threading.Event: set, the camera reads no more frames and the loop ends
    pub stop_event: Option<Arc<Py<PyAny>>>,
    pub stop: Arc<AtomicBool>,
}

impl Ctx {
    pub fn frame_obj(&self, py: Python<'_>, index: i64) -> Option<Py<PyAny>> {
        match &*locked(&self.last_frame) {
            Some((i, f)) if *i == index => Some(f.clone_ref(py)),
            _ => None,
        }
    }
}

fn hold(state: &str) -> NavOut {
    NavOut::new(0.0, 0.0, 0.0, 0.0, state, false)
}

fn rows3<'py>(py: Python<'py>, rows: &[[f64; 3]]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    crate::convert::rows_to_py(py, rows)
}

/// An (N, K) array-like -> rows.
pub fn py_rows<const K: usize>(o: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<[f64; K]>> {
    let np = o.py().import("numpy")?;
    let a = np
        .call_method1("asarray", (o, "float64"))?
        .call_method1("reshape", (-1i64, K as i64))?;
    let a: PyReadonlyArray2<'_, f64> = a.extract()?;
    crate::convert::rows(&a, name)
}

// ---------------------------------------------------------------------------------------------- camera

pub struct PyCamera {
    pub obj: Py<PyAny>,
    rays: Vec<[f64; 3]>,
    rays_low: Vec<[f64; 3]>,
    mask_shape: (usize, usize),
    ctx: Ctx,
    /// A replay: EOFError is the end of the recording, not an error
    replay: bool,
}

impl PyCamera {
    pub fn new(obj: &Bound<'_, PyAny>, ctx: Ctx, replay: bool) -> PyResult<Self> {
        let rays = py_rows::<3>(&obj.getattr("rays")?, "rays")?;
        let rays_low = py_rows::<3>(&obj.getattr("rays_low")?, "rays_low")?;
        let (h, w): (usize, usize) = obj.getattr("mask_shape")?.extract()?;
        Ok(Self {
            obj: obj.clone().unbind(),
            rays,
            rays_low,
            mask_shape: (h, w),
            ctx,
            replay,
        })
    }

    fn fail(&self, e: PyErr) -> CameraError {
        let m = e.to_string();
        self.ctx.errs.set(e);
        CameraError::Failed(m)
    }

    /// The Python frame of a Rust one: the one read, or a new Frame.
    fn py_frame(&self, py: Python<'_>, frame: &Frame) -> PyResult<Py<PyAny>> {
        if let Some(f) = self.ctx.frame_obj(py, frame.index) {
            return Ok(f);
        }
        let t = numpy::PyArray1::from_slice(py, frame.t_base_cam.as_flattened()).reshape([4, 4])?;
        let f = PyFrame {
            t: frame.t,
            index: frame.index,
            t_base_cam: t.into_any().unbind(),
            image: py.None(),
            under: py.None(),
            ms: PyDict::new(py).into_any().unbind(),
        };
        Ok(Py::new(py, f)?.into_any())
    }
}

impl Camera for PyCamera {
    fn rays(&self) -> &[[f64; 3]] {
        &self.rays
    }
    fn rays_low(&self) -> &[[f64; 3]] {
        &self.rays_low
    }
    fn mask_shape(&self) -> (usize, usize) {
        self.mask_shape
    }

    fn read(&mut self) -> Result<Option<Frame>, CameraError> {
        if self.ctx.errs.poisoned() {
            return Err(CameraError::Failed("a Python callback raised".into()));
        }
        Python::attach(|py| {
            if let Some(ev) = &self.ctx.stop_event {
                match ev.bind(py).call_method0("is_set").and_then(|v| v.is_truthy()) {
                    Ok(true) => {
                        self.ctx.stop.store(true, Ordering::SeqCst);
                        return Ok(None);
                    }
                    Ok(false) => {}
                    Err(e) => return Err(self.fail(e)),
                }
            }
            let f = match self.obj.bind(py).call_method0("read") {
                Ok(f) => f,
                Err(e) if self.replay && e.is_instance_of::<PyEOFError>(py) => return Err(CameraError::Eof),
                Err(e) => return Err(self.fail(e)),
            };
            if f.is_none() {
                return Ok(None);
            }
            let frame = frame_from_py(&f).map_err(|e| self.fail(e))?;
            *locked(&self.ctx.last_frame) = Some((frame.index, f.unbind()));
            Ok(Some(frame))
        })
    }

    fn segment(&mut self, frame: &mut Frame) -> Result<Vec<bool>, CameraError> {
        Python::attach(|py| {
            let pf = self.py_frame(py, frame).map_err(|e| self.fail(e))?;
            let m = self
                .obj
                .bind(py)
                .call_method1("segment", (pf.bind(py),))
                .map_err(|e| self.fail(e))?;
            let mask = super::interfaces::mask_from_py(&m).map_err(|e| self.fail(e))?;
            if mask.len() != self.mask_shape.0 * self.mask_shape.1 {
                let e = PyValueError::new_err(format!(
                    "segment: a mask of {} pixels, mask_shape {:?}",
                    mask.len(),
                    self.mask_shape
                ));
                return Err(self.fail(e));
            }
            // segment() may set frame.under (drawn on the preview)
            if let Ok(Some(u)) = pf.bind(py).getattr_opt("under") {
                frame.under = if u.is_none() {
                    None
                } else {
                    super::interfaces::mask_from_py(&u).ok()
                };
            }
            Ok(mask)
        })
    }

    fn pause_saving(&self) -> Option<bool> {
        Python::attach(|py| {
            let v = self.obj.bind(py).getattr_opt("pause_saving").ok()??;
            v.is_truthy().ok()
        })
    }

    fn set_pause_saving(&mut self, pause: bool) {
        Python::attach(|py| {
            let o = self.obj.bind(py);
            if let Err(e) = o.setattr("pause_saving", pause) {
                self.ctx.errs.set(e);
            }
        })
    }

    fn save(&mut self, frame: &Frame) -> Result<(), CameraError> {
        Python::attach(|py| {
            let pf = self.py_frame(py, frame).map_err(|e| self.fail(e))?;
            self.obj
                .bind(py)
                .call_method1("save", (pf.bind(py),))
                .map_err(|e| self.fail(e))?;
            Ok(())
        })
    }
}

// ---------------------------------------------------------------------------------------------- imu

pub struct PyImu {
    pub obj: Py<PyAny>,
    errs: ErrSlot,
}

impl PyImu {
    pub fn new(obj: &Bound<'_, PyAny>, errs: ErrSlot) -> Self {
        Self {
            obj: obj.clone().unbind(),
            errs,
        }
    }
}

impl Imu for PyImu {
    fn name(&self) -> String {
        Python::attach(
            |py| match self.obj.bind(py).getattr("name").and_then(|n| n.str()) {
                Ok(s) => s.to_string(),
                Err(e) => {
                    self.errs.set(e);
                    String::new()
                }
            },
        )
    }

    fn read(&mut self) -> Vec<ImuSample> {
        Python::attach(|py| {
            match self
                .obj
                .bind(py)
                .call_method0("read")
                .and_then(|s| imu_samples_from_py(&s))
            {
                Ok(v) => v,
                Err(e) => {
                    self.errs.set(e);
                    Vec::new()
                }
            }
        })
    }

    fn g(&self) -> Option<f64> {
        Python::attach(|py| {
            let g = self.obj.bind(py).getattr_opt("g").ok()??;
            if g.is_none() {
                None
            } else {
                g.extract().ok()
            }
        })
    }
}

// ---------------------------------------------------------------------------------------------- base

pub struct PyBase {
    pub obj: Py<PyAny>,
    errs: ErrSlot,
    /// The last exception that is not a BaseError (Python lets it propagate out of the controller's
    /// start / stop: the controller binding raises it again)
    pub other: Mutex<Option<PyErr>>,
}

impl PyBase {
    pub fn new(obj: &Bound<'_, PyAny>, errs: ErrSlot) -> Self {
        Self {
            obj: obj.clone().unbind(),
            errs,
            other: Mutex::new(None),
        }
    }

    pub fn take_other(&self) -> Option<PyErr> {
        locked(&self.other).take()
    }

    fn err(&self, py: Python<'_>, e: PyErr) -> BaseError {
        let (be, sr, _) = classes(py);
        let v = e.value(py);
        let msg = v.str().map(|s| s.to_string()).unwrap_or_default();
        if v.is_instance(sr.bind(py)).unwrap_or(false) {
            let transient = v
                .getattr("transient")
                .and_then(|t| t.is_truthy())
                .unwrap_or(false);
            BaseError::Refused {
                message: msg,
                transient,
            }
        } else if v.is_instance(be.bind(py)).unwrap_or(false) {
            BaseError::Failed(msg)
        } else {
            let r = v.repr().map(|s| s.to_string()).unwrap_or(msg);
            *locked(&self.other) = Some(e);
            BaseError::Other(r)
        }
    }

    fn call(
        &self,
        name: &str,
        args: impl for<'py> FnOnce(Python<'py>) -> PyResult<Bound<'py, PyTuple>>,
    ) -> Result<Py<PyAny>, BaseError> {
        Python::attach(|py| {
            let a = args(py).map_err(|e| self.err(py, e))?;
            self.obj
                .bind(py)
                .call_method1(name, a)
                .map(Bound::unbind)
                .map_err(|e| self.err(py, e))
        })
    }
}

impl Base for PyBase {
    fn balancing(&self) -> bool {
        Python::attach(|py| {
            self.obj
                .bind(py)
                .getattr("balancing")
                .and_then(|b| b.is_truthy())
                .unwrap_or(false)
        })
    }

    fn odometry(&self) -> Option<Odometry> {
        Python::attach(|py| {
            match self
                .obj
                .bind(py)
                .call_method0("odometry")
                .and_then(|o| odometry_from_py(&o))
            {
                Ok(o) => o,
                Err(e) => {
                    self.errs.set(e);
                    None
                }
            }
        })
    }

    fn start(&self) -> Result<(), BaseError> {
        self.call("start", |py| Ok(PyTuple::empty(py))).map(|_| ())
    }

    fn command(&self, v: f64, w: f64) -> Result<Option<i64>, BaseError> {
        let r = self.call("command", |py| PyTuple::new(py, [v, w]))?;
        Python::attach(|py| Ok(r.bind(py).extract::<Option<i64>>().unwrap_or(None)))
    }

    fn stop(&self) -> Result<(), BaseError> {
        self.call("stop", |py| Ok(PyTuple::empty(py))).map(|_| ())
    }

    fn park(&self) -> Result<bool, BaseError> {
        let r = self.call("park", |py| Ok(PyTuple::empty(py)))?;
        Python::attach(|py| Ok(r.bind(py).is_truthy().unwrap_or(false)))
    }

    fn status(&self) -> Result<BaseStatus, BaseError> {
        let r = self.call("status", |py| Ok(PyTuple::empty(py)))?;
        Python::attach(|py| base_status_from_py(r.bind(py)).map_err(|e| self.err(py, e)))
    }
}

// ---------------------------------------------------------------------------------------------- head

pub struct PyHead {
    pub obj: Py<PyAny>,
    errs: ErrSlot,
}

impl PyHead {
    pub fn new(obj: &Bound<'_, PyAny>, errs: ErrSlot) -> Self {
        Self {
            obj: obj.clone().unbind(),
            errs,
        }
    }

    fn call0(&self, name: &str) -> Option<Py<PyAny>> {
        Python::attach(|py| match self.obj.bind(py).call_method0(name) {
            Ok(v) => Some(v.unbind()),
            Err(e) => {
                self.errs.set(e);
                None
            }
        })
    }
}

impl Head for PyHead {
    fn move_s(&self) -> f64 {
        Python::attach(
            |py| match self.obj.bind(py).getattr("move_s").and_then(|v| v.extract()) {
                Ok(v) => v,
                Err(e) => {
                    self.errs.set(e);
                    0.0
                }
            },
        )
    }
    fn look_down(&mut self) {
        self.call0("look_down");
    }
    fn look_back(&mut self) {
        self.call0("look_back");
    }
    fn is_back(&mut self) -> bool {
        self.call0("is_back")
            .map(|v| Python::attach(|py| v.bind(py).is_truthy().unwrap_or(false)))
            .unwrap_or(false)
    }
    fn glances(&self) -> bool {
        Python::attach(|py| match self.obj.bind(py).getattr_opt("glances") {
            Ok(Some(v)) => v.is_truthy().unwrap_or(true),
            _ => true,
        })
    }
    fn look_yaw(&mut self, yaw: f64) -> bool {
        Python::attach(|py| {
            let o = self.obj.bind(py);
            if !o.hasattr("look_yaw").unwrap_or(false) {
                return false;
            }
            match o.call_method1("look_yaw", (yaw,)) {
                Ok(v) => v.is_truthy().unwrap_or(false),
                Err(e) => {
                    self.errs.set(e);
                    false
                }
            }
        })
    }
}

// ---------------------------------------------------------------------------------------------- hooks

/// The robot object's on_stop / meta / close.
pub struct PyHooks {
    pub obj: Py<PyAny>,
    errs: ErrSlot,
}

impl PyHooks {
    pub fn new(obj: &Bound<'_, PyAny>, errs: ErrSlot) -> Self {
        Self {
            obj: obj.clone().unbind(),
            errs,
        }
    }
}

/// A Rust stop function as a Python callable: stop(reason="STOP").
pub fn stop_fn_to_py(py: Python<'_>, stop: StopFn) -> PyResult<Py<PyAny>> {
    let f = PyCFunction::new_closure(py, Some(c"stop"), None, move |args, kw| -> PyResult<()> {
        let reason: String = match (args.len(), kw) {
            (0, Some(kw)) => match kw.get_item("reason")? {
                Some(r) => r.extract()?,
                None => "STOP".into(),
            },
            (0, None) => "STOP".into(),
            _ => args.get_item(0)?.extract()?,
        };
        let s = stop.clone();
        args.py().detach(move || s(&reason));
        Ok(())
    })?;
    Ok(f.into_any().unbind())
}

pub fn json_from_py(o: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    let py = o.py();
    let kw = PyDict::new(py);
    kw.set_item("default", py.import("builtins")?.getattr("str")?)?;
    let s: String = py
        .import("json")?
        .call_method("dumps", (o,), Some(&kw))?
        .extract()?;
    serde_json::from_str(&s).map_err(|e| PyValueError::new_err(e.to_string()))
}

impl RobotHooks for PyHooks {
    fn on_stop(&mut self, stop: StopFn) {
        Python::attach(|py| {
            let r = stop_fn_to_py(py, stop).and_then(|f| self.obj.bind(py).call_method1("on_stop", (f,)));
            if let Err(e) = r {
                self.errs.set(e);
            }
        })
    }
    fn meta(&self) -> serde_json::Value {
        Python::attach(|py| {
            match self
                .obj
                .bind(py)
                .call_method0("meta")
                .and_then(|m| json_from_py(&m))
            {
                Ok(v) => v,
                Err(e) => {
                    self.errs.set(e);
                    serde_json::Value::Object(Default::default())
                }
            }
        })
    }
    fn close(&mut self) {
        self.obj_call("close");
    }
}

impl PyHooks {
    fn obj_call(&self, name: &str) {
        Python::attach(|py| {
            if let Err(e) = self.obj.bind(py).call_method0(name) {
                self.errs.set(e);
            }
        })
    }
}

// ---------------------------------------------------------------------------------------------- navigators

/// The Python object of a navigator the loop holds (a RelocLook: its navigator's), for Python code that
/// takes it (the SLAM's live map, the preview).
pub fn nav_py_object(py: Python<'_>, nav: &dyn Nav) -> Option<Py<PyAny>> {
    let any = nav.as_any();
    if let Some(n) = any.downcast_ref::<CoreNav>() {
        return Some(n.obj.clone_ref(py).into_any());
    }
    if let Some(n) = any.downcast_ref::<ObjNav>() {
        return Some(n.obj.clone_ref(py));
    }
    if let Some(r) = any.downcast_ref::<navette_runtime::slam::RelocLook>() {
        return nav_py_object(py, r.nav.as_ref());
    }
    None
}

/// A navigator from make_navigator: a core Navigator (run in Rust) or any Python object.
pub fn nav_from_py(obj: &Bound<'_, PyAny>, errs: ErrSlot) -> Box<dyn Nav> {
    match obj.cast_exact::<PyNavigator>() {
        Ok(n) => Box::new(CoreNav {
            obj: n.clone().unbind(),
        }),
        Err(_) => Box::new(ObjNav {
            obj: obj.clone().unbind(),
            errs,
        }),
    }
}

/// A core navette.Navigator: its step runs in Rust (without the GIL, the object borrowed meanwhile, as its
/// binding's step), its map lent through with_grid.
pub struct CoreNav {
    pub obj: Py<PyNavigator>,
}

impl CoreNav {
    fn with<R: Send>(&self, f: impl FnOnce(&mut navette_core::navigator::Navigator) -> R + Send) -> R {
        Python::attach(|py| loop {
            // (borrowed by a Python thread that let the GIL go meanwhile: wait for it)
            if let Ok(mut n) = self.obj.bind(py).try_borrow_mut() {
                return n.with(py, f);
            }
            py.detach(|| std::thread::sleep(std::time::Duration::from_millis(1)));
        })
    }
    fn read<R>(&self, f: impl FnOnce(&navette_core::navigator::Navigator) -> R) -> R {
        Python::attach(|py| loop {
            if let Ok(n) = self.obj.bind(py).try_borrow() {
                return f(&n.inner);
            }
            py.detach(|| std::thread::sleep(std::time::Duration::from_millis(1)));
        })
    }
}

impl Nav for CoreNav {
    fn step(
        &mut self,
        t: f64,
        dt: f64,
        pose: [f64; 3],
        scan: &Scan,
        cam_h: f64,
        a: f64,
        v: f64,
        w: f64,
        v_prev: f64,
    ) -> NavOut {
        self.with(|n| Nav::step(n, t, dt, pose, scan, cam_h, a, v, w, v_prev))
    }
    fn observe(&mut self, t: f64, pose: [f64; 3], scan: &Scan, cam_h: f64) {
        self.with(|n| Nav::observe(n, t, pose, scan, cam_h))
    }
    fn set_mapping(&mut self, on: bool) {
        self.with(|n| Nav::set_mapping(n, on))
    }
    fn set_request(&mut self, v: f64, w: f64, t: f64) {
        self.with(|n| Nav::set_request(n, v, w, t))
    }
    fn set_goal(&mut self, x: f64, y: f64, theta: f64) {
        self.with(|n| Nav::set_goal(n, x, y, theta))
    }
    fn goal_state(&self) -> String {
        self.read(Nav::goal_state)
    }
    fn has_request_look(&self) -> bool {
        true
    }
    fn request_look(&mut self) {
        self.with(Nav::request_look)
    }
    fn with_grid(&self, f: &mut dyn FnMut(Option<&OccupancyGrid>)) {
        Python::attach(|py| {
            let n = self.obj.bind(py).borrow();
            match n.grid.bind(py).try_borrow() {
                Ok(g) => f(Some(&g.inner)),
                Err(_) => f(None),
            }
        })
    }
    fn with_grid_mut(&mut self, f: &mut dyn FnMut(Option<&mut OccupancyGrid>)) {
        Python::attach(|py| {
            let n = self.obj.bind(py).borrow();
            match n.grid.bind(py).try_borrow_mut() {
                Ok(mut g) => f(Some(&mut g.inner)),
                Err(_) => f(None),
            }
        })
    }
    fn target(&self) -> Option<Point2> {
        self.read(Nav::target)
    }
    fn frontier_vec(&self) -> Option<Vec<Point2>> {
        self.read(Nav::frontier_vec)
    }
    fn path_vec(&self) -> Option<Vec<Point2>> {
        self.read(Nav::path_vec)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Any Python navigator (a test double, a wrapper): every call through its attributes.
pub struct ObjNav {
    pub obj: Py<PyAny>,
    errs: ErrSlot,
}

impl ObjNav {
    pub fn new(obj: &Bound<'_, PyAny>, errs: ErrSlot) -> Self {
        Self {
            obj: obj.clone().unbind(),
            errs,
        }
    }

    fn call(
        &self,
        name: &str,
        args: impl for<'py> FnOnce(Python<'py>) -> PyResult<Bound<'py, PyTuple>>,
    ) -> Option<Py<PyAny>> {
        Python::attach(|py| {
            let r = args(py).and_then(|a| self.obj.bind(py).call_method1(name, a));
            match r {
                Ok(v) => Some(v.unbind()),
                Err(e) => {
                    self.errs.set(e);
                    None
                }
            }
        })
    }

    fn attr(&self, py: Python<'_>, name: &str) -> Option<Py<PyAny>> {
        match self.obj.bind(py).getattr_opt(name) {
            Ok(Some(v)) if !v.is_none() => Some(v.unbind()),
            _ => None,
        }
    }
}

/// A navigator output (any object with v, w, v_req, w_req, state, finished[, blind_stop]).
pub fn nav_out_from_py(o: &Bound<'_, PyAny>) -> PyResult<NavOut> {
    let mut out = NavOut::new(
        o.getattr("v")?.extract()?,
        o.getattr("w")?.extract()?,
        o.getattr("v_req")?.extract()?,
        o.getattr("w_req")?.extract()?,
        &o.getattr("state")?.str()?.to_string(),
        o.getattr("finished")?.is_truthy()?,
    );
    out.blind_stop = match o.getattr_opt("blind_stop")? {
        Some(b) => b.is_truthy()?,
        None => false,
    };
    Ok(out)
}

fn pose_tuple(py: Python<'_>, p: [f64; 3]) -> PyResult<Bound<'_, PyTuple>> {
    PyTuple::new(py, p)
}

fn scan_py(py: Python<'_>, scan: &Scan) -> PyResult<Py<PyScan>> {
    Py::new(py, PyScan::from_core(py, scan))
}

impl Nav for ObjNav {
    fn step(
        &mut self,
        t: f64,
        dt: f64,
        pose: [f64; 3],
        scan: &Scan,
        cam_h: f64,
        a: f64,
        v: f64,
        w: f64,
        v_prev: f64,
    ) -> NavOut {
        if self.errs.poisoned() {
            return hold("ERROR");
        }
        let r = self.call("step", |py| {
            let s = scan_py(py, scan)?;
            PyTuple::new(
                py,
                [
                    t.into_pyobject(py)?.into_any(),
                    dt.into_pyobject(py)?.into_any(),
                    pose_tuple(py, pose)?.into_any(),
                    s.into_bound(py).into_any(),
                    cam_h.into_pyobject(py)?.into_any(),
                    a.into_pyobject(py)?.into_any(),
                    v.into_pyobject(py)?.into_any(),
                    w.into_pyobject(py)?.into_any(),
                    v_prev.into_pyobject(py)?.into_any(),
                ],
            )
        });
        match r {
            None => hold("ERROR"),
            Some(o) => Python::attach(|py| match nav_out_from_py(o.bind(py)) {
                Ok(out) => out,
                Err(e) => {
                    self.errs.set(e);
                    hold("ERROR")
                }
            }),
        }
    }
    fn observe(&mut self, t: f64, pose: [f64; 3], scan: &Scan, cam_h: f64) {
        self.call("observe", |py| {
            let s = scan_py(py, scan)?;
            PyTuple::new(
                py,
                [
                    t.into_pyobject(py)?.into_any(),
                    pose_tuple(py, pose)?.into_any(),
                    s.into_bound(py).into_any(),
                    cam_h.into_pyobject(py)?.into_any(),
                ],
            )
        });
    }
    fn set_mapping(&mut self, on: bool) {
        let has = Python::attach(|py| self.obj.bind(py).hasattr("set_mapping").unwrap_or(false));
        if has {
            self.call("set_mapping", |py| PyTuple::new(py, [on]));
        }
    }
    fn set_request(&mut self, v: f64, w: f64, t: f64) {
        self.call("set_request", |py| PyTuple::new(py, [v, w, t]));
    }
    fn set_goal(&mut self, x: f64, y: f64, theta: f64) {
        self.call("set_goal", |py| PyTuple::new(py, [x, y, theta]));
    }
    fn goal_state(&self) -> String {
        Python::attach(|py| match self.obj.bind(py).getattr("goal_state") {
            Ok(s) => s.str().map(|s| s.to_string()).unwrap_or_default(),
            Err(e) => {
                self.errs.set(e);
                "none".into()
            }
        })
    }
    fn has_request_look(&self) -> bool {
        Python::attach(|py| self.obj.bind(py).hasattr("request_look").unwrap_or(false))
    }
    fn request_look(&mut self) {
        self.call("request_look", |py| Ok(PyTuple::empty(py)));
    }
    fn with_grid(&self, f: &mut dyn FnMut(Option<&OccupancyGrid>)) {
        Python::attach(|py| {
            let g = self.attr(py, "grid");
            match g.as_ref().map(|g| g.bind(py).cast::<PyOccupancyGrid>()) {
                Some(Ok(g)) => match g.try_borrow() {
                    Ok(g) => f(Some(&g.inner)),
                    Err(_) => f(None),
                },
                _ => f(None),
            }
        })
    }
    fn with_grid_mut(&mut self, f: &mut dyn FnMut(Option<&mut OccupancyGrid>)) {
        Python::attach(|py| {
            let g = self.attr(py, "grid");
            match g.as_ref().map(|g| g.bind(py).cast::<PyOccupancyGrid>()) {
                Some(Ok(g)) => match g.try_borrow_mut() {
                    Ok(mut g) => f(Some(&mut g.inner)),
                    Err(_) => f(None),
                },
                _ => f(None),
            }
        })
    }
    fn target(&self) -> Option<Point2> {
        Python::attach(|py| {
            let t = self.attr(py, "target")?;
            let v: Vec<f64> = t.bind(py).extract().ok()?;
            (v.len() == 2).then(|| [v[0], v[1]])
        })
    }
    fn frontier_vec(&self) -> Option<Vec<Point2>> {
        Python::attach(|py| {
            let f = self.attr(py, "frontier")?;
            py_rows::<2>(f.bind(py), "frontier").ok()
        })
    }
    fn path_vec(&self) -> Option<Vec<Point2>> {
        Python::attach(|py| {
            let f = self.attr(py, "path")?;
            py_rows::<2>(f.bind(py), "path").ok()
        })
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------------------------- up filters

pub struct PyUpFilterObj {
    pub obj: Py<PyAny>,
    errs: ErrSlot,
}

impl UpFilter for PyUpFilterObj {
    fn update(&mut self, t: f64, gyro: [f64; 3], acc: [f64; 3]) -> Option<[f64; 3]> {
        Python::attach(|py| {
            let r = self.obj.bind(py).call_method1(
                "update",
                (t, PyArray1::from_slice(py, &gyro), PyArray1::from_slice(py, &acc)),
            );
            match r {
                Ok(u) if u.is_none() => None,
                Ok(u) => match u.extract::<Vec<f64>>() {
                    Ok(v) if v.len() == 3 => Some([v[0], v[1], v[2]]),
                    Ok(_) => None,
                    Err(e) => {
                        self.errs.set(e);
                        None
                    }
                },
                Err(e) => {
                    self.errs.set(e);
                    None
                }
            }
        })
    }
    fn g(&self) -> f64 {
        Python::attach(|py| {
            self.obj
                .bind(py)
                .getattr("g")
                .and_then(|g| g.extract())
                .unwrap_or(f64::NAN)
        })
    }
}

/// make_up_filter(g) -> a Python filter object, behind the trait; the last object made is kept in `made`.
pub fn make_filter_from_py(
    make: &Bound<'_, PyAny>,
    errs: ErrSlot,
    made: Arc<Mutex<Option<Py<PyAny>>>>,
) -> navette_runtime::up::MakeFilter {
    let make = make.clone().unbind();
    Box::new(move |g: f64| -> Box<dyn UpFilter> {
        Python::attach(|py| match make.call1(py, (g,)) {
            Ok(o) => {
                *locked(&made) = Some(o.clone_ref(py));
                Box::new(PyUpFilterObj {
                    obj: o,
                    errs: errs.clone(),
                }) as Box<dyn UpFilter>
            }
            Err(e) => {
                errs.set(e);
                Box::new(PyUpFilterObj {
                    obj: py.None(),
                    errs: errs.clone(),
                })
            }
        })
    })
}

// ---------------------------------------------------------------------------------------------- SLAM

/// A bytes object and its copy.
type JpgCache = (Py<PyAny>, Arc<Vec<u8>>);

/// A Python SLAM shadow (navette.runtime.slam_shadow.SlamShadow) behind the Rust `Slam` trait. The
/// integrator swaps a Rust shadow in by giving the loop that one instead (see DIFFERENCES.md).
pub struct PySlam {
    pub obj: Py<PyAny>,
    errs: ErrSlot,
    log: Py<PyAny>,
    ctx: Ctx,
    /// view_jpg: the last bytes object seen and its copy (the worker redraws it now and then)
    jpg: Mutex<Option<JpgCache>>,
}

impl PySlam {
    pub fn new(obj: &Bound<'_, PyAny>, log: &Bound<'_, PyAny>, ctx: Ctx) -> Self {
        Self {
            obj: obj.clone().unbind(),
            errs: ctx.errs.clone(),
            log: log.clone().unbind(),
            ctx,
            jpg: Mutex::new(None),
        }
    }

    fn get<'py>(&self, py: Python<'py>, name: &str) -> Option<Bound<'py, PyAny>> {
        match self.obj.bind(py).getattr(name) {
            Ok(v) => Some(v),
            Err(e) => {
                self.errs.set(e);
                None
            }
        }
    }

    fn call<'py>(&self, py: Python<'py>, name: &str, args: Bound<'py, PyTuple>) -> Option<Bound<'py, PyAny>> {
        match self.obj.bind(py).call_method1(name, args) {
            Ok(v) => Some(v),
            Err(e) => {
                self.errs.set(e);
                None
            }
        }
    }
}

fn pose3(o: &Bound<'_, PyAny>) -> Option<Pose3> {
    if o.is_none() {
        return None;
    }
    let v: Vec<f64> = o.extract().ok()?;
    (v.len() >= 3).then(|| [v[0], v[1], v[2]])
}

impl Slam for PySlam {
    fn chunk_id(&self) -> u64 {
        Python::attach(|py| self.get(py, "chunk").map_or(0, |c| c.as_ptr() as u64))
    }
    fn request_checkpoint(&mut self) {
        Python::attach(|py| {
            self.call(py, "request_checkpoint", PyTuple::empty(py));
        })
    }
    fn add_imu(&mut self, samples: &[ImuSample]) {
        Python::attach(|py| {
            let list: PyResult<Vec<Bound<'_, PyTuple>>> = samples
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
            match list.and_then(|l| PyTuple::new(py, [pyo3::types::PyList::new(py, l)?])) {
                Ok(a) => {
                    self.call(py, "add_imu", a);
                }
                Err(e) => self.errs.set(e),
            }
        })
    }
    fn set_moving(&mut self, moving: bool, t: f64) {
        Python::attach(|py| {
            if let Ok(a) = (moving, t).into_pyobject(py) {
                self.call(py, "set_moving", a);
            }
        })
    }
    fn needs_reloc(&self) -> bool {
        Python::attach(|py| {
            self.call(py, "needs_reloc", PyTuple::empty(py))
                .is_some_and(|v| v.is_truthy().unwrap_or(false))
        })
    }
    fn relocalising(&self) -> bool {
        Python::attach(|py| {
            self.get(py, "relocalising")
                .is_some_and(|v| v.is_truthy().unwrap_or(false))
        })
    }
    fn mark_stuck(&mut self, t: f64) {
        Python::attach(|py| {
            if let Ok(a) = (t,).into_pyobject(py) {
                self.call(py, "mark_stuck", a);
            }
        })
    }
    fn step(
        &mut self,
        t: f64,
        pose: (f64, f64, f64),
        scan: &Scan,
        cam_h: f64,
        cam_heading: f64,
        gray: Option<(usize, usize, Vec<u8>)>,
        driving: bool,
        up_c: [f64; 3],
        cam_offset: (f64, f64),
        full_look: bool,
    ) {
        Python::attach(|py| {
            let r = (|| -> PyResult<()> {
                // the grey picture from the frame's own image, as Python (cv2.cvtColor)
                let gray_py = match locked(&self.ctx.last_frame).as_ref() {
                    Some((_, f)) => {
                        let img = f.bind(py).getattr_opt("image")?;
                        match img {
                            Some(i) if !i.is_none() => py
                                .import("navette.runtime.loop")?
                                .getattr("_gray")?
                                .call1((i,))?
                                .unbind(),
                            _ => py.None(),
                        }
                    }
                    None => match gray {
                        Some((w, h, d)) => PyArray1::from_vec(py, d).reshape([h, w])?.into_any().unbind(),
                        None => py.None(),
                    },
                };
                let kw = PyDict::new(py);
                kw.set_item("up_c", PyArray1::from_slice(py, &up_c))?;
                kw.set_item("cam_offset", cam_offset)?;
                kw.set_item("full_look", full_look)?;
                let s = scan_py(py, scan)?;
                self.obj.bind(py).call_method(
                    "step",
                    (t, pose, s, cam_h, cam_heading, gray_py, driving),
                    Some(&kw),
                )?;
                Ok(())
            })();
            if let Err(e) = r {
                self.errs.set(e);
            }
        })
    }
    fn status(&self) -> String {
        Python::attach(|py| {
            self.get(py, "status")
                .and_then(|s| s.str().ok().map(|s| s.to_string()))
                .unwrap_or_default()
        })
    }
    fn view_jpg(&self) -> Option<Arc<Vec<u8>>> {
        Python::attach(|py| {
            let v = self.get(py, "view_jpg")?;
            if v.is_none() {
                return None;
            }
            let mut g = locked(&self.jpg);
            if let Some((o, a)) = g.as_ref() {
                if o.bind(py).is(&v) {
                    return Some(a.clone());
                }
            }
            let bytes: Vec<u8> = v.extract().ok()?;
            let a = Arc::new(bytes);
            *g = Some((v.unbind(), a.clone()));
            Some(a)
        })
    }
    fn view_frame(&self) -> Option<serde_json::Value> {
        Python::attach(|py| {
            let v = self.get(py, "view_frame")?;
            if v.is_none() {
                return None;
            }
            json_from_py(&v).ok()
        })
    }
    fn goal(&self) -> Option<Pose3> {
        Python::attach(|py| pose3(&self.get(py, "goal")?))
    }
    fn set_goal(&mut self, goal: Option<Pose3>) {
        Python::attach(|py| {
            let g = match goal {
                Some(g) => match PyTuple::new(py, g) {
                    Ok(t) => t.into_any(),
                    Err(e) => return self.errs.set(e),
                },
                None => py.None().into_bound(py),
            };
            if let Ok(a) = PyTuple::new(py, [g]) {
                self.call(py, "set_goal", a);
            }
        })
    }
    fn save(&mut self) -> Result<(), String> {
        Python::attach(|py| match self.obj.bind(py).call_method0("save") {
            Ok(_) => Ok(()),
            Err(e) => {
                let m = e.to_string();
                self.errs.set(e);
                Err(m)
            }
        })
    }
    fn chunk_placement(&self) -> Option<Pose3> {
        Python::attach(|py| pose3(&self.get(py, "chunk")?.getattr("T").ok()?))
    }
    fn chunk_correction(&self) -> Option<Pose3> {
        Python::attach(|py| {
            let o = self.obj.bind(py);
            let c = o.getattr_opt("correction").ok()??;
            let chunks = o.getattr_opt("chunks").ok()??;
            if c.is_none() || chunks.is_none() || !chunks.is_truthy().ok()? {
                return None;
            }
            let k: usize = c.getattr("chunk").ok()?.extract().ok()?;
            if k >= chunks.len().ok()? {
                return None;
            }
            let chunk = o.getattr("chunk").ok()?;
            if !chunks.get_item(k).ok()?.is(&chunk) {
                return None;
            }
            pose3(&c.getattr("T").ok()?.get_item(-1).ok()?)
        })
    }
    fn prior_points(&self) -> (Vec<Point2>, Vec<Point2>) {
        Python::attach(|py| {
            let r = self.call(py, "prior_points", PyTuple::empty(py));
            let Some(r) = r else {
                return (Vec::new(), Vec::new());
            };
            let get = |k: i64| -> Vec<Point2> {
                r.get_item(k)
                    .ok()
                    .and_then(|a| py_rows::<2>(&a, "prior points").ok())
                    .unwrap_or_default()
            };
            (get(0), get(1))
        })
    }
    fn begin_look(&mut self, pose: Pose3) {
        Python::attach(|py| {
            if let Ok(p) = PyTuple::new(py, pose).and_then(|p| PyTuple::new(py, [p])) {
                self.call(py, "begin_look", p);
            }
        })
    }
    fn request_end_look(&mut self) {
        Python::attach(|py| {
            self.call(py, "request_end_look", PyTuple::empty(py));
        })
    }
    fn make_live(&mut self) -> Box<dyn SlamLive> {
        Python::attach(|py| {
            let r = py
                .import("navette.runtime.slam_live")
                .and_then(|m| m.getattr("SlamLive"))
                .and_then(|c| c.call1((self.obj.bind(py), self.log.bind(py))));
            let obj = match r {
                Ok(o) => o.unbind(),
                Err(e) => {
                    self.errs.set(e);
                    py.None()
                }
            };
            Box::new(PySlamLive {
                obj,
                errs: self.errs.clone(),
            }) as Box<dyn SlamLive>
        })
    }
}

/// A Python SlamLive (navette.runtime.slam_live) behind the Rust trait.
pub struct PySlamLive {
    pub obj: Py<PyAny>,
    errs: ErrSlot,
}

impl SlamLive for PySlamLive {
    fn start(&mut self, keep: bool) {
        Python::attach(|py| {
            let kw = PyDict::new(py);
            let r = kw
                .set_item("keep", keep)
                .and_then(|_| self.obj.bind(py).call_method("start", (), Some(&kw)));
            if let Err(e) = r {
                self.errs.set(e);
            }
        })
    }
    fn pose(&mut self, t: f64, pose: (f64, f64, f64)) -> (f64, f64, f64) {
        Python::attach(|py| {
            match self
                .obj
                .bind(py)
                .call_method1("pose", (t, pose))
                .and_then(|p| p.extract::<(f64, f64, f64)>())
            {
                Ok(p) => p,
                Err(e) => {
                    self.errs.set(e);
                    pose
                }
            }
        })
    }
    fn poll(&mut self, nav: &mut dyn Nav) {
        Python::attach(|py| {
            let n = nav_py_object(py, nav).unwrap_or_else(|| py.None());
            if let Err(e) = self.obj.bind(py).call_method1("poll", (n,)) {
                self.errs.set(e);
            }
        })
    }
    fn status(&self) -> String {
        Python::attach(|py| {
            self.obj
                .bind(py)
                .getattr("status")
                .and_then(|s| s.str().map(|s| s.to_string()))
                .unwrap_or_default()
        })
    }
    fn held(&self) -> Pose3 {
        Python::attach(|py| {
            self.obj
                .bind(py)
                .getattr("held")
                .and_then(|h| h.getattr("T"))
                .and_then(|t| t.get_item(-1))
                .ok()
                .and_then(|p| pose3(&p))
                .unwrap_or([0.0, 0.0, 0.0])
        })
    }
}

#[allow(dead_code)]
fn _unused(py: Python<'_>) -> PyResult<()> {
    let _ = rows3(py, &[])?;
    Ok(())
}
