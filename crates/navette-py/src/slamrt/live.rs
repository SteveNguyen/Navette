//! `navette.runtime.slam_live`: [slam] live, the navigator in the SLAM-corrected frame (navette_runtime::slam::
//! live). `Correction`, `moved`, `SlamLive`.
//!
//! `SlamLive(shadow, log)` over the Rust `Live`: with the bound SlamShadow, its shared state (the correction
//! its worker publishes, its number of chunks); with any other object having `correction` and `chunks` (a
//! test's stand-in, a duck-typed shadow), an own shared state synced from them before each `start` / `poll`
//! ([`SyncedLive`], also what the loop's wrapper of a duck-typed SLAM makes for [slam] live).

use std::sync::{Arc, Mutex};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use navette_runtime::controller::Log;
use navette_runtime::nav_loop::Nav;
use navette_runtime::slam::live::{moved as rs_moved, Correction, Live, LiveShared, SharedLive};
use navette_runtime::slam::{Pose3, SlamLive};

use super::conv::{rows_any, rows_py, vec_any, vec_py};
use super::shadow::PySlamShadow;
use crate::rt::wrappers::nav_from_py;
use crate::rt::{py_log, ErrSlot};

// ---------------------------------------------------------------------------------------------- Correction

/// A chunk's corrections after its version-th loop closure: frame times t (N,) and map <- odom corrections T
/// (N, 3). Built by the shadow's worker, never changed afterwards.
#[pyclass(name = "Correction", module = "navette.runtime.slam_live", frozen)]
pub struct PyCorrection {
    pub inner: Arc<Correction>,
}

/// The Rust correction of a bound Correction or of any object with chunk, version, t, T.
pub fn correction_of(o: &Bound<'_, PyAny>) -> PyResult<Arc<Correction>> {
    if let Ok(c) = o.cast::<PyCorrection>() {
        return Ok(c.get().inner.clone());
    }
    let chunk: Option<usize> = o.getattr("chunk")?.extract()?;
    let version: usize = o.getattr("version")?.extract()?;
    new_correction(chunk, version, &o.getattr("t")?, &o.getattr("T")?)
}

fn new_correction(
    chunk: Option<usize>,
    version: usize,
    t: &Bound<'_, PyAny>,
    big_t: &Bound<'_, PyAny>,
) -> PyResult<Arc<Correction>> {
    let t: Vec<f64> = vec_any(t, "float64")?;
    let big_t: Vec<Pose3> = rows_any(big_t)?;
    if big_t.is_empty() || t.len() != big_t.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "a correction has as many times as corrections, at least one: {} and {}",
            t.len(),
            big_t.len()
        )));
    }
    Ok(Arc::new(Correction::new(chunk, version, t, big_t)))
}

#[pymethods]
impl PyCorrection {
    #[new]
    #[allow(non_snake_case)]
    fn new(
        chunk: Option<usize>,
        version: usize,
        t: &Bound<'_, PyAny>,
        T: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: new_correction(chunk, version, t, T)?,
        })
    }

    #[getter]
    fn chunk(&self) -> Option<usize> {
        self.inner.chunk
    }

    #[getter]
    fn version(&self) -> usize {
        self.inner.version
    }

    #[getter]
    fn t<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        vec_py(py, &self.inner.t)
    }

    #[getter(T)]
    fn big_t<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        rows_py(py, &self.inner.big_t)
    }

    /// (N, 3) the corrections of the frames nearest the given times.
    fn at<'py>(&self, py: Python<'py>, times: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let times: Vec<f64> = vec_any(times, "float64")?;
        let r: Vec<Pose3> = times.iter().map(|&t| self.inner.at(t)).collect();
        rows_py(py, &r)
    }

    fn __repr__(&self) -> String {
        format!(
            "Correction(chunk={}, version={}, frames={})",
            self.inner.chunk.map_or("None".into(), |c| c.to_string()),
            self.inner.version,
            self.inner.t.len()
        )
    }
}

/// Keyframe poses (N, 3) at `times`, holding the correction `held`, moved to the correction c:
/// C(t) o H(t)^-1 o pose.
#[pyfunction]
fn moved<'py>(
    py: Python<'py>,
    c: &Bound<'py, PyAny>,
    held: &Bound<'py, PyAny>,
    times: &Bound<'py, PyAny>,
    poses: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let times: Vec<f64> = vec_any(times, "float64")?;
    let poses: Vec<Pose3> = rows_any(poses)?;
    if times.is_empty() {
        return rows_py(py, &poses);
    }
    let (c, h) = (correction_of(c)?, correction_of(held)?);
    rows_py(py, &rs_moved(&c, &h, &times, &poses))
}

// ---------------------------------------------------------------------------------------------- SlamLive

/// A Python correction object and the Rust one made of it (its identity kept: `live.held is C1`).
type Known = (Py<PyAny>, Arc<Correction>);

/// A [`Live`] and, for a duck-typed shadow, the Python object its shared state is synced from before each
/// `start` / `poll` (its `correction` and `len(chunks)`).
pub struct SyncedLive {
    pub live: Live,
    src: Option<(Py<PyAny>, SharedLive)>,
    /// the Python corrections seen last (the held one's object returned as is)
    known: Vec<Known>,
}

impl SyncedLive {
    /// Over a bound SlamShadow's shared state.
    pub fn bound(shared: SharedLive, log: Log) -> Self {
        Self {
            live: Live::new(shared, log),
            src: None,
            known: Vec::new(),
        }
    }

    /// Over a duck-typed shadow (shadow.correction, shadow.chunks).
    pub fn duck(py: Python<'_>, shadow: &Bound<'_, PyAny>, log: Log) -> PyResult<Self> {
        let shared: SharedLive = Arc::new(Mutex::new(LiveShared::default()));
        let mut s = Self {
            live: Live::new(shared.clone(), log.clone()),
            src: Some((shadow.clone().unbind(), shared)),
            known: Vec::new(),
        };
        s.sync(py)?;
        // Live::new ran start() before the sync: again with the shadow's state
        s.live.start(false);
        Ok(s)
    }

    fn sync(&mut self, py: Python<'_>) -> PyResult<()> {
        let Some((obj, shared)) = &self.src else {
            return Ok(());
        };
        let o = obj.bind(py);
        let c = o.getattr("correction")?;
        let correction = if c.is_none() {
            None
        } else if let Some((_, a)) = self.known.iter().find(|(k, _)| k.bind(py).is(&c)) {
            Some(a.clone())
        } else {
            let a = correction_of(&c)?;
            self.known.push((c.clone().unbind(), a.clone()));
            if self.known.len() > 4 {
                self.known.remove(0);
            }
            Some(a)
        };
        let n_chunks = o.getattr("chunks")?.len()?;
        let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
        g.correction = correction;
        g.n_chunks = n_chunks;
        Ok(())
    }

    /// The held correction as a Python object: the one it came from if it came from Python.
    fn held_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let h = self.live.held_correction();
        if let Some((o, _)) = self.known.iter().find(|(_, a)| Arc::ptr_eq(a, &h)) {
            return Ok(o.clone_ref(py));
        }
        Ok(Py::new(py, PyCorrection { inner: h })?.into_any())
    }

    fn sync_or_report(&mut self) {
        Python::attach(|py| {
            if let Err(e) = self.sync(py) {
                e.write_unraisable(py, None);
            }
        })
    }
}

/// The loop's live SLAM over a duck-typed shadow (rt::wrappers::PySlam::make_live).
impl SlamLive for SyncedLive {
    fn start(&mut self, keep: bool) {
        if !keep {
            self.sync_or_report();
        }
        self.live.start(keep)
    }
    fn pose(&mut self, t: f64, pose: (f64, f64, f64)) -> (f64, f64, f64) {
        self.live.pose(t, pose)
    }
    fn poll(&mut self, nav: &mut dyn Nav) {
        self.sync_or_report();
        self.live.poll(nav)
    }
    fn status(&self) -> String {
        self.live.status.clone()
    }
    fn held(&self) -> Pose3 {
        self.live.held()
    }
}

/// shadow: the run's SlamShadow (its `correction`, published by its worker), or any object with `correction`
/// and `chunks`. status: one line for the page. See slam_live.py.
#[pyclass(name = "SlamLive", module = "navette.runtime.slam_live")]
pub struct PySlamLive {
    inner: SyncedLive,
    #[pyo3(get)]
    shadow: Py<PyAny>,
    #[pyo3(get)]
    log: Py<PyAny>,
    /// the job object of the rebuild under way: (its number, the object)
    job_obj: Option<(u64, Py<PyAny>)>,
}

#[pymethods]
impl PySlamLive {
    #[new]
    #[pyo3(signature = (shadow, log=None))]
    fn new(py: Python<'_>, shadow: &Bound<'_, PyAny>, log: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let log_obj = match log {
            Some(l) if !l.is_none() => l.clone(),
            _ => py.import("builtins")?.getattr("print")?,
        };
        let rlog = py_log(&log_obj, None);
        let inner = match shadow.cast::<PySlamShadow>() {
            Ok(s) => SyncedLive::bound(s.get().live_shared(py), rlog),
            Err(_) => SyncedLive::duck(py, shadow, rlog)?,
        };
        Ok(Self {
            inner,
            shadow: shadow.clone().unbind(),
            log: log_obj.unbind(),
            job_obj: None,
        })
    }

    /// START: a new navigator, an empty map (keep: it takes the previous one's grid).
    #[pyo3(signature = (keep=false))]
    fn start(&mut self, py: Python<'_>, keep: bool) -> PyResult<()> {
        if !keep {
            self.inner.sync(py)?;
        }
        self.inner.live.start(keep);
        Ok(())
    }

    /// The navigator's pose of the frame at t: T o odom.
    fn pose(&mut self, t: f64, odom: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64)> {
        let o: Vec<f64> = vec_any(odom, "float64")?;
        if o.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err("odom: (x, y, theta)"));
        }
        Ok(self.inner.live.pose(t, (o[0], o[1], o[2])))
    }

    /// After a navigator step: swap a finished rebuild in; start one for a new correction. nav: any object
    /// whose `grid` is a navette.OccupancyGrid or None.
    fn poll(&mut self, py: Python<'_>, nav: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.sync(py)?;
        let errs = ErrSlot::default();
        let mut n = nav_from_py(nav, errs.clone());
        self.inner.live.poll(n.as_mut());
        match errs.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    #[getter]
    fn status(&self) -> String {
        self.inner.live.status.clone()
    }

    /// (chunk, version) of the correction applied last, or None.
    #[getter]
    fn applied(&self) -> Option<(Option<usize>, usize)> {
        self.inner.live.applied()
    }

    /// The correction the navigator's keyframes hold.
    #[getter]
    fn held(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.held_py(py)
    }

    /// None, or the rebuild under way: {"thread": an object with join(timeout=None) and is_alive()} (the same
    /// object while the same rebuild runs).
    #[getter]
    fn job(slf: &Bound<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let py = slf.py();
        let mut me = slf.borrow_mut();
        let Some(n) = me.inner.live.job_serial() else {
            me.job_obj = None;
            return Ok(None);
        };
        if let Some((k, o)) = &me.job_obj {
            if *k == n {
                return Ok(Some(o.clone_ref(py)));
            }
        }
        let d = PyDict::new(py);
        d.set_item(
            "thread",
            Py::new(
                py,
                PyRebuild {
                    live: slf.clone().unbind(),
                    serial: n,
                },
            )?,
        )?;
        me.job_obj = Some((n, d.clone().into_any().unbind()));
        Ok(Some(d.into_any().unbind()))
    }
}

/// The rebuild thread of a SlamLive's job (join waits for it to finish, 10 s at most).
#[pyclass(name = "RebuildThread", module = "navette.runtime.slam_live", frozen)]
pub struct PyRebuild {
    live: Py<PySlamLive>,
    serial: u64,
}

#[pymethods]
impl PyRebuild {
    #[pyo3(signature = (timeout=None))]
    fn join(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<()> {
        let _ = timeout; // Live::wait_rebuild: 10 s at most (the tests' join(10))
        let me = self
            .live
            .bind(py)
            .try_borrow()
            .map_err(|_| PyRuntimeError::new_err("the SlamLive is in use"))?;
        if me.inner.live.job_serial() != Some(self.serial) {
            return Ok(());
        }
        let live = &me.inner.live;
        py.detach(|| live.wait_rebuild());
        Ok(())
    }

    fn is_alive(&self, py: Python<'_>) -> PyResult<bool> {
        let me = self.live.bind(py).borrow();
        Ok(me.inner.live.job_serial() == Some(self.serial) && me.inner.live.rebuild_running())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCorrection>()?;
    m.add_class::<PySlamLive>()?;
    m.add_class::<PyRebuild>()?;
    m.add_function(wrap_pyfunction!(moved, m)?)?;
    Ok(())
}
