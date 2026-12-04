//! `navette.runtime.reloc_worker`: relocalisations at the lowest CPU priority (navette_runtime::slam::
//! reloc_worker). The worker is a thread, not a process (see navette-runtime's DIFFERENCES.md): `proc` is
//! gone, the tests' process handling has `kill_for_test`, `stall_for_test`, `has_proc`, `nice`.

use std::path::PathBuf;
use std::time::Duration;

use pyo3::exceptions::{PyIndexError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use navette_runtime::slam::places::PlaceResult;
use navette_runtime::slam::reloc_worker::{
    self as rw, Answer, EntriesInfo, Extras, RelocWorker, Relocalisers, WorkerPaths,
};

use super::conv::{nd_of, nd_py, path_of, pose_of, some, tuple3};
use super::places::{camera_rust, views_rust, PyPlaceDB, PyPlaceResult};
use crate::rt::py_log;
use crate::slam_shadow_py::result_of;

/// {entry: (tag, pose)} as a dict.
pub fn info_py<'py>(py: Python<'py>, info: &EntriesInfo) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (e, (tag, pose)) in info {
        d.set_item(e, (tag, tuple3(*pose)))?;
    }
    Ok(d)
}

/// A dict {entry: (tag, pose)} as entries info.
pub fn info_of(o: &Bound<'_, PyAny>) -> PyResult<EntriesInfo> {
    let mut info = EntriesInfo::new();
    if o.is_none() {
        return Ok(info);
    }
    for (k, v) in o.cast::<PyDict>()?.iter() {
        let tag: f64 = v.get_item(0)?.extract()?;
        info.insert(k.extract()?, (tag, pose_of(&v.get_item(1)?)?));
    }
    Ok(info)
}

/// (result, note, info) as Python's tuple.
pub fn answer_py<'py>(py: Python<'py>, a: &Answer) -> PyResult<Bound<'py, PyTuple>> {
    let (r, note, info) = a;
    PyTuple::new(
        py,
        [
            Py::new(py, PyPlaceResult::from_rust(py, r)?)?
                .into_any()
                .into_bound(py),
            note.clone().into_pyobject(py)?.into_any(),
            info_py(py, info)?.into_any(),
        ],
    )
}

/// Python's (result, note, info) as an answer.
pub fn answer_of(o: &Bound<'_, PyAny>) -> PyResult<Answer> {
    let r = result_of(&o.get_item(0)?)?;
    let note: Option<String> = o.get_item(1)?.extract()?;
    let info = info_of(&o.get_item(2)?)?;
    Ok((r, note, info))
}

/// A request's placed stretches [(PlaceDB arrays, T)] from Python.
pub fn extras_of(o: &Bound<'_, PyAny>) -> PyResult<Extras> {
    o.try_iter()?
        .map(|e| {
            let e = e?;
            let (a, t) = (e.get_item(0)?, e.get_item(1)?);
            let mut arrays = Vec::new();
            for k in a.call_method0("keys")?.try_iter()? {
                let k: String = k?.extract()?;
                arrays.push((k.clone(), nd_of(&a.get_item(&k)?)?));
            }
            Ok((arrays, pose_of(&t)?))
        })
        .collect()
}

/// Extras as Python's [(dict of arrays, T)].
pub fn extras_py<'py>(py: Python<'py>, x: &Extras) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    let l = pyo3::types::PyList::empty(py);
    for (arrays, t) in x {
        let d = PyDict::new(py);
        for (k, v) in arrays {
            d.set_item(k, nd_py(py, v)?)?;
        }
        l.append((d, tuple3(*t)))?;
    }
    Ok(l)
}

fn result_rust(o: &Bound<'_, PyAny>) -> PyResult<PlaceResult> {
    result_of(o)
}

/// The relocalisation the shadow runs on a reference PlaceDB: georeloc when asked and possible, else the ORB
/// votes. -> (PlaceResult, note or None).
#[pyfunction]
fn relocalise_reference(
    py: Python<'_>,
    r#ref: &Bound<'_, PyPlaceDB>,
    views: &Bound<'_, PyAny>,
    camera: Option<&Bound<'_, PyAny>>,
    use_geo: bool,
) -> PyResult<(PyPlaceResult, Option<String>)> {
    let vs = views_rust(views)?;
    let cam = some(camera).map(camera_rust).transpose()?;
    let (r, note) = r#ref
        .get()
        .with(py, |d| {
            rw::relocalise_reference(d, &vs, cam.as_ref(), use_geo, &Relocalisers::default())
        })?
        .map_err(PyRuntimeError::new_err)?;
    Ok((PyPlaceResult::from_rust(py, &r)?, note))
}

/// {entry: (tag, pose)} of the map images a result's votes name.
#[pyfunction]
fn entries_info<'py>(
    py: Python<'py>,
    r#ref: &Bound<'py, PyPlaceDB>,
    result: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let r = result_rust(result)?;
    let info = r#ref
        .get()
        .with(py, |d| rw::entries_info(d, &r))?
        .map_err(PyIndexError::new_err)?;
    info_py(py, &info)
}

/// The relocalisation worker. map_path: the saved map (or None / missing: this run's stretches only).
#[pyclass(name = "RelocWorker", module = "navette.runtime.reloc_worker")]
pub struct PyRelocWorker {
    inner: std::sync::Mutex<RelocWorker>,
    #[pyo3(get)]
    args: Py<PyAny>,
    #[pyo3(get)]
    log: Py<PyAny>,
}

fn opt_path(o: Option<&Bound<'_, PyAny>>) -> PyResult<Option<PathBuf>> {
    some(o).map(|p| path_of(p).map(PathBuf::from)).transpose()
}

fn lock(m: &std::sync::Mutex<RelocWorker>) -> std::sync::MutexGuard<'_, RelocWorker> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl PyRelocWorker {
    /// f on the worker, its lock taken without the GIL (a request holds it while it runs, and logs).
    fn with<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut RelocWorker) -> R + Send) -> R {
        let m = &self.inner;
        py.detach(|| f(&mut lock(m)))
    }
}

#[pymethods]
impl PyRelocWorker {
    #[new]
    #[pyo3(signature = (map_path, vocab_path, calib_path, log=None))]
    fn new(
        py: Python<'_>,
        map_path: Option<&Bound<'_, PyAny>>,
        vocab_path: &Bound<'_, PyAny>,
        calib_path: Option<&Bound<'_, PyAny>>,
        log: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let log_obj = match log {
            Some(l) if !l.is_none() => l.clone(),
            _ => py.import("builtins")?.getattr("print")?,
        };
        let paths = WorkerPaths {
            map: opt_path(map_path)?,
            vocab: PathBuf::from(path_of(vocab_path)?),
            calib: opt_path(calib_path)?,
        };
        let args = PyTuple::new(
            py,
            [
                map_path.map_or_else(|| py.None().into_bound(py), |p| p.clone()),
                vocab_path.clone(),
                calib_path.map_or_else(|| py.None().into_bound(py), |p| p.clone()),
            ],
        )?;
        let rlog = py_log(&log_obj, None);
        let inner = py.detach(|| RelocWorker::new(paths, rlog));
        Ok(Self {
            inner: std::sync::Mutex::new(inner),
            args: args.into_any().unbind(),
            log: log_obj.unbind(),
        })
    }

    /// (PlaceResult, note, {entry: (tag, pose)}) of one relocalisation, or raises RuntimeError (the worker
    /// died or did not answer in time: it is restarted for the next request).
    #[pyo3(signature = (views, extras, use_geo, timeout_s=rw::REQUEST_TIMEOUT_S))]
    fn relocalise<'py>(
        &mut self,
        py: Python<'py>,
        views: &Bound<'py, PyAny>,
        extras: &Bound<'py, PyAny>,
        use_geo: bool,
        timeout_s: f64,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let vs = views_rust(views)?;
        let ex = extras_of(extras)?;
        let w = &self.inner;
        let a = py
            .detach(|| lock(w).relocalise_timeout(&vs, ex, use_geo, timeout_s))
            .map_err(PyRuntimeError::new_err)?;
        answer_py(py, &a)
    }

    fn close(&self, py: Python<'_>) {
        let w = &self.inner;
        py.detach(|| lock(w).close());
    }

    /// The answer to the "ready" message was seen.
    #[getter]
    fn ready(&self, py: Python<'_>) -> bool {
        self.with(py, |w| w.ready)
    }

    /// A worker thread is held, alive or not (Python: `proc is not None`).
    fn has_proc(&self, py: Python<'_>) -> bool {
        self.with(py, |w| w.has_proc())
    }

    /// The worker thread is running.
    fn alive(&self, py: Python<'_>) -> bool {
        self.with(py, |w| w.alive())
    }

    /// The worker's priority once it set it (Python: `os.getpriority(PRIO_PROCESS, proc.pid)`), else None.
    fn nice(&self, py: Python<'_>) -> Option<i32> {
        self.with(py, |w| w.nice())
    }

    /// Tests: the worker thread ends now, as a killed process.
    fn kill_for_test(&self, py: Python<'_>) {
        let w = &self.inner;
        py.detach(|| lock(w).kill_for_test());
    }

    /// Tests: the worker stops answering for s seconds, as a SIGSTOPped process.
    fn stall_for_test(&self, py: Python<'_>, s: f64) {
        let d = Duration::from_secs_f64(s.max(0.0));
        self.with(py, move |w| w.stall_for_test(d));
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("REQUEST_TIMEOUT_S", rw::REQUEST_TIMEOUT_S)?;
    m.add("NICE", rw::NICE)?;
    m.add_function(wrap_pyfunction!(relocalise_reference, m)?)?;
    m.add_function(wrap_pyfunction!(entries_info, m)?)?;
    m.add_class::<PyRelocWorker>()?;
    Ok(())
}
