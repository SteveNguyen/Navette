//! `navette._core._rt.Runtime`: navette_runtime::runtime (the loop on a robot in its own thread, controlled
//! as the status page does) for a Python caller. There was no Python counterpart (cli.py's run_robot, with
//! the page served by uvicorn, stays Python): this is the embedding API a daemon uses, bound as is.
//!
//! ```text
//! h = Runtime.spawn(robot, cfg, out)       # the loop in its perception thread, nothing moves
//! h.control("start")                       # POST /api/start   -> {"ok": ..., "status": ..., "code": ...}
//! h.poll()                                 # GET /api/status   (the page dead-man's heartbeat)
//! h.control("stop")
//! h.shutdown()                             # stop, park, close
//! ```

use std::path::PathBuf;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use navette_runtime::runtime::{self as rr, Control, Options, Record, RuntimeHandle};

use super::config::PyConfig;
use super::nav_loop::{robot_from_py, run_err};
use super::wrappers::Ctx;
use super::{py_log, ErrSlot};

fn runtime_err(py: Python<'_>, e: rr::RuntimeError) -> PyErr {
    match e {
        rr::RuntimeError::Config(m) => PyValueError::new_err(m),
        rr::RuntimeError::Io(e) => pyo3::exceptions::PyOSError::new_err(e.to_string()),
        rr::RuntimeError::Run(e) => run_err(py, e),
        rr::RuntimeError::Panic(m) => PyRuntimeError::new_err(format!("perception thread panicked: {m}")),
    }
}

fn json_to_py<'py>(py: Python<'py>, v: &rr::StatusReply) -> PyResult<Bound<'py, PyAny>> {
    let text = serde_json::to_string(v).map_err(|e| PyValueError::new_err(e.to_string()))?;
    py.import("json")?.call_method1("loads", (text,))
}

/// The running loop (navette_runtime::runtime::RuntimeHandle).
#[pyclass(name = "Runtime", module = "navette.runtime", frozen)]
pub struct PyRuntime {
    handle: RuntimeHandle,
    errs: ErrSlot,
}

#[pymethods]
impl PyRuntime {
    /// The loop on `robot` (a navette.interfaces.Robot, already open) in a perception thread, a run folder
    /// `<out>/<YYYYmmdd-HHMMSS>/`; returns once the controller exists (IDLE: nothing moves before a START).
    /// The options are cli.py's (record: "all" or "keyframes"). The robot is closed at shutdown.
    #[staticmethod]
    #[pyo3(signature = (robot, cfg, out, behaviour=None, forward_v=None, session=None, record="all",
                        dry_run=false, no_base=false, v_max=None, w_max=None, stale_s=None, port=None,
                        page_timeout_s=None, log=None))]
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        py: Python<'_>,
        robot: &Bound<'_, PyAny>,
        cfg: &Bound<'_, PyConfig>,
        out: &Bound<'_, PyAny>,
        behaviour: Option<String>,
        forward_v: Option<f64>,
        session: Option<String>,
        record: &str,
        dry_run: bool,
        no_base: bool,
        v_max: Option<f64>,
        w_max: Option<f64>,
        stale_s: Option<f64>,
        port: Option<i64>,
        page_timeout_s: Option<f64>,
        log: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let record = match record {
            "all" => Record::All,
            "keyframes" => Record::Keyframes,
            r => {
                return Err(PyValueError::new_err(format!(
                    "record: {r:?}, expected 'all' or 'keyframes'"
                )))
            }
        };
        let out: String = py.import("os")?.call_method1("fspath", (out,))?.extract()?;
        let ctx = Ctx::default();
        let errs = ctx.errs.clone();
        let mut options = Options::new(PathBuf::from(out));
        options.behaviour = behaviour;
        options.forward_v = forward_v;
        options.session = session;
        options.record = record;
        options.dry_run = dry_run;
        options.no_base = no_base;
        options.v_max = v_max;
        options.w_max = w_max;
        options.stale_s = stale_s;
        options.port = port;
        options.page_timeout_s = page_timeout_s;
        options.log = log.map(|l| py_log(l, Some(errs.clone())));
        let mut rcfg = cfg.get().to_rust(py)?;
        rr::apply_overrides(&mut rcfg, &options).map_err(|e| PyValueError::new_err(e.0))?;
        let (robot_r, _) = robot_from_py(robot, &ctx, false)?;
        let r = py.detach(move || rr::Runtime::spawn(robot_r, &rcfg, options));
        if let Some(e) = errs.take() {
            return Err(e);
        }
        Ok(Self {
            handle: r.map_err(|e| runtime_err(py, e))?,
            errs,
        })
    }

    /// The page's POSTs: "start" (mode=None: the current one), "stop", "goal" (x, y, theta), "teleop" (v, w).
    /// -> {"ok": bool, "status": str, "code": the HTTP status page.py answers}.
    #[pyo3(signature = (what, mode=None, x=0.0, y=0.0, theta=0.0, v=0.0, w=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn control<'py>(
        &self,
        py: Python<'py>,
        what: &str,
        mode: Option<String>,
        x: f64,
        y: f64,
        theta: f64,
        v: f64,
        w: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let c = match what {
            "start" => Control::Start { mode },
            "stop" => Control::Stop,
            "goal" => Control::Goal { x, y, theta },
            "teleop" => Control::Teleop { v, w },
            o => {
                return Err(PyValueError::new_err(format!(
                    "control: {o:?}, expected 'start', 'stop', 'goal' or 'teleop'"
                )))
            }
        };
        let r = py.detach(|| self.handle.control(c));
        let d = PyDict::new(py);
        d.set_item("ok", r.ok)?;
        d.set_item("status", r.status)?;
        d.set_item("code", r.code)?;
        Ok(d)
    }

    /// GET /api/status: the controller's snapshot and the loop's status; a heartbeat of the page dead-man.
    fn poll<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let s = py.detach(|| self.handle.poll());
        json_to_py(py, &s)
    }

    /// The status, without counting as a heartbeat.
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let s = py.detach(|| self.handle.snapshot());
        json_to_py(py, &s)
    }

    /// The run folder.
    #[getter]
    fn out_dir(&self) -> String {
        self.handle.out_dir().display().to_string()
    }

    /// The perception thread has ended (camera end, error).
    #[getter]
    fn finished(&self) -> bool {
        self.handle.finished()
    }

    /// Stop the run: the loop stops the base, waits for it to park, writes meta.json, closes the robot. Raises
    /// what ended the run badly (an exception of the robot's Python code first).
    fn shutdown(&self, py: Python<'_>) -> PyResult<()> {
        let r = py.detach(|| self.handle.shutdown());
        if let Some(e) = self.errs.take() {
            return Err(e);
        }
        r.map_err(|e| runtime_err(py, e))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRuntime>()?;
    Ok(())
}
