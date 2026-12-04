//! `navette.runtime.controller`: the Controller (state machine between the navigator's outputs and the base)
//! and the command thread, over navette_runtime::controller.
//!
//! Every method runs without the GIL (the controller's lock is held while it calls the base, which takes the
//! GIL for a Python base). Differences: an exception from a Python base that is not a BaseError, in start()
//! or stop(), halts the controller (Rust handles it as tick() does) and is raised again here, where Python
//! raised it without halting.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use navette_runtime::controller::{self as rc, Controller, ControllerParams};
use navette_runtime::interfaces::Base;

use super::nav_loop::nav_out_any;
use super::wrappers::PyBase;
use super::{py_clock, py_log, ErrSlot};

/// The controller of a run or of a test: the Rust controller, the Python base (if any) and its clock.
#[pyclass(name = "Controller", module = "navette.runtime.controller", frozen)]
pub struct PyController {
    pub inner: Arc<Controller>,
    base: Option<Arc<PyBase>>,
    base_obj: Py<PyAny>,
    clock: Py<PyAny>,
}

impl PyController {
    pub fn wrap(
        py: Python<'_>,
        inner: Arc<Controller>,
        base: Option<Arc<PyBase>>,
        base_obj: Py<PyAny>,
    ) -> PyResult<Self> {
        let clock = py.import("time")?.getattr("monotonic")?.unbind();
        Ok(Self {
            inner,
            base,
            base_obj,
            clock,
        })
    }

    /// Forget an exception left by an earlier base call: in a run the Rust command thread ticks (not
    /// PyController.tick, which clears it), and START / STOP must raise only what their own call raised
    /// (Python's controller logged a tick's exception, halted and forgot it).
    fn clear_other(&self) {
        if let Some(b) = &self.base {
            b.take_other();
        }
    }

    fn raise_other(&self) -> PyResult<()> {
        match self.base.as_ref().and_then(|b| b.take_other()) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// A snapshot as Python's dict.
pub fn snapshot_dict<'py>(py: Python<'py>, s: &rc::Snapshot) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("state", s.state.as_str())?;
    d.set_item("reason", &s.reason)?;
    d.set_item("v", s.v)?;
    d.set_item("w", s.w)?;
    d.set_item("v_max", s.v_max)?;
    d.set_item("w_max", s.w_max)?;
    d.set_item("dry_run", s.dry_run)?;
    match &s.base {
        None => d.set_item("base", py.None())?,
        Some(b) => {
            let bd = PyDict::new(py);
            bd.set_item("state", &b.state)?;
            bd.set_item("fault", &b.fault)?;
            bd.set_item("low_battery", b.low_battery)?;
            bd.set_item("notice", &b.notice)?;
            d.set_item("base", bd)?;
        }
    }
    d.set_item("notice", &s.notice)?;
    Ok(d)
}

#[pymethods]
impl PyController {
    /// base: navette.interfaces.Base or None (no base: commands are only logged). on_command(t, state, cmd,
    /// v, w, seq, reason): every command (the run's commands.csv). clock: seconds (default time.monotonic).
    #[new]
    #[pyo3(signature = (base, v_max, w_max, dry_run=false, stale_s=0.3, start_timeout_s=10.0, clock=None,
                        on_command=None, log=None, page_timeout_s=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        base: &Bound<'_, PyAny>,
        v_max: f64,
        w_max: f64,
        dry_run: bool,
        stale_s: f64,
        start_timeout_s: f64,
        clock: Option<&Bound<'_, PyAny>>,
        on_command: Option<&Bound<'_, PyAny>>,
        log: Option<&Bound<'_, PyAny>>,
        page_timeout_s: f64,
    ) -> PyResult<Self> {
        let clock_obj = match clock {
            Some(c) => c.clone(),
            None => py.import("time")?.getattr("monotonic")?,
        };
        let print = py.import("builtins")?.getattr("print")?;
        let log = log.cloned().unwrap_or(print);
        let pybase = if base.is_none() {
            None
        } else {
            Some(Arc::new(PyBase::new(base, ErrSlot::default())))
        };
        let on_command: Option<rc::OnCommand> = on_command.map(|f| {
            let f = f.clone().unbind();
            Box::new(move |r: &rc::CommandRecord| {
                Python::attach(|py| {
                    let seq = r
                        .seq
                        .into_pyobject(py)
                        .map(|o| o.into_any().unbind())
                        .unwrap_or_else(|_| py.None());
                    if let Err(e) = f.call1(
                        py,
                        (r.t, r.state.as_str(), r.cmd, r.v, r.w, seq, r.reason.as_str()),
                    ) {
                        e.write_unraisable(py, Some(f.bind(py)));
                    }
                })
            }) as rc::OnCommand
        });
        let p = ControllerParams {
            dry_run,
            stale_s,
            start_timeout_s,
            clock: py_clock(&clock_obj)?,
            on_command,
            log: py_log(&log, None),
            page_timeout_s,
        };
        let b = pybase.clone().map(|b| b as Arc<dyn Base>);
        let inner = py.detach(|| Arc::new(Controller::new(b, v_max, w_max, p)));
        Ok(Self {
            inner,
            base: pybase,
            base_obj: base.clone().unbind(),
            clock: clock_obj.unbind(),
        })
    }

    #[getter]
    fn state(&self, py: Python<'_>) -> &'static str {
        py.detach(|| self.inner.state().as_str())
    }
    #[getter]
    fn reason(&self, py: Python<'_>) -> String {
        py.detach(|| self.inner.reason())
    }
    #[getter]
    fn notice(&self, py: Python<'_>) -> String {
        py.detach(|| self.inner.notice())
    }
    #[setter]
    fn set_notice(&self, py: Python<'_>, notice: String) {
        py.detach(|| self.inner.set_notice(&notice))
    }
    /// (v, w) last sent
    #[getter]
    fn sent(&self, py: Python<'_>) -> (f64, f64) {
        py.detach(|| self.inner.sent())
    }
    /// START count: a navigator output counts for the START it was computed in
    #[getter]
    fn run(&self, py: Python<'_>) -> u64 {
        py.detach(|| self.inner.run())
    }
    #[getter]
    fn v_max(&self) -> f64 {
        self.inner.v_max
    }
    #[getter]
    fn w_max(&self) -> f64 {
        self.inner.w_max
    }
    #[getter]
    fn dry_run(&self) -> bool {
        self.inner.dry_run
    }
    #[getter]
    fn stale_s(&self) -> f64 {
        self.inner.stale_s
    }
    #[getter]
    fn start_timeout_s(&self) -> f64 {
        self.inner.start_timeout_s
    }
    #[getter]
    fn page_timeout_s(&self, py: Python<'_>) -> f64 {
        py.detach(|| self.inner.page_timeout())
    }
    #[setter]
    fn set_page_timeout_s(&self, py: Python<'_>, s: f64) {
        py.detach(|| self.inner.set_page_timeout_s(s))
    }
    #[getter]
    fn base(&self, py: Python<'_>) -> Py<PyAny> {
        self.base_obj.clone_ref(py)
    }
    #[getter]
    fn clock(&self, py: Python<'_>) -> Py<PyAny> {
        self.clock.clone_ref(py)
    }

    /// The navigator's output for the frame captured at t, computed during START number `run`.
    fn set_nav(&self, py: Python<'_>, out: &Bound<'_, PyAny>, t: f64, run: u64) -> PyResult<()> {
        let o = nav_out_any(out)?;
        py.detach(|| self.inner.set_nav(&o, t, run));
        Ok(())
    }

    /// The status page polled: its dead-man heartbeat.
    fn page_alive(&self, py: Python<'_>) {
        py.detach(|| self.inner.page_alive())
    }

    /// START: (ok, message).
    fn start(&self, py: Python<'_>) -> PyResult<(bool, String)> {
        self.clear_other();
        let r = py.detach(|| self.inner.start());
        self.raise_other()?;
        Ok(r)
    }

    /// STOP (page, stop button, exploration finished, exit): Base.stop() now, park once it has stopped.
    #[pyo3(signature = (reason="STOP"))]
    fn stop(&self, py: Python<'_>, reason: &str) -> PyResult<()> {
        self.clear_other();
        py.detach(|| self.inner.stop(reason));
        self.raise_other()
    }

    /// One command period: watchdog, sequencing, command. Never raises.
    fn tick(&self, py: Python<'_>) {
        py.detach(|| self.inner.tick());
        if let Some(b) = &self.base {
            b.take_other(); // handled as a halt, as Python's tick
        }
    }

    /// Status for the page.
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = py.detach(|| self.inner.snapshot());
        snapshot_dict(py, &s)
    }
}

/// The controller's caps on what is sent, keeping the arc (w / v): (v, w).
#[pyfunction]
fn cap_speed(v: f64, w: f64, v_max: f64, w_max: f64) -> (f64, f64) {
    rc::cap_speed(v, w, v_max, w_max)
}

/// Command thread: ctrl.tick() at hz on a fixed schedule (resynced if late, never bursting), until
/// stop_event (a threading.Event) is set. Survives anything.
#[pyfunction]
#[pyo3(signature = (ctrl, stop_event, log=None, hz=20.0))]
fn command_loop(
    py: Python<'_>,
    ctrl: &Bound<'_, PyAny>,
    stop_event: &Bound<'_, PyAny>,
    log: Option<&Bound<'_, PyAny>>,
    hz: f64,
) -> PyResult<()> {
    let period = 1.0 / hz;
    let mono = navette_runtime::clock::monotonic;
    let mut next_t = mono();
    while !stop_event.call_method0("is_set")?.is_truthy()? {
        let r = match ctrl.cast::<PyController>() {
            Ok(c) => {
                c.get().tick(py);
                Ok(())
            }
            Err(_) => ctrl.call_method0("tick").map(|_| ()),
        };
        if let Err(e) = r {
            let m = format!("command loop: {}", e.value(py).repr()?);
            match log {
                Some(l) => {
                    l.call1((m,))?;
                }
                None => println!("{m}"),
            }
        }
        next_t += period;
        let sleep = next_t - mono();
        if sleep > 0.0 {
            stop_event.call_method1("wait", (sleep,))?;
        } else {
            next_t = mono();
        }
    }
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyController>()?;
    m.add_function(wrap_pyfunction!(cap_speed, m)?)?;
    m.add_function(wrap_pyfunction!(command_loop, m)?)?;
    m.add("IDLE", "IDLE")?;
    m.add("STARTING", "STARTING")?;
    m.add("DRIVING", "DRIVING")?;
    m.add("STOPPING", "STOPPING")?;
    m.add("START_RETRY_S", rc::START_RETRY_S)?;
    Ok(())
}
