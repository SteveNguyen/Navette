//! Bindings of navette-runtime (the Python module `navette._core._rt`): the runtime's interfaces, config,
//! loop, controller and helpers, and the wrappers that let a Python robot adapter (the `navette.interfaces`
//! contract) drive the Rust runtime. `python/navette/{config,interfaces,rays}.py`, `python/navette/runtime/*`
//! and `python/navette/testing/*` re-export from here.
//!
//! Threads and the GIL: a Rust call that can take long (the loop, the replay, a controller call that reaches
//! the base) runs without the GIL (`py.detach`); the wrappers take it back (`Python::attach`) to call the
//! Python objects. A Rust lock that is also held while Rust calls Python (the controller's, the status's) is
//! only ever taken without the GIL, or a Python caller and the Rust thread would wait for each other.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use pyo3::prelude::*;
use pyo3::types::PyCFunction;

use navette_runtime::clock::{self, Clock};

pub mod config;
pub mod conformance;
pub mod controller;
pub mod fakes;
pub mod helpers;
pub mod interfaces;
pub mod nav_loop;
pub mod replay;
pub mod runtime;
pub mod wrappers;

pub fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The first Python exception a callback raised while Rust was running: the Rust side ends (the loop stops
/// the base in its finally) and the binding raises it once Rust has returned, as Python would have.
#[derive(Clone, Default)]
pub struct ErrSlot {
    err: Arc<Mutex<Option<PyErr>>>,
    poisoned: Arc<AtomicBool>,
}

impl ErrSlot {
    pub fn set(&self, e: PyErr) {
        let mut g = locked(&self.err);
        if g.is_none() {
            *g = Some(e);
        }
        self.poisoned.store(true, Ordering::SeqCst);
    }
    pub fn poisoned(&self) -> bool {
        self.poisoned.load(Ordering::SeqCst)
    }
    pub fn take(&self) -> Option<PyErr> {
        locked(&self.err).take()
    }
}

/// `obj` is Python's `time.monotonic`.
pub fn is_monotonic(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let m = py.import("time")?.getattr("monotonic")?;
    Ok(obj.is(&m))
}

/// A Python clock (a callable returning seconds) as a Rust one: `time.monotonic` and a ManualClock without
/// the GIL, anything else through Python (NaN if it raises).
pub fn py_clock(obj: &Bound<'_, PyAny>) -> PyResult<Clock> {
    let py = obj.py();
    if let Ok(c) = obj.cast::<fakes::PyManualClock>() {
        return Ok(c.borrow().inner.clock());
    }
    if is_monotonic(py, obj)? {
        return Ok(clock::system());
    }
    let f = obj.clone().unbind();
    Ok(Arc::new(move || {
        Python::attach(|py| match f.call0(py).and_then(|v| v.extract::<f64>(py)) {
            Ok(t) => t,
            Err(e) => {
                e.write_unraisable(py, Some(f.bind(py)));
                f64::NAN
            }
        })
    }))
}

/// A Rust clock as a Python callable (Controller.clock).
pub fn clock_to_py(py: Python<'_>, c: Clock) -> PyResult<Py<PyAny>> {
    let f = PyCFunction::new_closure(py, None, None, move |_args, _kw| -> PyResult<f64> { Ok(c()) })?;
    Ok(f.into_any().unbind())
}

/// A Python `log(message)` as a Rust one; an exception goes to `errs` (or is reported as unraisable).
pub fn py_log(obj: &Bound<'_, PyAny>, errs: Option<ErrSlot>) -> navette_runtime::controller::Log {
    let f = obj.clone().unbind();
    Arc::new(move |m: &str| {
        Python::attach(|py| {
            if let Err(e) = f.call1(py, (m,)) {
                match &errs {
                    Some(s) => s.set(e),
                    None => e.write_unraisable(py, Some(f.bind(py))),
                }
            }
        })
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    interfaces::register(m)?;
    config::register(m)?;
    helpers::register(m)?;
    controller::register(m)?;
    nav_loop::register(m)?;
    replay::register(m)?;
    runtime::register(m)?;
    fakes::register(m)?;
    conformance::register(m)?;
    Ok(())
}
