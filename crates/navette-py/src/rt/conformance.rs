//! `navette.testing.conformance`: the conformance checks of navette_runtime::testing::conformance on a Python
//! adapter. The Python module (python/navette/testing/conformance.py) checks the Python types first (what the
//! Rust wrappers cannot see: a float that is an int, a mask that is not C-contiguous), with Python's messages,
//! then calls these. A failed check raises AssertionError with the Rust check's message (the same as
//! Python's); an exception the adapter raised is raised as is.
//!
//! **check_base MOVES THE ROBOT** on a real base.

use std::sync::Arc;

use pyo3::exceptions::PyAssertionError;
use pyo3::prelude::*;

use navette_runtime::clock::Clock;
use navette_runtime::testing::conformance::{self as rc, BaseCheck, CameraCheck, Timebase};

use super::wrappers::{Ctx, PyBase, PyCamera, PyImu};
use super::{py_clock, ErrSlot};

/// The time base of a check: Python's clock and sleep (time.sleep: Rust's, without the GIL).
fn timebase(
    py: Python<'_>,
    clock: Option<&Bound<'_, PyAny>>,
    sleep: Option<&Bound<'_, PyAny>>,
    errs: &ErrSlot,
) -> PyResult<Timebase> {
    let clock: Clock = match clock {
        Some(c) => py_clock(c)?,
        None => navette_runtime::clock::system(),
    };
    let time_sleep = py.import("time")?.getattr("sleep")?;
    let sleep: Arc<dyn Fn(f64) + Send + Sync> = match sleep {
        Some(s) if !s.is(&time_sleep) => {
            let f = s.clone().unbind();
            let errs = errs.clone();
            Arc::new(move |dt: f64| {
                Python::attach(|py| {
                    if let Err(e) = f.call1(py, (dt,)) {
                        errs.set(e);
                    }
                })
            })
        }
        _ => Timebase::system().sleep,
    };
    Ok(Timebase { clock, sleep })
}

/// The check's result: the adapter's exception first, then the check's failure.
fn result(errs: &ErrSlot, other: Option<PyErr>, r: Result<(), String>) -> PyResult<()> {
    if let Some(e) = errs.take() {
        return Err(e);
    }
    if let Some(e) = other {
        return Err(e);
    }
    r.map_err(PyAssertionError::new_err)
}

/// Rays and mask shape; n_frames frames: capture times on the clock and strictly increasing, indices
/// increasing, a proper camera pose within the mounting limits of the Camera contract, a bool mask.
#[pyfunction]
#[pyo3(signature = (camera, n_frames=5, timeout_s=10.0, max_yaw_deg=navette_runtime::interfaces::MAX_CAMERA_YAW_DEG,
                    max_offset_m=0.05, clock=None, sleep=None))]
#[allow(clippy::too_many_arguments)]
fn check_camera(
    py: Python<'_>,
    camera: &Bound<'_, PyAny>,
    n_frames: usize,
    timeout_s: f64,
    max_yaw_deg: f64,
    max_offset_m: f64,
    clock: Option<&Bound<'_, PyAny>>,
    sleep: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let ctx = Ctx::default();
    let tb = timebase(py, clock, sleep, &ctx.errs)?;
    let mut cam = PyCamera::new(camera, ctx.clone(), false)?;
    let p = CameraCheck {
        n_frames,
        timeout_s,
        max_yaw_deg,
        max_offset_m,
    };
    let r = py.detach(|| rc::check_camera(&mut cam, &p, &tb));
    result(&ctx.errs, None, r)
}

/// Robot standing still for duration_s: samples arrive, each once, on the clock, acc ~9.81 m/s^2 pointing up,
/// gyro ~0. up_c: the expected 'up' in the camera frame, if known.
#[pyfunction]
#[pyo3(signature = (imu, up_c=None, duration_s=0.5, clock=None, sleep=None))]
fn check_imu(
    py: Python<'_>,
    imu: &Bound<'_, PyAny>,
    up_c: Option<&Bound<'_, PyAny>>,
    duration_s: f64,
    clock: Option<&Bound<'_, PyAny>>,
    sleep: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let errs = ErrSlot::default();
    let tb = timebase(py, clock, sleep, &errs)?;
    let up = match up_c {
        Some(u) if !u.is_none() => {
            let v: Vec<f64> = py
                .import("numpy")?
                .call_method1("asarray", (u, "float64"))?
                .call_method0("ravel")?
                .extract()?;
            if v.len() != 3 {
                return Err(PyAssertionError::new_err("up_c: expected a 3-vector"));
            }
            Some([v[0], v[1], v[2]])
        }
        _ => None,
    };
    let mut w = PyImu::new(imu, errs.clone());
    let r = py.detach(|| rc::check_imu(&mut w, up, duration_s, &tb));
    result(&errs, None, r)
}

/// ROBOT MOTION on a real base: see navette_runtime::testing::conformance::check_base.
#[pyfunction]
#[pyo3(signature = (base, v=0.1, w=0.3, drive_s=1.0, deadman_s=1.0, stop_s=0.3, start_timeout_s=10.0,
                    inject_fault=None, clock=None, sleep=None))]
#[allow(clippy::too_many_arguments)]
fn check_base(
    py: Python<'_>,
    base: &Bound<'_, PyAny>,
    v: f64,
    w: f64,
    drive_s: f64,
    deadman_s: f64,
    stop_s: f64,
    start_timeout_s: f64,
    inject_fault: Option<&Bound<'_, PyAny>>,
    clock: Option<&Bound<'_, PyAny>>,
    sleep: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let errs = ErrSlot::default();
    let tb = timebase(py, clock, sleep, &errs)?;
    let b = PyBase::new(base, errs.clone());
    let p = BaseCheck {
        v,
        w,
        drive_s,
        deadman_s,
        stop_s,
        start_timeout_s,
    };
    let inject = inject_fault.filter(|f| !f.is_none()).map(|f| {
        let f = f.clone().unbind();
        let errs = errs.clone();
        move || {
            Python::attach(|py| {
                if let Err(e) = f.call0(py) {
                    errs.set(e);
                }
            })
        }
    });
    let r = py.detach(|| rc::check_base(&b, &p, inject.as_ref().map(|f| f as &dyn Fn()), &tb));
    result(&errs, b.take_other(), r)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(check_camera, m)?)?;
    m.add_function(wrap_pyfunction!(check_imu, m)?)?;
    m.add_function(wrap_pyfunction!(check_base, m)?)?;
    m.add("conformance_PERIOD_S", rc::PERIOD_S)?;
    m.add("conformance_STILL_WINDOW_S", rc::STILL_WINDOW_S)?;
    m.add("conformance_STILL_RAD", rc::STILL_RAD)?;
    Ok(())
}
