//! `navette.runtime.replay`: a recorded run through the navigator again, over navette_runtime::replay. The
//! adapter's replay robot (its Python Camera / Imu / Base reading the run folder) drives the Rust replay; the
//! live.mp4 is drawn by the Python module (OpenCV, preview.py) from the `on_step` callback.

use std::path::Path;
use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use navette_runtime::interfaces::Frame;
use navette_runtime::nav_loop::{Nav, NavOut};
use navette_runtime::replay::{self as rr, ReplayNavigator};

use super::config::PyConfig;
use super::nav_loop::{make_up_filter as make_filter, robot_from_py, run_err, PyLoopNavOut};
use super::wrappers::{nav_from_py, nav_py_object, Ctx, ObjNav};
use super::{locked, py_log};

fn path(o: &Bound<'_, PyAny>) -> PyResult<String> {
    o.py().import("os")?.call_method1("fspath", (o,))?.extract()
}

/// A robot run's steps.csv -> {frame: (navigator run id, v_prev the robot passed, state, (v_req, w_req), mode)},
/// or None (not a robot run).
#[pyfunction]
fn robot_steps(py: Python<'_>, run_dir: &Bound<'_, PyAny>) -> PyResult<Option<Py<PyDict>>> {
    let p = path(run_dir)?;
    let Some(m) = rr::robot_steps(Path::new(&p)).map_err(|e| run_err(py, e))? else {
        return Ok(None);
    };
    let d = PyDict::new(py);
    let mut keys: Vec<_> = m.keys().copied().collect();
    keys.sort_unstable();
    for k in keys {
        let (run, v_prev, state, req, mode) = &m[&k];
        d.set_item(k, (*run, *v_prev, state.as_str(), *req, mode.as_deref()))?;
    }
    Ok(Some(d.unbind()))
}

/// The "args" of a run's meta.json ({} if none); behaviour "v3" (the prototype's) is "explore".
#[pyfunction]
fn run_args<'py>(py: Python<'py>, run_dir: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let p = path(run_dir)?;
    let a = rr::run_args(Path::new(&p)).map_err(|e| run_err(py, e))?;
    let text = serde_json::Value::Object(a).to_string();
    py.import("json")?.call_method1("loads", (text,))
}

/// The replay; make_navigator(behaviour, forward_v, odometry) -> navigator; on_step(frame, floor, out, cam_h,
/// pitch, nav, pose, scan) after each step (the Python module's live.mp4). Returns the steps.csv rows.
#[pyfunction]
#[pyo3(signature = (robot, cfg, run_dir, out_dir, make_navigator, make_up_filter, log=None, on_step=None))]
#[allow(clippy::too_many_arguments)]
fn replay<'py>(
    py: Python<'py>,
    robot: &Bound<'py, PyAny>,
    cfg: &Bound<'py, PyConfig>,
    run_dir: &Bound<'py, PyAny>,
    out_dir: &Bound<'py, PyAny>,
    make_navigator: &Bound<'py, PyAny>,
    make_up_filter: &Bound<'py, PyAny>,
    log: Option<&Bound<'py, PyAny>>,
    on_step: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let ctx = Ctx::default();
    let errs = ctx.errs.clone();
    let print = py.import("builtins")?.getattr("print")?;
    let rlog = py_log(&log.cloned().unwrap_or(print), Some(errs.clone()));
    let rcfg = cfg.get().to_rust(py)?;
    let (run_dir, out_dir) = (path(run_dir)?, path(out_dir)?);
    let (mut robot_r, _) = robot_from_py(robot, &ctx, true)?;
    let mn = make_navigator.clone().unbind();
    let nerrs = errs.clone();
    let make_uf = make_filter(py, make_up_filter, errs.clone(), Arc::new(Mutex::new(None)))?;
    let on_step = on_step.filter(|f| !f.is_none()).map(|f| f.clone().unbind());
    let ctx2 = ctx.clone();
    let shape: (usize, usize) = robot.getattr("camera")?.getattr("mask_shape")?.extract()?;
    let mut step_cb = move |frame: &Frame,
                            floor: &[bool],
                            out: &NavOut,
                            cam_h: f64,
                            pitch: f64,
                            nav: &dyn Nav,
                            pose: [f64; 3],
                            scan: &navette_core::scan::Scan| {
        let Some(f) = &on_step else { return };
        if ctx2.errs.poisoned() {
            return;
        }
        Python::attach(|py| {
            let r = (|| -> PyResult<()> {
                let pf = match ctx2.frame_obj(py, frame.index) {
                    Some(p) => p,
                    None => return Ok(()),
                };
                let fl = PyArray1::from_slice(py, floor).reshape([shape.0, shape.1])?;
                let o = Py::new(py, PyLoopNavOut::from(out))?;
                let n = nav_py_object(py, nav).unwrap_or_else(|| py.None());
                let s = Py::new(py, crate::scan::PyScan::from_core(py, scan))?;
                f.call1(py, (pf, fl, o, cam_h, pitch, n, PyTuple::new(py, pose)?, s))?;
                Ok(())
            })();
            if let Err(e) = r {
                ctx2.errs.set(e);
            }
        })
    };
    let r = py.detach(move || {
        let make_nav: ReplayNavigator =
            Box::new(move |b: &str, forward_v: f64, odometry: bool| -> Box<dyn Nav> {
                Python::attach(|py| match mn.call1(py, (b, forward_v, odometry)) {
                    Ok(n) => nav_from_py(n.bind(py), nerrs.clone()),
                    Err(e) => {
                        nerrs.set(e);
                        Box::new(ObjNav::new(&py.None().into_bound(py), nerrs.clone()))
                    }
                })
            });
        rr::replay_with(
            &mut robot_r,
            &rcfg,
            Path::new(&run_dir),
            Path::new(&out_dir),
            make_nav,
            make_uf,
            &rlog,
            Some(&mut step_cb),
        )
    });
    if let Some(e) = errs.take() {
        return Err(e);
    }
    let rows = r.map_err(|e| run_err(py, e))?;
    let out = PyList::empty(py);
    for row in rows {
        let l = PyList::empty(py);
        for (k, c) in row.into_iter().enumerate() {
            if k == 1 {
                // the frame index: an int, as Python's step_row
                l.append(
                    c.parse::<i64>()
                        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?,
                )?;
            } else {
                l.append(c)?;
            }
        }
        out.append(l)?;
    }
    let _ = locked(&ctx.last_frame).take();
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(robot_steps, m)?)?;
    m.add_function(wrap_pyfunction!(run_args, m)?)?;
    m.add_function(wrap_pyfunction!(replay, m)?)?;
    Ok(())
}
