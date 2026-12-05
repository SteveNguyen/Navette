//! `navette.slam.extract`: a SLAM Sequence from a recorded run (navette_runtime::slam::extract), the adapter's
//! replay robot and the up filter wrapped as navette.runtime.replay's binding wraps them.

use std::path::Path;
use std::sync::{Arc, Mutex};

use pyo3::prelude::*;

use navette_runtime::slam::extract as ex;

use super::conv::path_of;
use super::data::PySequence;
use crate::rt::config::PyConfig;
use crate::rt::nav_loop::{make_up_filter as make_filter, robot_from_py, run_err};
use crate::rt::py_log;
use crate::rt::wrappers::Ctx;

/// Sequence of a replayed run. robot: the adapter's open_replay(cfg, run_dir); make_up_filter: None is
/// navette.runtime.loop.default_up_filter.
#[pyfunction]
#[pyo3(signature = (robot, cfg, run_dir, make_up_filter=None, log=None))]
fn extract(
    py: Python<'_>,
    robot: &Bound<'_, PyAny>,
    cfg: &Bound<'_, PyConfig>,
    run_dir: &Bound<'_, PyAny>,
    make_up_filter: Option<&Bound<'_, PyAny>>,
    log: Option<&Bound<'_, PyAny>>,
) -> PyResult<PySequence> {
    let ctx = Ctx::default();
    let errs = ctx.errs.clone();
    let log = match log.filter(|l| !l.is_none()) {
        Some(l) => l.clone(),
        None => py.import("builtins")?.getattr("print")?,
    };
    let rlog = py_log(&log, Some(errs.clone()));
    let rcfg = cfg.get().to_rust(py)?;
    let run_dir = path_of(run_dir)?;
    let (mut robot_r, _) = robot_from_py(robot, &ctx, true)?;
    let uf = match make_up_filter.filter(|f| !f.is_none()) {
        Some(f) => f.clone(),
        None => py
            .import("navette._core")?
            .getattr("_rt")?
            .getattr("default_up_filter")?,
    };
    let make_uf = make_filter(py, &uf, errs.clone(), Arc::new(Mutex::new(None)))?;
    let r = py.detach(move || ex::extract(&mut robot_r, &rcfg, Path::new(&run_dir), make_uf, &rlog));
    if let Some(e) = errs.take() {
        return Err(e);
    }
    let seq = r.map_err(|e| run_err(py, e))?;
    PySequence::from_rust(py, &seq, None)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(extract, m)?)?;
    Ok(())
}
