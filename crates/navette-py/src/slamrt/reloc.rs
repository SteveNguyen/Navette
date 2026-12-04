//! `navette.slam.reloc`: floor-scan refinement of a relocalisation (navette_runtime::slam::reloc).

use pyo3::prelude::*;

use navette_runtime::slam::reloc::{self as r, RelocParams, RelocResult};

use super::conv::{dataclass, err, params_conv, pose_of, rows_any, rows_py, submaps_of, tuple3};

dataclass! {
    /// The loop-closure checks and the local() window (reloc.py RelocParams; defaults: navette_runtime's).
    #[derive(Clone)]
    pub struct PyRelocParams as "RelocParams" in "navette.slam.reloc" (py) {
        min_score: f64 = RelocParams::default().min_score,
        min_observed_frac: f64 = RelocParams::default().min_observed_frac,
        min_observed_points: usize = RelocParams::default().min_observed_points,
        max_cond_m: f64 = RelocParams::default().max_cond_m,
        max_cond_deg: f64 = RelocParams::default().max_cond_deg,
        local_xy_m: f64 = RelocParams::default().local_xy_m,
        local_th_deg: f64 = RelocParams::default().local_th_deg,
        match_res: f64 = RelocParams::default().match_res,
        match_sigma: f64 = RelocParams::default().match_sigma,
    }
}

params_conv!(PyRelocParams, RelocParams;
    min_score, min_observed_frac, min_observed_points, max_cond_m, max_cond_deg, local_xy_m, local_th_deg,
    match_res, match_sigma);

dataclass! {
    pub struct PyRelocResult as "RelocResult" in "navette.slam.reloc" (py) {
        accepted: bool,
        reason: String,
        pose: Option<(f64, f64, f64)> = None,
        score: f64 = 0.0,
        n: usize = 0,
        n_obs: usize = 0,
        sigma_xy: f64 = f64::NAN,
        sigma_th: f64 = f64::NAN,
    }
}

impl PyRelocResult {
    pub fn from_rust(x: &RelocResult) -> Self {
        Self {
            accepted: x.accepted,
            reason: x.reason.clone(),
            pose: x.pose.map(tuple3),
            score: x.score,
            n: x.n,
            n_obs: x.n_obs,
            sigma_xy: x.sigma_xy,
            sigma_th: x.sigma_th,
        }
    }
}

/// (obstacle points (N, 2), observed cell centres (M, 2)) of closed submaps in the map frame; poses[k]: the
/// map pose of submaps[k]'s anchor.
#[pyfunction]
fn map_layers<'py>(
    py: Python<'py>,
    submaps: &Bound<'py, PyAny>,
    poses: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let subs = submaps_of(submaps)?;
    let (p, o) = r::map_layers(&subs, rows_any::<3>(poses)?);
    Ok((rows_py(py, &p)?, rows_py(py, &o)?))
}

/// The query points (anchor frame) matched in one window around guess (map pose), with the loop-closure
/// checks (see reloc.py).
#[pyfunction]
#[pyo3(signature = (map_points, map_observed, query, guess, params=None, floor_at_guess=false))]
fn local(
    py: Python<'_>,
    map_points: &Bound<'_, PyAny>,
    map_observed: &Bound<'_, PyAny>,
    query: &Bound<'_, PyAny>,
    guess: &Bound<'_, PyAny>,
    params: Option<&Bound<'_, PyAny>>,
    floor_at_guess: bool,
) -> PyResult<PyRelocResult> {
    let p = PyRelocParams::rust_of(params)?;
    let (mp, mo, q, g) = (
        rows_any(map_points)?,
        rows_any(map_observed)?,
        rows_any(query)?,
        pose_of(guess)?,
    );
    let res = py
        .detach(|| r::local(&mp, &mo, &q, g, Some(&p), floor_at_guess))
        .map_err(err)?;
    Ok(PyRelocResult::from_rust(&res))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRelocParams>()?;
    m.add_class::<PyRelocResult>()?;
    m.add_function(wrap_pyfunction!(map_layers, m)?)?;
    m.add_function(wrap_pyfunction!(local, m)?)?;
    Ok(())
}
