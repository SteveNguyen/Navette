//! `navette.slam.frontend`: the SLAM front end (navette_runtime::slam::frontend). `SlamFrontEnd` reaches its
//! Rust front end through a [`Backend`]: one it owns (`SlamFrontEnd(params, loops)` from Python), or a shadow
//! chunk's (stage B: `PySlamFrontEnd::shared`). Its `submaps`, `matches`, `odom_edges`, `graph` and `p` are
//! snapshots of the Rust state at the time they are read (Python's were the live lists).

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use navette_runtime::slam::frontend::{self as fe, Match, SlamFrontEnd, SlamParams, Submap};
use navette_runtime::slam::Pose3;

use super::conv::{dataclass, err, params_conv, pose_of, rows_py, scan_of, tuple3, vec_any, Access, Backend};

dataclass! {
    /// Front-end parameters (frontend.py SlamParams; defaults: navette_runtime's, the same values).
    #[derive(Clone)]
    pub struct PySlamParams as "SlamParams" in "navette.slam.frontend" (py) {
        spin_deg: f64 = SlamParams::default().spin_deg,
        spin_max_trans_m: f64 = SlamParams::default().spin_max_trans_m,
        travel_m: f64 = SlamParams::default().travel_m,
        travel_max_s: f64 = SlamParams::default().travel_max_s,
        grid_res: f64 = SlamParams::default().grid_res,
        grid_size_m: f64 = SlamParams::default().grid_size_m,
        grid_max_range_m: Option<f64> = SlamParams::default().grid_max_range_m,
        grid_sigma: Option<f64> = SlamParams::default().grid_sigma,
        points_logodds: f64 = SlamParams::default().points_logodds,
        odom_xy_per_m: f64 = SlamParams::default().odom_xy_per_m,
        odom_xy_min: f64 = SlamParams::default().odom_xy_min,
        odom_th_per_rad: f64 = SlamParams::default().odom_th_per_rad,
        odom_th_per_m: f64 = SlamParams::default().odom_th_per_m,
        odom_bias_deg_min: f64 = SlamParams::default().odom_bias_deg_min,
        odom_th_min_deg: f64 = SlamParams::default().odom_th_min_deg,
        match_res: f64 = SlamParams::default().match_res,
        match_sigma: f64 = SlamParams::default().match_sigma,
        ref_radius_m: f64 = SlamParams::default().ref_radius_m,
        loop_min_path_m: f64 = SlamParams::default().loop_min_path_m,
        loop_min_s: f64 = SlamParams::default().loop_min_s,
        ref_max_path_m: f64 = SlamParams::default().ref_max_path_m,
        window_nsigma: f64 = SlamParams::default().window_nsigma,
        window_xy_min: f64 = SlamParams::default().window_xy_min,
        window_xy_max: f64 = SlamParams::default().window_xy_max,
        window_th_min_deg: f64 = SlamParams::default().window_th_min_deg,
        window_th_max_deg: f64 = SlamParams::default().window_th_max_deg,
        min_points: usize = SlamParams::default().min_points,
        min_ref_points: usize = SlamParams::default().min_ref_points,
        min_score: f64 = SlamParams::default().min_score,
        observed_score: bool = SlamParams::default().observed_score,
        min_observed_frac: f64 = SlamParams::default().min_observed_frac,
        min_observed_points: usize = SlamParams::default().min_observed_points,
        max_cond_frac: f64 = SlamParams::default().max_cond_frac,
        max_th_cond_frac: f64 = SlamParams::default().max_th_cond_frac,
        border_frac: f64 = SlamParams::default().border_frac,
        match_travel: bool = SlamParams::default().match_travel,
        travel_min_score: f64 = SlamParams::default().travel_min_score,
        cov_scale: f64 = SlamParams::default().cov_scale,
        cov_xy_min: f64 = SlamParams::default().cov_xy_min,
        cov_th_min_deg: f64 = SlamParams::default().cov_th_min_deg,
        dcs_phi: f64 = SlamParams::default().dcs_phi,
        opt_iters: usize = SlamParams::default().opt_iters,
        min_dcs_scale: f64 = SlamParams::default().min_dcs_scale,
    }
}

params_conv!(PySlamParams, SlamParams;
    spin_deg, spin_max_trans_m, travel_m, travel_max_s, grid_res, grid_size_m, grid_max_range_m, grid_sigma,
    points_logodds, odom_xy_per_m, odom_xy_min, odom_th_per_rad, odom_th_per_m, odom_bias_deg_min,
    odom_th_min_deg, match_res, match_sigma, ref_radius_m, loop_min_path_m, loop_min_s, ref_max_path_m,
    window_nsigma, window_xy_min, window_xy_max, window_th_min_deg, window_th_max_deg, min_points,
    min_ref_points, min_score, observed_score, min_observed_frac, min_observed_points, max_cond_frac,
    max_th_cond_frac, border_frac, match_travel, travel_min_score, cov_scale, cov_xy_min, cov_th_min_deg,
    dcs_phi, opt_iters, min_dcs_scale);

dataclass! {
    /// One submap. first / last: frame indices [first, last] (last None while open; -1 in a loaded map).
    /// anchor_odom: odometry pose of frame `first`. points: (N, 2) obstacle points in the anchor frame (None
    /// until closed); observed: (M, 2) centres of its known cells.
    pub struct PySubmap as "Submap" in "navette.slam.frontend" (py) {
        index: usize,
        kind: String,
        first: i64,
        anchor_odom: Py<PyAny>,
        last: Option<i64> = None,
        points: Py<PyAny> = py.None(),
        observed: Py<PyAny> = py.None(),
    }
}

impl PySubmap {
    pub fn from_rust(py: Python<'_>, s: &Submap) -> PyResult<Self> {
        let pts = |p: &Option<Vec<[f64; 2]>>| -> PyResult<Py<PyAny>> {
            Ok(match p {
                Some(v) => rows_py(py, v)?.unbind(),
                None => py.None(),
            })
        };
        Ok(Self {
            index: s.index,
            kind: s.kind.clone(),
            first: s.first,
            anchor_odom: pyo3::types::PyTuple::new(py, s.anchor_odom)?.into_any().unbind(),
            last: s.last,
            points: pts(&s.points)?,
            observed: pts(&s.observed)?,
        })
    }
}

/// Submap objects of Rust submaps.
pub fn submaps_py<'py>(py: Python<'py>, subs: &[Submap]) -> PyResult<Bound<'py, PyList>> {
    let l = PyList::empty(py);
    for s in subs {
        l.append(Py::new(py, PySubmap::from_rust(py, s)?)?)?;
    }
    Ok(l)
}

type T3 = Option<(f64, f64, f64)>;

dataclass! {
    /// One matching attempt of submap `query` (see frontend.py Match).
    pub struct PyMatch as "Match" in "navette.slam.frontend" (py) {
        query: usize,
        kind: String,
        r#ref: Vec<usize>,
        base: Option<usize> = None,
        odom_sigma: Option<(f64, f64)> = None,
        guess: T3 = None,
        pose: T3 = None,
        window: T3 = None,
        score: f64 = 0.0,
        n: usize = 0,
        n_obs: usize = 0,
        n_ref: usize = 0,
        sigma_xy: f64 = f64::NAN,
        sigma_th: f64 = f64::NAN,
        accepted: bool = false,
        reason: String = String::new(),
        edge: Option<usize> = None,
        z: T3 = None,
        dcs_scale: f64 = f64::NAN,
        ms: f64 = 0.0,
    }
}

impl PyMatch {
    pub fn from_rust(m: &Match) -> Self {
        Self {
            query: m.query,
            kind: m.kind.clone(),
            r#ref: m.refs.clone(),
            base: m.base,
            odom_sigma: m.odom_sigma,
            guess: m.guess.map(tuple3),
            pose: m.pose.map(tuple3),
            window: m.window,
            score: m.score,
            n: m.n,
            n_obs: m.n_obs,
            n_ref: m.n_ref,
            sigma_xy: m.sigma_xy,
            sigma_th: m.sigma_th,
            accepted: m.accepted,
            reason: m.reason.clone(),
            edge: m.edge,
            z: m.z.map(tuple3),
            dcs_scale: m.dcs_scale,
            ms: m.ms,
        }
    }
}

/// (sigma_xy (m), sigma_theta (rad)) of the odometry motion over one edge.
#[pyfunction]
fn odometry_sigmas(p: &Bound<'_, PyAny>, dist: f64, turn: f64, dt: f64) -> PyResult<(f64, f64)> {
    Ok(fe::odometry_sigmas(
        &PySlamParams::rust_of(Some(p))?,
        dist,
        turn,
        dt,
    ))
}

/// Span (max - min, rad) of unwrapped headings.
#[pyfunction]
fn heading_span(heading: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(fe::heading_span(&vec_any::<f64>(heading, "float64")?))
}

/// The front end's pose graph as read (`fe.graph`): node poses and edge DCS scales.
#[pyclass(name = "FrontEndGraph", module = "navette.slam.frontend", frozen)]
pub struct PyFrontEndGraph {
    poses: Vec<(f64, f64, f64)>,
    scales: Vec<f64>,
}

#[pymethods]
impl PyFrontEndGraph {
    fn poses(&self) -> Vec<(f64, f64, f64)> {
        self.poses.clone()
    }

    fn edge_scales(&self) -> Vec<f64> {
        self.scales.clone()
    }

    fn pose(&self, k: usize) -> PyResult<(f64, f64, f64)> {
        self.poses
            .get(k)
            .copied()
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("node index out of range"))
    }
}

/// See the module docstring of frontend.py. Use: add() per frame (in time order), then finish() at the end of
/// a run; pose(), map_to_odom(), poses(), scan_poses() at any time; submaps, matches, graph for diagnostics.
#[pyclass(name = "SlamFrontEnd", module = "navette.slam.frontend", frozen)]
pub struct PySlamFrontEnd {
    pub(crate) fe: Backend<SlamFrontEnd>,
}

impl PySlamFrontEnd {
    /// A front end someone else owns (stage B: a shadow chunk's), reached through `access`.
    pub fn shared(access: Arc<dyn Access<SlamFrontEnd>>) -> Self {
        Self {
            fe: Backend::Shared(access),
        }
    }

    pub fn with<R: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut SlamFrontEnd) -> R + Send,
    ) -> PyResult<R> {
        self.fe.with(py, f)
    }
}

fn poses_py<'py>(py: Python<'py>, p: &[Pose3]) -> PyResult<Bound<'py, PyAny>> {
    rows_py(py, p)
}

#[pymethods]
impl PySlamFrontEnd {
    #[new]
    #[pyo3(signature = (params=None, loops=true))]
    fn new(params: Option<&Bound<'_, PyAny>>, loops: bool) -> PyResult<Self> {
        let p = PySlamParams::rust_of(params)?;
        Ok(Self {
            fe: Backend::owned(SlamFrontEnd::new(Some(p), loops).map_err(err)?),
        })
    }

    /// Feed one frame. odom: (x, y, theta) base pose in odom; scan: navette.Scan or dict of its arrays; cam_h:
    /// camera height (m); cam_heading: camera heading in the base frame (rad); glance: a head-glance frame.
    #[pyo3(signature = (t, odom, scan, cam_h, cam_heading=0.0, glance=false))]
    #[allow(clippy::too_many_arguments)]
    fn add(
        &self,
        py: Python<'_>,
        t: f64,
        odom: &Bound<'_, PyAny>,
        scan: &Bound<'_, PyAny>,
        cam_h: f64,
        cam_heading: f64,
        glance: bool,
    ) -> PyResult<()> {
        let (o, s) = (pose_of(odom)?, scan_of(scan)?);
        self.with(py, |f| f.add(t, o, &s, cam_h, cam_heading, glance))?
            .map_err(err)
    }

    /// Close the open submap (end of the run).
    fn finish(&self, py: Python<'_>) -> PyResult<()> {
        self.with(py, |f| f.finish())?.map_err(err)
    }

    /// (N, 3) corrected base poses of all frames fed.
    fn poses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let p = self.with(py, |f| f.poses())?;
        poses_py(py, &p)
    }

    /// (N, 3) corrected scan poses (theta + cam_heading).
    fn scan_poses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let p = self.with(py, |f| f.scan_poses())?;
        poses_py(py, &p)
    }

    /// Corrected base pose of the latest frame (map frame), or None before the first.
    fn pose(&self, py: Python<'_>) -> PyResult<Option<(f64, f64, f64)>> {
        Ok(self.with(py, |f| f.pose())?.map(tuple3))
    }

    /// The map -> odom correction T: map pose = T o odom pose.
    fn map_to_odom(&self, py: Python<'_>) -> PyResult<(f64, f64, f64)> {
        Ok(tuple3(self.with(py, |f| f.map_to_odom())?))
    }

    /// (N, 3) odometry base poses of the frames fed.
    fn odometry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let p = self.with(py, |f| f.odometry())?;
        poses_py(py, &p)
    }

    /// (N,) times of the frames fed.
    fn times<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let t = self.with(py, |f| f.times())?;
        Ok(super::conv::vec_py(py, &t))
    }

    /// (N, 3) map -> odom correction at each frame fed.
    fn corrections<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let p = self.with(py, |f| f.corrections())?;
        poses_py(py, &p)
    }

    /// (N,) submap index of each frame.
    fn frame_submaps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let s = self.with(py, |f| f.frame_submaps())?;
        let s: Vec<i64> = s.into_iter().map(|v| v as i64).collect();
        Ok(super::conv::vec_py(py, &s))
    }

    /// Current DCS scale of every accepted loop edge.
    fn loop_scales(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        self.with(py, |f| f.loop_scales())
    }

    /// Counts for a report: frames, submaps, spins, travel, tried, accepted, kept, correction_m, correction_deg.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.with(py, |f| f.stats())?;
        let d = PyDict::new(py);
        d.set_item("frames", s.frames)?;
        d.set_item("submaps", s.submaps)?;
        d.set_item("spins", s.spins)?;
        d.set_item("travel", s.travel)?;
        d.set_item("tried", s.tried)?;
        d.set_item("accepted", s.accepted)?;
        d.set_item("kept", s.kept)?;
        d.set_item("correction_m", s.correction_m)?;
        d.set_item("correction_deg", s.correction_deg)?;
        Ok(d)
    }

    #[getter]
    fn p(&self, py: Python<'_>) -> PyResult<PySlamParams> {
        Ok(PySlamParams::from_rust(&self.with(py, |f| f.p.clone())?))
    }

    #[getter]
    fn loops(&self, py: Python<'_>) -> PyResult<bool> {
        self.with(py, |f| f.loops)
    }

    #[getter]
    fn submaps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let subs = self.with(py, |f| f.submaps.clone())?;
        submaps_py(py, &subs)
    }

    #[getter]
    fn matches<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let ms = self.with(py, |f| f.matches.clone())?;
        let l = PyList::empty(py);
        for m in &ms {
            l.append(Py::new(py, PyMatch::from_rust(m))?)?;
        }
        Ok(l)
    }

    /// [(i, j, z, sigma_xy, sigma_th)] of the odometry edges.
    #[getter]
    #[allow(clippy::type_complexity)]
    fn odom_edges(&self, py: Python<'_>) -> PyResult<Vec<(usize, usize, (f64, f64, f64), f64, f64)>> {
        let e = self.with(py, |f| f.odom_edges.clone())?;
        Ok(e.into_iter()
            .map(|(i, j, z, a, b)| (i, j, tuple3(z), a, b))
            .collect())
    }

    #[getter]
    fn graph(&self, py: Python<'_>) -> PyResult<PyFrontEndGraph> {
        let (poses, scales) = self.with(py, |f| {
            (
                f.graph.poses().iter().map(|q| (q.x, q.y, q.theta)).collect(),
                f.graph.edge_scales(),
            )
        })?;
        Ok(PyFrontEndGraph { poses, scales })
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.with(py, |f| f.len())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySlamParams>()?;
    m.add_class::<PySubmap>()?;
    m.add_class::<PyMatch>()?;
    m.add_class::<PySlamFrontEnd>()?;
    m.add_class::<PyFrontEndGraph>()?;
    m.add_function(wrap_pyfunction!(odometry_sigmas, m)?)?;
    m.add_function(wrap_pyfunction!(heading_span, m)?)?;
    Ok(())
}
