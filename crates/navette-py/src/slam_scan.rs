//! Hidden bindings of the Rust port of the floor-scan SLAM (navette-runtime `slam::{metrics, data, npz,
//! frontend, reloc, mapstore, maptools}`), as the Python module `navette._core._slam_scan`: for the equivalence
//! tests that run the Python reference (python/navette/slam/*, runtime/slam_shadow.py) and the port side by side
//! (tests/equivalence/test_scan_slam.py). Not an API: the public bindings are `navette._core._slam`.
//!
//! Poses are (N, 3) float64 arrays, points (N, 2); a submap is any object with the attributes of
//! frontend.Submap (`points`, `observed`, optionally `index`, `kind`, `first`, `last`, `anchor_odom`) and comes
//! back as a dict of them; meta goes as its JSON text.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use navette_core::scan::Scan;
use navette_runtime::slam::data::{self, Sequence};
use navette_runtime::slam::frontend::{self, Match, SlamFrontEnd, SlamParams, Submap};
use navette_runtime::slam::mapstore::{self, MapPlaces, SavedMap};
use navette_runtime::slam::maptools;
use navette_runtime::slam::metrics as m;
use navette_runtime::slam::npz;
use navette_runtime::slam::reloc::{self, RelocParams};
use navette_runtime::slam::Pose3;

/// (obstacle points, observed cell centres) as two (N, 2) arrays.
type Layers<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);
/// frontend.py's odom_edges entry: (i, j, z, sigma_xy, sigma_th).
type PyOdomEdge = (usize, usize, (f64, f64, f64), f64, f64);

fn err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

/// numpy.asarray(x, float).reshape(-1, K) as rows.
pub(crate) fn rows_any<const K: usize>(x: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; K]>> {
    let np = x.py().import("numpy")?;
    let a = np
        .call_method1("asarray", (x, "float64"))?
        .call_method1("reshape", (-1i64, K))?;
    let a: PyReadonlyArray2<f64> = a.extract()?;
    Ok(a.as_array()
        .rows()
        .into_iter()
        .map(|r| std::array::from_fn(|k| r[k]))
        .collect())
}

pub(crate) fn vec_any<T: numpy::Element + Copy>(x: &Bound<'_, PyAny>, dtype: &str) -> PyResult<Vec<T>> {
    let np = x.py().import("numpy")?;
    let a = np.call_method1("asarray", (x, dtype))?.call_method0("ravel")?;
    let a: PyReadonlyArray1<T> = a.extract()?;
    Ok(a.as_array().to_vec())
}

pub(crate) fn rows_py<'py, const K: usize>(
    py: Python<'py>,
    r: &[[f64; K]],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    PyArray1::from_slice(py, r.as_flattened()).reshape([r.len(), K])
}

/// obj[name] for a dict, else obj.name; None if absent.
pub(crate) fn field<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    if let Ok(d) = obj.cast::<PyDict>() {
        return d.get_item(name);
    }
    match obj.getattr(name) {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyAttributeError>(obj.py()) => Ok(None),
        Err(e) => Err(e),
    }
}

fn opt<'py>(v: Option<Bound<'py, PyAny>>) -> Option<Bound<'py, PyAny>> {
    v.filter(|x| !x.is_none())
}

pub(crate) fn scan_of(obj: &Bound<'_, PyAny>) -> PyResult<Scan> {
    let get = |k: &str| field(obj, k)?.ok_or_else(|| err(format!("scan without {k}")));
    Ok(Scan {
        bearing_deg: vec_any(&get("bearing_deg")?, "float64")?,
        seen: vec_any(&get("seen")?, "bool")?,
        obstacle: vec_any(&get("obstacle")?, "float64")?,
        near: vec_any(&get("near")?, "bool")?,
        floor: vec_any(&get("floor")?, "float64")?,
        closest: vec_any(&get("closest")?, "float64")?,
    })
}

pub(crate) fn submap_of(obj: &Bound<'_, PyAny>, k: usize) -> PyResult<Submap> {
    Ok(Submap {
        index: opt(field(obj, "index")?)
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(k),
        kind: opt(field(obj, "kind")?)
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or_else(|| "travel".to_string()),
        first: opt(field(obj, "first")?)
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(-1),
        last: opt(field(obj, "last")?).map(|v| v.extract()).transpose()?,
        anchor_odom: opt(field(obj, "anchor_odom")?)
            .map(|v| v.extract::<[f64; 3]>())
            .transpose()?
            .unwrap_or([0.0; 3]),
        points: opt(field(obj, "points")?)
            .map(|v| rows_any::<2>(&v))
            .transpose()?,
        observed: opt(field(obj, "observed")?)
            .map(|v| rows_any::<2>(&v))
            .transpose()?,
    })
}

pub(crate) fn submaps_of(seq: &Bound<'_, PyAny>) -> PyResult<Vec<Submap>> {
    seq.try_iter()?
        .enumerate()
        .map(|(k, s)| submap_of(&s?, k))
        .collect()
}

fn submap_py<'py>(py: Python<'py>, s: &Submap) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("index", s.index)?;
    d.set_item("kind", &s.kind)?;
    d.set_item("first", s.first)?;
    d.set_item("last", s.last)?;
    d.set_item(
        "anchor_odom",
        (s.anchor_odom[0], s.anchor_odom[1], s.anchor_odom[2]),
    )?;
    d.set_item("points", s.points.as_ref().map(|p| rows_py(py, p)).transpose()?)?;
    d.set_item(
        "observed",
        s.observed.as_ref().map(|p| rows_py(py, p)).transpose()?,
    )?;
    Ok(d)
}

fn match_py<'py>(py: Python<'py>, x: &Match) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let t3 = |p: Option<Pose3>| p.map(|v| (v[0], v[1], v[2]));
    d.set_item("query", x.query)?;
    d.set_item("kind", &x.kind)?;
    d.set_item("ref", x.refs.clone())?;
    d.set_item("base", x.base)?;
    d.set_item("odom_sigma", x.odom_sigma)?;
    d.set_item("guess", t3(x.guess))?;
    d.set_item("pose", t3(x.pose))?;
    d.set_item("window", x.window)?;
    d.set_item("score", x.score)?;
    d.set_item("n", x.n)?;
    d.set_item("n_obs", x.n_obs)?;
    d.set_item("n_ref", x.n_ref)?;
    d.set_item("sigma_xy", x.sigma_xy)?;
    d.set_item("sigma_th", x.sigma_th)?;
    d.set_item("accepted", x.accepted)?;
    d.set_item("reason", &x.reason)?;
    d.set_item("edge", x.edge)?;
    d.set_item("z", t3(x.z))?;
    d.set_item("dcs_scale", x.dcs_scale)?;
    Ok(d)
}

macro_rules! set_fields {
    ($p:ident, $d:ident, $what:literal; $($f:ident),* $(,)?) => {
        if let Some(d) = $d {
            for (k, v) in d.iter() {
                let k: String = k.extract()?;
                match k.as_str() {
                    $(stringify!($f) => $p.$f = v.extract()?,)*
                    _ => return Err(err(format!("unknown {} field {k}", $what))),
                }
            }
        }
    };
}

fn slam_params(d: Option<&Bound<'_, PyDict>>) -> PyResult<SlamParams> {
    let mut p = SlamParams::default();
    set_fields!(p, d, "SlamParams";
        spin_deg, spin_max_trans_m, travel_m, travel_max_s, grid_res, grid_size_m, grid_max_range_m,
        grid_sigma, points_logodds, odom_xy_per_m, odom_xy_min, odom_th_per_rad, odom_th_per_m,
        odom_bias_deg_min, odom_th_min_deg, match_res, match_sigma, ref_radius_m, loop_min_path_m, loop_min_s,
        ref_max_path_m, window_nsigma, window_xy_min, window_xy_max, window_th_min_deg, window_th_max_deg,
        min_points, min_ref_points, min_score, observed_score, min_observed_frac, min_observed_points,
        max_cond_frac, max_th_cond_frac, border_frac, match_travel, travel_min_score, cov_scale, cov_xy_min,
        cov_th_min_deg, dcs_phi, opt_iters, min_dcs_scale);
    Ok(p)
}

fn reloc_params(d: Option<&Bound<'_, PyDict>>) -> PyResult<RelocParams> {
    let mut p = RelocParams::default();
    set_fields!(p, d, "RelocParams";
        min_score, min_observed_frac, min_observed_points, max_cond_m, max_cond_deg, local_xy_m, local_th_deg,
        match_res, match_sigma);
    Ok(p)
}

/// The Rust SlamFrontEnd.
#[pyclass(name = "FrontEnd", module = "navette._core._slam_scan")]
struct PyFrontEnd {
    inner: SlamFrontEnd,
}

#[pymethods]
impl PyFrontEnd {
    #[new]
    #[pyo3(signature = (params=None, loops=true))]
    fn new(params: Option<&Bound<'_, PyDict>>, loops: bool) -> PyResult<Self> {
        Ok(Self {
            inner: SlamFrontEnd::new(Some(slam_params(params)?), loops).map_err(err)?,
        })
    }

    #[pyo3(signature = (t, odom, scan, cam_h, cam_heading=0.0, glance=false))]
    fn add(
        &mut self,
        t: f64,
        odom: &Bound<'_, PyAny>,
        scan: &Bound<'_, PyAny>,
        cam_h: f64,
        cam_heading: f64,
        glance: bool,
    ) -> PyResult<()> {
        let o: Vec<f64> = vec_any(odom, "float64")?;
        let scan = scan_of(scan)?;
        self.inner
            .add(t, [o[0], o[1], o[2]], &scan, cam_h, cam_heading, glance)
            .map_err(err)
    }

    fn finish(&mut self) -> PyResult<()> {
        self.inner.finish().map_err(err)
    }

    fn poses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows_py(py, &self.inner.poses())
    }

    fn scan_poses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows_py(py, &self.inner.scan_poses())
    }

    fn corrections<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows_py(py, &self.inner.corrections())
    }

    fn map_to_odom(&self) -> (f64, f64, f64) {
        let t = self.inner.map_to_odom();
        (t[0], t[1], t[2])
    }

    fn frame_submaps(&self) -> Vec<usize> {
        self.inner.frame_submaps()
    }

    fn graph_poses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let p: Vec<Pose3> = self
            .inner
            .graph
            .poses()
            .iter()
            .map(|q| [q.x, q.y, q.theta])
            .collect();
        rows_py(py, &p)
    }

    fn submaps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let l = PyList::empty(py);
        for s in &self.inner.submaps {
            l.append(submap_py(py, s)?)?;
        }
        Ok(l)
    }

    fn matches<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let l = PyList::empty(py);
        for x in &self.inner.matches {
            l.append(match_py(py, x)?)?;
        }
        Ok(l)
    }

    fn odom_edges(&self) -> Vec<PyOdomEdge> {
        self.inner
            .odom_edges
            .iter()
            .map(|&(i, j, z, a, b)| (i, j, (z[0], z[1], z[2]), a, b))
            .collect()
    }

    fn loop_scales(&mut self) -> Vec<f64> {
        self.inner.loop_scales()
    }

    fn stats<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.stats();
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

    /// mapstore.save(path, mapstore.from_frontend(fe, meta=json.loads(meta_json))).
    fn save_map(&self, path: &str, meta_json: &str) -> PyResult<()> {
        let meta = serde_json::from_str(meta_json).map_err(|e| err(e.to_string()))?;
        let mm: SavedMap = mapstore::from_frontend(&self.inner, None, Some(meta));
        mapstore::save(path, &mm).map_err(err)
    }
}

/// frontend's loop edge information, a 3x3 product and inverse, as ported (default SlamParams).
#[pyfunction]
fn loop_information(cov: [[f64; 3]; 3], theta: f64) -> Option<[[f64; 3]; 3]> {
    frontend::loop_information(&SlamParams::default(), &cov, theta)
}

#[pyfunction]
fn matmul3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    frontend::matmul3_ref(&a, &b)
}

#[pyfunction]
fn matmul3_bt(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    frontend::matmul3_bt_ref(&a, &b)
}

#[pyfunction]
fn inv3(a: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    frontend::inv3_ref(&a)
}

/// Python's math.hypot, as ported (navette_runtime::numpy::py_hypot).
#[pyfunction]
fn py_hypot(x: f64, y: f64) -> f64 {
    navette_runtime::numpy::py_hypot(x, y)
}

#[pyfunction]
fn heading_span(h: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(frontend::heading_span(&vec_any::<f64>(h, "float64")?))
}

#[pyfunction]
fn odometry_sigmas(dist: f64, turn: f64, dt: f64) -> (f64, f64) {
    frontend::odometry_sigmas(&SlamParams::default(), dist, turn, dt)
}

// ---------------------------------------------------------------------- metrics

#[pyfunction]
fn compose<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    rows_py(py, &m::compose_all(&rows_any(a)?, &rows_any(b)?))
}

#[pyfunction]
fn inverse<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    rows_py(py, &m::inverse_all(&rows_any(a)?))
}

#[pyfunction]
fn relative<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    rows_py(py, &m::relative_all(&rows_any(a)?, &rows_any(b)?))
}

#[pyfunction]
fn wrap<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(PyArray1::from_vec(py, m::wrap_all(&vec_any(a, "float64")?)))
}

#[pyfunction]
fn align(est: &Bound<'_, PyAny>, ref_: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64)> {
    let t = m::align(&rows_any(est)?, &rows_any(ref_)?);
    Ok((t[0], t[1], t[2]))
}

#[pyfunction]
fn anchor<'py>(
    py: Python<'py>,
    est: &Bound<'py, PyAny>,
    ref_: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    rows_py(py, &m::anchor(&rows_any(est)?, &rows_any(ref_)?))
}

#[pyfunction]
fn path_length(p: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(m::path_length(&rows_any(p)?))
}

#[pyfunction]
#[pyo3(signature = (est, ref_, aligned=true))]
fn ate<'py>(
    py: Python<'py>,
    est: &Bound<'py, PyAny>,
    ref_: &Bound<'py, PyAny>,
    aligned: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let a = m::ate(&rows_any(est)?, &rows_any(ref_)?, aligned);
    let d = PyDict::new(py);
    d.set_item("rmse", a.rmse)?;
    d.set_item("mean", a.mean)?;
    d.set_item("max", a.max)?;
    d.set_item("rot_rmse", a.rot_rmse)?;
    d.set_item("T", (a.t[0], a.t[1], a.t[2]))?;
    d.set_item("est_aligned", rows_py(py, &a.est_aligned)?)?;
    Ok(d)
}

#[pyfunction]
fn rpe_pairs(ref_: &Bound<'_, PyAny>, delta: f64) -> PyResult<(Vec<usize>, Vec<usize>)> {
    Ok(m::rpe_pairs(&rows_any(ref_)?, delta))
}

#[pyfunction]
fn rpe<'py>(
    py: Python<'py>,
    est: &Bound<'py, PyAny>,
    ref_: &Bound<'py, PyAny>,
    delta: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let r = m::rpe(&rows_any(est)?, &rows_any(ref_)?, delta);
    let d = PyDict::new(py);
    d.set_item("n", r.n)?;
    d.set_item("trans_rmse", r.trans_rmse)?;
    d.set_item("trans_mean", r.trans_mean)?;
    d.set_item("trans_max", r.trans_max)?;
    d.set_item("trans_pct", r.trans_pct)?;
    d.set_item("rot_rmse", r.rot_rmse)?;
    d.set_item("rot_mean", r.rot_mean)?;
    d.set_item("rot_per_m", r.rot_per_m)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (est, ref_=None))]
fn return_to_start(est: &Bound<'_, PyAny>, ref_: Option<&Bound<'_, PyAny>>) -> PyResult<(f64, f64)> {
    let r = ref_.map(rows_any::<3>).transpose()?;
    Ok(m::return_to_start(&rows_any(est)?, r.as_deref()))
}

#[pyfunction]
fn drift<'py>(
    py: Python<'py>,
    est: &Bound<'py, PyAny>,
    ref_: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let r = m::drift(&rows_any(est)?, &rows_any(ref_)?);
    let d = PyDict::new(py);
    d.set_item("end_m", r.end_m)?;
    d.set_item("end_rot", r.end_rot)?;
    d.set_item("path_m", r.path_m)?;
    d.set_item("pct", r.pct)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (est, ref_, delta=1.0))]
fn summary<'py>(
    py: Python<'py>,
    est: &Bound<'py, PyAny>,
    ref_: &Bound<'py, PyAny>,
    delta: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let s = m::summary(&rows_any(est)?, &rows_any(ref_)?, delta);
    let d = PyDict::new(py);
    d.set_item("path_m", s.path_m)?;
    d.set_item("ate_rmse", s.ate_rmse)?;
    d.set_item("ate_max", s.ate_max)?;
    d.set_item("ate_anchored_rmse", s.ate_anchored_rmse)?;
    d.set_item("ate_anchored_max", s.ate_anchored_max)?;
    d.set_item("rpe_trans_mean", s.rpe_trans_mean)?;
    d.set_item("rpe_trans_pct", s.rpe_trans_pct)?;
    d.set_item("rpe_rot_deg_per_m", s.rpe_rot_deg_per_m)?;
    d.set_item("end_m", s.end_m)?;
    d.set_item("end_pct", s.end_pct)?;
    d.set_item("end_rot_deg", s.end_rot_deg)?;
    Ok(d)
}

// ---------------------------------------------------------------------- files

/// {name: (dtype str, shape)} of an npz as the Rust reader sees it.
#[pyfunction]
fn npz_describe(path: &str) -> PyResult<Vec<(String, String, Vec<usize>)>> {
    Ok(npz::load_npz(path)
        .map_err(err)?
        .into_iter()
        .map(|(k, a)| (k, a.data.descr(), a.shape))
        .collect())
}

/// Read an npz with Rust and write it back with Rust (dst; compressed or not).
#[pyfunction]
fn npz_copy(src: &str, dst: &str, compressed: bool) -> PyResult<()> {
    let a = npz::load_npz(src).map_err(err)?;
    npz::save_npz(dst, a.iter().map(|(k, v)| (k.as_str(), v)), compressed).map_err(err)
}

/// Sequence.load then Sequence.save (Rust).
#[pyfunction]
fn sequence_copy(src: &str, dst: &str) -> PyResult<usize> {
    let s = Sequence::load(src).map_err(err)?;
    s.save(dst).map_err(err)?;
    Ok(s.len())
}

/// data.py's json.dumps, as ported.
#[pyfunction]
fn json_dumps(text: &str) -> PyResult<String> {
    let v = serde_json::from_str(text).map_err(|e| err(e.to_string()))?;
    Ok(data::py_json_dumps(&v))
}

/// mapstore.save of submaps / poses / meta (JSON) / sub_runs, no places.
#[pyfunction]
#[pyo3(signature = (path, submaps, poses, meta_json, sub_runs=None))]
fn map_save(
    path: &str,
    submaps: &Bound<'_, PyAny>,
    poses: &Bound<'_, PyAny>,
    meta_json: &str,
    sub_runs: Option<Vec<String>>,
) -> PyResult<()> {
    let mut mm: SavedMap = SavedMap::new(
        submaps_of(submaps)?,
        rows_any(poses)?,
        None,
        serde_json::from_str(meta_json).map_err(|e| err(e.to_string()))?,
    );
    mm.sub_runs = sub_runs;
    mapstore::save(path, &mm).map_err(err)
}

/// mapstore.load (places raw): dict(submaps, poses, meta (JSON text), sub_runs, place_keys, vocab_k).
#[pyfunction]
fn map_load<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let mm = mapstore::load(path).map_err(err)?;
    let d = PyDict::new(py);
    let l = PyList::empty(py);
    for s in &mm.submaps {
        l.append(submap_py(py, s)?)?;
    }
    d.set_item("submaps", l)?;
    d.set_item("poses", rows_py(py, &mm.poses)?)?;
    d.set_item(
        "meta",
        serde_json::to_string(&mm.meta).map_err(|e| err(e.to_string()))?,
    )?;
    d.set_item("sub_runs", mm.sub_runs.clone())?;
    d.set_item(
        "place_keys",
        mm.places
            .as_ref()
            .map(|p| p.arrays().into_iter().map(|(k, _)| k).collect::<Vec<_>>()),
    )?;
    d.set_item("n_places", mm.places.as_ref().map(|p| p.len()))?;
    d.set_item("vocab_k", mm.places.as_ref().and_then(|p| p.stored_vocab_k()))?;
    Ok(d)
}

/// mapstore.load then mapstore.save (Rust): the place arrays pass through raw.
#[pyfunction]
fn map_copy(src: &str, dst: &str) -> PyResult<()> {
    let mm = mapstore::load(src).map_err(err)?;
    mapstore::save(dst, &mm).map_err(err)
}

// ---------------------------------------------------------------------- reloc, maptools

#[pyfunction]
fn map_layers<'py>(
    py: Python<'py>,
    submaps: &Bound<'py, PyAny>,
    poses: &Bound<'py, PyAny>,
) -> PyResult<Layers<'py>> {
    let subs = submaps_of(submaps)?;
    let (p, o) = reloc::map_layers(&subs, rows_any::<3>(poses)?);
    Ok((rows_py(py, &p)?, rows_py(py, &o)?))
}

/// reloc.local: dict(accepted, reason, pose, score, n, n_obs, sigma_xy, sigma_th).
#[pyfunction]
#[pyo3(signature = (map_points, map_observed, query, guess, params=None, floor_at_guess=false))]
fn local<'py>(
    py: Python<'py>,
    map_points: &Bound<'py, PyAny>,
    map_observed: &Bound<'py, PyAny>,
    query: &Bound<'py, PyAny>,
    guess: [f64; 3],
    params: Option<&Bound<'py, PyDict>>,
    floor_at_guess: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let p = reloc_params(params)?;
    let r = reloc::local(
        &rows_any(map_points)?,
        &rows_any(map_observed)?,
        &rows_any(query)?,
        guess,
        Some(&p),
        floor_at_guess,
    )
    .map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("accepted", r.accepted)?;
    d.set_item("reason", r.reason)?;
    d.set_item("pose", r.pose.map(|v| (v[0], v[1], v[2])))?;
    d.set_item("score", r.score)?;
    d.set_item("n", r.n)?;
    d.set_item("n_obs", r.n_obs)?;
    d.set_item("sigma_xy", r.sigma_xy)?;
    d.set_item("sigma_th", r.sigma_th)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (submaps, poses, res=maptools::CELL_M, wall_frac=maptools::PRIOR_WALL_FRAC))]
fn prior_layers<'py>(
    py: Python<'py>,
    submaps: &Bound<'py, PyAny>,
    poses: &Bound<'py, PyAny>,
    res: f64,
    wall_frac: f64,
) -> PyResult<Layers<'py>> {
    let subs = submaps_of(submaps)?;
    let (w, s) = maptools::prior_layers(&subs, rows_any::<3>(poses)?, res, wall_frac);
    Ok((rows_py(py, &w)?, rows_py(py, &s)?))
}

/// Whether navette-vision's distance transform is implemented yet (MapCheck and trim need it).
#[pyfunction]
fn has_distance_transform() -> bool {
    std::panic::catch_unwind(|| navette_vision::distance::distance_transform_l2_5(&[0, 255], 1, 2)).is_ok()
}

#[pyclass(name = "MapCheck", module = "navette._core._slam_scan")]
struct PyMapCheck {
    inner: maptools::MapCheck,
}

#[pymethods]
impl PyMapCheck {
    #[new]
    fn new(submaps: &Bound<'_, PyAny>, poses: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mm: SavedMap = SavedMap::new(
            submaps_of(submaps)?,
            rows_any(poses)?,
            None,
            serde_json::json!({}),
        );
        Ok(Self {
            inner: maptools::MapCheck::new(&mm),
        })
    }

    fn free_fraction(&self, submap: &Bound<'_, PyAny>, pose: [f64; 3]) -> PyResult<f64> {
        Ok(self.inner.free_fraction(&submap_of(submap, 0)?, pose))
    }

    #[getter]
    fn empty(&self) -> bool {
        self.inner.empty
    }

    #[getter]
    fn lo(&self) -> (f64, f64) {
        (self.inner.lo[0], self.inner.lo[1])
    }

    #[getter]
    fn n(&self) -> (i64, i64) {
        (self.inner.n[0], self.inner.n[1])
    }

    #[getter]
    fn dist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        PyArray1::from_slice(py, &self.inner.dist)
            .reshape([self.inner.n[0] as usize, self.inner.n[1] as usize])
    }
}

#[pyfunction]
#[pyo3(signature = (old_submaps, old_poses, old_runs, new_submaps, new_poses, protect=Vec::new()))]
fn trim(
    old_submaps: &Bound<'_, PyAny>,
    old_poses: &Bound<'_, PyAny>,
    old_runs: Option<Vec<String>>,
    new_submaps: &Bound<'_, PyAny>,
    new_poses: &Bound<'_, PyAny>,
    protect: Vec<String>,
) -> PyResult<Vec<usize>> {
    let mut old: SavedMap = SavedMap::new(
        submaps_of(old_submaps)?,
        rows_any(old_poses)?,
        None,
        serde_json::json!({}),
    );
    old.sub_runs = old_runs;
    let protect: Vec<&str> = protect.iter().map(String::as_str).collect();
    Ok(maptools::trim(
        &old,
        &submaps_of(new_submaps)?,
        &rows_any(new_poses)?,
        &protect,
    ))
}

#[pyfunction]
#[pyo3(signature = (lm, t, back=false))]
fn lm_moved<'py>(
    py: Python<'py>,
    lm: Option<PyReadonlyArray2<'py, f32>>,
    t: [f64; 3],
    back: bool,
) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
    let rows: Option<Vec<[f32; 3]>> = lm.map(|a| {
        a.as_array()
            .rows()
            .into_iter()
            .map(|r| [r[0], r[1], r[2]])
            .collect()
    });
    maptools::lm_moved(rows.as_deref(), t, back)
        .map(|v| PyArray1::from_slice(py, v.as_flattened()).reshape([v.len(), 3]))
        .transpose()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFrontEnd>()?;
    m.add_class::<PyMapCheck>()?;
    m.add_function(wrap_pyfunction!(py_hypot, m)?)?;
    m.add_function(wrap_pyfunction!(loop_information, m)?)?;
    m.add_function(wrap_pyfunction!(matmul3, m)?)?;
    m.add_function(wrap_pyfunction!(inv3, m)?)?;
    m.add_function(wrap_pyfunction!(matmul3_bt, m)?)?;
    m.add_function(wrap_pyfunction!(heading_span, m)?)?;
    m.add_function(wrap_pyfunction!(odometry_sigmas, m)?)?;
    m.add_function(wrap_pyfunction!(compose, m)?)?;
    m.add_function(wrap_pyfunction!(inverse, m)?)?;
    m.add_function(wrap_pyfunction!(relative, m)?)?;
    m.add_function(wrap_pyfunction!(wrap, m)?)?;
    m.add_function(wrap_pyfunction!(align, m)?)?;
    m.add_function(wrap_pyfunction!(anchor, m)?)?;
    m.add_function(wrap_pyfunction!(path_length, m)?)?;
    m.add_function(wrap_pyfunction!(ate, m)?)?;
    m.add_function(wrap_pyfunction!(rpe_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(rpe, m)?)?;
    m.add_function(wrap_pyfunction!(return_to_start, m)?)?;
    m.add_function(wrap_pyfunction!(drift, m)?)?;
    m.add_function(wrap_pyfunction!(summary, m)?)?;
    m.add_function(wrap_pyfunction!(npz_describe, m)?)?;
    m.add_function(wrap_pyfunction!(npz_copy, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_copy, m)?)?;
    m.add_function(wrap_pyfunction!(json_dumps, m)?)?;
    m.add_function(wrap_pyfunction!(map_save, m)?)?;
    m.add_function(wrap_pyfunction!(map_load, m)?)?;
    m.add_function(wrap_pyfunction!(map_copy, m)?)?;
    m.add_function(wrap_pyfunction!(map_layers, m)?)?;
    m.add_function(wrap_pyfunction!(local, m)?)?;
    m.add_function(wrap_pyfunction!(prior_layers, m)?)?;
    m.add_function(wrap_pyfunction!(has_distance_transform, m)?)?;
    m.add_function(wrap_pyfunction!(trim, m)?)?;
    m.add_function(wrap_pyfunction!(lm_moved, m)?)?;
    Ok(())
}
