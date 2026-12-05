//! `navette.runtime.slam_shadow`: the SLAM shadow (navette_runtime::slam::shadow), its module functions and
//! constants, and `RelocLook` (navette_runtime::slam::RelocLook).
//!
//! The Rust shadow is shared ([`Handle`]): the bound loop drives it through [`ShadowSlam`] (the `Slam` trait,
//! `RunArgs.slam`) while Python reads it. Its inputs take `&self` and are synchronised inside it (the worker's
//! core behind a mutex, what the loop reads published after each job); `save` / `close` take the write side.
//! Every wait on a Rust lock is made without the GIL: the worker (and an inline step) calls Python (the log,
//! the test hooks).
//!
//! `chunks` / `chunk` are proxies (the shadow and the chunk's id) reading and writing the worker's chunks:
//! `fe` (a SlamFrontEnd), `db` (a PlaceDB) and `kf_frames` (a list with append) write through. `saved.places`
//! is a PlaceDB on the shadow's saved map. The Python tests' monkeypatching is replaced by test hooks
//! (`set_votes`, `set_geo`, `set_build_landmarks`, `set_refine_agree`, `set_refine`, `set_locate`, `set_trim`,
//! the constructor's `reloc_worker` factory): see crates/navette-py/DIFFERENCES.md.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PySlice, PyTuple};

use navette_core::geometry::Point2;
use navette_core::scan::Scan;
use navette_runtime::controller::Log;
use navette_runtime::interfaces::ImuSample;
use navette_runtime::nav_loop::{Nav, NavOut};
use navette_runtime::slam::frontend::{SlamFrontEnd, Submap};
use navette_runtime::slam::live::Live;
use navette_runtime::slam::mapstore::SavedMap;
use navette_runtime::slam::maptools::{self as mt, MapCheck};
use navette_runtime::slam::places::{FloorCamera, PlaceDB, PlaceResult, Rel, View};
use navette_runtime::slam::reloc_worker::{Answer, Extras, RelocFn, Relocaliser, WorkerFactory, WorkerPaths};
use navette_runtime::slam::shadow::{
    self as rs, Chunk, Look, Refine, RefineAgreeFn, RefineFn, ShadowCore, ShadowOptions, SlamShadow, StepArgs,
};
use navette_runtime::slam::{Pose3, RelocLook, SharedSlam, Slam, SlamLive};

use super::conv::{
    json_py, pose_of, rows, rows_any, rows_py, some, submaps_of, to_py, tuple3, vec_py, xf_py,
};
use super::frontend::{submaps_py, PySlamFrontEnd};
use super::live::{correction_of, PyCorrection};
use super::mapstore::{saved_py, PySavedMap};
use super::places::{
    camera_rust, gray_of, PyFloorCamera, PyPlaceDB, PyPlaceParams, PyPlaceResult, PyVocabulary,
};
use super::reloc_worker::{answer_of, extras_py};
use super::xfeat::{extractor_of, init_ort};
use crate::rt::config::PyConfig;
use crate::rt::interfaces::imu_samples_from_py;
use crate::rt::wrappers::{nav_from_py, Ctx, PySlam};
use crate::rt::{py_log, ErrSlot};
use crate::slam_scan::{scan_of, submap_of};
use crate::slam_shadow_py::result_of;

/// The shared Rust shadow.
pub type Handle = Arc<RwLock<SlamShadow>>;

fn read(h: &Handle) -> RwLockReadGuard<'_, SlamShadow> {
    h.read().unwrap_or_else(|e| e.into_inner())
}

fn write(h: &Handle) -> RwLockWriteGuard<'_, SlamShadow> {
    h.write().unwrap_or_else(|e| e.into_inner())
}

fn rt_err(e: String) -> PyErr {
    PyRuntimeError::new_err(e)
}

/// A Python exception's text (`str(e)`), as the Rust shadow logs and reports errors.
fn py_text(py: Python<'_>, e: &PyErr) -> String {
    e.value(py)
        .str()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| e.to_string())
}

// ---------------------------------------------------------------------------------------------- the loop's Slam

/// The bound shadow as the loop's `Slam` (RunArgs.slam): the shadow's own calls, under its read lock (save:
/// the write lock), with the errors logged as its `Slam` implementation does.
pub struct ShadowSlam {
    pub h: Handle,
}

impl ShadowSlam {
    fn log_err(&self, r: Result<(), String>, what: &str) {
        if let Err(e) = r {
            let sh = read(&self.h);
            (sh.log())(&format!("slam: {what} failed: {e}"));
        }
    }
}

impl Slam for ShadowSlam {
    fn chunk_id(&self) -> u64 {
        Slam::chunk_id(&*read(&self.h))
    }
    fn request_checkpoint(&mut self) {
        let r = read(&self.h).request_checkpoint();
        self.log_err(r, "_checkpoint");
    }
    fn add_imu(&mut self, samples: &[ImuSample]) {
        read(&self.h).add_imu(samples)
    }
    fn set_moving(&mut self, moving: bool, t: f64) {
        read(&self.h).set_moving(moving, t)
    }
    fn needs_reloc(&self) -> bool {
        read(&self.h).needs_reloc()
    }
    fn relocalising(&self) -> bool {
        read(&self.h).relocalising()
    }
    fn mark_stuck(&mut self, t: f64) {
        read(&self.h).mark_stuck(t)
    }
    fn step(
        &mut self,
        t: f64,
        pose: (f64, f64, f64),
        scan: &Scan,
        cam_h: f64,
        cam_heading: f64,
        gray: Option<(usize, usize, Vec<u8>)>,
        driving: bool,
        up_c: [f64; 3],
        cam_offset: (f64, f64),
        full_look: bool,
    ) {
        let a = StepArgs {
            t,
            odom: [pose.0, pose.1, pose.2],
            scan: scan.clone(),
            cam_h,
            cam_heading,
            gray: gray.map(|(w, h, d)| navette_vision::image::Gray::new(w, h, d)),
            driving,
            up_c: Some(up_c),
            cam_offset,
            full_look,
        };
        let r = read(&self.h).step(a);
        self.log_err(r, "_step");
    }
    fn status(&self) -> String {
        read(&self.h).status()
    }
    fn view_jpg(&self) -> Option<Arc<Vec<u8>>> {
        read(&self.h).view_jpg()
    }
    fn view_frame(&self) -> Option<serde_json::Value> {
        read(&self.h).view_frame()
    }
    fn goal(&self) -> Option<Pose3> {
        read(&self.h).goal()
    }
    fn set_goal(&mut self, goal: Option<Pose3>) {
        let r = read(&self.h).set_goal(goal);
        self.log_err(r, "_update_view");
    }
    fn save(&mut self) -> Result<(), String> {
        write(&self.h).save().map(|_| ())
    }
    fn chunk_placement(&self) -> Option<Pose3> {
        Slam::chunk_placement(&*read(&self.h))
    }
    fn chunk_correction(&self) -> Option<Pose3> {
        Slam::chunk_correction(&*read(&self.h))
    }
    fn prior_points(&self) -> (Vec<Point2>, Vec<Point2>) {
        read(&self.h).prior_points()
    }
    fn begin_look(&mut self, pose: Pose3) {
        let r = read(&self.h).begin_look(pose);
        self.log_err(r, "_begin_look");
    }
    fn request_end_look(&mut self) {
        let sh = read(&self.h);
        if let Err(e) = sh.request_end_look() {
            (sh.log())(&format!("slam: end_look failed: {e}"));
            sh.clear_relocalising();
        }
    }
    fn make_live(&mut self) -> Box<dyn SlamLive> {
        let sh = read(&self.h);
        Box::new(Live::new(sh.live_shared(), sh.log()))
    }
}

/// The loop's Slam for a `slam` argument: the bound shadow's own, or a wrapper of a duck-typed object.
pub fn slam_of(obj: &Bound<'_, PyAny>, log: &Bound<'_, PyAny>, ctx: Ctx) -> Box<dyn Slam> {
    match obj.cast::<PySlamShadow>() {
        Ok(s) => Box::new(ShadowSlam { h: s.get().h.clone() }),
        Err(_) => Box::new(PySlam::new(obj, log, ctx)),
    }
}

// ---------------------------------------------------------------------------------------------- conversions

fn views_py<'py>(py: Python<'py>, views: &[View]) -> PyResult<Bound<'py, PyList>> {
    let l = PyList::empty(py);
    for v in views {
        let kp = match &v.kp {
            Some(k) => rows_py(py, k)?,
            None => py.None().into_bound(py),
        };
        let rel = match v.rel {
            Rel::Heading(h) => h.into_pyobject(py)?.into_any(),
            Rel::Pose(p) => PyTuple::new(py, p)?.into_any(),
        };
        let xf = match &v.xf {
            Some(x) => xf_py(py, x)?,
            None => py.None().into_bound(py),
        };
        let att = match &v.att {
            Some(a) => vec_py(py, a),
            None => py.None().into_bound(py),
        };
        l.append(PyTuple::new(py, [kp, rows_py(py, &v.desc)?, rel, xf, att])?)?;
    }
    Ok(l)
}

pub fn camera_py(py: Python<'_>, c: &FloorCamera) -> PyResult<PyFloorCamera> {
    Ok(PyFloorCamera {
        K: to_py(py, &[3, 3], c.k.as_flattened())?.into_any().unbind(),
        D: vec_py(py, &c.d).unbind(),
        calib_width: c.calib_width,
        pitch_deg: c.pitch_deg,
        height_m: c.height_m,
        min_inliers: c.min_inliers,
        ransac_px: c.ransac_px,
    })
}

fn camera_opt_py(py: Python<'_>, c: Option<&FloorCamera>) -> PyResult<Py<PyAny>> {
    Ok(match c {
        Some(c) => Py::new(py, camera_py(py, c)?)?.into_any(),
        None => py.None(),
    })
}

fn refine_py<'py>(py: Python<'py>, r: &Refine) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("vote", tuple3(r.vote))?;
    d.set_item("anchor", tuple3(r.anchor))?;
    d.set_item("start", r.start)?;
    d.set_item("end", r.end)?;
    d.set_item("look_n", r.look_n)?;
    d.set_item("retry", r.retry)?;
    d.set_item("anchor_frame", r.anchor_frame)?;
    Ok(d)
}

fn look_py<'py>(py: Python<'py>, l: &Look) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("anchor", tuple3(l.anchor))?;
    d.set_item("views", views_py(py, &l.views)?)?;
    let grays = PyList::empty(py);
    for g in &l.grays {
        grays.append(to_py(py, &[g.h, g.w], &g.data)?)?;
    }
    d.set_item("grays", grays)?;
    d.set_item("last", l.last)?;
    d.set_item("start", l.start)?;
    d.set_item("anchor_frame", l.anchor_frame)?;
    d.set_item("retry", l.retry)?;
    d.set_item("chunk", l.chunk)?;
    Ok(d)
}

fn opt_pose(o: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Pose3>> {
    some(o).map(pose_of).transpose()
}

/// A SavedMap (or any object with its attributes) as a Rust map; places: a PlaceDB's copy (with_places), else
/// None.
fn map_rust(py: Python<'_>, m: &Bound<'_, PyAny>, with_places: bool) -> PyResult<SavedMap<PlaceDB>> {
    let submaps = submaps_of(&m.getattr("submaps")?)?;
    let poses: Vec<Pose3> = rows_any(&m.getattr("poses")?)?;
    if poses.len() != submaps.len() {
        return Err(PyValueError::new_err(format!(
            "a map of {} submaps with {} poses",
            submaps.len(),
            poses.len()
        )));
    }
    let places = if with_places {
        let p = m.getattr("places")?;
        if p.is_none() {
            None
        } else {
            let db = p
                .cast::<PyPlaceDB>()
                .map_err(|_| PyValueError::new_err("the map's places: a navette.slam.places.PlaceDB"))?;
            Some(db.get().with(py, |d| d.clone())?)
        }
    } else {
        None
    };
    let meta = crate::rt::wrappers::json_from_py(&m.getattr("meta")?)?;
    let mut out = SavedMap::new(submaps, poses, places, meta);
    let runs = m.getattr("sub_runs")?;
    out.sub_runs = if runs.is_none() {
        None
    } else {
        Some(
            runs.try_iter()?
                .map(|r| r?.str().map(|s| s.to_string()))
                .collect::<PyResult<_>>()?,
        )
    };
    Ok(out)
}

/// A Rust map as a SavedMap (places: a new PlaceDB).
fn map_py(py: Python<'_>, m: SavedMap<PlaceDB>) -> PyResult<PySavedMap> {
    let places = match m.places {
        Some(db) => Py::new(py, PyPlaceDB::owned(db))?.into_any(),
        None => py.None(),
    };
    saved_py(py, &m.submaps, &m.poses, places, &m.meta, m.sub_runs.as_deref())
}

// ---------------------------------------------------------------------------------------------- module functions

/// A new place keyframe at (t, x, y, camera heading)? last: the previous one (t, x, y, cam) or None.
#[pyfunction]
fn place_keyframe(
    last: Option<(f64, f64, f64, f64)>,
    t: f64,
    x: f64,
    y: f64,
    cam: f64,
    view_deg: f64,
) -> bool {
    rs::place_keyframe(last, t, x, y, cam, view_deg)
}

/// Is the scan refinement of an image vote trusted? (ok, reason).
#[pyfunction]
fn refine_agree(
    vote: &Bound<'_, PyAny>,
    look_fit: Option<&Bound<'_, PyAny>>,
    driven_fit: Option<&Bound<'_, PyAny>>,
) -> PyResult<(bool, String)> {
    Ok(rs::refine_agree(
        pose_of(vote)?,
        opt_pose(look_fit)?,
        opt_pose(driven_fit)?,
    ))
}

/// A saved map as a goal's plan prior: (wall cell centres (N, 2), observed cell centres (M, 2)), map frame.
/// submaps: any objects with points and observed.
#[pyfunction]
#[pyo3(signature = (submaps, poses, res=mt::CELL_M, wall_frac=mt::PRIOR_WALL_FRAC))]
fn prior_layers<'py>(
    py: Python<'py>,
    submaps: &Bound<'py, PyAny>,
    poses: &Bound<'py, PyAny>,
    res: f64,
    wall_frac: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let subs = submaps_of(submaps)?;
    let poses: Vec<Pose3> = rows_any(poses)?;
    let (w, s) = py.detach(|| mt::prior_layers(&subs, poses.iter().copied(), res, wall_frac));
    Ok((rows_py(py, &w)?, rows_py(py, &s)?))
}

/// An image's landmarks (n, 3) float32, or None, moved by the pose T (back: from the map's frame to T's).
#[pyfunction]
#[pyo3(name = "_lm_moved", signature = (lm, T, back=false))]
#[allow(non_snake_case)]
fn lm_moved<'py>(
    py: Python<'py>,
    lm: Option<&Bound<'py, PyAny>>,
    T: &Bound<'py, PyAny>,
    back: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(lm) = some(lm) else { return Ok(None) };
    let pts: Vec<[f32; 3]> = rows::<f32, 3>(lm, "float32")?;
    let out = mt::lm_moved(Some(&pts), pose_of(T)?, back).unwrap_or_default();
    Ok(Some(rows_py(py, &out)?))
}

/// Two SavedMaps in the same frame -> one.
#[pyfunction]
fn merge(py: Python<'_>, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PySavedMap> {
    let (a, b) = (map_rust(py, a, true)?, map_rust(py, b, true)?);
    let m = py.detach(|| mt::merge(&a, &b));
    map_py(py, m)
}

/// The indices of old's submaps to keep when new submaps (map frame poses) are merged in.
#[pyfunction]
#[pyo3(signature = (old, new_subs, new_poses, protect=None))]
fn trim(
    py: Python<'_>,
    old: &Bound<'_, PyAny>,
    new_subs: &Bound<'_, PyAny>,
    new_poses: &Bound<'_, PyAny>,
    protect: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<usize>> {
    let old = map_rust(py, old, false)?;
    let subs = submaps_of(new_subs)?;
    let poses: Vec<Pose3> = rows_any(new_poses)?;
    let protect: Vec<String> = match some(protect) {
        Some(p) => p.try_iter()?.map(|r| r?.extract()).collect::<PyResult<_>>()?,
        None => Vec::new(),
    };
    Ok(py.detach(|| {
        let p: Vec<&str> = protect.iter().map(String::as_str).collect();
        mt::trim(&old, &subs, &poses, &p)
    }))
}

/// A saved map's walls and observed floor: does a new submap agree with it? (see slam_shadow.py)
#[pyclass(name = "MapCheck", module = "navette.runtime.slam_shadow", frozen)]
pub struct PyMapCheck {
    inner: MapCheck,
}

#[pymethods]
impl PyMapCheck {
    #[new]
    fn new(py: Python<'_>, saved: &Bound<'_, PyAny>) -> PyResult<Self> {
        let m = map_rust(py, saved, false)?;
        Ok(Self {
            inner: py.detach(|| MapCheck::new(&m)),
        })
    }

    #[getter]
    fn empty(&self) -> bool {
        self.inner.empty
    }

    /// The fraction of the submap's wall points (at pose, map frame) on the saved map's observed floor, far
    /// from its walls.
    fn free_fraction(&self, sm: &Bound<'_, PyAny>, pose: &Bound<'_, PyAny>) -> PyResult<f64> {
        Ok(self.inner.free_fraction(&submap_of(sm, 0)?, pose_of(pose)?))
    }

    /// m without the submaps that disagree and the images taken during them: (map, kept image indices,
    /// submaps dropped); m itself when none disagrees.
    fn consistent_part<'py>(
        &self,
        py: Python<'py>,
        m: &Bound<'py, PyAny>,
        kf_frames: Vec<i64>,
    ) -> PyResult<(Py<PyAny>, Vec<usize>, usize)> {
        let rm = map_rust(py, m, true)?;
        let (out, kept, n_bad) = py.detach(|| self.inner.consistent_part(rm, &kf_frames));
        if n_bad == 0 {
            return Ok((m.clone().unbind(), kept, 0));
        }
        Ok((Py::new(py, map_py(py, out)?)?.into_any(), kept, n_bad))
    }
}

// ---------------------------------------------------------------------------------------------- shared values

/// A chunk's front end, place database or the saved map's places, reached in the shadow.
struct InShadow {
    h: Handle,
    id: u64,
}

impl InShadow {
    fn chunk<R>(&self, f: impl FnOnce(&mut Chunk) -> R) -> Result<R, String> {
        let id = self.id;
        read(&self.h).with_core(|c| match c.chunks.iter_mut().find(|k| k.id == id) {
            Some(k) => Ok(f(k)),
            None => Err(format!("chunk {id}: not in the shadow any more")),
        })
    }
}

struct ChunkFe(InShadow);

impl super::conv::Access<SlamFrontEnd> for ChunkFe {
    fn access(&self, f: &mut dyn FnMut(&mut SlamFrontEnd)) -> Result<(), String> {
        self.0.chunk(|k| f(&mut k.fe))
    }
}

struct ChunkDb(InShadow);

impl super::conv::Access<PlaceDB> for ChunkDb {
    fn access(&self, f: &mut dyn FnMut(&mut PlaceDB)) -> Result<(), String> {
        self.0.chunk(|k| f(&mut k.db))
    }
}

/// The shadow's saved map's places (copied out of the map it shares with the loop's prior at the first
/// access: Arc::make_mut).
struct SavedPlaces(Handle);

impl super::conv::Access<PlaceDB> for SavedPlaces {
    fn access(&self, f: &mut dyn FnMut(&mut PlaceDB)) -> Result<(), String> {
        read(&self.0).with_core(|c| match c.saved.as_mut() {
            Some(s) => match Arc::make_mut(s).places.as_mut() {
                Some(p) => {
                    f(p);
                    Ok(())
                }
                None => Err("the saved map has no places".into()),
            },
            None => Err("no saved map".into()),
        })
    }
}

// ---------------------------------------------------------------------------------------------- Chunk

/// A chunk of the shadow (the frames between two handlings), read and written in the shadow's worker state.
#[pyclass(name = "Chunk", module = "navette.runtime.slam_shadow", frozen)]
pub struct PyChunk {
    h: Handle,
    #[pyo3(get)]
    id: u64,
}

impl PyChunk {
    fn with<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut Chunk) -> R + Send) -> PyResult<R> {
        let s = InShadow {
            h: self.h.clone(),
            id: self.id,
        };
        py.detach(|| s.chunk(f)).map_err(rt_err)
    }
}

#[pymethods]
impl PyChunk {
    #[getter]
    fn fe(&self) -> PySlamFrontEnd {
        PySlamFrontEnd::shared(Arc::new(ChunkFe(InShadow {
            h: self.h.clone(),
            id: self.id,
        })))
    }

    #[getter]
    fn db(&self) -> PyPlaceDB {
        PyPlaceDB::shared(Arc::new(ChunkDb(InShadow {
            h: self.h.clone(),
            id: self.id,
        })))
    }

    /// map <- this chunk's loop-corrected frame, or None.
    #[getter(T)]
    fn get_t(&self, py: Python<'_>) -> PyResult<Option<(f64, f64, f64)>> {
        Ok(self.with(py, |k| k.t)?.map(tuple3))
    }

    #[setter(T)]
    fn set_t(&self, py: Python<'_>, v: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let t = opt_pose(v)?;
        self.with(py, move |k| k.t = t)
    }

    #[getter(confirmed)]
    fn get_confirmed(&self, py: Python<'_>) -> PyResult<bool> {
        self.with(py, |k| k.confirmed)
    }

    #[setter(confirmed)]
    fn set_confirmed(&self, py: Python<'_>, v: bool) -> PyResult<()> {
        self.with(py, move |k| k.confirmed = v)
    }

    #[getter]
    fn frames(&self, py: Python<'_>) -> PyResult<usize> {
        self.with(py, |k| k.frames)
    }

    #[getter]
    fn cum(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        self.with(py, |k| k.cum.clone())
    }

    #[getter]
    fn last_odom(&self, py: Python<'_>) -> PyResult<Option<(f64, f64, f64)>> {
        Ok(self.with(py, |k| k.last_odom)?.map(tuple3))
    }

    #[getter]
    fn last_kf(&self, py: Python<'_>) -> PyResult<Option<(f64, f64, f64, f64)>> {
        self.with(py, |k| k.last_kf)
    }

    /// The place keyframes' front-end frames (a list proxy: append, item assignment write through).
    #[getter]
    fn kf_frames(&self) -> PyKfFrames {
        PyKfFrames {
            h: self.h.clone(),
            id: self.id,
        }
    }

    #[setter(kf_frames)]
    fn set_kf_frames(&self, py: Python<'_>, v: Vec<i64>) -> PyResult<()> {
        self.with(py, move |k| k.kf_frames = v)
    }

    #[getter(last_retry)]
    fn get_last_retry(&self, py: Python<'_>) -> PyResult<f64> {
        self.with(py, |k| k.last_retry)
    }

    #[setter(last_retry)]
    fn set_last_retry(&self, py: Python<'_>, v: f64) -> PyResult<()> {
        self.with(py, move |k| k.last_retry = v)
    }

    /// The accepted look waiting for its scan refinement: a dict (vote, anchor, start, end, look_n, retry,
    /// anchor_frame) or None.
    #[getter(refine)]
    fn get_refine<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.with(py, |k| k.refine.clone())?
            .map(|r| refine_py(py, &r))
            .transpose()
    }

    /// Only None (the refinement dropped) can be set.
    #[setter(refine)]
    fn set_refine(&self, py: Python<'_>, v: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        if some(v).is_some() {
            return Err(PyValueError::new_err("refine: only None can be set"));
        }
        self.with(py, |k| k.refine = None)
    }

    /// Placements that agree (T = their mean), a list of tuples.
    #[getter(fixes)]
    fn get_fixes(&self, py: Python<'_>) -> PyResult<Vec<(f64, f64, f64)>> {
        Ok(self
            .with(py, |k| k.fixes.clone())?
            .into_iter()
            .map(tuple3)
            .collect())
    }

    #[setter(fixes)]
    fn set_fixes(&self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let f: Vec<Pose3> = v.try_iter()?.map(|p| pose_of(&p?)).collect::<PyResult<_>>()?;
        self.with(py, move |k| k.fixes = f)
    }

    #[getter]
    fn loops(&self, py: Python<'_>) -> PyResult<usize> {
        self.with(py, |k| k.loops)
    }

    #[getter]
    fn n_logged(&self, py: Python<'_>) -> PyResult<usize> {
        self.with(py, |k| k.n_logged)
    }

    /// This chunk as a SavedMap in the map frame (T, default its own). corrections: the images moved by these
    /// (one per front-end frame) instead of the front end's.
    #[pyo3(signature = (T=None, corrections=None))]
    #[allow(non_snake_case)]
    fn as_map(
        &self,
        py: Python<'_>,
        T: Option<&Bound<'_, PyAny>>,
        corrections: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PySavedMap> {
        let t = opt_pose(T)?;
        let corr: Option<Vec<Pose3>> = some(corrections).map(rows_any).transpose()?;
        let m = self
            .with(py, move |k| k.as_map_with(t, corr.as_deref()))?
            .map_err(rt_err)?;
        map_py(py, m)
    }

    /// The keyframe images at their loop-corrected poses (chunk frame), a new PlaceDB.
    fn places(&self, py: Python<'_>) -> PyResult<PyPlaceDB> {
        Ok(PyPlaceDB::owned(self.with(py, |k| k.places())?))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<PyChunk>()
            .is_ok_and(|o| Arc::ptr_eq(&o.get().h, &self.h) && o.get().id == self.id)
    }

    fn __hash__(&self) -> u64 {
        self.id
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let (t, frames, conf) = self.with(py, |k| (k.t, k.frames, k.confirmed))?;
        Ok(format!(
            "<Chunk {}: {frames} frames, T {:?}, confirmed {conf}>",
            self.id, t
        ))
    }
}

/// A chunk's kf_frames, as a list writing through.
#[pyclass(
    name = "KeyframeFrames",
    module = "navette.runtime.slam_shadow",
    frozen,
    sequence
)]
pub struct PyKfFrames {
    h: Handle,
    id: u64,
}

impl PyKfFrames {
    fn with<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut Vec<i64>) -> R + Send) -> PyResult<R> {
        let s = InShadow {
            h: self.h.clone(),
            id: self.id,
        };
        py.detach(|| s.chunk(|k| f(&mut k.kf_frames))).map_err(rt_err)
    }

    fn list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.with(py, |v| v.clone())?)
    }
}

#[pymethods]
impl PyKfFrames {
    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.with(py, |v| v.len())
    }

    fn __getitem__<'py>(&self, py: Python<'py>, i: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.list(py)?.as_any().get_item(i)
    }

    fn __setitem__(&self, py: Python<'_>, i: isize, v: i64) -> PyResult<()> {
        let r = self.with(py, move |l| {
            let n = l.len() as isize;
            let k = if i < 0 { i + n } else { i };
            if k < 0 || k >= n {
                return false;
            }
            l[k as usize] = v;
            true
        })?;
        if r {
            Ok(())
        } else {
            Err(pyo3::exceptions::PyIndexError::new_err(
                "list assignment index out of range",
            ))
        }
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.list(py)?.as_any().try_iter().map(|i| i.into_any())
    }

    fn __eq__<'py>(&self, py: Python<'py>, other: &Bound<'py, PyAny>) -> PyResult<bool> {
        if other.cast::<PySlice>().is_ok() {
            return Ok(false);
        }
        self.list(py)?.as_any().eq(other)
    }

    fn append(&self, py: Python<'_>, v: i64) -> PyResult<()> {
        self.with(py, move |l| l.push(v))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.list(py)?.repr()?.to_string())
    }
}

// ---------------------------------------------------------------------------------------------- hooks

/// A Python relocalisation worker (the constructor's `reloc_worker` factory's object): relocalise(views,
/// extras, use_geo) -> (PlaceResult, note, info), close().
struct PyRelocaliser {
    obj: Py<PyAny>,
}

impl Relocaliser for PyRelocaliser {
    fn relocalise(&mut self, views: &[View], extras: Extras, use_geo: bool) -> Result<Answer, String> {
        Python::attach(|py| {
            let r = (|| -> PyResult<Answer> {
                let a = self.obj.bind(py).call_method1(
                    "relocalise",
                    (views_py(py, views)?, extras_py(py, &extras)?, use_geo),
                )?;
                answer_of(&a)
            })();
            r.map_err(|e| py_text(py, &e))
        })
    }

    fn close(&mut self) {
        Python::attach(|py| {
            if let Err(e) = self.obj.bind(py).call_method0("close") {
                e.write_unraisable(py, Some(self.obj.bind(py)));
            }
        })
    }
}

/// A relocaliser hook: f(db, views, PlaceParams(), camera=camera) (places.relocalise_views' call) or
/// f(db, views, camera) (georeloc.relocalise_geo's); db: a copy of the reference.
fn reloc_hook(f: Py<PyAny>, votes: bool) -> Arc<RelocFn> {
    Arc::new(
        move |db: &PlaceDB, views: &[View], cam: Option<&FloorCamera>| -> Result<PlaceResult, String> {
            Python::attach(|py| {
                let r = (|| -> PyResult<PlaceResult> {
                    let d = Py::new(py, PyPlaceDB::owned(db.clone()))?;
                    let v = views_py(py, views)?;
                    let c = camera_opt_py(py, cam)?;
                    let out = if votes {
                        let kw = PyDict::new(py);
                        kw.set_item("camera", c)?;
                        let p = Py::new(py, PyPlaceParams::from_rust(&Default::default()))?;
                        f.bind(py).call((d, v, p), Some(&kw))?
                    } else {
                        f.bind(py).call1((d, v, c))?
                    };
                    result_of(&out)
                })();
                r.map_err(|e| py_text(py, &e))
            })
        },
    )
}

// ---------------------------------------------------------------------------------------------- SlamShadow

/// SLAM in shadow mode (see slam_shadow.py): the map of a home across runs, the relocalisation at START.
/// cfg: the robot config (navette.config.Config); home: the map's name.
#[pyclass(name = "SlamShadow", module = "navette.runtime.slam_shadow", frozen)]
pub struct PySlamShadow {
    pub h: Handle,
    #[pyo3(get)]
    cfg: Py<PyAny>,
    #[pyo3(get)]
    home: String,
    #[pyo3(get)]
    run: String,
    #[pyo3(get)]
    log: Py<PyAny>,
    #[pyo3(get)]
    out_dir: Py<PyAny>,
    /// the relocalisation worker's Python object (a factory's), if any
    reloc_obj: Arc<Mutex<Option<Py<PyAny>>>>,
    /// the object given to the xfeat setter
    xfeat_obj: Mutex<Option<Py<PyAny>>>,
}

impl PySlamShadow {
    /// The shared state a Live reads.
    pub fn live_shared(&self, py: Python<'_>) -> navette_runtime::slam::live::SharedLive {
        let h = self.h.clone();
        py.detach(move || read(&h).live_shared())
    }

    fn sh<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&SlamShadow) -> R + Send) -> R {
        let h = &self.h;
        py.detach(|| f(&read(h)))
    }

    fn core<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut ShadowCore) -> R + Send) -> R {
        let h = &self.h;
        py.detach(|| read(h).with_core(f))
    }

    fn chunk_py(&self, id: u64) -> PyChunk {
        PyChunk {
            h: self.h.clone(),
            id,
        }
    }
}

#[pymethods]
impl PySlamShadow {
    #[classattr]
    #[pyo3(name = "MATCH_COLS")]
    fn match_cols() -> Vec<&'static str> {
        rs::MATCH_COLS.to_vec()
    }

    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (cfg, home, run="", log=None, threaded=false, out_dir=None, reloc_process=false, reloc_worker=None))]
    fn new(
        py: Python<'_>,
        cfg: &Bound<'_, PyConfig>,
        home: &str,
        run: &str,
        log: Option<&Bound<'_, PyAny>>,
        threaded: bool,
        out_dir: Option<&Bound<'_, PyAny>>,
        reloc_process: bool,
        reloc_worker: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let rcfg = cfg.borrow().to_rust(py)?;
        let log_obj = match log {
            Some(l) if !l.is_none() => l.clone(),
            _ => py.import("builtins")?.getattr("print")?,
        };
        let rlog: Log = py_log(&log_obj, None);
        // onnxruntime for [slam] reloc = "geo" (not found: the shadow logs the ORB fallback)
        if rcfg.slam.reloc == "geo" {
            if let Err(e) = init_ort(py) {
                e.write_unraisable(py, None);
            }
        }
        let out = some(out_dir)
            .map(|d| super::conv::path_of(d).map(PathBuf::from))
            .transpose()?;
        let reloc_obj: Arc<Mutex<Option<Py<PyAny>>>> = Arc::default();
        let mut hooks = rs::Hooks::default();
        if let Some(f) = reloc_worker.filter(|f| !f.is_none(py)) {
            let slot = reloc_obj.clone();
            let lo = log_obj.clone().unbind();
            hooks.reloc_worker = Some(
                Arc::new(move |p: WorkerPaths, _log: Log| -> Box<dyn Relocaliser> {
                    Python::attach(|py| {
                        let path = |p: &Option<PathBuf>| match p {
                            Some(p) => p.display().to_string().into_pyobject(py).map(|s| s.into_any()),
                            None => Ok(py.None().into_bound(py)),
                        };
                        let r = (|| -> PyResult<Py<PyAny>> {
                            let args = (
                                path(&p.map)?,
                                p.vocab.display().to_string(),
                                path(&p.calib)?,
                                lo.bind(py),
                            );
                            Ok(f.bind(py).call1(args)?.unbind())
                        })();
                        let obj = r.unwrap_or_else(|e| {
                            e.write_unraisable(py, Some(f.bind(py)));
                            py.None()
                        });
                        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(obj.clone_ref(py));
                        Box::new(PyRelocaliser { obj }) as Box<dyn Relocaliser>
                    })
                }) as Arc<WorkerFactory>,
            );
        }
        let opts = ShadowOptions {
            run: run.into(),
            threaded,
            out_dir: out.clone(),
            reloc_process,
            hooks,
        };
        let home_s = home.to_string();
        let sh = py
            .detach(move || SlamShadow::new(&rcfg, &home_s, rlog, opts))
            .map_err(rt_err)?;
        Ok(Self {
            h: Arc::new(RwLock::new(sh)),
            cfg: cfg.as_any().getattr("slam")?.unbind(),
            home: home.into(),
            run: run.into(),
            log: log_obj.unbind(),
            out_dir: match out_dir {
                Some(d) => d.clone().unbind(),
                None => py.None(),
            },
            reloc_obj,
            xfeat_obj: Mutex::new(None),
        })
    }

    // --- inputs

    /// One navigation step's data: t, odom (x, y, theta), scan, camera height and heading, gray (h, w) uint8
    /// or None, driving, up_c (camera frame) or None, cam_offset (forward, left), full_look.
    #[pyo3(signature = (t, odom, scan, cam_h, cam_heading, gray=None, driving=true, up_c=None, cam_offset=(0.0, 0.0), full_look=false))]
    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        py: Python<'_>,
        t: f64,
        odom: &Bound<'_, PyAny>,
        scan: &Bound<'_, PyAny>,
        cam_h: f64,
        cam_heading: f64,
        gray: Option<&Bound<'_, PyAny>>,
        driving: bool,
        up_c: Option<&Bound<'_, PyAny>>,
        cam_offset: (f64, f64),
        full_look: bool,
    ) -> PyResult<()> {
        let a = StepArgs {
            t,
            odom: pose_of(odom)?,
            scan: scan_of(scan)?,
            cam_h,
            cam_heading,
            gray: some(gray).map(gray_of).transpose()?,
            driving,
            up_c: opt_pose(up_c)?,
            cam_offset,
            full_look,
        };
        self.sh(py, |s| s.step(a)).map_err(rt_err)
    }

    fn begin_look(&self, py: Python<'_>, cam_pose: &Bound<'_, PyAny>) -> PyResult<()> {
        let p = pose_of(cam_pose)?;
        self.sh(py, |s| s.begin_look(p)).map_err(rt_err)
    }

    fn request_end_look(&self, py: Python<'_>) -> PyResult<()> {
        self.sh(py, |s| s.request_end_look()).map_err(rt_err)
    }

    /// Relocalise the look's views now: the PlaceResult, or None (no reference).
    fn end_look(&self, py: Python<'_>) -> PyResult<Option<PyPlaceResult>> {
        self.sh(py, |s| s.end_look())
            .map_err(rt_err)?
            .map(|r| PyPlaceResult::from_rust(py, &r))
            .transpose()
    }

    fn set_goal(&self, py: Python<'_>, goal: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let g = opt_pose(goal)?;
        self.sh(py, |s| s.set_goal(g)).map_err(rt_err)
    }

    /// The saved map's (wall cell centres (N, 2), observed cell centres (M, 2)), map frame.
    fn prior_points<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let (w, s) = self.sh(py, |s| s.prior_points());
        Ok((rows_py(py, &w)?, rows_py(py, &s)?))
    }

    fn request_checkpoint(&self, py: Python<'_>) -> PyResult<()> {
        self.sh(py, |s| s.request_checkpoint()).map_err(rt_err)
    }

    /// Let the worker finish its queue (timeout_s at most), then stop it and the relocalisation worker.
    #[pyo3(signature = (timeout_s=60.0))]
    fn close(&self, py: Python<'_>, timeout_s: f64) {
        let h = &self.h;
        py.detach(|| write(h).close_timeout(timeout_s));
    }

    /// End of the run: the paths written.
    fn save(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let h = &self.h;
        let r = py.detach(|| write(h).save()).map_err(rt_err)?;
        Ok(r.iter().map(|p| p.display().to_string()).collect())
    }

    /// samples: [(t, gyro, acc), ...].
    fn add_imu(&self, py: Python<'_>, samples: &Bound<'_, PyAny>) -> PyResult<()> {
        let s = imu_samples_from_py(samples)?;
        self.sh(py, |sh| sh.add_imu(&s));
        Ok(())
    }

    fn set_moving(&self, py: Python<'_>, on: bool, t: f64) {
        self.sh(py, |s| s.set_moving(on, t))
    }

    fn mark_stuck(&self, py: Python<'_>, t: f64) {
        self.sh(py, |s| s.mark_stuck(t))
    }

    #[pyo3(signature = (include_current=false))]
    fn has_reference(&self, py: Python<'_>, include_current: bool) -> bool {
        self.sh(py, |s| s.has_reference(include_current))
    }

    fn needs_reloc(&self, py: Python<'_>) -> bool {
        self.sh(py, |s| s.needs_reloc())
    }

    /// The place database to relocalise in (a new PlaceDB).
    fn reference(&self, py: Python<'_>) -> PyPlaceDB {
        PyPlaceDB::owned(self.core(py, |c| c.reference()))
    }

    /// Redraw view_jpg now.
    fn _update_view(&self, py: Python<'_>) {
        self.core(py, |c| c.update_view())
    }

    /// Chunk c's placement from a look (c: a Chunk, or any object with fe.corrections()).
    #[staticmethod]
    #[pyo3(signature = (c, pose, anchor, frame=None))]
    fn _placement(
        py: Python<'_>,
        c: &Bound<'_, PyAny>,
        pose: &Bound<'_, PyAny>,
        anchor: &Bound<'_, PyAny>,
        frame: Option<i64>,
    ) -> PyResult<(f64, f64, f64)> {
        let (pose, anchor) = (pose_of(pose)?, pose_of(anchor)?);
        let corr: Vec<Pose3> = match c.cast::<PyChunk>() {
            Ok(k) => k.get().with(py, |k| k.fe.corrections())?,
            Err(_) => rows_any(&c.getattr("fe")?.call_method0("corrections")?)?,
        };
        Ok(tuple3(ShadowCore::placement_with(&corr, pose, anchor, frame)))
    }

    // --- what the loop reads

    #[getter]
    fn status(&self, py: Python<'_>) -> String {
        self.sh(py, |s| s.status())
    }

    #[getter]
    fn last(&self, py: Python<'_>) -> PyResult<Option<PyPlaceResult>> {
        self.sh(py, |s| s.last())
            .map(|r| PyPlaceResult::from_rust(py, &r))
            .transpose()
    }

    #[getter]
    fn looks(&self, py: Python<'_>) -> usize {
        self.sh(py, |s| s.looks())
    }

    #[getter]
    fn dropped(&self, py: Python<'_>) -> usize {
        self.sh(py, |s| s.dropped())
    }

    /// Jobs waiting for the worker (0 when not threaded).
    #[getter]
    fn pending(&self, py: Python<'_>) -> usize {
        self.sh(py, |s| s.pending())
    }

    #[getter]
    fn relocalising(&self, py: Python<'_>) -> bool {
        self.sh(py, |s| s.relocalising())
    }

    #[getter]
    fn saving(&self, py: Python<'_>) -> bool {
        self.sh(py, |s| s.saving())
    }

    #[getter]
    fn view_jpg<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.sh(py, |s| s.view_jpg()).map(|b| PyBytes::new(py, &b))
    }

    #[getter]
    fn view_frame<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.sh(py, |s| s.view_frame())
            .map(|v| json_py(py, &v))
            .transpose()
    }

    #[getter]
    fn goal(&self, py: Python<'_>) -> Option<(f64, f64, f64)> {
        self.sh(py, |s| s.goal()).map(tuple3)
    }

    /// [slam] live: the current chunk's latest published corrections (a Correction), or None.
    #[getter(correction)]
    fn get_correction(&self, py: Python<'_>) -> Option<PyCorrection> {
        self.sh(py, |s| s.correction()).map(|c| PyCorrection { inner: c })
    }

    /// Publish a correction as the worker does (tests).
    #[setter(correction)]
    fn set_correction(&self, py: Python<'_>, v: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let c = some(v).map(correction_of).transpose()?;
        let shared = self.live_shared(py);
        py.detach(move || shared.lock().unwrap_or_else(|e| e.into_inner()).correction = c);
        Ok(())
    }

    #[getter]
    fn vocab(&self, py: Python<'_>) -> PyVocabulary {
        PyVocabulary {
            inner: self.core(py, |c| c.vocab.clone()),
        }
    }

    /// The home's saved map at launch (a SavedMap; its places a PlaceDB on the shadow's), or None.
    #[getter]
    fn saved(&self, py: Python<'_>) -> PyResult<Option<PySavedMap>> {
        let m = self.core(py, |c| {
            c.saved.as_ref().map(|s| {
                (
                    s.submaps.clone(),
                    s.poses.clone(),
                    s.places.is_some(),
                    s.meta.clone(),
                    s.sub_runs.clone(),
                )
            })
        });
        let Some((subs, poses, has_places, meta, runs)) = m else {
            return Ok(None);
        };
        let places = if has_places {
            Py::new(py, PyPlaceDB::shared(Arc::new(SavedPlaces(self.h.clone()))))?.into_any()
        } else {
            py.None()
        };
        Ok(Some(saved_py(py, &subs, &poses, places, &meta, runs.as_deref())?))
    }

    /// The floor camera (FloorCamera) of the calibration, or None.
    #[getter(camera)]
    fn get_camera(&self, py: Python<'_>) -> PyResult<Option<PyFloorCamera>> {
        self.core(py, |c| c.camera.clone())
            .map(|c| camera_py(py, &c))
            .transpose()
    }

    #[setter(camera)]
    fn set_camera(&self, py: Python<'_>, v: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let cam = some(v).map(camera_rust).transpose()?;
        self.core(py, move |c| c.camera = cam);
        Ok(())
    }

    /// The XFeat extractor ([slam] reloc = "geo"): the object set, None without one; True for the one the
    /// shadow made itself from the config.
    #[getter(xfeat)]
    fn get_xfeat(&self, py: Python<'_>) -> Py<PyAny> {
        if let Some(o) = &*self.xfeat_obj.lock().unwrap_or_else(|e| e.into_inner()) {
            return o.clone_ref(py);
        }
        if self.core(py, |c| c.xfeat.is_some()) {
            true.into_pyobject(py)
                .map_or_else(|_| py.None(), |b| b.to_owned().into_any().unbind())
        } else {
            py.None()
        }
    }

    /// Any object with features(gray) -> (keypoints (n, 2) float32, descriptors (n, 64) int8), or None.
    #[setter(xfeat)]
    fn set_xfeat(&self, py: Python<'_>, v: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let x = some(v).map(|o| extractor_of(o).0);
        self.core(py, move |c| c.xfeat = x);
        *self.xfeat_obj.lock().unwrap_or_else(|e| e.into_inner()) = some(v).map(|o| o.clone().unbind());
        Ok(())
    }

    /// The chunks (Chunk proxies), the current one last.
    #[getter]
    fn chunks(&self, py: Python<'_>) -> Vec<PyChunk> {
        let ids = self.core(py, |c| c.chunks.iter().map(|k| k.id).collect::<Vec<_>>());
        ids.into_iter().map(|id| self.chunk_py(id)).collect()
    }

    /// The current chunk.
    #[getter]
    fn chunk(&self, py: Python<'_>) -> PyChunk {
        let id = self.core(py, |c| c.chunk().id);
        self.chunk_py(id)
    }

    /// The relocalisation worker's object (a reloc_worker factory's), True for the shadow's own, None without.
    #[getter]
    fn reloc(&self, py: Python<'_>) -> Py<PyAny> {
        if let Some(o) = &*self.reloc_obj.lock().unwrap_or_else(|e| e.into_inner()) {
            return o.clone_ref(py);
        }
        if self.core(py, |c| c.reloc.is_some()) {
            true.into_pyobject(py)
                .map_or_else(|_| py.None(), |b| b.to_owned().into_any().unbind())
        } else {
            py.None()
        }
    }

    #[getter]
    fn path(&self, py: Python<'_>) -> String {
        self.core(py, |c| c.path.display().to_string())
    }

    #[getter]
    fn maps_dir(&self, py: Python<'_>) -> String {
        self.core(py, |c| c.maps_dir.display().to_string())
    }

    #[getter]
    fn trim(&self, py: Python<'_>) -> bool {
        self.core(py, |c| c.trim)
    }

    // --- test hooks (the Python tests' monkeypatching)

    /// slam_shadow.TRIM for this shadow.
    fn set_trim(&self, py: Python<'_>, on: bool) {
        self.core(py, move |c| c.trim = on)
    }

    /// places.relocalise_views replaced by f(db, views, params, camera=...) -> PlaceResult; None: the real
    /// one.
    fn set_votes(&self, py: Python<'_>, f: Option<Py<PyAny>>) {
        let hook = f.filter(|f| !f.is_none(py)).map(|f| reloc_hook(f, true));
        self.core(py, move |c| c.hooks.relocalisers.votes = hook)
    }

    /// georeloc.relocalise_geo replaced by f(db, views, camera) -> PlaceResult; None: the real one.
    fn set_geo(&self, py: Python<'_>, f: Option<Py<PyAny>>) {
        let hook = f.filter(|f| !f.is_none(py)).map(|f| reloc_hook(f, false));
        self.core(py, move |c| c.hooks.relocalisers.geo = hook)
    }

    /// georeloc.build_landmarks replaced by f(db, camera, only=[...]) -> number built; db: a PlaceDB copy whose
    /// lms are written back after the call. None: the real one.
    fn set_build_landmarks(&self, py: Python<'_>, f: Option<Py<PyAny>>) {
        let hook = f.filter(|f| !f.is_none(py)).map(|f| {
            Arc::new(
                move |db: &mut PlaceDB, cam: Option<&FloorCamera>, only: &[usize]| -> usize {
                    Python::attach(|py| {
                        let r = (|| -> PyResult<usize> {
                            let d = Py::new(py, PyPlaceDB::owned(db.clone()))?;
                            let kw = PyDict::new(py);
                            kw.set_item("only", PyList::new(py, only)?)?;
                            let n: usize = f
                                .bind(py)
                                .call((d.clone_ref(py), camera_opt_py(py, cam)?), Some(&kw))?
                                .extract()?;
                            let lms = d.get().with(py, |x| x.lms.clone())?;
                            db.lms = lms;
                            Ok(n)
                        })();
                        r.unwrap_or_else(|e| {
                            e.write_unraisable(py, Some(f.bind(py)));
                            0
                        })
                    })
                },
            ) as Arc<rs::LandmarksFn>
        });
        self.core(py, move |c| c.hooks.build_landmarks = hook)
    }

    /// slam_shadow.refine_agree replaced by f(vote, look_fit, driven_fit) -> (bool, str); None: the real one.
    fn set_refine_agree(&self, py: Python<'_>, f: Option<Py<PyAny>>) {
        let hook = f.filter(|f| !f.is_none(py)).map(|f| {
            Arc::new(
                move |vote: Pose3, a: Option<Pose3>, b: Option<Pose3>| -> (bool, String) {
                    Python::attach(|py| {
                        f.call1(py, (tuple3(vote), a.map(tuple3), b.map(tuple3)))
                            .and_then(|r| r.extract::<(bool, String)>(py))
                            .unwrap_or_else(|e| (false, py_text(py, &e)))
                    })
                },
            ) as Arc<RefineAgreeFn>
        });
        self.core(py, move |c| c.hooks.refine_agree = hook)
    }

    /// SlamShadow._refine replaced by f(c, refine, look_subs, driven_subs) (c: the chunk's {"id", "T",
    /// "frames", "confirmed"}, refine: its refine dict, the submaps fitted: Submap lists); None: the real one.
    fn set_refine(&self, py: Python<'_>, f: Option<Py<PyAny>>) {
        let hook = f.filter(|f| !f.is_none(py)).map(|f| {
            Arc::new(move |c: &Chunk, r: &Refine, s1: &[Submap], s2: &[Submap]| {
                Python::attach(|py| {
                    let res = (|| -> PyResult<()> {
                        let d = PyDict::new(py);
                        d.set_item("id", c.id)?;
                        d.set_item("T", c.t.map(tuple3))?;
                        d.set_item("frames", c.frames)?;
                        d.set_item("confirmed", c.confirmed)?;
                        f.bind(py)
                            .call1((d, refine_py(py, r)?, submaps_py(py, s1)?, submaps_py(py, s2)?))?;
                        Ok(())
                    })();
                    if let Err(e) = res {
                        e.write_unraisable(py, Some(f.bind(py)));
                    }
                })
            }) as Arc<RefineFn>
        });
        self.core(py, move |c| c.hooks.refine = hook)
    }

    /// SlamShadow._locate replaced by f(look) -> PlaceResult (look: {"anchor", "views", "grays", "start",
    /// "anchor_frame", "retry", "last", "chunk"}); None: the real one.
    fn set_locate(&self, py: Python<'_>, f: Option<Py<PyAny>>) {
        let hook = f.filter(|f| !f.is_none(py)).map(|f| {
            Arc::new(move |l: &Look| -> Result<PlaceResult, String> {
                Python::attach(|py| {
                    let r = (|| -> PyResult<PlaceResult> {
                        let out = f.bind(py).call1((look_py(py, l)?,))?;
                        result_of(&out)
                    })();
                    r.map_err(|e| py_text(py, &e))
                })
            }) as Arc<rs::LocateFn>
        });
        self.core(py, move |c| c.hooks.locate = hook)
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!("<SlamShadow {}: {}>", self.home, self.status(py))
    }
}

// ---------------------------------------------------------------------------------------------- RelocLook

/// A navigator wrapper for a START that relocalises first (slam_shadow.py RelocLook): once is_driving(),
/// turn in place look_deg at look_w feeding the navigator's map (observe) and the shadow's views; then
/// shadow.request_end_look() while the robot holds still (shadow.relocalising); then the navigator takes over
/// (or, then_stop, the output says finished). nav: a navigator (any object); shadow: the bound SlamShadow or
/// any object with relocalising, begin_look(pose), request_end_look(). Other attributes are the navigator's.
#[pyclass(name = "RelocLook", module = "navette.runtime.slam_shadow")]
pub struct PyRelocLook {
    inner: Mutex<RelocLook>,
    errs: ErrSlot,
    #[pyo3(get)]
    nav: Py<PyAny>,
    #[pyo3(get)]
    shadow: Py<PyAny>,
    #[pyo3(get)]
    cfg: Py<PyAny>,
    #[pyo3(get)]
    is_driving: Py<PyAny>,
    #[pyo3(get)]
    log: Py<PyAny>,
    #[pyo3(get)]
    then_stop: bool,
}

fn empty_scan() -> Scan {
    Scan {
        bearing_deg: Vec::new(),
        seen: Vec::new(),
        obstacle: Vec::new(),
        near: Vec::new(),
        floor: Vec::new(),
        closest: Vec::new(),
    }
}

#[pymethods]
impl PyRelocLook {
    #[new]
    #[pyo3(signature = (nav, shadow, cfg, is_driving, log=None, then_stop=false))]
    fn new(
        py: Python<'_>,
        nav: &Bound<'_, PyAny>,
        shadow: &Bound<'_, PyAny>,
        cfg: &Bound<'_, PyConfig>,
        is_driving: &Bound<'_, PyAny>,
        log: Option<&Bound<'_, PyAny>>,
        then_stop: bool,
    ) -> PyResult<Self> {
        let log_obj = match log {
            Some(l) if !l.is_none() => l.clone(),
            _ => py.import("builtins")?.getattr("print")?,
        };
        let errs = ErrSlot::default();
        let ctx = Ctx {
            errs: errs.clone(),
            ..Default::default()
        };
        let slam: SharedSlam = Arc::new(Mutex::new(slam_of(shadow, &log_obj, ctx)));
        let f = is_driving.clone().unbind();
        let e2 = errs.clone();
        let driving = Box::new(move || {
            Python::attach(|py| match f.call0(py).and_then(|v| v.is_truthy(py)) {
                Ok(b) => b,
                Err(e) => {
                    e2.set(e);
                    false
                }
            })
        });
        let scfg = cfg.borrow().to_rust(py)?.slam;
        Ok(Self {
            inner: Mutex::new(RelocLook::new(
                nav_from_py(nav, errs.clone()),
                slam,
                &scfg,
                driving,
                then_stop,
            )),
            errs,
            nav: nav.clone().unbind(),
            shadow: shadow.clone().unbind(),
            cfg: cfg.as_any().getattr("slam")?.unbind(),
            is_driving: is_driving.clone().unbind(),
            log: log_obj.unbind(),
            then_stop,
        })
    }

    /// The look done (turned look_deg).
    #[getter]
    fn done(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).done
    }

    /// A navigator step (scan None: an empty scan for the navigator).
    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        py: Python<'_>,
        t: f64,
        dt: f64,
        pose: &Bound<'_, PyAny>,
        scan: &Bound<'_, PyAny>,
        cam_h: f64,
        a: f64,
        v: f64,
        w: f64,
        v_prev: f64,
    ) -> PyResult<Py<PyAny>> {
        let p = pose_of(pose)?;
        let s = if scan.is_none() {
            empty_scan()
        } else {
            scan_of(scan)?
        };
        let look = &self.inner;
        let out: NavOut = py.detach(|| {
            let mut l = look.lock().unwrap_or_else(|e| e.into_inner());
            Nav::step(&mut *l, t, dt, p, &s, cam_h, a, v, w, v_prev)
        });
        if let Some(e) = self.errs.take() {
            return Err(e);
        }
        Ok(Py::new(py, crate::rt::nav_loop::PyLoopNavOut::from(&out))?.into_any())
    }

    fn observe(
        &self,
        py: Python<'_>,
        t: f64,
        pose: &Bound<'_, PyAny>,
        scan: &Bound<'_, PyAny>,
        cam_h: f64,
    ) -> PyResult<()> {
        self.nav
            .bind(py)
            .call_method1("observe", (t, pose, scan, cam_h))?;
        Ok(())
    }

    fn __getattr__<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        self.nav.bind(py).getattr(name)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("MAX_QUEUE", rs::MAX_QUEUE)?;
    m.add("KF_MOVE_M", rs::KF_MOVE_M)?;
    m.add("KF_GAP_S", rs::KF_GAP_S)?;
    m.add("REFINE_M", rs::REFINE_M)?;
    m.add("REFINE_MAX_M", rs::REFINE_MAX_M)?;
    m.add("REFINE_AGREE_M", rs::REFINE_AGREE_M)?;
    m.add("REFINE_AGREE_DEG", rs::REFINE_AGREE_DEG)?;
    m.add("REFINE_MAX_JUMP_M", rs::REFINE_MAX_JUMP_M)?;
    m.add("REFINE_XY_M", rs::REFINE_XY_M)?;
    m.add("REFINE_TH_DEG", rs::REFINE_TH_DEG)?;
    m.add("CELL_M", mt::CELL_M)?;
    m.add("RETRY_M", rs::RETRY_M)?;
    m.add("RETRY_VIEWS", rs::RETRY_VIEWS)?;
    m.add("FIX_GATE_M", rs::FIX_GATE_M)?;
    m.add("FIX_GATE_DEG", rs::FIX_GATE_DEG)?;
    m.add("FIX_MIN_VIEWS", rs::FIX_MIN_VIEWS)?;
    m.add("VIEW_S", rs::VIEW_S)?;
    m.add("PRIOR_WALL_FRAC", mt::PRIOR_WALL_FRAC)?;
    m.add("CONSIST_FREE_MAX", mt::CONSIST_FREE_MAX)?;
    m.add("CONSIST_TOL_M", mt::CONSIST_TOL_M)?;
    m.add("CONSIST_RES", mt::CONSIST_RES)?;
    m.add("CONSIST_WALL_FRAC", mt::CONSIST_WALL_FRAC)?;
    m.add("TRIM", mt::TRIM)?;
    m.add("TRIM_WALL_M", mt::TRIM_WALL_M)?;
    m.add("TRIM_FRAC", mt::TRIM_FRAC)?;
    m.add("TRIM_DRES", mt::TRIM_DRES)?;
    m.add_function(wrap_pyfunction!(place_keyframe, m)?)?;
    m.add_function(wrap_pyfunction!(refine_agree, m)?)?;
    m.add_function(wrap_pyfunction!(prior_layers, m)?)?;
    m.add_function(wrap_pyfunction!(lm_moved, m)?)?;
    m.add_function(wrap_pyfunction!(merge, m)?)?;
    m.add_function(wrap_pyfunction!(trim, m)?)?;
    m.add_class::<PyMapCheck>()?;
    m.add_class::<PyChunk>()?;
    m.add_class::<PyKfFrames>()?;
    m.add_class::<PySlamShadow>()?;
    m.add_class::<PyRelocLook>()?;
    Ok(())
}
