//! `navette.slam.georeloc`: relocalisation by XFeat matches (navette_runtime::slam::georeloc).
//!
//! Functions taking a database take a PlaceDB (run on its Rust entries without the GIL) or any object with the
//! Python's duck-typed surface: poses, xfs, retrieve(desc, top_k, mask) (relocalise_geo / view_rays), plus atts,
//! lms (and has_landmarks) for the landmarks and the PnP ([`PyGeo`]); build_landmarks writes the landmarks it
//! builds back with `db.lms[i] = array` (only those: the others keep their objects).

use std::cell::RefCell;
use std::collections::BTreeMap;

use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use navette_runtime::slam::georeloc::{self as g, GeoParams, GeoSource, Ray, Solver};
use navette_runtime::slam::places::{Attitude, Desc, View, XFeatures};
use navette_runtime::slam::Pose3;

use super::conv::{arr, dataclass, err, pose_of, rows, rows_py, some, to_py, tuple3, vec_py};
use super::places::{
    att_of, camera_rust, kps_of, lm_of, mask_rust, views_rust, xf_of, PyPlaceDB, PyPlaceResult,
};

dataclass! {
    /// Relocalisation by XFeat parameters (georeloc.py GeoParams; defaults: navette_runtime's). solver: "pnp"
    /// or "snap".
    #[derive(Clone)]
    pub struct PyGeoParams as "GeoParams" in "navette.slam.georeloc" (py) {
        orb_top: usize = GeoParams::default().orb_top,
        top_c: usize = GeoParams::default().top_c,
        min_cos: f64 = GeoParams::default().min_cos,
        min_matches: usize = GeoParams::default().min_matches,
        ransac_px: f64 = GeoParams::default().ransac_px,
        ransac_iters: usize = GeoParams::default().ransac_iters,
        h_max: f64 = GeoParams::default().h_max,
        tilt_max: f64 = GeoParams::default().tilt_max,
        min_inliers: usize = GeoParams::default().min_inliers,
        cluster_deg: f64 = GeoParams::default().cluster_deg,
        min_views: usize = GeoParams::default().min_views,
        other_m: f64 = GeoParams::default().other_m,
        solver: String = "pnp".to_string(),
        snap_m: f64 = GeoParams::default().snap_m,
        lm_partners: usize = GeoParams::default().lm_partners,
        lm_min_b: f64 = GeoParams::default().lm_min_b,
        lm_max_b: f64 = GeoParams::default().lm_max_b,
        lm_max_dh: f64 = GeoParams::default().lm_max_dh,
        lm_min_par: f64 = GeoParams::default().lm_min_par,
        lm_max_d: f64 = GeoParams::default().lm_max_d,
        lm_max_z: f64 = GeoParams::default().lm_max_z,
        lm_px: f64 = GeoParams::default().lm_px,
        lm_min_obs: usize = GeoParams::default().lm_min_obs,
        lm_agree: f64 = GeoParams::default().lm_agree,
        pnp_top: usize = GeoParams::default().pnp_top,
        pnp_step_deg: f64 = GeoParams::default().pnp_step_deg,
        view_kp: usize = GeoParams::default().view_kp,
        view_min_orb: usize = GeoParams::default().view_min_orb,
        pnp_coarse_deg: f64 = GeoParams::default().pnp_coarse_deg,
        pnp_coarse_factor: f64 = GeoParams::default().pnp_coarse_factor,
        pnp_coarse_keep: usize = GeoParams::default().pnp_coarse_keep,
        pnp_stop_views: usize = GeoParams::default().pnp_stop_views,
        pnp_hyp: usize = GeoParams::default().pnp_hyp,
        pnp_px: f64 = GeoParams::default().pnp_px,
        pnp_min_v: f64 = GeoParams::default().pnp_min_v,
        pnp_min_inliers: usize = GeoParams::default().pnp_min_inliers,
        pnp_cluster_m: f64 = GeoParams::default().pnp_cluster_m,
        pnp_cluster_deg: f64 = GeoParams::default().pnp_cluster_deg,
        pnp_min_views: usize = GeoParams::default().pnp_min_views,
    }
}

fn solver_of(s: &str) -> Solver {
    // the Python compared `p.solver == "pnp"`: anything else is the snap
    if s == "pnp" {
        Solver::Pnp
    } else {
        Solver::Snap
    }
}

fn solver_name(s: Solver) -> String {
    match s {
        Solver::Pnp => "pnp",
        Solver::Snap => "snap",
    }
    .to_string()
}

macro_rules! geo_conv {
    ($($f:ident),*) => {
        impl PyGeoParams {
            pub fn to_rust(&self) -> GeoParams {
                GeoParams { $( $f: self.$f, )* solver: solver_of(&self.solver) }
            }

            pub fn from_rust(r: &GeoParams) -> Self {
                Self { $( $f: r.$f, )* solver: solver_name(r.solver) }
            }

            /// None: the defaults; a bound instance; or any object with the fields as attributes.
            pub fn rust_of(o: Option<&Bound<'_, PyAny>>) -> PyResult<GeoParams> {
                let Some(o) = some(o) else { return Ok(GeoParams::default()) };
                if let Ok(p) = o.cast::<Self>() {
                    return Ok(p.borrow().to_rust());
                }
                Ok(GeoParams {
                    $( $f: o.getattr(stringify!($f))?.extract()?, )*
                    solver: solver_of(&o.getattr("solver")?.extract::<String>()?),
                })
            }
        }
    };
}

geo_conv!(
    orb_top,
    top_c,
    min_cos,
    min_matches,
    ransac_px,
    ransac_iters,
    h_max,
    tilt_max,
    min_inliers,
    cluster_deg,
    min_views,
    other_m,
    snap_m,
    lm_partners,
    lm_min_b,
    lm_max_b,
    lm_max_dh,
    lm_min_par,
    lm_max_d,
    lm_max_z,
    lm_px,
    lm_min_obs,
    lm_agree,
    pnp_top,
    pnp_step_deg,
    view_kp,
    view_min_orb,
    pnp_coarse_deg,
    pnp_coarse_factor,
    pnp_coarse_keep,
    pnp_stop_views,
    pnp_hyp,
    pnp_px,
    pnp_min_v,
    pnp_min_inliers,
    pnp_cluster_m,
    pnp_cluster_deg,
    pnp_min_views
);

// ------------------------------------------------------------------------------------- duck-typed databases

/// A duck-typed database read once (poses, xfs, atts, lms), retrieve() called back with the GIL; the first
/// Python exception kept. `set` collects the landmarks build_landmarks makes, written back after.
pub struct PyGeo<'py> {
    obj: Bound<'py, PyAny>,
    poses: Vec<Pose3>,
    xfs: Vec<Option<XFeatures>>,
    atts: Vec<Option<Attitude>>,
    lms: Vec<Option<Vec<[f32; 3]>>>,
    has_lm: bool,
    set: BTreeMap<usize, ()>,
    err: RefCell<Option<PyErr>>,
}

/// The values of attribute `name` (a list), each converted (None kept as None); n None when it is missing.
fn column<'py, T>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    n: usize,
    f: impl Fn(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<Option<T>>> {
    if !obj.hasattr(name)? {
        return Ok((0..n).map(|_| None).collect());
    }
    obj.getattr(name)?
        .try_iter()?
        .map(|v| {
            let v = v?;
            if v.is_none() {
                Ok(None)
            } else {
                f(&v).map(Some)
            }
        })
        .collect()
}

impl<'py> PyGeo<'py> {
    pub fn new(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        let poses: Vec<Pose3> = obj
            .getattr("poses")?
            .try_iter()?
            .map(|p| pose_of(&p?))
            .collect::<PyResult<_>>()?;
        let n = poses.len();
        let xfs = column(obj, "xfs", n, xf_of)?;
        let atts = column(obj, "atts", n, att_of)?;
        let lms = column(obj, "lms", n, lm_of)?;
        let has_lm = match obj.getattr("has_landmarks") {
            Ok(h) => h.is_truthy()?,
            Err(_) => false,
        };
        if xfs.len() != n || atts.len() != n || lms.len() != n {
            return Err(err("a database's poses, xfs, atts and lms: one per image"));
        }
        Ok(Self {
            obj: obj.clone(),
            poses,
            xfs,
            atts,
            lms,
            has_lm,
            set: BTreeMap::new(),
            err: RefCell::new(None),
        })
    }

    fn fail(&self, e: PyErr) {
        self.err.borrow_mut().get_or_insert(e);
    }

    /// The first Python exception of the callbacks.
    pub fn check(&self) -> PyResult<()> {
        match self.err.borrow_mut().take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Write the landmarks set back to the object (`obj.lms[i] = array`).
    pub fn write_back(&self) -> PyResult<()> {
        if self.set.is_empty() {
            return Ok(());
        }
        let py = self.obj.py();
        let lms = self.obj.getattr("lms")?;
        for &i in self.set.keys() {
            let v = match &self.lms[i] {
                Some(l) => rows_py(py, l)?,
                None => py.None().into_bound(py),
            };
            lms.set_item(i, v)?;
        }
        Ok(())
    }
}

impl GeoSource for PyGeo<'_> {
    fn len(&self) -> usize {
        self.poses.len()
    }
    fn pose(&self, e: usize) -> Pose3 {
        self.poses[e]
    }
    fn xf(&self, e: usize) -> Option<&XFeatures> {
        self.xfs[e].as_ref()
    }
    fn att(&self, e: usize) -> Option<Attitude> {
        self.atts[e]
    }
    fn lm(&self, e: usize) -> Option<&[[f32; 3]]> {
        self.lms[e].as_deref()
    }
    fn set_lm(&mut self, e: usize, lm: Vec<[f32; 3]>) {
        self.lms[e] = Some(lm);
        self.set.insert(e, ());
    }
    fn retrieve(&self, desc: &[Desc], top_k: usize, mask: Option<&[bool]>) -> Vec<usize> {
        if self.err.borrow().is_some() {
            return Vec::new();
        }
        let py = self.obj.py();
        let r = (|| -> PyResult<Vec<usize>> {
            let m = match mask {
                Some(m) => vec_py(py, m),
                None => py.None().into_bound(py),
            };
            let out = self
                .obj
                .call_method1("retrieve", (rows_py(py, desc)?, top_k, m))?;
            let v: Vec<usize> = out.try_iter()?.map(|e| e?.extract()).collect::<PyResult<_>>()?;
            if let Some(&e) = v.iter().find(|&&e| e >= self.poses.len()) {
                return Err(PyIndexError::new_err(format!(
                    "retrieve: entry {e} of {}",
                    self.poses.len()
                )));
            }
            Ok(v)
        })();
        r.unwrap_or_else(|e| {
            self.fail(e);
            Vec::new()
        })
    }
    fn has_landmarks(&self) -> bool {
        self.has_lm
    }
}

/// Run f over a database: a PlaceDB's Rust entries (without the GIL), or a duck-typed object's.
fn on_db<R: Send>(
    py: Python<'_>,
    db: &Bound<'_, PyAny>,
    f: impl Fn(&mut dyn GeoSource) -> R + Send + Sync,
) -> PyResult<R> {
    if let Ok(d) = db.cast::<PyPlaceDB>() {
        return d.get().with(py, |d| f(d));
    }
    let mut src = PyGeo::new(db)?;
    let r = f(&mut src);
    src.check()?;
    src.write_back()?;
    Ok(r)
}

fn db_len(py: Python<'_>, db: &Bound<'_, PyAny>) -> PyResult<usize> {
    if let Ok(d) = db.cast::<PyPlaceDB>() {
        return d.get().with(py, |d| d.len());
    }
    db.getattr("poses")?.len()
}

// ------------------------------------------------------------------------------------------------ functions

fn lev2(o: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 2]>> {
    rows::<f64, 2>(o, "float64")
}

fn h3(o: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 3]>> {
    rows::<f64, 3>(o, "float64")
}

fn att_arg(o: &Bound<'_, PyAny>) -> PyResult<Attitude> {
    att_of(o)
}

/// Image pixels (n, 2) -> level normalised coordinates (undistorted, the camera's nav pitch undone).
#[pyfunction]
fn level_points<'py>(
    py: Python<'py>,
    px: &Bound<'py, PyAny>,
    camera: &Bound<'py, PyAny>,
    image_width: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let c = camera_rust(camera)?;
    rows_py(py, &g::level_points(&kps_of(px)?, &c, image_width))
}

/// (yaw a, bearing, inliers) of the planar motion of level points n1 -> n2, or None.
#[pyfunction]
fn planar_pose(
    py: Python<'_>,
    n1: &Bound<'_, PyAny>,
    n2: &Bound<'_, PyAny>,
    thr: f64,
    p: &Bound<'_, PyAny>,
) -> PyResult<Option<(f64, f64, usize)>> {
    let p = PyGeoParams::rust_of(Some(p))?;
    let (a, b) = (lev2(n1)?, lev2(n2)?);
    Ok(py.detach(|| g::planar_pose(&a, &b, thr, &p)))
}

/// Angle (deg) between the matches' best free rotation and a yaw (180: none).
#[pyfunction]
fn tilt_deg(n1: &Bound<'_, PyAny>, n2: &Bound<'_, PyAny>, thr: f64) -> PyResult<f64> {
    Ok(g::tilt_deg(&lev2(n1)?, &lev2(n2)?, thr))
}

/// Share of the matches a homography explains.
#[pyfunction]
fn homography_share(n1: &Bound<'_, PyAny>, n2: &Bound<'_, PyAny>, thr: f64) -> PyResult<f64> {
    Ok(g::homography_share(&lev2(n1)?, &lev2(n2)?, thr))
}

/// (a, phi) of the best 3-match planar model, or None.
#[pyfunction]
#[pyo3(signature = (x1, x2, thr, iters, seed=0))]
fn planar_ransac(
    x1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
    thr: f64,
    iters: usize,
    seed: u64,
) -> PyResult<Option<(f64, f64)>> {
    Ok(g::planar_ransac(&h3(x1)?, &h3(x2)?, thr, iters, seed))
}

/// (a, unit t) of the least-squares planar essential matrix, or None.
#[pyfunction]
fn planar_fit<'py>(
    py: Python<'py>,
    x1: &Bound<'py, PyAny>,
    x2: &Bound<'py, PyAny>,
) -> PyResult<Option<(f64, Bound<'py, PyAny>)>> {
    Ok(g::planar_fit(&h3(x1)?, &h3(x2)?).map(|(a, t)| (a, vec_py(py, &t))))
}

/// The planar essential matrix (3, 3) of yaw a and bearing phi.
#[pyfunction]
fn planar_e(py: Python<'_>, a: f64, phi: f64) -> PyResult<Bound<'_, PyAny>> {
    rows_py(py, &g::planar_e(a, phi))
}

/// (a, phi) refined by Gauss-Newton on the Sampson residuals.
#[pyfunction]
#[pyo3(signature = (x1, x2, a, phi, iters=10))]
fn refine_planar(
    x1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
    a: f64,
    phi: f64,
    iters: usize,
) -> PyResult<(f64, f64)> {
    Ok(g::refine_planar(&h3(x1)?, &h3(x2)?, a, phi, iters))
}

/// Sampson errors (squared) of matches under E.
#[pyfunction]
#[allow(non_snake_case)]
fn sampson<'py>(
    py: Python<'py>,
    x1: &Bound<'py, PyAny>,
    x2: &Bound<'py, PyAny>,
    E: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let e = h3(E)?;
    if e.len() != 3 {
        return Err(err("sampson: E (3, 3)"));
    }
    Ok(vec_py(py, &g::sampson(&h3(x1)?, &h3(x2)?, &[e[0], e[1], e[2]])))
}

fn ray_py<'py>(py: Python<'py>, r: &Ray) -> PyResult<Bound<'py, PyAny>> {
    Ok((r.h, r.qx, r.qy, r.ux, r.uy, r.view, r.entry, r.inliers)
        .into_pyobject(py)?
        .into_any())
}

fn ray_of(o: &Bound<'_, PyAny>) -> PyResult<Ray> {
    let g = |i: usize| o.get_item(i);
    let n: f64 = g(7)?.extract()?;
    Ok(Ray {
        h: g(0)?.extract()?,
        qx: g(1)?.extract()?,
        qy: g(2)?.extract()?,
        ux: g(3)?.extract()?,
        uy: g(4)?.extract()?,
        view: g(5)?.extract()?,
        entry: g(6)?.extract()?,
        inliers: n as usize,
    })
}

fn view_one(o: &Bound<'_, PyAny>) -> PyResult<View> {
    let l = PyList::new(o.py(), [o])?;
    Ok(views_rust(l.as_any())?.remove(0))
}

/// The relative poses of one view to its best matched map images, as rays [(anchor heading, qx, qy, ux, uy,
/// view index, entry, inliers)].
#[pyfunction]
#[pyo3(signature = (db, view, vi, camera, p, mask=None, image_width=640))]
#[allow(clippy::too_many_arguments)]
fn view_rays<'py>(
    py: Python<'py>,
    db: &Bound<'py, PyAny>,
    view: &Bound<'py, PyAny>,
    vi: usize,
    camera: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    mask: Option<&Bound<'py, PyAny>>,
    image_width: usize,
) -> PyResult<Bound<'py, PyList>> {
    let (v, c, p) = (
        view_one(view)?,
        camera_rust(camera)?,
        PyGeoParams::rust_of(Some(p))?,
    );
    let m = mask_rust(mask, Some(db_len(py, db)?))?;
    let rays = on_db(py, db, |d| {
        g::view_rays(d, &v, vi, &c, &p, m.as_deref(), image_width)
    })?;
    let l = PyList::empty(py);
    for r in &rays {
        l.append(ray_py(py, r)?)?;
    }
    Ok(l)
}

/// (anchor pose (x, y, heading), supporting rays, distinct views of the best other place), or (None, [], 0).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn solve_snap<'py>(
    py: Python<'py>,
    rays: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
) -> PyResult<(Option<(f64, f64, f64)>, Bound<'py, PyList>, usize)> {
    let p = PyGeoParams::rust_of(Some(p))?;
    let rs: Vec<Ray> = rays.try_iter()?.map(|r| ray_of(&r?)).collect::<PyResult<_>>()?;
    let (pose, sup, second) = g::solve_snap(&rs, &p);
    let l = PyList::empty(py);
    for r in &sup {
        l.append(ray_py(py, r)?)?;
    }
    Ok((pose.map(tuple3), l, second))
}

/// views: [(ORB keypoints, ORB descriptors, rel, (XFeat keypoints, descriptors)[, att])]. The anchor pose in
/// the map frame, or not accepted (a places.PlaceResult).
#[pyfunction]
#[pyo3(signature = (db, views, camera, p=None, mask=None, image_width=640))]
fn relocalise_geo(
    py: Python<'_>,
    db: &Bound<'_, PyAny>,
    views: &Bound<'_, PyAny>,
    camera: &Bound<'_, PyAny>,
    p: Option<&Bound<'_, PyAny>>,
    mask: Option<&Bound<'_, PyAny>>,
    image_width: usize,
) -> PyResult<PyPlaceResult> {
    let (vs, c, p) = (views_rust(views)?, camera_rust(camera)?, PyGeoParams::rust_of(p)?);
    let m = mask_rust(mask, Some(db_len(py, db)?))?;
    let r = on_db(py, db, |d| {
        g::relocalise_geo(d, &vs, &c, &p, m.as_deref(), image_width)
    })?;
    PyPlaceResult::from_rust(py, &r)
}

/// As relocalise_geo, with the PnP solver whatever the map and views.
#[pyfunction]
#[pyo3(signature = (db, views, camera, p=None, mask=None, image_width=640))]
fn relocalise_pnp(
    py: Python<'_>,
    db: &Bound<'_, PyAny>,
    views: &Bound<'_, PyAny>,
    camera: &Bound<'_, PyAny>,
    p: Option<&Bound<'_, PyAny>>,
    mask: Option<&Bound<'_, PyAny>>,
    image_width: usize,
) -> PyResult<PyPlaceResult> {
    let (vs, c, p) = (views_rust(views)?, camera_rust(camera)?, PyGeoParams::rust_of(p)?);
    let m = mask_rust(mask, Some(db_len(py, db)?))?;
    let r = on_db(py, db, |d| {
        g::relocalise_pnp(d, &vs, &c, &p, m.as_deref(), image_width)
    })?;
    PyPlaceResult::from_rust(py, &r)
}

/// The camera's level rotation (3, 3) from 'up' in its frame.
#[pyfunction]
fn level_rotation<'py>(py: Python<'py>, up: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let (_, v) = arr::<f64>(up, "float64")?;
    let u: [f64; 3] = v.try_into().map_err(|_| err("up: 3 values"))?;
    rows_py(py, &g::level_rotation(&u))
}

/// Image pixels (n, 2) -> level normalised coordinates, levelled with the image's own attitude att.
#[pyfunction]
fn level_points_att<'py>(
    py: Python<'py>,
    px: &Bound<'py, PyAny>,
    camera: &Bound<'py, PyAny>,
    image_width: usize,
    att: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let c = camera_rust(camera)?;
    rows_py(
        py,
        &g::level_points_att(&kps_of(px)?, &c, image_width, &att_arg(att)?),
    )
}

/// The camera centre (x, y, z) in the map of an image at pose (x, y, camera heading) with attitude att.
#[pyfunction]
fn camera_centre<'py>(
    py: Python<'py>,
    pose: &Bound<'py, PyAny>,
    att: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(vec_py(py, &g::camera_centre(&pose_of(pose)?, &att_arg(att)?)))
}

fn only_of(only: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<usize>>> {
    some(only)
        .map(|o| {
            o.try_iter()?
                .map(|i| i?.extract())
                .collect::<PyResult<Vec<usize>>>()
        })
        .transpose()
}

/// db.lms of the images with XFeat features and an attitude (only: of these indices; None: all), triangulated
/// with their partner images. Returns the number of landmarks built.
#[pyfunction]
#[pyo3(signature = (db, camera, p=None, image_width=640, only=None))]
fn build_landmarks(
    py: Python<'_>,
    db: &Bound<'_, PyAny>,
    camera: &Bound<'_, PyAny>,
    p: Option<&Bound<'_, PyAny>>,
    image_width: usize,
    only: Option<&Bound<'_, PyAny>>,
) -> PyResult<usize> {
    let (c, p, only) = (camera_rust(camera)?, PyGeoParams::rust_of(p)?, only_of(only)?);
    on_db(py, db, |d| {
        g::build_landmarks(d, &c, &p, image_width, only.as_deref())
    })
}

/// The image pairs (i, j), i < j, build_landmarks matches (each once): an image to build and one of its
/// partners. (Not in the Python: its test counted the matcher's calls by patching the module.)
#[pyfunction]
#[pyo3(signature = (db, p=None, only=None))]
fn landmark_pairs(
    py: Python<'_>,
    db: &Bound<'_, PyAny>,
    p: Option<&Bound<'_, PyAny>>,
    only: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<(usize, usize)>> {
    let (p, only) = (PyGeoParams::rust_of(p)?, only_of(only)?);
    on_db(py, db, |d| g::landmark_pairs(d, &p, only.as_deref()))
}

/// (camera pose (x, y, heading), inlier mask) of a level camera at height h seeing world points X at level
/// coordinates n, or None. X float32 (landmarks) or float64: computed in its precision, as numpy.
#[pyfunction]
#[pyo3(signature = (n, X, h, p, f_px))]
#[allow(non_snake_case)]
#[allow(clippy::type_complexity)]
fn planar_pnp<'py>(
    py: Python<'py>,
    n: &Bound<'py, PyAny>,
    X: &Bound<'py, PyAny>,
    h: f64,
    p: &Bound<'py, PyAny>,
    f_px: f64,
) -> PyResult<Option<((f64, f64, f64), Bound<'py, PyAny>)>> {
    let (nn, p) = (lev2(n)?, PyGeoParams::rust_of(Some(p))?);
    let dt: String = py
        .import("numpy")?
        .call_method1("asarray", (X,))?
        .getattr("dtype")?
        .getattr("name")?
        .extract()?;
    let r = if dt == "float32" {
        let x = rows::<f32, 3>(X, "float32")?;
        py.detach(|| g::planar_pnp(&nn, &x, h, &p, f_px))
    } else {
        let x = rows::<f64, 3>(X, "float64")?;
        py.detach(|| g::planar_pnp(&nn, &x, h, &p, f_px))
    };
    r.map(|(pose, inl)| Ok((tuple3(pose), to_py(py, &[inl.len()], &inl)?.into_any())))
        .transpose()
}

/// (base pose (x, y, camera heading) of one view, its inliers, its best map image) or None. view: (ORB
/// keypoints, descriptors, rel, (XFeat keypoints, descriptors), att).
#[pyfunction]
#[pyo3(signature = (db, view, camera, p, mask=None, image_width=640))]
#[allow(clippy::type_complexity)]
fn view_pnp(
    py: Python<'_>,
    db: &Bound<'_, PyAny>,
    view: &Bound<'_, PyAny>,
    camera: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    mask: Option<&Bound<'_, PyAny>>,
    image_width: usize,
) -> PyResult<Option<((f64, f64, f64), usize, usize)>> {
    let (v, c, p) = (
        view_one(view)?,
        camera_rust(camera)?,
        PyGeoParams::rust_of(Some(p))?,
    );
    let m = mask_rust(mask, Some(db_len(py, db)?))?;
    let r = on_db(py, db, |d| g::view_pnp(d, &v, &c, &p, m.as_deref(), image_width))?;
    Ok(r.map(|(pose, n, e)| (tuple3(pose), n, e)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGeoParams>()?;
    for f in [
        wrap_pyfunction!(level_points, m)?,
        wrap_pyfunction!(planar_pose, m)?,
        wrap_pyfunction!(tilt_deg, m)?,
        wrap_pyfunction!(homography_share, m)?,
        wrap_pyfunction!(planar_ransac, m)?,
        wrap_pyfunction!(planar_fit, m)?,
        wrap_pyfunction!(planar_e, m)?,
        wrap_pyfunction!(refine_planar, m)?,
        wrap_pyfunction!(sampson, m)?,
        wrap_pyfunction!(view_rays, m)?,
        wrap_pyfunction!(solve_snap, m)?,
        wrap_pyfunction!(relocalise_geo, m)?,
        wrap_pyfunction!(relocalise_pnp, m)?,
        wrap_pyfunction!(level_rotation, m)?,
        wrap_pyfunction!(level_points_att, m)?,
        wrap_pyfunction!(camera_centre, m)?,
        wrap_pyfunction!(build_landmarks, m)?,
        wrap_pyfunction!(landmark_pairs, m)?,
        wrap_pyfunction!(planar_pnp, m)?,
        wrap_pyfunction!(view_pnp, m)?,
    ] {
        m.add_function(f)?;
    }
    Ok(())
}
