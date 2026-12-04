//! A hidden binding module of the image relocalisation's Rust port (navette-runtime `slam::places`, `xfeat`,
//! `georeloc` and numpy's random generator), `navette._core._slam_image`: what the equivalence tests
//! (tests/equivalence/test_image_reloc.py) call to run the Rust side by side with the Python. Not an API: the
//! Python modules keep their own implementation until the SLAM bindings replace them.
//!
//! Arguments take the Python functions' shapes (views as tuples (kp, desc, rel[, (xkps, xdescs)[, att]]), the
//! camera as a places.FloorCamera, parameters as keyword overrides of the defaults); results come back as
//! dicts / tuples / numpy arrays.

// tuples of the Python functions' results
#![allow(clippy::type_complexity)]

use std::collections::BTreeMap;
use std::sync::Arc;

use numpy::{Element, PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use navette_runtime::numpy as rnp;
use navette_runtime::slam::georeloc::{self, GeoParams, GeoSource, Ray, Solver};
use navette_runtime::slam::npz::{NpyArray, NpyData};
use navette_runtime::slam::places::{
    self, Desc, Entry, FloorCamera, PlaceDB, PlaceParams, PlaceResult, Rel, View, Vocabulary, XFeatures,
};
use navette_runtime::slam::xfeat;
use navette_vision::image::Gray;

// --- numpy <-> Rust

/// np.ascontiguousarray(obj, dtype) -> (shape, values).
pub(crate) fn arr<T: Element + Copy>(obj: &Bound<'_, PyAny>, dtype: &str) -> PyResult<(Vec<usize>, Vec<T>)> {
    let np = obj.py().import("numpy")?;
    let a = np.call_method1("ascontiguousarray", (obj, dtype))?;
    let a: PyReadonlyArrayDyn<'_, T> = a.extract()?;
    Ok((a.shape().to_vec(), a.as_slice()?.to_vec()))
}

pub(crate) fn rows<T: Element + Copy + Default, const K: usize>(
    obj: &Bound<'_, PyAny>,
    dtype: &str,
) -> PyResult<Vec<[T; K]>> {
    let (shape, v) = arr::<T>(obj, dtype)?;
    if v.is_empty() {
        return Ok(Vec::new());
    }
    if *shape.last().unwrap_or(&0) != K {
        return Err(PyValueError::new_err(format!(
            "expected rows of {K}, got shape {shape:?}"
        )));
    }
    Ok(v.chunks(K).map(|c| std::array::from_fn(|i| c[i])).collect())
}

pub(crate) fn to_py<'py, T: Element + Copy>(
    py: Python<'py>,
    shape: &[usize],
    v: &[T],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    PyArray1::from_slice(py, v).reshape(shape.to_vec())
}

pub(crate) fn rows_py<'py, T: Element + Copy, const K: usize>(
    py: Python<'py>,
    r: &[[T; K]],
) -> PyResult<Bound<'py, PyAny>> {
    Ok(to_py(py, &[r.len(), K], r.as_flattened())?.into_any())
}

fn opt<'a, 'py>(o: &'a Option<Bound<'py, PyAny>>) -> Option<&'a Bound<'py, PyAny>> {
    o.as_ref().filter(|x| !x.is_none())
}

pub(crate) fn xfeatures(obj: &Bound<'_, PyAny>) -> PyResult<XFeatures> {
    let t = obj
        .cast::<PyTuple>()
        .map_err(|_| PyValueError::new_err("xf: a (keypoints, descriptors) tuple"))?;
    Ok(XFeatures {
        kps: rows::<f32, 2>(&t.get_item(0)?, "float32")?,
        descs: rows::<i8, 64>(&t.get_item(1)?, "int8")?,
    })
}

pub(crate) fn xf_py<'py>(py: Python<'py>, x: &XFeatures) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyTuple::new(py, [rows_py(py, &x.kps)?, rows_py(py, &x.descs)?])?.into_any())
}

pub(crate) fn rel_of(obj: &Bound<'_, PyAny>) -> PyResult<Rel> {
    if let Ok(h) = obj.extract::<f64>() {
        return Ok(Rel::Heading(h));
    }
    let (_, v) = arr::<f64>(obj, "float64")?;
    if v.len() == 1 {
        return Ok(Rel::Heading(v[0]));
    }
    Ok(Rel::Pose([v[0], v[1], v[2]]))
}

/// A view tuple (kp, desc, rel[, xf[, att]]).
pub(crate) fn view_of(obj: &Bound<'_, PyAny>) -> PyResult<View> {
    let t = obj
        .cast::<PyTuple>()
        .map_err(|_| PyValueError::new_err("a view is a tuple"))?;
    let kp = t.get_item(0)?;
    let get = |i: usize| -> PyResult<Option<Bound<'_, PyAny>>> {
        Ok(if t.len() > i {
            Some(t.get_item(i)?).filter(|x| !x.is_none())
        } else {
            None
        })
    };
    Ok(View {
        kp: if kp.is_none() {
            None
        } else {
            Some(rows::<f32, 2>(&kp, "float32")?)
        },
        desc: rows::<u8, 32>(&t.get_item(1)?, "uint8")?,
        rel: rel_of(&t.get_item(2)?)?,
        xf: get(3)?.map(|x| xfeatures(&x)).transpose()?,
        att: get(4)?
            .map(|a| -> PyResult<[f64; 6]> {
                let (_, v) = arr::<f64>(&a, "float64")?;
                v.try_into().map_err(|_| PyValueError::new_err("att: 6 values"))
            })
            .transpose()?,
    })
}

fn views_of(obj: &Bound<'_, PyAny>) -> PyResult<Vec<View>> {
    obj.try_iter()?.map(|v| view_of(&v?)).collect()
}

/// A places.FloorCamera (its attributes).
pub(crate) fn camera_of(obj: &Bound<'_, PyAny>) -> PyResult<FloorCamera> {
    let k = rows::<f64, 3>(&obj.getattr("K")?, "float64")?;
    let (_, d) = arr::<f64>(&obj.getattr("D")?, "float64")?;
    let mut c = FloorCamera::new([k[0], k[1], k[2]], d, obj.getattr("calib_width")?.extract()?);
    c.pitch_deg = obj.getattr("pitch_deg")?.extract()?;
    c.height_m = obj.getattr("height_m")?.extract()?;
    c.min_inliers = obj.getattr("min_inliers")?.extract()?;
    c.ransac_px = obj.getattr("ransac_px")?.extract()?;
    Ok(c)
}

pub(crate) fn mask_of(obj: &Option<Bound<'_, PyAny>>) -> PyResult<Option<Vec<bool>>> {
    opt(obj).map(|m| Ok(arr::<bool>(m, "bool")?.1)).transpose()
}

macro_rules! set_fields {
    ($p:expr, $d:expr, $($f:ident),*) => {
        if let Some(d) = $d {
            for (k, v) in d.iter() {
                let k: String = k.extract()?;
                match k.as_str() {
                    $(stringify!($f) => $p.$f = v.extract()?,)*
                    "solver" => {}
                    other => return Err(PyValueError::new_err(format!("unknown parameter {other}"))),
                }
            }
        }
    };
}

fn place_params(d: Option<&Bound<'_, PyDict>>) -> PyResult<PlaceParams> {
    let mut p = PlaceParams::default();
    set_fields!(
        p,
        d,
        top_k,
        ratio,
        ransac_px,
        min_inliers,
        cluster_m,
        cluster_deg,
        min_votes,
        min_margin
    );
    Ok(p)
}

fn geo_params(d: Option<&Bound<'_, PyDict>>) -> PyResult<GeoParams> {
    let mut p = GeoParams::default();
    set_fields!(
        p,
        d,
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
    if let Some(s) = d.and_then(|d| d.get_item("solver").ok().flatten()) {
        p.solver = match s.extract::<String>()?.as_str() {
            "pnp" => Solver::Pnp,
            "snap" => Solver::Snap,
            other => return Err(PyValueError::new_err(format!("unknown solver {other}"))),
        };
    }
    Ok(p)
}

fn result_py<'py>(py: Python<'py>, r: &PlaceResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("accepted", r.accepted)?;
    d.set_item("reason", &r.reason)?;
    d.set_item("pose", r.pose.map(|p| (p[0], p[1], p[2])))?;
    d.set_item("votes", r.votes)?;
    d.set_item("cluster", r.cluster)?;
    d.set_item("second", r.second)?;
    d.set_item("entries", r.entries.clone())?;
    let votes: Vec<(f64, f64, f64, f64, usize, usize)> = r
        .all_votes
        .iter()
        .map(|v| (v.x, v.y, v.theta, v.weight, v.entry, v.view))
        .collect();
    d.set_item("all_votes", votes)?;
    Ok(d)
}

fn words_of(obj: &Bound<'_, PyAny>) -> PyResult<Arc<Vocabulary>> {
    Ok(Arc::new(Vocabulary::new(rows::<u8, 32>(obj, "uint8")?)))
}

pub(crate) fn nd_py<'py>(py: Python<'py>, a: &NpyArray) -> PyResult<Bound<'py, PyAny>> {
    Ok(match &a.data {
        NpyData::F64(v) => to_py(py, &a.shape, v)?.into_any(),
        NpyData::F32(v) => to_py(py, &a.shape, v)?.into_any(),
        NpyData::I64(v) => to_py(py, &a.shape, v)?.into_any(),
        NpyData::U8(v) => to_py(py, &a.shape, v)?.into_any(),
        NpyData::I8(v) => to_py(py, &a.shape, v)?.into_any(),
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported dtype {}",
                other.descr()
            )))
        }
    })
}

pub(crate) fn nd_of(obj: &Bound<'_, PyAny>) -> PyResult<NpyArray> {
    let dt: String = obj.getattr("dtype")?.getattr("name")?.extract()?;
    let (shape, data) = match dt.as_str() {
        "float64" => {
            let (s, v) = arr::<f64>(obj, "float64")?;
            (s, NpyData::F64(v))
        }
        "float32" => {
            let (s, v) = arr::<f32>(obj, "float32")?;
            (s, NpyData::F32(v))
        }
        "int64" => {
            let (s, v) = arr::<i64>(obj, "int64")?;
            (s, NpyData::I64(v))
        }
        "uint8" => {
            let (s, v) = arr::<u8>(obj, "uint8")?;
            (s, NpyData::U8(v))
        }
        "int8" => {
            let (s, v) = arr::<i8>(obj, "int8")?;
            (s, NpyData::I8(v))
        }
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    Ok(NpyArray::new(shape, data))
}

// --- numpy's generator and sorts

/// np.random.default_rng(seed).integers(low, high, size)
#[pyfunction]
fn rng_integers(seed: u64, low: i64, high: i64, size: usize) -> Vec<i64> {
    rnp::Generator::new(seed as u128).integers(low, high, size)
}

/// np.random.default_rng(seed).choice(n, k, replace=False)
#[pyfunction]
fn rng_choice(seed: u64, n: usize, k: usize) -> Vec<usize> {
    rnp::Generator::new(seed as u128).choice_without_replacement(n, k)
}

/// np.random.default_rng(seed).bit_generator.random_raw(n)
#[pyfunction]
fn rng_raw(seed: u64, n: usize) -> Vec<u64> {
    let mut g = rnp::Pcg64::new(seed as u128);
    (0..n).map(|_| g.next_u64()).collect()
}

/// np.random.default_rng(seed): uniform(lo, hi, n), standard_normal(n), then integers(0, k, n), interleaved
/// as one stream (each call continues the generator).
#[pyfunction]
fn rng_mixed(seed: u64, n: usize, lo: f64, hi: f64, k: i64) -> (Vec<f64>, Vec<f64>, Vec<i64>) {
    let mut g = rnp::Generator::new(seed as u128);
    let u = (0..n).map(|_| g.uniform(lo, hi)).collect();
    let z = (0..n).map(|_| g.standard_normal()).collect();
    (u, z, g.integers(0, k, n))
}

/// np.argsort(v) (quicksort) of a float32 or float64 array.
#[pyfunction]
fn argsort(v: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let dt: String = v.getattr("dtype")?.getattr("name")?.extract()?;
    Ok(if dt == "float32" {
        rnp::argsort_quick(&arr::<f32>(v, "float32")?.1)
    } else {
        rnp::argsort_quick(&arr::<f64>(v, "float64")?.1)
    })
}

// --- places

#[pyclass(name = "PlaceDB", module = "navette._core._slam_image")]
struct PyPlaceDB {
    db: PlaceDB,
}

#[pymethods]
impl PyPlaceDB {
    #[new]
    fn new(words: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            db: PlaceDB::new(words_of(words)?),
        })
    }

    #[staticmethod]
    fn from_arrays(words: &Bound<'_, PyAny>, arrays: &Bound<'_, PyDict>) -> PyResult<Self> {
        let mut a = BTreeMap::new();
        for (k, v) in arrays.iter() {
            a.insert(k.extract::<String>()?, nd_of(&v)?);
        }
        Ok(Self {
            db: PlaceDB::from_arrays(words_of(words)?, &a).map_err(PyValueError::new_err)?,
        })
    }

    #[pyo3(signature = (pose, kp, desc, tag=f64::NAN, xf=None, att=None, lm=None))]
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        pose: [f64; 3],
        kp: &Bound<'_, PyAny>,
        desc: &Bound<'_, PyAny>,
        tag: f64,
        xf: Option<Bound<'_, PyAny>>,
        att: Option<Bound<'_, PyAny>>,
        lm: Option<Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let mut e = Entry::new(
            pose,
            rows::<f32, 2>(kp, "float32")?,
            rows::<u8, 32>(desc, "uint8")?,
        );
        e.tag = tag;
        e.xf = opt(&xf).map(xfeatures).transpose()?;
        e.att = opt(&att)
            .map(|a| -> PyResult<[f64; 6]> {
                arr::<f64>(a, "float64")?
                    .1
                    .try_into()
                    .map_err(|_| PyValueError::new_err("att: 6 values"))
            })
            .transpose()?;
        e.lm = opt(&lm).map(|l| rows::<f32, 3>(l, "float32")).transpose()?;
        Ok(self.db.add(e))
    }

    fn extend(&mut self, other: PyRef<'_, PyPlaceDB>, t: [f64; 3]) {
        self.db.extend(&other.db, t);
    }

    fn __len__(&self) -> usize {
        self.db.len()
    }

    fn arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in self.db.arrays() {
            d.set_item(k, nd_py(py, &v)?)?;
        }
        Ok(d)
    }

    fn poses(&self) -> Vec<(f64, f64, f64)> {
        self.db.poses.iter().map(|p| (p[0], p[1], p[2])).collect()
    }

    fn histogram<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyAny>> {
        Ok(to_py(py, &[self.db.vocab.k], &self.db.hists[i])?.into_any())
    }

    fn xf<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.db.xfs[i].as_ref().map(|x| xf_py(py, x)).transpose()
    }

    fn att(&self, i: usize) -> Option<Vec<f64>> {
        self.db.atts[i].map(|a| a.to_vec())
    }

    fn lm<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.db.lms[i].as_ref().map(|l| rows_py(py, l)).transpose()
    }

    fn similarities<'py>(&self, py: Python<'py>, desc: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let s = self.db.similarities(&rows::<u8, 32>(desc, "uint8")?);
        Ok(to_py(py, &[s.len()], &s)?.into_any())
    }

    #[pyo3(signature = (desc, top_k, mask=None))]
    fn retrieve(
        &self,
        desc: &Bound<'_, PyAny>,
        top_k: usize,
        mask: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Vec<usize>> {
        let m = mask_of(&mask)?;
        Ok(self
            .db
            .retrieve(&rows::<u8, 32>(desc, "uint8")?, top_k, m.as_deref()))
    }

    #[pyo3(signature = (kp, desc, params=None, mask=None))]
    fn query(
        &self,
        kp: &Bound<'_, PyAny>,
        desc: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyDict>>,
        mask: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Vec<(usize, usize)>> {
        let m = mask_of(&mask)?;
        Ok(self.db.query(
            &rows::<f32, 2>(kp, "float32")?,
            &rows::<u8, 32>(desc, "uint8")?,
            &place_params(params)?,
            m.as_deref(),
        ))
    }

    #[pyo3(signature = (views, params=None, mask=None, camera=None))]
    fn relocalise_views<'py>(
        &self,
        py: Python<'py>,
        views: &Bound<'py, PyAny>,
        params: Option<&Bound<'py, PyDict>>,
        mask: Option<Bound<'py, PyAny>>,
        camera: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let m = mask_of(&mask)?;
        let cam = opt(&camera).map(camera_of).transpose()?;
        let r = places::relocalise_views(
            &self.db,
            &views_of(views)?,
            &place_params(params)?,
            m.as_deref(),
            cam.as_ref(),
        );
        result_py(py, &r)
    }

    #[pyo3(signature = (views, camera, params=None, mask=None, image_width=640))]
    fn relocalise_geo<'py>(
        &self,
        py: Python<'py>,
        views: &Bound<'py, PyAny>,
        camera: &Bound<'py, PyAny>,
        params: Option<&Bound<'py, PyDict>>,
        mask: Option<Bound<'py, PyAny>>,
        image_width: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let m = mask_of(&mask)?;
        let r = georeloc::relocalise_geo(
            &self.db,
            &views_of(views)?,
            &camera_of(camera)?,
            &geo_params(params)?,
            m.as_deref(),
            image_width,
        );
        result_py(py, &r)
    }

    #[pyo3(signature = (camera, params=None, image_width=640, only=None))]
    fn build_landmarks(
        &mut self,
        camera: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyDict>>,
        image_width: usize,
        only: Option<Vec<usize>>,
    ) -> PyResult<usize> {
        Ok(georeloc::build_landmarks(
            &mut self.db,
            &camera_of(camera)?,
            &geo_params(params)?,
            image_width,
            only.as_deref(),
        ))
    }
}

/// The tests' `Ref` / `LmRef` (test_slam_georeloc.py): map images whose retrieve returns every usable image.
#[pyclass(name = "GeoRef", module = "navette._core._slam_image")]
struct PyGeoRef {
    poses: Vec<[f64; 3]>,
    xfs: Vec<Option<XFeatures>>,
    atts: Vec<Option<[f64; 6]>>,
    lms: Vec<Option<Vec<[f32; 3]>>>,
}

impl GeoSource for PyGeoRef {
    fn len(&self) -> usize {
        self.poses.len()
    }
    fn pose(&self, e: usize) -> [f64; 3] {
        self.poses[e]
    }
    fn xf(&self, e: usize) -> Option<&XFeatures> {
        self.xfs[e].as_ref()
    }
    fn att(&self, e: usize) -> Option<[f64; 6]> {
        self.atts[e]
    }
    fn lm(&self, e: usize) -> Option<&[[f32; 3]]> {
        self.lms[e].as_deref()
    }
    fn set_lm(&mut self, e: usize, lm: Vec<[f32; 3]>) {
        self.lms[e] = Some(lm);
    }
    fn retrieve(&self, _desc: &[Desc], _top_k: usize, mask: Option<&[bool]>) -> Vec<usize> {
        (0..self.poses.len())
            .filter(|&i| mask.is_none_or(|m| m[i]))
            .collect()
    }
}

#[pymethods]
impl PyGeoRef {
    /// poses [(x, y, h)], xfs [(kps, descs)], atts: None or [att or None], lms: None or [lm or None].
    #[new]
    #[pyo3(signature = (poses, xfs, atts=None, lms=None))]
    fn new(
        poses: Vec<(f64, f64, f64)>,
        xfs: &Bound<'_, PyAny>,
        atts: Option<Bound<'_, PyAny>>,
        lms: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let n = poses.len();
        let xfs: Vec<Option<XFeatures>> = xfs
            .try_iter()?
            .map(|x| {
                let x = x?;
                if x.is_none() {
                    Ok(None)
                } else {
                    xfeatures(&x).map(Some)
                }
            })
            .collect::<PyResult<_>>()?;
        let atts = match opt(&atts) {
            None => vec![None; n],
            Some(a) => a
                .try_iter()?
                .map(|x| {
                    let x = x?;
                    if x.is_none() {
                        Ok(None)
                    } else {
                        let v = arr::<f64>(&x, "float64")?.1;
                        Ok(Some(
                            v.try_into().map_err(|_| PyValueError::new_err("att: 6 values"))?,
                        ))
                    }
                })
                .collect::<PyResult<_>>()?,
        };
        let lms = match opt(&lms) {
            None => vec![None; n],
            Some(a) => a
                .try_iter()?
                .map(|x| {
                    let x = x?;
                    if x.is_none() {
                        Ok(None)
                    } else {
                        rows::<f32, 3>(&x, "float32").map(Some)
                    }
                })
                .collect::<PyResult<_>>()?,
        };
        Ok(Self {
            poses: poses.into_iter().map(|p| [p.0, p.1, p.2]).collect(),
            xfs,
            atts,
            lms,
        })
    }

    fn lm<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.lms[i].as_ref().map(|l| rows_py(py, l)).transpose()
    }

    fn set_lms(&mut self, lms: &Bound<'_, PyAny>) -> PyResult<()> {
        self.lms = lms
            .try_iter()?
            .map(|x| {
                let x = x?;
                if x.is_none() {
                    Ok(None)
                } else {
                    rows::<f32, 3>(&x, "float32").map(Some)
                }
            })
            .collect::<PyResult<_>>()?;
        Ok(())
    }

    #[pyo3(signature = (camera, params=None, image_width=640, only=None))]
    fn build_landmarks(
        &mut self,
        camera: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyDict>>,
        image_width: usize,
        only: Option<Vec<usize>>,
    ) -> PyResult<usize> {
        let cam = camera_of(camera)?;
        let p = geo_params(params)?;
        Ok(georeloc::build_landmarks(
            self,
            &cam,
            &p,
            image_width,
            only.as_deref(),
        ))
    }

    #[pyo3(signature = (views, camera, params=None, mask=None, image_width=640))]
    fn relocalise_geo<'py>(
        &self,
        py: Python<'py>,
        views: &Bound<'py, PyAny>,
        camera: &Bound<'py, PyAny>,
        params: Option<&Bound<'py, PyDict>>,
        mask: Option<Bound<'py, PyAny>>,
        image_width: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let m = mask_of(&mask)?;
        let r = georeloc::relocalise_geo(
            self,
            &views_of(views)?,
            &camera_of(camera)?,
            &geo_params(params)?,
            m.as_deref(),
            image_width,
        );
        result_py(py, &r)
    }

    #[pyo3(signature = (view, camera, params=None, image_width=640))]
    fn view_pnp(
        &self,
        view: &Bound<'_, PyAny>,
        camera: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyDict>>,
        image_width: usize,
    ) -> PyResult<Option<((f64, f64, f64), usize, usize)>> {
        let r = georeloc::view_pnp(
            self,
            &view_of(view)?,
            &camera_of(camera)?,
            &geo_params(params)?,
            None,
            image_width,
        );
        Ok(r.map(|(p, n, e)| ((p[0], p[1], p[2]), n, e)))
    }

    #[pyo3(signature = (view, vi, camera, params=None, image_width=640))]
    fn view_rays(
        &self,
        view: &Bound<'_, PyAny>,
        vi: usize,
        camera: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyDict>>,
        image_width: usize,
    ) -> PyResult<Vec<(f64, f64, f64, f64, f64, usize, usize, usize)>> {
        let r = georeloc::view_rays(
            self,
            &view_of(view)?,
            vi,
            &camera_of(camera)?,
            &geo_params(params)?,
            None,
            image_width,
        );
        Ok(r.iter()
            .map(|r| (r.h, r.qx, r.qy, r.ux, r.uy, r.view, r.entry, r.inliers))
            .collect())
    }
}

#[pyfunction]
#[pyo3(signature = (kp1, d1, kp2, d2, params=None))]
fn verify(
    kp1: &Bound<'_, PyAny>,
    d1: &Bound<'_, PyAny>,
    kp2: &Bound<'_, PyAny>,
    d2: &Bound<'_, PyAny>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<usize> {
    Ok(places::verify(
        &rows::<f32, 2>(kp1, "float32")?,
        &rows::<u8, 32>(d1, "uint8")?,
        &rows::<f32, 2>(kp2, "float32")?,
        &rows::<u8, 32>(d2, "uint8")?,
        &place_params(params)?,
    ))
}

/// cluster_votes([(x, y, theta, weight, entry)]) -> (best, second)
#[pyfunction]
#[pyo3(signature = (votes, params=None))]
#[allow(clippy::type_complexity)]
fn cluster_votes(
    votes: Vec<(f64, f64, f64, f64, usize)>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<(Vec<(f64, f64, f64, f64, usize)>, usize)> {
    let v: Vec<places::Vote> = votes
        .iter()
        .map(|&(x, y, theta, weight, entry)| places::Vote {
            x,
            y,
            theta,
            weight,
            entry,
            view: 0,
        })
        .collect();
    let (best, second) = places::cluster_votes(&v, &place_params(params)?);
    Ok((
        best.iter()
            .map(|v| (v.x, v.y, v.theta, v.weight, v.entry))
            .collect(),
        second,
    ))
}

#[pyfunction]
#[pyo3(signature = (kp1, d1, kp2, d2, camera, image_width=640, ratio=0.8))]
#[allow(clippy::too_many_arguments)]
fn floor_relpose(
    kp1: &Bound<'_, PyAny>,
    d1: &Bound<'_, PyAny>,
    kp2: &Bound<'_, PyAny>,
    d2: &Bound<'_, PyAny>,
    camera: &Bound<'_, PyAny>,
    image_width: usize,
    ratio: f64,
) -> PyResult<Option<(f64, f64, f64, usize)>> {
    Ok(places::floor_relpose(
        &rows::<f32, 2>(kp1, "float32")?,
        &rows::<u8, 32>(d1, "uint8")?,
        &rows::<f32, 2>(kp2, "float32")?,
        &rows::<u8, 32>(d2, "uint8")?,
        &camera_of(camera)?,
        image_width,
        ratio,
    ))
}

// --- xfeat

#[pyfunction]
#[pyo3(signature = (feats, kp_logits, rel, top_k, threshold=0.05))]
fn xfeat_keypoints<'py>(
    py: Python<'py>,
    feats: &Bound<'py, PyAny>,
    kp_logits: &Bound<'py, PyAny>,
    rel: &Bound<'py, PyAny>,
    top_k: usize,
    threshold: f32,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (s, f) = arr::<f32>(feats, "float32")?;
    let (_, k) = arr::<f32>(kp_logits, "float32")?;
    let (_, r) = arr::<f32>(rel, "float32")?;
    let (kps, d) = xfeat::keypoints(&f, &k, &r, s[1], s[2], top_k, threshold);
    Ok((rows_py(py, &kps)?, rows_py(py, &d)?))
}

/// sample(m (C, h, w) float32, xs, ys, H, W) -> (n, C) float64
#[pyfunction]
#[pyo3(name = "xfeat_sample")]
fn xfeat_sample_py<'py>(
    py: Python<'py>,
    m: &Bound<'py, PyAny>,
    xs: Vec<i64>,
    ys: Vec<i64>,
    nh: usize,
    nw: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (s, v) = arr::<f32>(m, "float32")?;
    let out = xfeat::sample(&v, s[0], s[1], s[2], &xs, &ys, nh, nw);
    let flat: Vec<f64> = out.iter().flatten().copied().collect();
    Ok(to_py(py, &[out.len(), s[0]], &flat)?.into_any())
}

#[pyfunction]
fn quantise<'py>(py: Python<'py>, d: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    rows_py(py, &xfeat::quantise(&rows::<f32, 64>(d, "float32")?))
}

#[pyfunction]
fn mutual_matches(
    d1: &Bound<'_, PyAny>,
    d2: &Bound<'_, PyAny>,
    min_cos: f64,
) -> PyResult<(Vec<usize>, Vec<usize>)> {
    Ok(xfeat::mutual_matches(
        &rows::<i8, 64>(d1, "int8")?,
        &rows::<i8, 64>(d2, "int8")?,
        min_cos,
    ))
}

/// XFeat.features' preprocessing: (input (1, 1, H, W) float32, W, H)
#[pyfunction]
fn xfeat_preprocess<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    width: usize,
) -> PyResult<(Bound<'py, PyAny>, usize, usize)> {
    let (s, v) = arr::<u8>(gray, "uint8")?;
    let (x, nw, nh) = xfeat::preprocess(&Gray::new(s[1], s[0], v), width);
    Ok((to_py(py, &[1, 1, nh, nw], &x)?.into_any(), nw, nh))
}

#[pyclass(name = "XFeat", module = "navette._core._slam_image", unsendable)]
struct PyXFeat {
    inner: xfeat::XFeat,
}

#[pymethods]
impl PyXFeat {
    /// dylib: the onnxruntime library to load first (the onnxruntime package's capi/libonnxruntime.*), or None
    /// (ORT_DYLIB_PATH / already loaded).
    #[new]
    #[pyo3(signature = (model, dylib=None, width=320, top_k=500, threshold=0.05, threads=1))]
    fn new(
        model: String,
        dylib: Option<String>,
        width: usize,
        top_k: usize,
        threshold: f32,
        threads: usize,
    ) -> PyResult<Self> {
        let inner = match dylib {
            Some(d) => xfeat::XFeat::with_dylib(d, model, width, top_k, threshold, threads),
            None => xfeat::XFeat::new(model, width, top_k, threshold, threads),
        }
        .map_err(PyRuntimeError::new_err)?;
        Ok(Self { inner })
    }

    /// The network's outputs (feats, keypoints, heatmap) of an input (1, 1, H, W) float32, with numpy shapes.
    fn run<'py>(&mut self, py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
        let (s, v) = arr::<f32>(x, "float32")?;
        let o = self.inner.run(&v, s[3], s[2]).map_err(PyRuntimeError::new_err)?;
        PyTuple::new(
            py,
            [
                to_py(py, &[1, 64, o.h, o.w], &o.feats)?.into_any(),
                to_py(py, &[1, 65, o.h, o.w], &o.kp_logits)?.into_any(),
                to_py(py, &[1, 1, o.h, o.w], &o.rel)?.into_any(),
            ],
        )
    }

    fn features<'py>(&mut self, py: Python<'py>, gray: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let (s, v) = arr::<u8>(gray, "uint8")?;
        let f = self
            .inner
            .features(&Gray::new(s[1], s[0], v))
            .map_err(PyRuntimeError::new_err)?;
        xf_py(py, &f)
    }
}

// --- georeloc

fn n2(obj: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 2]>> {
    rows::<f64, 2>(obj, "float64")
}

#[pyfunction]
#[pyo3(signature = (n1, n2_, thr, params=None))]
fn planar_pose(
    n1: &Bound<'_, PyAny>,
    n2_: &Bound<'_, PyAny>,
    thr: f64,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<(f64, f64, usize)>> {
    Ok(georeloc::planar_pose(
        &n2(n1)?,
        &n2(n2_)?,
        thr,
        &geo_params(params)?,
    ))
}

#[pyfunction]
fn planar_ransac(
    x1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
    thr: f64,
    iters: usize,
) -> PyResult<Option<(f64, f64)>> {
    Ok(georeloc::planar_ransac(
        &rows::<f64, 3>(x1, "float64")?,
        &rows::<f64, 3>(x2, "float64")?,
        thr,
        iters,
        0,
    ))
}

#[pyfunction]
fn planar_fit(x1: &Bound<'_, PyAny>, x2: &Bound<'_, PyAny>) -> PyResult<Option<(f64, Vec<f64>)>> {
    Ok(
        georeloc::planar_fit(&rows::<f64, 3>(x1, "float64")?, &rows::<f64, 3>(x2, "float64")?)
            .map(|(a, t)| (a, t.to_vec())),
    )
}

#[pyfunction]
fn refine_planar(x1: &Bound<'_, PyAny>, x2: &Bound<'_, PyAny>, a: f64, phi: f64) -> PyResult<(f64, f64)> {
    Ok(georeloc::refine_planar(
        &rows::<f64, 3>(x1, "float64")?,
        &rows::<f64, 3>(x2, "float64")?,
        a,
        phi,
        10,
    ))
}

#[pyfunction]
fn level_points<'py>(
    py: Python<'py>,
    px: &Bound<'py, PyAny>,
    camera: &Bound<'py, PyAny>,
    image_width: usize,
) -> PyResult<Bound<'py, PyAny>> {
    rows_py(
        py,
        &georeloc::level_points(&rows::<f32, 2>(px, "float32")?, &camera_of(camera)?, image_width),
    )
}

#[pyfunction]
fn level_points_att<'py>(
    py: Python<'py>,
    px: &Bound<'py, PyAny>,
    camera: &Bound<'py, PyAny>,
    image_width: usize,
    att: [f64; 6],
) -> PyResult<Bound<'py, PyAny>> {
    rows_py(
        py,
        &georeloc::level_points_att(
            &rows::<f32, 2>(px, "float32")?,
            &camera_of(camera)?,
            image_width,
            &att,
        ),
    )
}

/// planar_pnp(n, X, h, params, f_px) with X float32 or float64 (as numpy computes in X's precision).
#[pyfunction]
#[pyo3(signature = (n, x, h, f_px, params=None))]
fn planar_pnp(
    n: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    h: f64,
    f_px: f64,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<((f64, f64, f64), Vec<bool>)>> {
    let p = geo_params(params)?;
    let dt: String = x.getattr("dtype")?.getattr("name")?.extract()?;
    let r = if dt == "float32" {
        georeloc::planar_pnp(&n2(n)?, &rows::<f32, 3>(x, "float32")?, h, &p, f_px)
    } else {
        georeloc::planar_pnp(&n2(n)?, &rows::<f64, 3>(x, "float64")?, h, &p, f_px)
    };
    Ok(r.map(|(q, m)| ((q[0], q[1], q[2]), m)))
}

#[pyfunction]
#[pyo3(signature = (rays, params=None))]
#[allow(clippy::type_complexity)]
fn solve_snap(
    rays: Vec<(f64, f64, f64, f64, f64, usize, usize, usize)>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<(
    Option<(f64, f64, f64)>,
    Vec<(f64, f64, f64, f64, f64, usize, usize, usize)>,
    usize,
)> {
    let r: Vec<Ray> = rays
        .iter()
        .map(|&(h, qx, qy, ux, uy, view, entry, inliers)| Ray {
            h,
            qx,
            qy,
            ux,
            uy,
            view,
            entry,
            inliers,
        })
        .collect();
    let (pose, sup, second) = georeloc::solve_snap(&r, &geo_params(params)?);
    Ok((
        pose.map(|p| (p[0], p[1], p[2])),
        sup.iter()
            .map(|r| (r.h, r.qx, r.qy, r.ux, r.uy, r.view, r.entry, r.inliers))
            .collect(),
        second,
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPlaceDB>()?;
    m.add_class::<PyGeoRef>()?;
    m.add_class::<PyXFeat>()?;
    m.add_function(wrap_pyfunction!(rng_integers, m)?)?;
    m.add_function(wrap_pyfunction!(rng_choice, m)?)?;
    m.add_function(wrap_pyfunction!(rng_raw, m)?)?;
    m.add_function(wrap_pyfunction!(rng_mixed, m)?)?;
    m.add_function(wrap_pyfunction!(argsort, m)?)?;
    m.add_function(wrap_pyfunction!(verify, m)?)?;
    m.add_function(wrap_pyfunction!(cluster_votes, m)?)?;
    m.add_function(wrap_pyfunction!(floor_relpose, m)?)?;
    m.add_function(wrap_pyfunction!(xfeat_keypoints, m)?)?;
    m.add_function(wrap_pyfunction!(xfeat_sample_py, m)?)?;
    m.add_function(wrap_pyfunction!(quantise, m)?)?;
    m.add_function(wrap_pyfunction!(mutual_matches, m)?)?;
    m.add_function(wrap_pyfunction!(xfeat_preprocess, m)?)?;
    m.add_function(wrap_pyfunction!(planar_pose, m)?)?;
    m.add_function(wrap_pyfunction!(planar_ransac, m)?)?;
    m.add_function(wrap_pyfunction!(planar_fit, m)?)?;
    m.add_function(wrap_pyfunction!(refine_planar, m)?)?;
    m.add_function(wrap_pyfunction!(level_points, m)?)?;
    m.add_function(wrap_pyfunction!(level_points_att, m)?)?;
    m.add_function(wrap_pyfunction!(planar_pnp, m)?)?;
    m.add_function(wrap_pyfunction!(solve_snap, m)?)?;
    Ok(())
}
