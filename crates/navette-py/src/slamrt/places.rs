//! `navette.slam.places`: place recognition from camera images (navette_runtime::slam::places).
//!
//! `PlaceDB` reaches its Rust database through a [`Backend`]: its own (`PlaceDB(vocab)`, a loaded map's), or
//! someone else's (stage B: a shadow chunk's, the shadow's saved map's: `PyPlaceDB::shared`). Its per-entry
//! lists (poses, kps, descs, hists, tags, xfs, atts, lms) are [`PyPlaceColumn`] proxies reading and writing
//! through to the Rust entries (`db.lms[i] = arr`); an item read is a new array each time (Python returned
//! the stored object). Functions taking a database also take any object with the Python's duck-typed surface
//! (relocalise_views: `query(kp, desc, p, mask)` and `poses`).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::exceptions::{PyIndexError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySlice, PyTuple};

use navette_runtime::slam::places::{
    self as pl, Desc, Entry, FloorCamera, Kp, PlaceDB, PlaceParams, PlaceResult, Vocabulary, VoteSource,
    XFeatures,
};
use navette_runtime::slam::Pose3;
use navette_vision::image::Gray;

use super::conv::{
    arr, camera_of, dataclass, err, mask_of, nd_of, nd_py, params_conv, path_of, pose_of, rows, rows_py,
    some, to_py, tuple3, vec_py, xf_py, xfeatures, Access, Backend,
};

dataclass! {
    /// Retrieval, verification and voting parameters (places.py PlaceParams; defaults: navette_runtime's).
    #[derive(Clone)]
    pub struct PyPlaceParams as "PlaceParams" in "navette.slam.places" (py) {
        top_k: usize = PlaceParams::default().top_k,
        ratio: f64 = PlaceParams::default().ratio,
        ransac_px: f64 = PlaceParams::default().ransac_px,
        min_inliers: usize = PlaceParams::default().min_inliers,
        cluster_m: f64 = PlaceParams::default().cluster_m,
        cluster_deg: f64 = PlaceParams::default().cluster_deg,
        min_votes: usize = PlaceParams::default().min_votes,
        min_margin: f64 = PlaceParams::default().min_margin,
    }
}

params_conv!(PyPlaceParams, PlaceParams;
    top_k, ratio, ransac_px, min_inliers, cluster_m, cluster_deg, min_votes, min_margin);

dataclass! {
    /// A relocalisation's answer: the anchor pose (x, y, theta) in the map frame, or not accepted. entries: the
    /// database entries of the best cluster's votes; all_votes: every vote (x, y, theta, inliers, entry, view).
    pub struct PyPlaceResult as "PlaceResult" in "navette.slam.places" (py) {
        accepted: bool,
        reason: String,
        pose: Option<(f64, f64, f64)> = None,
        votes: usize = 0,
        cluster: usize = 0,
        second: usize = 0,
        entries: Py<PyAny> = PyList::empty(py).into_any().unbind(),
        all_votes: Py<PyAny> = PyList::empty(py).into_any().unbind(),
    }
}

impl PyPlaceResult {
    pub fn from_rust(py: Python<'_>, r: &PlaceResult) -> PyResult<Self> {
        let votes: Vec<(f64, f64, f64, f64, usize, usize)> = r
            .all_votes
            .iter()
            .map(|v| (v.x, v.y, v.theta, v.weight, v.entry, v.view))
            .collect();
        Ok(Self {
            accepted: r.accepted,
            reason: r.reason.clone(),
            pose: r.pose.map(tuple3),
            votes: r.votes,
            cluster: r.cluster,
            second: r.second,
            entries: PyList::new(py, &r.entries)?.into_any().unbind(),
            all_votes: PyList::new(py, votes)?.into_any().unbind(),
        })
    }
}

dataclass! {
    /// What floor_relpose (and the image relocalisation) needs of the camera: calibration K, D at calib_width
    /// px wide, pitch (deg, down +) and height (m) over the floor at the navigation pose.
    #[allow(non_snake_case)]
    pub struct PyFloorCamera as "FloorCamera" in "navette.slam.places" (py) {
        K: Py<PyAny>,
        D: Py<PyAny>,
        calib_width: usize,
        pitch_deg: f64 = 15.0,
        height_m: f64 = 0.273,
        min_inliers: usize = 30,
        ransac_px: f64 = 2.5,
    }

    /// The camera of a calibration JSON file ({"K", "D", "image_resolution"}); kw: the other fields.
    #[classmethod]
    #[pyo3(signature = (path, **kw))]
    fn from_calib<'py>(
        cls: &Bound<'py, pyo3::types::PyType>,
        py: Python<'py>,
        path: &Bound<'py, PyAny>,
        kw: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let c = FloorCamera::from_calib(path_of(path)?).map_err(err)?;
        let k = to_py(py, &[3, 3], c.k.as_flattened())?;
        let d = vec_py(py, &c.d);
        cls.call((k, d, c.calib_width), kw)
    }
}

/// The Rust camera of a FloorCamera (or any object with its attributes).
pub fn camera_rust(o: &Bound<'_, PyAny>) -> PyResult<FloorCamera> {
    camera_of(o)
}

/// A grey image (h, w) uint8.
pub fn gray_of(o: &Bound<'_, PyAny>) -> PyResult<Gray> {
    let (s, v) = arr::<u8>(o, "uint8")?;
    if s.len() != 2 {
        return Err(err(format!("a grey image is (h, w), got shape {s:?}")));
    }
    Ok(Gray::new(s[1], s[0], v))
}

pub fn kps_of(o: &Bound<'_, PyAny>) -> PyResult<Vec<Kp>> {
    rows::<f32, 2>(o, "float32")
}

pub fn descs_of(o: &Bound<'_, PyAny>) -> PyResult<Vec<Desc>> {
    rows::<u8, 32>(o, "uint8")
}

/// (keypoints (N, 2) float32 px, descriptors (N, 32) uint8) of a grayscale image (N may be 0).
#[pyfunction]
#[pyo3(signature = (gray, n_features=pl::N_FEATURES))]
fn orb_features<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    n_features: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let g = gray_of(gray)?;
    let (k, d) = py.detach(|| pl::orb_features(&g, n_features));
    Ok((rows_py(py, &k)?, rows_py(py, &d)?))
}

/// Binary vocabulary (k, 32) uint8 from ORB descriptors (N, 32) uint8 (k-means on the bits, k-majority).
#[pyfunction]
#[pyo3(signature = (descriptors, k=1000, iters=10, seed=0))]
fn train_vocabulary<'py>(
    py: Python<'py>,
    descriptors: &Bound<'py, PyAny>,
    k: usize,
    iters: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyAny>> {
    let d = descs_of(descriptors)?;
    let w = py.detach(|| pl::train_vocabulary(&d, k, iters, seed));
    rows_py(py, &w)
}

/// The vocabulary training of `python -m navette.slam.places`: files (sorted image paths; masks, named
/// *_<letters>, are skipped), at most max_images of them (numpy's default_rng(0) sample), each read by
/// read_gray(path) -> (h, w) uint8 or None. Returns (Vocabulary, descriptors used, images used).
#[pyfunction]
#[pyo3(signature = (files, read_gray, k=1000, max_images=2000))]
fn train_from_images(
    files: Vec<String>,
    read_gray: &Bound<'_, PyAny>,
    k: usize,
    max_images: usize,
) -> PyResult<(PyVocabulary, usize, usize)> {
    let failed: RefCell<Option<PyErr>> = RefCell::new(None);
    let read = |f: &str| -> Option<Gray> {
        match read_gray.call1((f,)).and_then(|g| {
            if g.is_none() {
                Ok(None)
            } else {
                gray_of(&g).map(Some)
            }
        }) {
            Ok(g) => g,
            Err(e) => {
                failed.borrow_mut().get_or_insert(e);
                None
            }
        }
    };
    let r = pl::train_from_images(&files, k, max_images, read);
    if let Some(e) = failed.into_inner() {
        return Err(e);
    }
    let (v, n, m) = r.map_err(err)?;
    Ok((PyVocabulary { inner: Arc::new(v) }, n, m))
}

/// The binary vocabulary: K words (32-byte bit patterns).
#[pyclass(name = "Vocabulary", module = "navette.slam.places", frozen)]
pub struct PyVocabulary {
    pub(crate) inner: Arc<Vocabulary>,
}

/// The vocabulary of a Vocabulary object (or of anything with `words`).
pub fn vocab_of(o: &Bound<'_, PyAny>) -> PyResult<Arc<Vocabulary>> {
    if let Ok(v) = o.cast::<PyVocabulary>() {
        return Ok(v.get().inner.clone());
    }
    Ok(Arc::new(Vocabulary::new(descs_of(&o.getattr("words")?)?)))
}

#[pymethods]
impl PyVocabulary {
    #[new]
    fn new(words: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: Arc::new(Vocabulary::new(descs_of(words)?)),
        })
    }

    #[classmethod]
    fn load(_cls: &Bound<'_, pyo3::types::PyType>, path: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: Arc::new(Vocabulary::load(path_of(path)?).map_err(err)?),
        })
    }

    fn save(&self, path: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.save(path_of(path)?).map_err(err)
    }

    /// Word counts (k,) float32 of the descriptors (nearest word by Hamming distance).
    fn histogram<'py>(
        &self,
        py: Python<'py>,
        descriptors: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let d = descs_of(descriptors)?;
        Ok(vec_py(py, &self.inner.histogram(&d)))
    }

    #[getter]
    fn words<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        rows_py(py, &self.inner.words)
    }

    #[getter]
    fn k(&self) -> usize {
        self.inner.k
    }
}

/// Inliers of a RANSAC fundamental matrix over the ratio-test descriptor matches of two images.
#[pyfunction]
#[pyo3(signature = (kp1, d1, kp2, d2, p=None))]
fn verify(
    py: Python<'_>,
    kp1: &Bound<'_, PyAny>,
    d1: &Bound<'_, PyAny>,
    kp2: &Bound<'_, PyAny>,
    d2: &Bound<'_, PyAny>,
    p: Option<&Bound<'_, PyAny>>,
) -> PyResult<usize> {
    let p = PyPlaceParams::rust_of(p)?;
    let (a, b, c, d) = (kps_of(kp1)?, descs_of(d1)?, kps_of(kp2)?, descs_of(d2)?);
    Ok(py.detach(|| pl::verify(&a, &b, &c, &d, &p)))
}

/// votes: [(x, y, theta, weight, entry[, view])]. (best cluster, size of the next one).
#[pyfunction]
#[pyo3(signature = (votes, p=None))]
fn cluster_votes<'py>(
    py: Python<'py>,
    votes: &Bound<'py, PyAny>,
    p: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyList>, usize)> {
    let p = PyPlaceParams::rust_of(p)?;
    let mut v = Vec::new();
    let mut lens = Vec::new();
    for t in votes.try_iter()? {
        let t = t?;
        let n = t.len()?;
        let g = |i: usize| t.get_item(i);
        v.push(pl::Vote {
            x: g(0)?.extract()?,
            y: g(1)?.extract()?,
            theta: g(2)?.extract()?,
            weight: g(3)?.extract()?,
            entry: g(4)?.extract()?,
            view: if n > 5 { g(5)?.extract()? } else { 0 },
        });
        lens.push(n);
    }
    let (best, second) = pl::cluster_votes(&v, &p);
    let out = PyList::empty(py);
    for b in &best {
        let full = lens.first().is_some_and(|&n| n > 5);
        if full {
            out.append((b.x, b.y, b.theta, b.weight, b.entry, b.view))?;
        } else {
            out.append((b.x, b.y, b.theta, b.weight, b.entry))?;
        }
    }
    Ok((out, second))
}

/// Pose of camera 2 relative to camera 1 from the floor plane seen in both: (forward m, left m, yaw rad,
/// inliers) in camera 1's level frame, or None.
#[pyfunction]
#[pyo3(signature = (kp1, d1, kp2, d2, cam, image_width=640, ratio=0.8))]
#[allow(clippy::too_many_arguments)]
fn floor_relpose(
    py: Python<'_>,
    kp1: &Bound<'_, PyAny>,
    d1: &Bound<'_, PyAny>,
    kp2: &Bound<'_, PyAny>,
    d2: &Bound<'_, PyAny>,
    cam: &Bound<'_, PyAny>,
    image_width: usize,
    ratio: f64,
) -> PyResult<Option<(f64, f64, f64, usize)>> {
    let c = camera_rust(cam)?;
    let (a, b, k2, e) = (kps_of(kp1)?, descs_of(d1)?, kps_of(kp2)?, descs_of(d2)?);
    Ok(py.detach(|| pl::floor_relpose(&a, &b, &k2, &e, &c, image_width, ratio)))
}

/// The views of a look: tuples (kp, desc, rel[, xf[, att]]) (any sequence).
pub fn views_rust(o: &Bound<'_, PyAny>) -> PyResult<Vec<pl::View>> {
    let tuple = o.py().import("builtins")?.getattr("tuple")?;
    o.try_iter()?
        .map(|v| {
            let v = v?;
            let t = if v.cast::<PyTuple>().is_ok() {
                v
            } else {
                tuple.call1((v,))?
            };
            super::conv::view_of(&t)
        })
        .collect()
}

/// A mask (bool per entry) of n entries, checked.
pub fn mask_rust(o: Option<&Bound<'_, PyAny>>, n: Option<usize>) -> PyResult<Option<Vec<bool>>> {
    let m = mask_of(&some(o).cloned())?;
    if let (Some(m), Some(n)) = (&m, n) {
        if m.len() != n {
            return Err(err(format!("mask of {} values for {n} entries", m.len())));
        }
    }
    Ok(m)
}

/// relocalise_views over a duck-typed database (`query(kp, desc, p, mask)`, `poses`; `kps` / `descs` with a
/// camera): the Python calls made with the GIL held, the first exception kept and raised after.
struct PyVotes<'py> {
    obj: Bound<'py, PyAny>,
    p: Bound<'py, PyAny>,
    mask: Bound<'py, PyAny>,
    poses: Vec<Pose3>,
    orb: Vec<(Vec<Kp>, Vec<Desc>)>,
    err: RefCell<Option<PyErr>>,
}

impl PyVotes<'_> {
    fn fail(&self, e: PyErr) {
        self.err.borrow_mut().get_or_insert(e);
    }
}

impl VoteSource for PyVotes<'_> {
    fn query(
        &self,
        kp: &[Kp],
        desc: &[Desc],
        _p: &PlaceParams,
        _mask: Option<&[bool]>,
    ) -> Vec<(usize, usize)> {
        if self.err.borrow().is_some() {
            return Vec::new();
        }
        let py = self.obj.py();
        let r = (|| -> PyResult<Vec<(usize, usize)>> {
            let out = self.obj.call_method1(
                "query",
                (rows_py(py, kp)?, rows_py(py, desc)?, &self.p, &self.mask),
            )?;
            out.try_iter()?
                .map(|e| {
                    let e = e?;
                    let n: f64 = e.get_item(1)?.extract()?;
                    Ok((e.get_item(0)?.extract()?, n as usize))
                })
                .collect()
        })();
        r.unwrap_or_else(|e| {
            self.fail(e);
            Vec::new()
        })
    }

    fn pose(&self, e: usize) -> Pose3 {
        self.poses.get(e).copied().unwrap_or_else(|| {
            self.fail(PyIndexError::new_err(format!(
                "entry {e} of {} poses",
                self.poses.len()
            )));
            [f64::NAN; 3]
        })
    }

    fn orb(&self, e: usize) -> (&[Kp], &[Desc]) {
        match self.orb.get(e) {
            Some((k, d)) => (k, d),
            None => {
                self.fail(PyIndexError::new_err(format!("entry {e}: no ORB features")));
                (&[], &[])
            }
        }
    }
}

/// views: [(keypoints, descriptors, rel[, ...])]. The anchor pose in the map frame (see places.py), or not
/// accepted. db: a PlaceDB, or any object with query(kp, desc, p, mask) and poses (and kps, descs with a
/// camera).
#[pyfunction]
#[pyo3(signature = (db, views, p=None, mask=None, camera=None))]
fn relocalise_views(
    py: Python<'_>,
    db: &Bound<'_, PyAny>,
    views: &Bound<'_, PyAny>,
    p: Option<&Bound<'_, PyAny>>,
    mask: Option<&Bound<'_, PyAny>>,
    camera: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyPlaceResult> {
    let pr = PyPlaceParams::rust_of(p)?;
    let vs = views_rust(views)?;
    let cam = some(camera).map(camera_rust).transpose()?;
    if let Ok(pdb) = db.cast::<PyPlaceDB>() {
        let n = pdb.get().len(py)?;
        let m = mask_rust(mask, Some(n))?;
        let r = pdb.get().with(py, |d| {
            pl::relocalise_views(d, &vs, &pr, m.as_deref(), cam.as_ref())
        })?;
        return PyPlaceResult::from_rust(py, &r);
    }
    let p_obj = match some(p) {
        Some(p) => p.clone(),
        None => Bound::new(py, PyPlaceParams::from_rust(&pr))?.into_any(),
    };
    let poses = db
        .getattr("poses")?
        .try_iter()?
        .map(|q| pose_of(&q?))
        .collect::<PyResult<_>>()?;
    let orb = if cam.is_some() {
        let (k, d) = (db.getattr("kps")?, db.getattr("descs")?);
        k.try_iter()?
            .zip(d.try_iter()?)
            .map(|(k, d)| Ok((kps_of(&k?)?, descs_of(&d?)?)))
            .collect::<PyResult<_>>()?
    } else {
        Vec::new()
    };
    let src = PyVotes {
        obj: db.clone(),
        p: p_obj,
        mask: some(mask).cloned().unwrap_or_else(|| py.None().into_bound(py)),
        poses,
        orb,
        err: RefCell::new(None),
    };
    let m = mask_rust(mask, None)?;
    let r = pl::relocalise_views(&src, &vs, &pr, m.as_deref(), cam.as_ref());
    if let Some(e) = src.err.into_inner() {
        return Err(e);
    }
    PyPlaceResult::from_rust(py, &r)
}

// ---------------------------------------------------------------------------------------------- PlaceDB

/// Map keyframe images (see places.py PlaceDB): pose (x, y, camera heading) in the map frame, ORB keypoints /
/// descriptors, word histograms, optionally XFeat features, the camera at capture and landmarks.
#[pyclass(name = "PlaceDB", module = "navette.slam.places", frozen)]
pub struct PyPlaceDB {
    pub(crate) db: Backend<PlaceDB>,
}

impl PyPlaceDB {
    pub fn owned(db: PlaceDB) -> Self {
        Self {
            db: Backend::owned(db),
        }
    }

    /// A database someone else owns (stage B: a shadow chunk's, the shadow's saved map's).
    pub fn shared(access: Arc<dyn Access<PlaceDB>>) -> Self {
        Self {
            db: Backend::Shared(access),
        }
    }

    pub fn with<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut PlaceDB) -> R + Send) -> PyResult<R> {
        self.db.with(py, f)
    }

    fn len(&self, py: Python<'_>) -> PyResult<usize> {
        self.with(py, |d| d.len())
    }

    fn column(&self, col: Col) -> PyPlaceColumn {
        PyPlaceColumn {
            db: self.db.clone(),
            col,
        }
    }
}

/// An Entry from add()'s arguments.
#[allow(clippy::too_many_arguments)]
fn entry_of(
    pose: &Bound<'_, PyAny>,
    kp: &Bound<'_, PyAny>,
    desc: &Bound<'_, PyAny>,
    tag: f64,
    hist: Option<&Bound<'_, PyAny>>,
    xf: Option<&Bound<'_, PyAny>>,
    att: Option<&Bound<'_, PyAny>>,
    lm: Option<&Bound<'_, PyAny>>,
) -> PyResult<Entry> {
    let mut e = Entry::new(pose_of(pose)?, kps_of(kp)?, descs_of(desc)?);
    e.tag = tag;
    e.hist = some(hist)
        .map(|h| arr::<f32>(h, "float32").map(|(_, v)| Arc::new(v)))
        .transpose()?;
    e.xf = some(xf).map(xf_of).transpose()?;
    e.att = some(att).map(att_of).transpose()?;
    e.lm = some(lm).map(lm_of).transpose()?;
    Ok(e)
}

/// (keypoints, descriptors) of XFeat (any 2-sequence).
pub fn xf_of(o: &Bound<'_, PyAny>) -> PyResult<XFeatures> {
    if o.cast::<PyTuple>().is_ok() {
        return xfeatures(o);
    }
    let t = PyTuple::new(o.py(), [o.get_item(0)?, o.get_item(1)?])?;
    xfeatures(t.as_any())
}

pub fn att_of(o: &Bound<'_, PyAny>) -> PyResult<[f64; 6]> {
    let (_, v) = arr::<f64>(o, "float64")?;
    v.try_into().map_err(|_| err("att: 6 values"))
}

pub fn lm_of(o: &Bound<'_, PyAny>) -> PyResult<Vec<[f32; 3]>> {
    let (_, v) = arr::<f32>(o, "float32")?;
    if v.len() % 3 != 0 {
        return Err(err("lm: rows of 3 values"));
    }
    Ok(v.chunks(3).map(|c| [c[0], c[1], c[2]]).collect())
}

#[pymethods]
impl PyPlaceDB {
    #[new]
    fn new(vocab: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::owned(PlaceDB::new(vocab_of(vocab)?)))
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.len(py)
    }

    #[getter]
    fn vocab(&self, py: Python<'_>) -> PyResult<PyVocabulary> {
        Ok(PyVocabulary {
            inner: self.with(py, |d| d.vocab.clone())?,
        })
    }

    /// Every entry has its XFeat features (a map saved before them has none).
    #[getter]
    fn has_xfeat(&self, py: Python<'_>) -> PyResult<bool> {
        self.with(py, |d| d.has_xfeat())
    }

    /// Some entry has landmarks: the PnP relocalisation can run.
    #[getter]
    fn has_landmarks(&self, py: Python<'_>) -> PyResult<bool> {
        self.with(py, |d| d.has_landmarks())
    }

    #[getter]
    fn poses(&self) -> PyPlaceColumn {
        self.column(Col::Poses)
    }
    #[getter]
    fn kps(&self) -> PyPlaceColumn {
        self.column(Col::Kps)
    }
    #[getter]
    fn descs(&self) -> PyPlaceColumn {
        self.column(Col::Descs)
    }
    #[getter]
    fn hists(&self) -> PyPlaceColumn {
        self.column(Col::Hists)
    }
    #[getter]
    fn tags(&self) -> PyPlaceColumn {
        self.column(Col::Tags)
    }
    #[getter]
    fn xfs(&self) -> PyPlaceColumn {
        self.column(Col::Xfs)
    }
    #[getter]
    fn atts(&self) -> PyPlaceColumn {
        self.column(Col::Atts)
    }
    #[getter]
    fn lms(&self) -> PyPlaceColumn {
        self.column(Col::Lms)
    }

    /// pose: (x, y, camera heading rad) of the image in the map frame; tag: a number to find the image again;
    /// hist: its word histogram if already known; xf: its XFeat (keypoints, descriptors); att: its camera at
    /// capture; lm: its landmarks. Returns the entry index.
    #[pyo3(signature = (pose, kp, desc, tag=f64::NAN, hist=None, xf=None, att=None, lm=None))]
    #[allow(clippy::too_many_arguments)]
    fn add(
        &self,
        py: Python<'_>,
        pose: &Bound<'_, PyAny>,
        kp: &Bound<'_, PyAny>,
        desc: &Bound<'_, PyAny>,
        tag: f64,
        hist: Option<&Bound<'_, PyAny>>,
        xf: Option<&Bound<'_, PyAny>>,
        att: Option<&Bound<'_, PyAny>>,
        lm: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let e = entry_of(pose, kp, desc, tag, hist, xf, att, lm)?;
        self.with(py, |d| d.add(e))
    }

    /// Append another database's entries, their poses and landmarks moved by T (map <- its frame).
    #[pyo3(signature = (other, T=(0.0, 0.0, 0.0)))]
    #[allow(non_snake_case)]
    fn extend(&self, py: Python<'_>, other: &Bound<'_, PyPlaceDB>, T: (f64, f64, f64)) -> PyResult<()> {
        let src = other.get().with(py, |d| d.clone())?;
        self.with(py, |d| d.extend(&src, [T.0, T.1, T.2]))
    }

    /// [(entry, inliers)] of the top_k entries by TF-IDF similarity, best verified first.
    #[pyo3(signature = (kp, desc, p=None, mask=None))]
    fn query(
        &self,
        py: Python<'_>,
        kp: &Bound<'_, PyAny>,
        desc: &Bound<'_, PyAny>,
        p: Option<&Bound<'_, PyAny>>,
        mask: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<(usize, usize)>> {
        let p = PyPlaceParams::rust_of(p)?;
        let (k, d) = (kps_of(kp)?, descs_of(desc)?);
        let m = mask_rust(mask, Some(self.len(py)?))?;
        self.with(py, |db| db.query(&k, &d, &p, m.as_deref()))
    }

    /// The top_k entries by TF-IDF similarity of the ORB descriptors' words, most similar first.
    #[pyo3(signature = (desc, top_k, mask=None))]
    fn retrieve(
        &self,
        py: Python<'_>,
        desc: &Bound<'_, PyAny>,
        top_k: usize,
        mask: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<usize>> {
        let d = descs_of(desc)?;
        let m = mask_rust(mask, Some(self.len(py)?))?;
        self.with(py, |db| db.retrieve(&d, top_k, m.as_deref()))
    }

    /// The database as flat arrays (map save).
    fn arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let a = self.with(py, |d| d.arrays())?;
        let out = PyDict::new(py);
        for (k, v) in a {
            out.set_item(k, nd_py(py, &v)?)?;
        }
        Ok(out)
    }

    /// The database of flat arrays (a map file's place_* arrays; other keys ignored).
    #[classmethod]
    fn from_arrays(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        vocab: &Bound<'_, PyAny>,
        a: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let v = vocab_of(vocab)?;
        let mut m = BTreeMap::new();
        for k in a.call_method0("keys")?.try_iter()? {
            let k: String = k?.extract()?;
            if k.starts_with("place_") {
                m.insert(k.clone(), nd_of(&a.get_item(&k)?)?);
            }
        }
        let db = py.detach(|| PlaceDB::from_arrays(v, &m)).map_err(err)?;
        Ok(Self::owned(db))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!("<PlaceDB of {} images>", self.len(py)?))
    }
}

// ---------------------------------------------------------------------------------------------- columns

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Col {
    Poses,
    Kps,
    Descs,
    Hists,
    Tags,
    Xfs,
    Atts,
    Lms,
}

/// One entry's value of a column, copied out of the database.
enum Item {
    Pose(Pose3),
    Kps(Vec<Kp>),
    Descs(Vec<Desc>),
    Hist(Arc<Vec<f32>>),
    Tag(f64),
    Xf(Option<XFeatures>),
    Att(Option<[f64; 6]>),
    Lm(Option<Vec<[f32; 3]>>),
}

fn item_get(d: &PlaceDB, col: Col, i: usize) -> Item {
    match col {
        Col::Poses => Item::Pose(d.poses[i]),
        Col::Kps => Item::Kps(d.kps[i].clone()),
        Col::Descs => Item::Descs(d.descs[i].clone()),
        Col::Hists => Item::Hist(d.hists[i].clone()),
        Col::Tags => Item::Tag(d.tags[i]),
        Col::Xfs => Item::Xf(d.xfs[i].clone()),
        Col::Atts => Item::Att(d.atts[i]),
        Col::Lms => Item::Lm(d.lms[i].clone()),
    }
}

fn item_py<'py>(py: Python<'py>, it: &Item, k: usize) -> PyResult<Bound<'py, PyAny>> {
    let none = || Ok(py.None().into_bound(py));
    match it {
        Item::Pose(p) => Ok(PyTuple::new(py, p)?.into_any()),
        Item::Kps(v) => rows_py(py, v),
        Item::Descs(v) => rows_py(py, v),
        Item::Hist(h) => Ok(to_py(py, &[k], h)?.into_any()),
        Item::Tag(t) => Ok(t.into_pyobject(py)?.into_any()),
        Item::Xf(x) => x.as_ref().map_or_else(none, |x| xf_py(py, x)),
        Item::Att(a) => a.as_ref().map_or_else(none, |a| Ok(vec_py(py, a))),
        Item::Lm(l) => l.as_ref().map_or_else(none, |l| rows_py(py, l)),
    }
}

fn item_of(col: Col, v: &Bound<'_, PyAny>) -> PyResult<Item> {
    let opt = |f: &dyn Fn(&Bound<'_, PyAny>) -> PyResult<Item>| -> PyResult<Item> { f(v) };
    Ok(match col {
        Col::Poses => Item::Pose(pose_of(v)?),
        Col::Kps => Item::Kps(kps_of(v)?),
        Col::Descs => Item::Descs(descs_of(v)?),
        Col::Hists => Item::Hist(Arc::new(arr::<f32>(v, "float32")?.1)),
        Col::Tags => Item::Tag(v.extract()?),
        Col::Xfs => Item::Xf(if v.is_none() { None } else { Some(xf_of(v)?) }),
        Col::Atts => Item::Att(if v.is_none() { None } else { Some(att_of(v)?) }),
        Col::Lms => opt(&|v| Ok(Item::Lm(if v.is_none() { None } else { Some(lm_of(v)?) })))?,
    })
}

fn item_set(d: &mut PlaceDB, i: usize, it: Item) {
    match it {
        Item::Pose(p) => d.poses[i] = p,
        Item::Kps(v) => d.kps[i] = v,
        Item::Descs(v) => {
            d.descs[i] = v;
            d.invalidate_index();
        }
        Item::Hist(h) => {
            d.hists[i] = h;
            d.invalidate_index();
        }
        Item::Tag(t) => d.tags[i] = t,
        Item::Xf(x) => d.xfs[i] = x,
        Item::Att(a) => d.atts[i] = a,
        Item::Lm(l) => d.lms[i] = l,
    }
}

/// One per-entry list of a PlaceDB (`db.poses`, `db.lms`, ...), read and written through to the database:
/// len, indexing (negative indices, slices: a list), item assignment, iteration, == against a list or another
/// column.
#[pyclass(name = "PlaceColumn", module = "navette.slam.places", frozen, sequence)]
pub struct PyPlaceColumn {
    db: Backend<PlaceDB>,
    col: Col,
}

impl PyPlaceColumn {
    fn items(&self, py: Python<'_>) -> PyResult<(Vec<Item>, usize)> {
        let col = self.col;
        let (items, k) = self.db.with(py, |d| {
            (
                (0..d.len()).map(|i| item_get(d, col, i)).collect::<Vec<_>>(),
                d.vocab.k,
            )
        })?;
        Ok((items, k))
    }

    fn list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let (items, k) = self.items(py)?;
        let l = PyList::empty(py);
        for it in &items {
            l.append(item_py(py, it, k)?)?;
        }
        Ok(l)
    }

    fn index(&self, py: Python<'_>, i: isize) -> PyResult<usize> {
        let n = self.db.with(py, |d| d.len())? as isize;
        let k = if i < 0 { i + n } else { i };
        if k < 0 || k >= n {
            return Err(PyIndexError::new_err("list index out of range"));
        }
        Ok(k as usize)
    }
}

#[pymethods]
impl PyPlaceColumn {
    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.db.with(py, |d| d.len())
    }

    fn __getitem__<'py>(&self, py: Python<'py>, i: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        if i.cast::<PySlice>().is_ok() {
            return self.list(py)?.as_any().get_item(i);
        }
        let k = self.index(py, i.extract()?)?;
        let col = self.col;
        let (it, nk) = self.db.with(py, |d| (item_get(d, col, k), d.vocab.k))?;
        item_py(py, &it, nk)
    }

    fn __setitem__(&self, py: Python<'_>, i: isize, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let k = self.index(py, i)?;
        let it = item_of(self.col, v)?;
        self.db.with(py, |d| item_set(d, k, it))
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.list(py)?.try_iter()?.into_any())
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        if other.cast::<PyPlaceColumn>().is_err()
            && other.cast::<PyList>().is_err()
            && other.cast::<PyTuple>().is_err()
        {
            return Ok(py.NotImplemented());
        }
        let mine = self.list(py)?;
        let theirs = match other.cast::<PyPlaceColumn>() {
            Ok(c) => c.get().list(py)?.into_any(),
            Err(_) => other.clone(),
        };
        super::conv::py_eq(mine.as_any(), &theirs)?.into_py_any(py)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.list(py)?.repr()?.to_string())
    }

    fn append(&self, _v: &Bound<'_, PyAny>) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "a PlaceDB entry is added with PlaceDB.add (its lists move together)",
        ))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("N_FEATURES", pl::N_FEATURES)?;
    m.add("DESC_BYTES", pl::DESC_BYTES)?;
    m.add_class::<PyPlaceParams>()?;
    m.add_class::<PyPlaceResult>()?;
    m.add_class::<PyFloorCamera>()?;
    m.add_class::<PyVocabulary>()?;
    m.add_class::<PyPlaceDB>()?;
    m.add_class::<PyPlaceColumn>()?;
    m.add_function(wrap_pyfunction!(orb_features, m)?)?;
    m.add_function(wrap_pyfunction!(train_vocabulary, m)?)?;
    m.add_function(wrap_pyfunction!(train_from_images, m)?)?;
    m.add_function(wrap_pyfunction!(verify, m)?)?;
    m.add_function(wrap_pyfunction!(cluster_votes, m)?)?;
    m.add_function(wrap_pyfunction!(floor_relpose, m)?)?;
    m.add_function(wrap_pyfunction!(relocalise_views, m)?)?;
    Ok(())
}
