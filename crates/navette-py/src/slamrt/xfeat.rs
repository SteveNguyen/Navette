//! `navette.slam.xfeat`: XFeat local features (navette_runtime::slam::xfeat), the network run by onnxruntime.
//!
//! onnxruntime is loaded once per process before the first XFeat ([`init_ort`]): the library named by
//! `ORT_DYLIB_PATH` if set, else the pip `onnxruntime` package's (found with importlib.util.find_spec, not
//! imported: `<package>/capi/libonnxruntime*`). The XFeat object shares its network ([`SharedXFeat`]) so a SLAM
//! shadow (stage B) can extract with it from its own thread; any Python object with `features(gray)` is a
//! feature extractor too ([`extractor_of`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use pyo3::exceptions::{PyOSError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use navette_runtime::slam::places::{XDesc, XFeatures};
use navette_runtime::slam::xfeat::{self as xf, FeatureExtractor};
use navette_vision::image::Gray;

use super::conv::{arr, err, path_of, rows, rows_py, to_py, vec_py, xf_py};
use super::places::{gray_of, xf_of, PyPlaceDB};

static ORT: OnceLock<Result<Option<PathBuf>, String>> = OnceLock::new();

/// The onnxruntime library to load: ORT_DYLIB_PATH, else the onnxruntime package's, else None.
fn ort_dylib(py: Python<'_>) -> PyResult<Option<PathBuf>> {
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH").filter(|p| !p.is_empty()) {
        return Ok(Some(PathBuf::from(p)));
    }
    let spec = py
        .import("importlib.util")?
        .call_method1("find_spec", ("onnxruntime",))?;
    if spec.is_none() {
        return Ok(None);
    }
    let origin = spec.getattr("origin")?;
    if origin.is_none() {
        return Ok(None);
    }
    let origin: PathBuf = origin.extract::<String>()?.into();
    let capi = origin.parent().unwrap_or(Path::new(".")).join("capi");
    let mut libs: Vec<PathBuf> = std::fs::read_dir(&capi)
        .map(|d| {
            d.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    let n = p
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    n.starts_with("libonnxruntime") && (n.ends_with(".dylib") || n.contains(".so"))
                })
                .collect()
        })
        .unwrap_or_default();
    libs.sort();
    Ok(libs.into_iter().next())
}

/// Load onnxruntime once per process (before the first XFeat; the SLAM shadow calls it at construction).
/// Returns the library loaded (None: none found, ort's own lookup will run and fail with its message).
pub fn init_ort(py: Python<'_>) -> PyResult<Option<PathBuf>> {
    if let Some(r) = ORT.get() {
        return r.clone().map_err(PyRuntimeError::new_err);
    }
    let lib = ort_dylib(py)?;
    let r = ORT.get_or_init(|| match &lib {
        Some(p) => xf::init_onnxruntime(p).map(|_| Some(p.clone())),
        None => Ok(None),
    });
    r.clone().map_err(PyRuntimeError::new_err)
}

/// A bound XFeat's network, shareable with a Rust thread.
#[derive(Clone)]
pub struct SharedXFeat(pub Arc<Mutex<xf::XFeat>>);

impl FeatureExtractor for SharedXFeat {
    fn features(&mut self, gray: &Gray) -> Result<XFeatures, String> {
        self.0
            .lock()
            .map_err(|_| "XFeat: lock poisoned".to_string())?
            .features(gray)
    }
}

/// A Python object's `features(gray) -> (keypoints (n, 2) float32, descriptors (n, 64) int8)` as a feature
/// extractor (attaches to the interpreter at each call). The first Python exception is kept in `error`.
pub struct PyExtractor {
    pub obj: Py<PyAny>,
    pub error: Arc<Mutex<Option<PyErr>>>,
}

impl FeatureExtractor for PyExtractor {
    fn features(&mut self, gray: &Gray) -> Result<XFeatures, String> {
        Python::attach(|py| {
            let r = (|| -> PyResult<XFeatures> {
                let g = to_py(py, &[gray.h, gray.w], &gray.data)?;
                xf_of(&self.obj.bind(py).call_method1("features", (g,))?)
            })();
            r.map_err(|e| {
                let msg = e.to_string();
                if let Ok(mut slot) = self.error.lock() {
                    slot.get_or_insert(e);
                }
                msg
            })
        })
    }
}

/// The feature extractor of an object: a bound XFeat's network, or any object with features(gray) (its first
/// Python exception kept in the slot returned).
pub fn extractor_of(o: &Bound<'_, PyAny>) -> (Box<dyn FeatureExtractor + Send>, Arc<Mutex<Option<PyErr>>>) {
    let error: Arc<Mutex<Option<PyErr>>> = Arc::default();
    let ex: Box<dyn FeatureExtractor + Send> = match o.cast::<PyXFeat>() {
        Ok(x) => Box::new(x.get().net.clone()),
        Err(_) => Box::new(PyExtractor {
            obj: o.clone().unbind(),
            error: error.clone(),
        }),
    };
    (ex, error)
}

/// model: the ONNX file (input "image" 1x1xHxW in [0, 1], outputs "feats", "keypoints", "heatmap"), H and W
/// multiples of 32; width: the frame is resized to this width first (keeping its aspect), then to the network's
/// size (height down to a multiple of 32, as XFeat's preprocessing).
#[pyclass(name = "XFeat", module = "navette.slam.xfeat", frozen)]
pub struct PyXFeat {
    pub(crate) net: SharedXFeat,
    #[pyo3(get)]
    width: usize,
    #[pyo3(get)]
    top_k: usize,
    #[pyo3(get)]
    threshold: f32,
    #[pyo3(get)]
    threads: usize,
}

#[pymethods]
impl PyXFeat {
    #[new]
    #[pyo3(signature = (model, width=320, top_k=500, threshold=0.05, threads=1))]
    fn new(
        py: Python<'_>,
        model: &Bound<'_, PyAny>,
        width: usize,
        top_k: usize,
        threshold: f32,
        threads: usize,
    ) -> PyResult<Self> {
        let model = path_of(model)?;
        init_ort(py)?;
        let net = py
            .detach(|| xf::XFeat::new(&model, width, top_k, threshold, threads))
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            net: SharedXFeat(Arc::new(Mutex::new(net))),
            width,
            top_k,
            threshold,
            threads,
        })
    }

    #[getter]
    fn model(&self) -> PyResult<String> {
        let n = self.net.0.lock().map_err(|_| err("XFeat: lock poisoned"))?;
        Ok(n.model.display().to_string())
    }

    /// gray (h, w) uint8 -> keypoints (n, 2) float32 in gray's pixels, descriptors (n, 64) int8; n <= top_k,
    /// best first.
    fn features<'py>(&self, py: Python<'py>, gray: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let g = gray_of(gray)?;
        let mut net = self.net.clone();
        let f = py.detach(|| net.features(&g)).map_err(PyRuntimeError::new_err)?;
        xf_py(py, &f)
    }
}

/// XFeat's sparse extraction from its network outputs at an H x W input: feats (64, H/8, W/8), kp_logits
/// (65, H/8, W/8), rel (H/8, W/8). -> keypoints (n, 2) float32 (x, y) in network pixels, unit descriptors
/// (n, 64) float32, best score first.
#[pyfunction]
#[pyo3(signature = (feats, kp_logits, rel, top_k, threshold=0.05))]
fn keypoints<'py>(
    py: Python<'py>,
    feats: &Bound<'py, PyAny>,
    kp_logits: &Bound<'py, PyAny>,
    rel: &Bound<'py, PyAny>,
    top_k: usize,
    threshold: f32,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (fs, f) = arr::<f32>(feats, "float32")?;
    let (ks, k) = arr::<f32>(kp_logits, "float32")?;
    let (_, r) = arr::<f32>(rel, "float32")?;
    if fs.len() != 3 || ks.len() != 3 || fs[0] != xf::DESC_DIM || ks[0] != 65 || fs[1..] != ks[1..] {
        return Err(err(format!(
            "keypoints: feats (64, h, w), kp_logits (65, h, w), got {fs:?}, {ks:?}"
        )));
    }
    if r.len() != ks[1] * ks[2] {
        return Err(err("keypoints: rel (h, w)"));
    }
    let (kp, d) = py.detach(|| xf::keypoints(&f, &k, &r, ks[1], ks[2], top_k, threshold));
    Ok((rows_py(py, &kp)?, rows_py(py, &d)?))
}

/// Integral pixel coordinates (the keypoints' are).
fn ints(o: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let (_, v) = arr::<f64>(o, "float64")?;
    v.iter()
        .map(|&x| {
            if x.fract() == 0.0 {
                Ok(x as i64)
            } else {
                Err(err(format!(
                    "sample: integral pixel coordinates (keypoints), got {x}"
                )))
            }
        })
        .collect()
}

/// Bilinear samples (n, C) of m (C, h, w) at input pixels (xs, ys) of an H x W input, as XFeat's
/// InterpolateSparse2d (map coordinate u = x w / (W - 1) - 0.5, zero padding).
#[pyfunction]
#[pyo3(signature = (m, xs, ys, H, W))]
#[allow(non_snake_case)]
fn sample<'py>(
    py: Python<'py>,
    m: &Bound<'py, PyAny>,
    xs: &Bound<'py, PyAny>,
    ys: &Bound<'py, PyAny>,
    H: usize,
    W: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (s, v) = arr::<f32>(m, "float32")?;
    if s.len() != 3 {
        return Err(err(format!("sample: m (C, h, w), got shape {s:?}")));
    }
    let (x, y) = (ints(xs)?, ints(ys)?);
    if x.len() != y.len() {
        return Err(err("sample: as many xs as ys"));
    }
    let out = xf::sample(&v, s[0], s[1], s[2], &x, &y, H, W);
    let flat: Vec<f64> = out.concat();
    Ok(to_py(py, &[x.len(), s[0]], &flat)?.into_any())
}

/// Unit float descriptors -> int8 (x SCALE).
#[pyfunction]
fn quantise<'py>(py: Python<'py>, desc: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    rows_py(
        py,
        &xf::quantise(&rows::<f32, { xf::DESC_DIM }>(desc, "float32")?),
    )
}

pub fn xdescs_of(o: &Bound<'_, PyAny>) -> PyResult<Vec<XDesc>> {
    rows::<i8, { xf::DESC_DIM }>(o, "int8")
}

/// Mutual nearest neighbours of two int8 descriptor sets with cosine > min_cos -> (i1, i2) index arrays.
#[pyfunction]
fn mutual_matches<'py>(
    py: Python<'py>,
    d1: &Bound<'py, PyAny>,
    d2: &Bound<'py, PyAny>,
    min_cos: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (a, b) = (xdescs_of(d1)?, xdescs_of(d2)?);
    let (i, j) = py.detach(|| xf::mutual_matches(&a, &b, min_cos));
    let idx = |v: Vec<usize>| vec_py(py, &v.into_iter().map(|x| x as isize).collect::<Vec<_>>());
    Ok((idx(i), idx(j)))
}

/// {frame idx: (up in the camera frame (3,), camera height m)} of a recorded run, or {}.
#[pyfunction]
fn frame_attitudes<'py>(py: Python<'py>, run: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let a: HashMap<i64, ([f64; 3], f64)> =
        xf::frame_attitudes(Path::new(&path_of(run)?)).map_err(PyOSError::new_err)?;
    let mut keys: Vec<_> = a.keys().copied().collect();
    keys.sort_unstable();
    let d = PyDict::new(py);
    for k in keys {
        let (up, h) = a[&k];
        d.set_item(
            k,
            PyTuple::new(py, [vec_py(py, &up), h.into_pyobject(py)?.into_any()])?,
        )?;
    }
    Ok(d)
}

/// XFeat features for the entries of PlaceDB db that have none (redo: all of them), from the runs' recorded
/// frames; with cam_forward also each entry's camera attitude. Returns the number of entries still without
/// features. xf: an XFeat or any object with features(gray).
#[pyfunction]
#[pyo3(signature = (db, xf, runs, log=None, redo=false, cam_forward=None))]
fn add_to_map(
    py: Python<'_>,
    db: &Bound<'_, PyPlaceDB>,
    xf: &Bound<'_, PyAny>,
    runs: &Bound<'_, PyAny>,
    log: Option<&Bound<'_, PyAny>>,
    redo: bool,
    cam_forward: Option<f64>,
) -> PyResult<usize> {
    let runs: Vec<PathBuf> = runs
        .try_iter()?
        .map(|r| path_of(&r?).map(PathBuf::from))
        .collect::<PyResult<_>>()?;
    let mut copy = db.get().with(py, |d| d.clone())?;
    let (mut ex, error) = extractor_of(xf);
    let mut log_err: Option<PyErr> = None;
    let mut logf = |m: &str| {
        let r = match log.filter(|l| !l.is_none()) {
            Some(l) => l.call1((m,)).map(|_| ()),
            None => py
                .import("builtins")
                .and_then(|b| b.getattr("print")?.call1((m,)).map(|_| ())),
        };
        if let Err(e) = r {
            log_err.get_or_insert(e);
        }
    };
    let r = xf::add_to_map(&mut copy, ex.as_mut(), &runs, &mut logf, redo, cam_forward);
    if let Some(e) = error.lock().ok().and_then(|mut e| e.take()) {
        return Err(e);
    }
    if let Some(e) = log_err {
        return Err(e);
    }
    let missing = r.map_err(PyOSError::new_err)?;
    let (xfs, atts) = (copy.xfs, copy.atts);
    db.get().with(py, move |d| {
        let n = d.len().min(xfs.len());
        d.xfs[..n].clone_from_slice(&xfs[..n]);
        d.atts[..n].clone_from_slice(&atts[..n]);
    })?;
    Ok(missing)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("MAX_DT_S", xf::MAX_DT_S)?;
    m.add("DESC_DIM", xf::DESC_DIM)?;
    m.add("SCALE", xf::SCALE as f64)?;
    m.add_class::<PyXFeat>()?;
    m.add_function(wrap_pyfunction!(keypoints, m)?)?;
    m.add_function(wrap_pyfunction!(sample, m)?)?;
    m.add_function(wrap_pyfunction!(quantise, m)?)?;
    m.add_function(wrap_pyfunction!(mutual_matches, m)?)?;
    m.add_function(wrap_pyfunction!(frame_attitudes, m)?)?;
    m.add_function(wrap_pyfunction!(add_to_map, m)?)?;
    Ok(())
}
