//! `navette.slam.mapstore`: persistent maps (navette_runtime::slam::mapstore). SavedMap holds Python objects
//! (Submap objects, a poses array, a PlaceDB, a meta dict) as the dataclass did; save / load convert at the
//! file boundary.

use pyo3::prelude::*;
use pyo3::types::PyList;

use navette_runtime::slam::frontend::Submap;
use navette_runtime::slam::mapstore::{self as ms, MapPlaces};
use navette_runtime::slam::npz::NpyArray;
use navette_runtime::slam::reloc_worker::load_map;
use navette_runtime::slam::Pose3;

use super::conv::{dataclass, err, json_of, json_py, nd_of, path_of, rows_any, rows_py, submaps_of};
use super::frontend::{submaps_py, PySlamFrontEnd};
use super::places::{vocab_of, PyPlaceDB};

dataclass! {
    /// A saved map: submaps (frontend.Submap; first / last -1: frames are not kept), poses (n, 3) the map pose
    /// of each submap's anchor, places (PlaceDB or None), meta, sub_runs (per submap: the run that made it;
    /// None: unknown, maps before 2026-11-29).
    pub struct PySavedMap as "SavedMap" in "navette.slam.mapstore" (py) {
        submaps: Py<PyAny>,
        poses: Py<PyAny>,
        places: Py<PyAny> = py.None(),
        meta: Py<PyAny> = pyo3::types::PyDict::new(py).into_any().unbind(),
        sub_runs: Py<PyAny> = py.None(),
    }

    /// sub_runs, or "" for each submap when unknown.
    fn runs_of_submaps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let r = self.sub_runs.bind(py);
        if r.is_none() {
            let n = self.submaps.bind(py).len()?;
            return PyList::new(py, vec![""; n]);
        }
        PyList::new(py, r.try_iter()?.collect::<PyResult<Vec<_>>>()?)
    }
}

/// A place database's map arrays and vocabulary size, read once with the GIL (a PlaceDB's, or any object's
/// `arrays()` and `vocab.k`).
struct Places {
    arrays: Vec<(String, NpyArray)>,
    k: i64,
}

impl MapPlaces for Places {
    fn len(&self) -> usize {
        self.arrays
            .iter()
            .find(|(k, _)| k == "place_poses")
            .map_or(0, |(_, a)| a.rows())
    }
    fn arrays(&self) -> Vec<(String, NpyArray)> {
        self.arrays.clone()
    }
    fn vocab_k(&self) -> i64 {
        self.k
    }
}

fn places_of(py: Python<'_>, o: &Bound<'_, PyAny>) -> PyResult<Option<Places>> {
    if o.is_none() {
        return Ok(None);
    }
    if let Ok(db) = o.cast::<PyPlaceDB>() {
        let (arrays, k) = db.get().with(py, |d| (d.arrays(), d.vocab.k as i64))?;
        return Ok(Some(Places { arrays, k }));
    }
    let d = o.call_method0("arrays")?;
    let mut arrays = Vec::new();
    for k in d.call_method0("keys")?.try_iter()? {
        let k: String = k?.extract()?;
        arrays.push((k.clone(), nd_of(&d.get_item(&k)?)?));
    }
    let k = o.getattr("vocab")?.getattr("k")?.extract()?;
    Ok(Some(Places { arrays, k }))
}

/// The Rust map of a SavedMap (or any object with its attributes).
fn map_of(py: Python<'_>, m: &Bound<'_, PyAny>) -> PyResult<ms::SavedMap<Places>> {
    let submaps = submaps_of(&m.getattr("submaps")?)?;
    let poses: Vec<Pose3> = rows_any(&m.getattr("poses")?)?;
    if poses.len() != submaps.len() {
        return Err(err(format!(
            "a map of {} submaps with {} poses",
            submaps.len(),
            poses.len()
        )));
    }
    let places = places_of(py, &m.getattr("places")?)?;
    let meta = json_of(&m.getattr("meta")?)?;
    let mut out = ms::SavedMap::new(submaps, poses, places, meta);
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

pub(crate) fn saved_py(
    py: Python<'_>,
    submaps: &[Submap],
    poses: &[Pose3],
    places: Py<PyAny>,
    meta: &serde_json::Value,
    runs: Option<&[String]>,
) -> PyResult<PySavedMap> {
    Ok(PySavedMap {
        submaps: submaps_py(py, submaps)?.into_any().unbind(),
        poses: rows_py(py, poses)?.unbind(),
        places,
        meta: json_py(py, meta)?.unbind(),
        sub_runs: match runs {
            Some(r) => PyList::new(py, r)?.into_any().unbind(),
            None => py.None(),
        },
    })
}

/// The closed submaps of a SlamFrontEnd at their corrected poses (its graph's nodes).
#[pyfunction]
#[pyo3(signature = (fe, places=None, meta=None))]
fn from_frontend(
    py: Python<'_>,
    fe: &Bound<'_, PyAny>,
    places: Option<Py<PyAny>>,
    meta: Option<&Bound<'_, PyAny>>,
) -> PyResult<PySavedMap> {
    let meta = match meta {
        Some(m) if !m.is_none() => json_of(m)?,
        _ => serde_json::Value::Object(Default::default()),
    };
    let places = places.unwrap_or_else(|| py.None());
    let (subs, poses) = if let Ok(f) = fe.cast::<PySlamFrontEnd>() {
        let m = f.get().with(py, |f| ms::from_frontend::<()>(f, None, None))?;
        (m.submaps, m.poses)
    } else {
        // any object with graph.poses() and submaps
        let nodes: Vec<Pose3> = rows_any(&fe.getattr("graph")?.call_method0("poses")?)?;
        let subs: Vec<Submap> = submaps_of(&fe.getattr("submaps")?)?
            .into_iter()
            .filter(|s| s.points.is_some())
            .collect();
        let poses = subs
            .iter()
            .map(|s| {
                nodes
                    .get(s.index)
                    .copied()
                    .ok_or_else(|| err(format!("submap {}: no node", s.index)))
            })
            .collect::<PyResult<_>>()?;
        (subs, poses)
    };
    saved_py(py, &subs, &poses, places, &meta, None)
}

/// Write the map (written to a temporary file then renamed).
#[pyfunction]
fn save(py: Python<'_>, path: &Bound<'_, PyAny>, m: &Bound<'_, PyAny>) -> PyResult<()> {
    let p = path_of(path)?;
    let map = map_of(py, m)?;
    py.detach(|| ms::save(&p, &map)).map_err(err)
}

/// The saved map; vocab (places.Vocabulary): needed to load its place database (else places is None).
#[pyfunction]
#[pyo3(signature = (path, vocab=None))]
fn load(py: Python<'_>, path: &Bound<'_, PyAny>, vocab: Option<&Bound<'_, PyAny>>) -> PyResult<PySavedMap> {
    let p = path_of(path)?;
    match vocab.filter(|v| !v.is_none()) {
        None => {
            let m = py.detach(|| ms::load(&p)).map_err(err)?;
            saved_py(
                py,
                &m.submaps,
                &m.poses,
                py.None(),
                &m.meta,
                m.sub_runs.as_deref(),
            )
        }
        Some(v) => {
            let v = vocab_of(v)?;
            let m = py
                .detach(|| load_map(std::path::Path::new(&p), &v))
                .map_err(err)?;
            let places = match m.places {
                Some(db) => Py::new(py, PyPlaceDB::owned(db))?.into_any(),
                None => py.None(),
            };
            saved_py(py, &m.submaps, &m.poses, places, &m.meta, m.sub_runs.as_deref())
        }
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("FORMAT", ms::FORMAT)?;
    m.add_class::<PySavedMap>()?;
    m.add_function(wrap_pyfunction!(from_frontend, m)?)?;
    m.add_function(wrap_pyfunction!(save, m)?)?;
    m.add_function(wrap_pyfunction!(load, m)?)?;
    Ok(())
}
