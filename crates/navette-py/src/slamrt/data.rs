//! `navette.slam.data`: offline SLAM data (navette_runtime::slam::data). `Keyframe` and `Sequence` hold the
//! Python objects they are given (as the dataclasses: a Keyframe's scan is the dict passed, a Sequence's
//! arrays are numpy arrays); the Rust Sequence is built from them where an algorithm or a file needs it
//! (`Sequence.save`, `from_keyframes`, the extraction), and `Sequence.load` / `from_keyframes` come back as
//! numpy arrays of the Python's dtypes.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use navette_core::scan::Scan;
use navette_runtime::slam::data::{self as d, Keyframe, SeqScans, Sequence};

use super::conv::{
    dataclass, err, field, json_of, json_py, path_of, pose_of, rows_any, rows_py, scan_of, some, to_py,
    vec_any, vec_py,
};

/// A dict of the six arrays of a scan (Sim.scan's format) as numpy copies (float64 / bool).
pub fn scan_dict_py<'py>(py: Python<'py>, s: &Scan) -> PyResult<Bound<'py, PyDict>> {
    let o = PyDict::new(py);
    o.set_item("bearing_deg", vec_py(py, &s.bearing_deg))?;
    o.set_item("seen", vec_py(py, &s.seen))?;
    o.set_item("obstacle", vec_py(py, &s.obstacle))?;
    o.set_item("near", vec_py(py, &s.near))?;
    o.set_item("floor", vec_py(py, &s.floor))?;
    o.set_item("closest", vec_py(py, &s.closest))?;
    Ok(o)
}

/// The Rust Keyframe of any object with Keyframe's attributes (cam_heading, gt, glance optional).
pub fn keyframe_of(o: &Bound<'_, PyAny>) -> PyResult<Keyframe> {
    let opt = |k: &str| -> PyResult<Option<Bound<'_, PyAny>>> { Ok(field(o, k)?.filter(|v| !v.is_none())) };
    let req = |k: &str| opt(k)?.ok_or_else(|| err(format!("keyframe without {k}")));
    Ok(Keyframe {
        t: req("t")?.extract()?,
        odom: pose_of(&req("odom")?)?,
        scan: scan_of(&req("scan")?)?,
        cam_h: req("cam_h")?.extract()?,
        cam_heading: opt("cam_heading")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(0.0),
        gt: opt("gt")?.map(|v| pose_of(&v)).transpose()?,
        glance: opt("glance")?
            .map(|v| v.is_truthy())
            .transpose()?
            .unwrap_or(false),
    })
}

dataclass! {
    /// One frame. scan: dict of the six arrays of a navette.Scan (as tests/sim2d.Sim.scan returns).
    pub struct PyKeyframe as "Keyframe" in "navette.slam.data" (py) {
        t: f64,
        odom: Py<PyAny>,
        scan: Py<PyAny>,
        cam_h: f64,
        cam_heading: f64 = 0.0,
        gt: Py<PyAny> = py.None(),
        glance: bool = false,
    }

    /// (x, y, theta) of the scan's frame in odom: the pose the navigator's grid gets with this scan.
    fn scan_pose(&self, py: Python<'_>) -> PyResult<(f64, f64, f64)> {
        let [x, y, th] = pose_of(self.odom.bind(py))?;
        Ok((x, y, th + self.cam_heading))
    }
}

/// navette.Scan from a dict of its arrays.
#[pyfunction]
pub fn to_scan<'py>(py: Python<'py>, scan: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let kw = PyDict::new(py);
    for k in ["bearing_deg", "seen", "obstacle", "near", "floor", "closest"] {
        kw.set_item(k, scan.get_item(k)?)?;
    }
    py.import("navette._core")?.getattr("Scan")?.call((), Some(&kw))
}

/// Dict of the six arrays of a navette.Scan (or of a dict with them), as numpy copies.
#[pyfunction]
pub fn scan_dict<'py>(py: Python<'py>, scan: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    scan_dict_py(py, &scan_of(scan)?)
}

dataclass! {
    /// N frames in columns: t (N,), odom (N, 3), cam_h (N,), cam_heading (N,), glance (N,) bool, gt (N, 3) or
    /// None, bearing_deg (S,), scans: dict SCAN_KEY -> (N, S) array; meta: a JSON-serialisable dict.
    pub struct PySequence as "Sequence" in "navette.slam.data" (py) {
        t: Py<PyAny>,
        odom: Py<PyAny>,
        cam_h: Py<PyAny>,
        cam_heading: Py<PyAny>,
        glance: Py<PyAny>,
        bearing_deg: Py<PyAny>,
        scans: Py<PyAny>,
        gt: Py<PyAny> = py.None(),
        meta: Py<PyAny> = PyDict::new(py).into_any().unbind(),
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.t.bind(py).len()
    }

    fn __getitem__(&self, py: Python<'_>, i: isize) -> PyResult<PyKeyframe> {
        let n = self.__len__(py)? as isize;
        let k = if i < 0 { i + n } else { i };
        if k < 0 || k >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err("index out of range"));
        }
        self.keyframe(py, k as usize)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let l = PyList::empty(py);
        for i in 0..self.__len__(py)? {
            l.append(Py::new(py, self.keyframe(py, i)?)?)?;
        }
        l.try_iter().map(|it| it.into_any())
    }

    /// Frame i's scan as a dict of arrays (Sim.scan's format; views of the sequence's arrays).
    fn scan<'py>(&self, py: Python<'py>, i: isize) -> PyResult<Bound<'py, PyDict>> {
        let o = PyDict::new(py);
        for k in d::SCAN_KEYS {
            o.set_item(k, self.scans.bind(py).get_item(k)?.get_item(i)?)?;
        }
        o.set_item("bearing_deg", self.bearing_deg.bind(py))?;
        Ok(o)
    }

    /// Frame i's scan as a navette.Scan.
    fn navette_scan<'py>(&self, py: Python<'py>, i: isize) -> PyResult<Bound<'py, PyAny>> {
        let s = self.scan(py, i)?;
        to_scan(py, &s)
    }

    /// (N, 3) poses of the scans in odom (theta + cam_heading).
    fn scan_poses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let odom = rows_any::<3>(self.odom.bind(py))?;
        let h: Vec<f64> = vec_any(self.cam_heading.bind(py), "float64")?;
        let p: Vec<[f64; 3]> = odom.iter().zip(&h).map(|(p, h)| [p[0], p[1], p[2] + h]).collect();
        rows_py(py, &p)
    }

    /// Sequence of a list of Keyframe (or objects with its attributes). Ground truth is kept only if every
    /// frame has one.
    #[classmethod]
    #[pyo3(signature = (frames, meta=None))]
    fn from_keyframes(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        frames: &Bound<'_, PyAny>,
        meta: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let kf: Vec<Keyframe> = frames.try_iter()?.map(|f| keyframe_of(&f?)).collect::<PyResult<_>>()?;
        let seq = Sequence::from_keyframes(&kf, None).map_err(err)?;
        let meta = match some(meta) {
            Some(m) => py.import("builtins")?.getattr("dict")?.call1((m,))?,
            None => PyDict::new(py).into_any(),
        };
        Self::from_rust(py, &seq, Some(meta))
    }

    /// One .npz (compressed); meta stored as JSON, so the file loads without pickle.
    fn save(&self, py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<()> {
        let s = self.to_rust(py)?;
        let p = path_of(path)?;
        py.detach(|| s.save(p)).map_err(err)
    }

    #[classmethod]
    fn load(_cls: &Bound<'_, pyo3::types::PyType>, py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<Self> {
        let p = path_of(path)?;
        let s = py.detach(|| Sequence::load(p)).map_err(err)?;
        Self::from_rust(py, &s, None)
    }
}

impl PySequence {
    fn keyframe(&self, py: Python<'_>, i: usize) -> PyResult<PyKeyframe> {
        let f = |o: &Py<PyAny>| -> PyResult<f64> { o.bind(py).get_item(i)?.extract() };
        let gt = self.gt.bind(py);
        Ok(PyKeyframe {
            t: f(&self.t)?,
            odom: PyTuple::new(py, pose_of(&self.odom.bind(py).get_item(i)?)?)?
                .into_any()
                .unbind(),
            scan: self.scan(py, i as isize)?.into_any().unbind(),
            cam_h: f(&self.cam_h)?,
            cam_heading: f(&self.cam_heading)?,
            gt: if gt.is_none() {
                py.None()
            } else {
                PyTuple::new(py, pose_of(&gt.get_item(i)?)?)?.into_any().unbind()
            },
            glance: self.glance.bind(py).get_item(i)?.is_truthy()?,
        })
    }

    /// The Rust Sequence of the arrays held.
    pub fn to_rust(&self, py: Python<'_>) -> PyResult<Sequence> {
        let scans = self.scans.bind(py);
        let get = |k: &str| scans.get_item(k);
        let gt = self.gt.bind(py);
        Ok(Sequence {
            t: vec_any(self.t.bind(py), "float64")?,
            odom: rows_any(self.odom.bind(py))?,
            cam_h: vec_any(self.cam_h.bind(py), "float64")?,
            cam_heading: vec_any(self.cam_heading.bind(py), "float64")?,
            glance: vec_any(self.glance.bind(py), "bool")?,
            bearing_deg: vec_any(self.bearing_deg.bind(py), "float64")?,
            scans: SeqScans {
                seen: vec_any(&get("seen")?, "bool")?,
                obstacle: vec_any(&get("obstacle")?, "float64")?,
                near: vec_any(&get("near")?, "bool")?,
                floor: vec_any(&get("floor")?, "float64")?,
                closest: vec_any(&get("closest")?, "float64")?,
            },
            gt: if gt.is_none() { None } else { Some(rows_any(gt)?) },
            meta: json_of(self.meta.bind(py))?,
        })
    }

    /// A Sequence of the Rust one's arrays; meta: this object, else the Rust meta as Python objects.
    pub fn from_rust(py: Python<'_>, s: &Sequence, meta: Option<Bound<'_, PyAny>>) -> PyResult<Self> {
        let (n, k) = (s.len(), s.bearing_deg.len());
        let scans = PyDict::new(py);
        scans.set_item("seen", to_py(py, &[n, k], &s.scans.seen)?)?;
        scans.set_item("obstacle", to_py(py, &[n, k], &s.scans.obstacle)?)?;
        scans.set_item("near", to_py(py, &[n, k], &s.scans.near)?)?;
        scans.set_item("floor", to_py(py, &[n, k], &s.scans.floor)?)?;
        scans.set_item("closest", to_py(py, &[n, k], &s.scans.closest)?)?;
        let meta = match meta {
            Some(m) => m,
            None => json_py(py, &s.meta)?,
        };
        Ok(Self {
            t: vec_py(py, &s.t).unbind(),
            odom: rows_py(py, &s.odom)?.unbind(),
            cam_h: vec_py(py, &s.cam_h).unbind(),
            cam_heading: vec_py(py, &s.cam_heading).unbind(),
            glance: vec_py(py, &s.glance).unbind(),
            bearing_deg: vec_py(py, &s.bearing_deg).unbind(),
            scans: scans.into_any().unbind(),
            gt: match &s.gt {
                Some(g) => rows_py(py, g)?.unbind(),
                None => py.None(),
            },
            meta: meta.unbind(),
        })
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("SCAN_KEYS", PyTuple::new(m.py(), d::SCAN_KEYS)?)?;
    m.add_class::<PyKeyframe>()?;
    m.add_class::<PySequence>()?;
    m.add_function(wrap_pyfunction!(to_scan, m)?)?;
    m.add_function(wrap_pyfunction!(scan_dict, m)?)?;
    Ok(())
}
