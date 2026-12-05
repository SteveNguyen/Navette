//! Hidden bindings of the SLAM shadow's port (navette-runtime slam::shadow), `navette._core._slam_shadow`: for
//! tests/equivalence/test_shadow.py, which runs it beside the Python SlamShadow. Not the runtime's API: the
//! python/navette shims over the SLAM come with the slamrt bindings.
//!
//! The test hooks (what the Python tests monkeypatch) are set from Python callables: `set_votes` (places.
//! relocalise_views: called with the number of views, returns a PlaceResult-like object or dict) and
//! `set_refine_agree` (slam_shadow.refine_agree: (vote, fit1, fit2) -> (bool, str)). A hook that raises fails
//! the call it is in (logged by the shadow as the Python's would be).

use std::path::PathBuf;
use std::sync::Arc;

use navette_runtime::controller::Log;
use navette_runtime::slam::places::{FloorCamera, PlaceDB, PlaceResult, View, Vote};
use navette_runtime::slam::shadow::{ShadowOptions, SlamShadow, StepArgs};
use navette_runtime::slam::Pose3;
use navette_vision::image::Gray;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::rt::config::PyConfig;
use crate::rt::interfaces::imu_samples_from_py;
use crate::slam_scan::{field, scan_of};

/// (chunk, version, times, T rows)
type CorrectionPy = (Option<usize>, usize, Vec<f64>, Vec<(f64, f64, f64)>);

fn rt_err(e: String) -> PyErr {
    PyRuntimeError::new_err(e)
}

fn pose_of(o: &Bound<'_, PyAny>) -> PyResult<Pose3> {
    let v: Vec<f64> = o.extract()?;
    v.try_into()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("a pose is (x, y, theta)"))
}

fn opt_pose(o: Option<Bound<'_, PyAny>>) -> PyResult<Option<Pose3>> {
    o.filter(|x| !x.is_none()).map(|x| pose_of(&x)).transpose()
}

/// A places.PlaceResult (or a dict with its fields).
pub(crate) fn result_of(o: &Bound<'_, PyAny>) -> PyResult<PlaceResult> {
    let get = |k: &str| field(o, k);
    let num = |k: &str| -> PyResult<usize> { get(k)?.map_or(Ok(0), |v| v.extract()) };
    let all_votes = match get("all_votes")? {
        Some(v) if !v.is_none() => {
            let rows: Vec<(f64, f64, f64, f64, usize, usize)> = v.extract()?;
            rows.into_iter()
                .map(|(x, y, theta, weight, entry, view)| Vote {
                    x,
                    y,
                    theta,
                    weight,
                    entry,
                    view,
                })
                .collect()
        }
        _ => Vec::new(),
    };
    Ok(PlaceResult {
        accepted: get("accepted")?.map_or(Ok(false), |v| v.extract())?,
        reason: get("reason")?.map_or(Ok(String::new()), |v| v.extract())?,
        pose: opt_pose(get("pose")?)?,
        votes: num("votes")?,
        cluster: num("cluster")?,
        second: num("second")?,
        entries: get("entries")?
            .filter(|v| !v.is_none())
            .map_or(Ok(Vec::new()), |v| v.extract())?,
        all_votes,
    })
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
    let v: Vec<_> = r
        .all_votes
        .iter()
        .map(|v| (v.x, v.y, v.theta, v.weight, v.entry, v.view))
        .collect();
    d.set_item("all_votes", v)?;
    Ok(d)
}

fn gray_of(o: &Bound<'_, PyAny>) -> PyResult<Gray> {
    let shape: (usize, usize) = o.getattr("shape")?.extract()?;
    let data: Vec<u8> = o.call_method0("ravel")?.call_method0("tolist")?.extract()?;
    Ok(Gray::new(shape.1, shape.0, data))
}

/// navette-runtime's SlamShadow (the Python's constructor and names; numbers and strings as the Python has them).
#[pyclass(name = "SlamShadow", module = "navette._core._slam_shadow")]
pub struct PySlamShadow {
    inner: Option<SlamShadow>,
}

impl PySlamShadow {
    fn sh(&self) -> PyResult<&SlamShadow> {
        self.inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("closed"))
    }
    fn sh_mut(&mut self) -> PyResult<&mut SlamShadow> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("closed"))
    }
}

#[pymethods]
impl PySlamShadow {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (cfg, home, run="", log=None, threaded=false, out_dir=None, reloc_process=false))]
    fn new(
        py: Python<'_>,
        cfg: PyRef<'_, PyConfig>,
        home: &str,
        run: &str,
        log: Option<Py<PyAny>>,
        threaded: bool,
        out_dir: Option<PathBuf>,
        reloc_process: bool,
    ) -> PyResult<Self> {
        let cfg = cfg.to_rust(py)?;
        let log: Log = match log {
            Some(f) => Arc::new(move |m: &str| {
                Python::attach(|py| {
                    if let Err(e) = f.call1(py, (m,)) {
                        e.print(py);
                    }
                })
            }),
            None => Arc::new(|m: &str| println!("{m}")),
        };
        let opts = ShadowOptions {
            run: run.into(),
            threaded,
            out_dir,
            reloc_process,
            ..Default::default()
        };
        let sh = py
            .detach(|| SlamShadow::new(&cfg, home, log, opts))
            .map_err(rt_err)?;
        Ok(Self { inner: Some(sh) })
    }

    /// step(t, odom, scan, cam_h, cam_heading, gray=None, driving=True, up_c=None, cam_offset=(0, 0),
    /// full_look=False)
    #[pyo3(signature = (t, odom, scan, cam_h, cam_heading, gray=None, driving=true, up_c=None, cam_offset=(0.0, 0.0), full_look=false))]
    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        py: Python<'_>,
        t: f64,
        odom: Bound<'_, PyAny>,
        scan: Bound<'_, PyAny>,
        cam_h: f64,
        cam_heading: f64,
        gray: Option<Bound<'_, PyAny>>,
        driving: bool,
        up_c: Option<Bound<'_, PyAny>>,
        cam_offset: (f64, f64),
        full_look: bool,
    ) -> PyResult<()> {
        let a = StepArgs {
            t,
            odom: pose_of(&odom)?,
            scan: scan_of(&scan)?,
            cam_h,
            cam_heading,
            gray: gray.filter(|g| !g.is_none()).map(|g| gray_of(&g)).transpose()?,
            driving,
            up_c: opt_pose(up_c)?,
            cam_offset,
            full_look,
        };
        let sh = self.sh()?;
        py.detach(|| sh.step(a)).map_err(rt_err)
    }

    fn begin_look(&self, py: Python<'_>, cam_pose: Bound<'_, PyAny>) -> PyResult<()> {
        let p = pose_of(&cam_pose)?;
        let sh = self.sh()?;
        py.detach(|| sh.begin_look(p)).map_err(rt_err)
    }

    fn request_end_look(&self, py: Python<'_>) -> PyResult<()> {
        let sh = self.sh()?;
        py.detach(|| sh.request_end_look()).map_err(rt_err)
    }

    /// The look's result as a dict (PlaceResult's fields), None without a look.
    fn end_look<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let sh = self.sh()?;
        let r = py.detach(|| sh.end_look()).map_err(rt_err)?;
        r.map(|r| result_py(py, &r)).transpose()
    }

    fn request_checkpoint(&self, py: Python<'_>) -> PyResult<()> {
        let sh = self.sh()?;
        py.detach(|| sh.request_checkpoint()).map_err(rt_err)
    }

    /// The files written.
    fn save(&mut self, py: Python<'_>) -> PyResult<Vec<String>> {
        let sh = self.sh_mut()?;
        let r = py.detach(|| sh.save()).map_err(rt_err)?;
        Ok(r.iter().map(|p| p.display().to_string()).collect())
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        let sh = self.sh_mut()?;
        py.detach(|| sh.close());
        Ok(())
    }

    /// samples: [(t, gyro, acc), ...] as interfaces.ImuSample.
    fn add_imu(&self, samples: Bound<'_, PyAny>) -> PyResult<()> {
        let s = imu_samples_from_py(&samples)?;
        self.sh()?.add_imu(&s);
        Ok(())
    }

    fn set_moving(&self, on: bool, t: f64) -> PyResult<()> {
        self.sh()?.set_moving(on, t);
        Ok(())
    }

    fn mark_stuck(&self, t: f64) -> PyResult<()> {
        self.sh()?.mark_stuck(t);
        Ok(())
    }

    fn needs_reloc(&self) -> PyResult<bool> {
        Ok(self.sh()?.needs_reloc())
    }

    #[pyo3(signature = (include_current=false))]
    fn has_reference(&self, include_current: bool) -> PyResult<bool> {
        Ok(self.sh()?.has_reference(include_current))
    }

    #[getter]
    fn status(&self) -> PyResult<String> {
        Ok(self.sh()?.status())
    }

    #[getter]
    fn last<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.sh()?.last().map(|r| result_py(py, &r)).transpose()
    }

    #[getter]
    fn looks(&self) -> PyResult<usize> {
        Ok(self.sh()?.looks())
    }

    #[getter]
    fn dropped(&self) -> PyResult<usize> {
        Ok(self.sh()?.dropped())
    }

    /// Jobs queued for the worker (and the one under way).
    #[getter]
    fn pending(&self) -> PyResult<usize> {
        Ok(self.sh()?.pending())
    }

    #[getter]
    fn relocalising(&self) -> PyResult<bool> {
        Ok(self.sh()?.relocalising())
    }

    #[getter]
    fn saving(&self) -> PyResult<bool> {
        Ok(self.sh()?.saving())
    }

    #[getter]
    fn view_jpg<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyBytes>>> {
        Ok(self.sh()?.view_jpg().map(|b| PyBytes::new(py, &b)))
    }

    #[getter]
    fn view_frame(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let Some(v) = self.sh()?.view_frame() else {
            return Ok(None);
        };
        Ok(Some(
            py.import("json")?
                .call_method1("loads", (v.to_string(),))?
                .unbind(),
        ))
    }

    #[getter]
    fn goal(&self) -> PyResult<Option<(f64, f64, f64)>> {
        Ok(self.sh()?.goal().map(|g| (g[0], g[1], g[2])))
    }

    fn set_goal(&self, goal: Option<Bound<'_, PyAny>>) -> PyResult<()> {
        self.sh()?.set_goal(opt_pose(goal)?).map_err(rt_err)
    }

    /// The latest published loop correction: (chunk, version, times, T (n, 3) as a list), or None.
    #[getter]
    fn correction(&self) -> PyResult<Option<CorrectionPy>> {
        Ok(self.sh()?.correction().map(|c| {
            let t = c.big_t.iter().map(|p| (p[0], p[1], p[2])).collect();
            (c.chunk, c.version, c.t.clone(), t)
        }))
    }

    /// Each chunk: {"T", "frames", "confirmed", "refine", "fixes", "loops", "kf_frames", "n_images"}
    /// (the worker's state: call it when the worker is idle).
    fn chunks<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let rows = self.sh()?.with_core(|c| {
            c.chunks
                .iter()
                .map(|k| {
                    (
                        k.t,
                        k.frames,
                        k.confirmed,
                        k.refine.is_some(),
                        k.fixes.clone(),
                        k.loops,
                        k.kf_frames.clone(),
                        k.db.len(),
                    )
                })
                .collect::<Vec<_>>()
        });
        rows.into_iter()
            .map(|(t, frames, confirmed, refine, fixes, loops, kf, n)| {
                let d = PyDict::new(py);
                d.set_item("T", t.map(|p| (p[0], p[1], p[2])))?;
                d.set_item("frames", frames)?;
                d.set_item("confirmed", confirmed)?;
                d.set_item("refine", refine)?;
                d.set_item(
                    "fixes",
                    fixes.iter().map(|p| (p[0], p[1], p[2])).collect::<Vec<_>>(),
                )?;
                d.set_item("loops", loops)?;
                d.set_item("kf_frames", kf)?;
                d.set_item("n_images", n)?;
                Ok(d)
            })
            .collect()
    }

    /// Set the current chunk's T and confirmed (the Python tests' `sh.chunk.T, sh.chunk.confirmed = ...`).
    fn set_chunk(&self, t: Option<Bound<'_, PyAny>>, confirmed: bool) -> PyResult<()> {
        let t = opt_pose(t)?;
        self.sh()?.with_core(|c| {
            let k = c.chunk_mut();
            k.t = t;
            k.confirmed = confirmed;
        });
        Ok(())
    }

    /// slam_shadow.TRIM for this shadow.
    fn set_trim(&self, on: bool) -> PyResult<()> {
        self.sh()?.with_core(|c| c.trim = on);
        Ok(())
    }

    /// places.relocalise_views replaced by f(n_views) -> PlaceResult (or dict); None: the real one.
    fn set_votes(&self, f: Option<Py<PyAny>>) -> PyResult<()> {
        let hook = f.map(|f| {
            Arc::new(
                move |_: &PlaceDB, views: &[View], _: Option<&FloorCamera>| -> Result<PlaceResult, String> {
                    Python::attach(|py| {
                        let r = f.call1(py, (views.len(),)).map_err(|e| e.to_string())?;
                        result_of(r.bind(py)).map_err(|e| e.to_string())
                    })
                },
            ) as Arc<navette_runtime::slam::reloc_worker::RelocFn>
        });
        self.sh()?.with_core(|c| c.hooks.relocalisers.votes = hook);
        Ok(())
    }

    /// slam_shadow.refine_agree replaced by f(vote, fit1, fit2) -> (bool, str); None: the real one.
    fn set_refine_agree(&self, f: Option<Py<PyAny>>) -> PyResult<()> {
        let hook = f.map(|f| {
            Arc::new(
                move |vote: Pose3, a: Option<Pose3>, b: Option<Pose3>| -> (bool, String) {
                    Python::attach(|py| {
                        let tup = |p: Pose3| (p[0], p[1], p[2]);
                        f.call1(py, (tup(vote), a.map(tup), b.map(tup)))
                            .and_then(|r| r.extract::<(bool, String)>(py))
                            .unwrap_or_else(|e| (false, e.to_string()))
                    })
                },
            ) as Arc<navette_runtime::slam::shadow::RefineAgreeFn>
        });
        self.sh()?.with_core(|c| c.hooks.refine_agree = hook);
        Ok(())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySlamShadow>()?;
    Ok(())
}
