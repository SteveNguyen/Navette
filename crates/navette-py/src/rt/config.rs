//! `navette.config`: the config classes (frozen, compared by value, a dataclass's repr) and `load`, over
//! navette_runtime::config.
//!
//! `load` reads the file and checks its TOML syntax with Python (open, tomllib), so that a missing file or
//! a syntax error raises what Python raised; the checks of the content are navette-runtime's (ValueError,
//! the same messages). `Config.replace` does not validate, as Python's. The Rust-only `[survey]` table is
//! accepted by `load` and kept, but not shown (Python has no such attribute).

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use pyo3::{BoundObject, IntoPyObjectExt};

use navette_runtime::config as rc;

/// `Explore.v_set`: a tuple of floats in Python, a Vec in Rust.
#[derive(Clone, PartialEq)]
pub struct Tup(pub Vec<f64>);

impl<'py> IntoPyObject<'py> for Tup {
    type Target = PyTuple;
    type Output = Bound<'py, PyTuple>;
    type Error = PyErr;
    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0)
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Tup {
    type Error = PyErr;
    fn extract(o: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let mut v = Vec::new();
        for x in o.try_iter()? {
            v.push(x?.extract::<f64>()?);
        }
        Ok(Tup(v))
    }
}

impl From<Vec<f64>> for Tup {
    fn from(v: Vec<f64>) -> Self {
        Tup(v)
    }
}

impl From<Tup> for Vec<f64> {
    fn from(t: Tup) -> Self {
        t.0
    }
}

fn py_repr<'py, T: IntoPyObject<'py>>(py: Python<'py>, v: T) -> PyResult<String> {
    let o = v.into_pyobject(py).map_err(Into::into)?.into_any().into_bound();
    Ok(o.repr()?.to_string())
}

/// One section class: `$py` holds the Rust struct; the constructor takes every field (keywords allowed),
/// the fields are read-only attributes.
macro_rules! section {
    ($py:ident, $rs:ident, $name:literal, [$($f:ident : $t:ty),* $(,)?]) => {
        #[pyclass(name = $name, module = "navette.config", frozen, eq)]
        #[derive(Clone, PartialEq)]
        pub struct $py(pub rc::$rs);

        #[pymethods]
        impl $py {
            #[new]
            #[pyo3(signature = ($($f),*))]
            #[allow(clippy::too_many_arguments)]
            fn new($($f: $t),*) -> Self {
                Self(rc::$rs { $($f: $f.into()),* })
            }

            $(
                #[getter]
                fn $f(&self) -> $t {
                    self.0.$f.clone().into()
                }
            )*

            /// The field names, in order (dataclasses.fields).
            #[classattr]
            fn _fields() -> Vec<&'static str> {
                vec![$(stringify!($f)),*]
            }

            fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
                let parts: Vec<String> = vec![$(
                    format!("{}={}", stringify!($f), py_repr(py, <$t>::from(self.0.$f.clone()))?)
                ),*];
                Ok(format!("{}({})", $name, parts.join(", ")))
            }

            fn __reduce__(slf: &Bound<'_, Self>) -> PyResult<(Py<PyAny>, Py<PyTuple>)> {
                let py = slf.py();
                let s = slf.get();
                let args = PyTuple::new(py, [$(<$t>::from(s.0.$f.clone()).into_bound_py_any(py)?),*])?;
                Ok((slf.get_type().into_any().unbind(), args.unbind()))
            }
        }
    };
}

section!(PyRobotCfg, RobotCfg, "RobotCfg", [name: String, adapter: String]);
section!(PyFootprint, Footprint, "Footprint", [radius: f64, margin: f64]);
section!(PySafety, Safety, "Safety", [v_max: f64, decel: f64, base_lag_s: f64, unseen_m: f64,
    reverse_max: f64, step: f64, n_speeds: i64]);
section!(PyPerception, Perception, "Perception", [stale_s: f64, imu_max_age_s: f64, up_g_s: f64,
    near_k: i64, near_n: i64, pose_at_capture: bool, map_size_m: f64]);
section!(PyCameraCfg, CameraCfg, "CameraCfg", [body_z: f64, blind_m: f64]);
section!(PyExplore, Explore, "Explore", [v_set: Tup, near_known: bool, spin_flip_deg: f64,
    spin_lead_s: f64, spin_accel: f64, spin_w_min: f64, blocked_s: f64, blocked_progress: bool, progress_m: f64,
    progress_deg: f64, recover_replan: bool, recover_hold_s: f64, look360_m: f64, look_again_m: f64]);
section!(PyBehaviour, Behaviour, "Behaviour", [default: String, forward_v: f64, resume_n: i64,
    resume_margin: f64]);
section!(PyTeleop, Teleop, "Teleop", [timeout_s: f64]);
section!(PyControllerCfg, ControllerCfg, "ControllerCfg", [v_max: f64, w_max: f64, cmd_hz: f64,
    start_timeout_s: f64]);
section!(PyPage, Page, "Page", [port: i64, timeout_s: f64, preview_s: f64]);
section!(PyGlance, Glance, "Glance", [n_frames: i64, settle_s: f64, cooldown_s: f64, moved_m: f64,
    turned_deg: f64, retries: i64]);
section!(PySlam, Slam, "Slam", [enabled: bool, maps_dir: String, vocab: String, look_w: f64,
    look_deg: f64, view_deg: f64, live: bool, reloc: String, xfeat_model: String, xfeat_width: i64]);

/// The section names, in the Config's field order (adapter between glance and slam).
const SECTIONS: [&str; 12] = [
    "robot",
    "footprint",
    "safety",
    "perception",
    "camera",
    "explore",
    "behaviour",
    "teleop",
    "controller",
    "page",
    "glance",
    "slam",
];

/// A robot config (`load`). Sections as attributes; `adapter`: the adapter's own table, a dict.
#[pyclass(name = "Config", module = "navette.config", frozen)]
pub struct PyConfig {
    pub inner: rc::Config,
    /// The adapter table as Python has it (a dict the adapter reads; changes are kept)
    adapter: Py<PyDict>,
}

fn json_to_py<'py>(py: Python<'py>, v: &serde_json::Value) -> PyResult<Bound<'py, PyAny>> {
    py.import("json")?.call_method1("loads", (v.to_string(),))
}

fn table_to_py<'py>(py: Python<'py>, t: &toml::Table) -> PyResult<Bound<'py, PyDict>> {
    let v = serde_json::to_value(t).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(json_to_py(py, &v)?.cast_into::<PyDict>()?)
}

fn py_to_table(d: &Bound<'_, PyDict>) -> PyResult<toml::Table> {
    let py = d.py();
    let s: String = py
        .import("json")?
        .call_method(
            "dumps",
            (d,),
            Some(&[("default", py.import("builtins")?.getattr("str")?)].into_py_dict(py)?),
        )?
        .extract()?;
    let v: serde_json::Value = serde_json::from_str(&s).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut t = toml::Table::new();
    if let serde_json::Value::Object(m) = v {
        for (k, v) in m {
            if let Ok(tv) = toml::Value::try_from(v) {
                t.insert(k, tv);
            }
        }
    }
    Ok(t)
}

use pyo3::types::IntoPyDict;

impl PyConfig {
    pub fn new(py: Python<'_>, inner: rc::Config) -> PyResult<Self> {
        let adapter = table_to_py(py, &inner.adapter)?.unbind();
        Ok(Self { inner, adapter })
    }

    /// The Rust config, the adapter dict as it is now.
    pub fn to_rust(&self, py: Python<'_>) -> PyResult<rc::Config> {
        let mut c = self.inner.clone();
        c.adapter = py_to_table(self.adapter.bind(py))?;
        Ok(c)
    }

    fn section<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let c = &self.inner;
        Ok(match name {
            "robot" => PyRobotCfg(c.robot.clone()).into_pyobject(py)?.into_any(),
            "footprint" => PyFootprint(c.footprint.clone()).into_pyobject(py)?.into_any(),
            "safety" => PySafety(c.safety.clone()).into_pyobject(py)?.into_any(),
            "perception" => PyPerception(c.perception.clone()).into_pyobject(py)?.into_any(),
            "camera" => PyCameraCfg(c.camera.clone()).into_pyobject(py)?.into_any(),
            "explore" => PyExplore(c.explore.clone()).into_pyobject(py)?.into_any(),
            "behaviour" => PyBehaviour(c.behaviour.clone()).into_pyobject(py)?.into_any(),
            "teleop" => PyTeleop(c.teleop.clone()).into_pyobject(py)?.into_any(),
            "controller" => PyControllerCfg(c.controller.clone())
                .into_pyobject(py)?
                .into_any(),
            "page" => PyPage(c.page.clone()).into_pyobject(py)?.into_any(),
            "glance" => PyGlance(c.glance.clone()).into_pyobject(py)?.into_any(),
            "slam" => PySlam(c.slam.clone()).into_pyobject(py)?.into_any(),
            "adapter" => self.adapter.bind(py).clone().into_any(),
            "path" => c.path.as_str().into_pyobject(py)?.into_any(),
            _ => return Err(PyTypeError::new_err(format!("Config has no section {name:?}"))),
        })
    }

    fn set_section(c: &mut rc::Config, name: &str, v: &Bound<'_, PyAny>) -> PyResult<()> {
        match name {
            "robot" => c.robot = v.cast::<PyRobotCfg>()?.get().0.clone(),
            "footprint" => c.footprint = v.cast::<PyFootprint>()?.get().0.clone(),
            "safety" => c.safety = v.cast::<PySafety>()?.get().0.clone(),
            "perception" => c.perception = v.cast::<PyPerception>()?.get().0.clone(),
            "camera" => c.camera = v.cast::<PyCameraCfg>()?.get().0.clone(),
            "explore" => c.explore = v.cast::<PyExplore>()?.get().0.clone(),
            "behaviour" => c.behaviour = v.cast::<PyBehaviour>()?.get().0.clone(),
            "teleop" => c.teleop = v.cast::<PyTeleop>()?.get().0.clone(),
            "controller" => c.controller = v.cast::<PyControllerCfg>()?.get().0.clone(),
            "page" => c.page = v.cast::<PyPage>()?.get().0.clone(),
            "glance" => c.glance = v.cast::<PyGlance>()?.get().0.clone(),
            "slam" => c.slam = v.cast::<PySlam>()?.get().0.clone(),
            "path" => c.path = v.extract()?,
            _ => {
                return Err(PyTypeError::new_err(format!(
                    "Config.__init__() got an unexpected keyword argument '{name}'"
                )))
            }
        }
        Ok(())
    }
}

#[pymethods]
impl PyConfig {
    #[new]
    #[pyo3(signature = (path, robot, footprint, safety, perception, camera, explore, behaviour, teleop, controller,
                        page, glance, adapter, slam=None))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        _py: Python<'_>,
        path: String,
        robot: Bound<'_, PyRobotCfg>,
        footprint: Bound<'_, PyFootprint>,
        safety: Bound<'_, PySafety>,
        perception: Bound<'_, PyPerception>,
        camera: Bound<'_, PyCameraCfg>,
        explore: Bound<'_, PyExplore>,
        behaviour: Bound<'_, PyBehaviour>,
        teleop: Bound<'_, PyTeleop>,
        controller: Bound<'_, PyControllerCfg>,
        page: Bound<'_, PyPage>,
        glance: Bound<'_, PyGlance>,
        adapter: Bound<'_, PyDict>,
        slam: Option<Bound<'_, PySlam>>,
    ) -> PyResult<Self> {
        let inner = rc::Config {
            path,
            robot: robot.get().0.clone(),
            footprint: footprint.get().0.clone(),
            safety: safety.get().0.clone(),
            perception: perception.get().0.clone(),
            camera: camera.get().0.clone(),
            explore: explore.get().0.clone(),
            behaviour: behaviour.get().0.clone(),
            teleop: teleop.get().0.clone(),
            controller: controller.get().0.clone(),
            page: page.get().0.clone(),
            glance: glance.get().0.clone(),
            survey: rc::survey_off(),
            adapter: py_to_table(&adapter)?,
            slam: slam.map_or_else(rc::slam_off, |s| s.get().0.clone()),
        };
        Ok(Self {
            inner,
            adapter: adapter.unbind(),
        })
    }

    #[getter]
    fn path(&self) -> &str {
        &self.inner.path
    }
    #[getter]
    fn robot(&self) -> PyRobotCfg {
        PyRobotCfg(self.inner.robot.clone())
    }
    #[getter]
    fn footprint(&self) -> PyFootprint {
        PyFootprint(self.inner.footprint.clone())
    }
    #[getter]
    fn safety(&self) -> PySafety {
        PySafety(self.inner.safety.clone())
    }
    #[getter]
    fn perception(&self) -> PyPerception {
        PyPerception(self.inner.perception.clone())
    }
    #[getter]
    fn camera(&self) -> PyCameraCfg {
        PyCameraCfg(self.inner.camera.clone())
    }
    #[getter]
    fn explore(&self) -> PyExplore {
        PyExplore(self.inner.explore.clone())
    }
    #[getter]
    fn behaviour(&self) -> PyBehaviour {
        PyBehaviour(self.inner.behaviour.clone())
    }
    #[getter]
    fn teleop(&self) -> PyTeleop {
        PyTeleop(self.inner.teleop.clone())
    }
    #[getter]
    fn controller(&self) -> PyControllerCfg {
        PyControllerCfg(self.inner.controller.clone())
    }
    #[getter]
    fn page(&self) -> PyPage {
        PyPage(self.inner.page.clone())
    }
    #[getter]
    fn glance(&self) -> PyGlance {
        PyGlance(self.inner.glance.clone())
    }
    #[getter]
    fn slam(&self) -> PySlam {
        PySlam(self.inner.slam.clone())
    }
    #[getter]
    fn adapter(&self, py: Python<'_>) -> Py<PyDict> {
        self.adapter.clone_ref(py)
    }

    /// Keyword arguments of navette.SafetyParams. The latency is the oldest perception the watchdog lets
    /// drive (perception.stale_s) plus the base's own lag: raising one raises the planned stopping distance.
    fn safety_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let c = &self.inner;
        let s = &c.safety;
        let d = PyDict::new(py);
        d.set_item("radius", c.footprint.radius)?;
        d.set_item("margin", c.footprint.margin)?;
        d.set_item("v_max", s.v_max)?;
        d.set_item("decel", s.decel)?;
        d.set_item("latency", c.perception.stale_s + s.base_lag_s)?;
        d.set_item("unseen_m", s.unseen_m)?;
        d.set_item("reverse_max", s.reverse_max)?;
        d.set_item("step", s.step)?;
        d.set_item("n_speeds", s.n_speeds)?;
        Ok(d)
    }

    /// A copy with some values of one section changed (command line overrides). Not validated.
    #[pyo3(signature = (section, **values))]
    fn replace(&self, py: Python<'_>, section: &str, values: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let cur = self.section(py, section)?;
        let mut new = self.to_rust(py)?;
        if section == "adapter" || section == "path" {
            return Err(PyTypeError::new_err(format!("{section} is not a section")));
        }
        let fields: Vec<String> = cur.getattr("_fields")?.extract()?;
        let kw = PyDict::new(py);
        for f in &fields {
            kw.set_item(f, cur.getattr(f.as_str())?)?;
        }
        if let Some(v) = values {
            for (k, val) in v.iter() {
                let k: String = k.extract()?;
                if !fields.contains(&k) {
                    return Err(PyTypeError::new_err(format!(
                        "{}.__init__() got an unexpected keyword argument '{k}'",
                        cur.get_type().name()?
                    )));
                }
                kw.set_item(k, val)?;
            }
        }
        let obj = cur.get_type().call((), Some(&kw))?;
        Self::set_section(&mut new, section, &obj)?;
        Ok(Self {
            inner: new,
            adapter: self.adapter.clone_ref(py),
        })
    }

    /// dataclasses.asdict(cfg): a dict of dicts (copies).
    fn as_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let c = self.to_rust(py)?;
        let d = json_to_py(py, &c.as_dict())?;
        let copy = py
            .import("copy")?
            .call_method1("deepcopy", (self.adapter.bind(py),))?;
        d.set_item("adapter", copy)?;
        // the field order of Python's dataclass: adapter before slam
        let slam = d.call_method1("pop", ("slam",))?;
        d.set_item("slam", slam)?;
        if let Ok(e) = d.get_item("explore") {
            let v = e.get_item("v_set")?;
            e.set_item("v_set", PyTuple::new(py, v.extract::<Vec<f64>>()?)?)?;
        }
        Ok(d)
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(o) = other.cast::<PyConfig>() else {
            return Ok(false);
        };
        let o = o.get();
        let mut a = self.inner.clone();
        let mut b = o.inner.clone();
        a.adapter.clear();
        b.adapter.clear();
        Ok(a == b && self.adapter.bind(py).eq(o.adapter.bind(py))?)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let mut parts = vec![format!("path={}", py_repr(py, self.inner.path.as_str())?)];
        for name in SECTIONS {
            if name == "slam" {
                parts.push(format!("adapter={}", self.adapter.bind(py).repr()?));
            }
            parts.push(format!("{name}={}", self.section(py, name)?.repr()?));
        }
        Ok(format!("Config({})", parts.join(", ")))
    }
}

/// A config file -> ValueError (navette-runtime's message).
fn config_err(e: rc::ConfigError) -> PyErr {
    PyValueError::new_err(e.0)
}

/// Read and check a robot config.
#[pyfunction]
fn load(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<PyConfig> {
    // the file and its TOML syntax through Python: the same exceptions as Python's load
    let builtins = py.import("builtins")?;
    let f = builtins.call_method1("open", (path, "rb"))?;
    let data = f.call_method0("read");
    f.call_method0("close")?;
    let data = data?;
    let tomllib = py.import("tomllib")?;
    tomllib.call_method1("load", (py.import("io")?.call_method1("BytesIO", (&data,))?,))?;
    let text: String = data.call_method1("decode", ("utf-8",))?.extract()?;
    let shown: String = py
        .import("os")?
        .call_method1("fspath", (path,))?
        .str()?
        .extract()?;
    let cfg = rc::parse(&text, &shown).map_err(config_err)?;
    PyConfig::new(py, cfg)
}

/// [`load`] of a config's text, as if read from `path` (navette-runtime's config::parse).
#[pyfunction]
fn parse(py: Python<'_>, text: &str, path: &str) -> PyResult<PyConfig> {
    PyConfig::new(py, rc::parse(text, path).map_err(config_err)?)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<PyRobotCfg>()?;
    m.add_class::<PyFootprint>()?;
    m.add_class::<PySafety>()?;
    m.add_class::<PyPerception>()?;
    m.add_class::<PyCameraCfg>()?;
    m.add_class::<PyExplore>()?;
    m.add_class::<PyBehaviour>()?;
    m.add_class::<PyTeleop>()?;
    m.add_class::<PyControllerCfg>()?;
    m.add_class::<PyPage>()?;
    // "Glance" is runtime.glance's class in this flat module
    m.add("config_Glance", py.get_type::<PyGlance>())?;
    m.add_class::<PySlam>()?;
    m.add_class::<PyConfig>()?;
    m.add("SLAM_OFF", PySlam(rc::slam_off()))?;
    m.add("RELOC_METHODS", PyTuple::new(py, rc::RELOC_METHODS)?)?;
    m.add("BEHAVIOURS", PyTuple::new(py, rc::BEHAVIOURS)?)?;
    m.add_function(wrap_pyfunction!(load, m)?)?;
    m.add_function(wrap_pyfunction!(parse, m)?)?;

    Ok(())
}
