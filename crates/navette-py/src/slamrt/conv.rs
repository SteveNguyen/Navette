//! Conversions and helpers shared by the SLAM binding files.
//!
//! - numpy <-> Rust: re-exported from the hidden equivalence-test bindings (`slam_image`, `slam_scan`), which
//!   take the Python functions' shapes (views as tuples, a camera as any object with FloorCamera's attributes,
//!   a submap as any object with Submap's attributes).
//! - [`Backend`]: where a bound object's Rust value lives. `Owned`: the binding owns it (a `PlaceDB()` /
//!   `SlamFrontEnd()` made from Python); `Shared`: someone else does (the SLAM shadow's chunks and saved map,
//!   stage B), reached through an [`Access`] implementation. Every method goes through [`Backend::with`],
//!   which waits for the value's lock without the GIL (a worker thread holding it may call Python).
//! - [`dataclass!`]: a pyclass with a Python dataclass's surface (fields as attributes, the constructor taking
//!   them positionally in order and by keyword with defaults, `__eq__` field by field, `__repr__`, `__dict__`).

use std::sync::{Arc, Mutex};

use numpy::PyArray1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use navette_runtime::slam::Pose3;

pub(crate) use crate::slam_image::{
    arr, camera_of, mask_of, nd_of, nd_py, rows, rows_py, to_py, view_of, xf_py, xfeatures,
};
pub(crate) use crate::slam_scan::{field, rows_any, scan_of, submaps_of, vec_any};

/// A Rust error message as Python's ValueError (the Python raised ValueError where the port returns Err).
pub fn err(e: impl Into<String>) -> PyErr {
    PyValueError::new_err(e.into())
}

/// os.fspath(path) as a String.
pub fn path_of(o: &Bound<'_, PyAny>) -> PyResult<String> {
    o.py().import("os")?.call_method1("fspath", (o,))?.extract()
}

/// None or the object.
pub fn some<'a, 'py>(o: Option<&'a Bound<'py, PyAny>>) -> Option<&'a Bound<'py, PyAny>> {
    o.filter(|x| !x.is_none())
}

/// A pose (x, y, theta) from any sequence of 3 numbers.
pub fn pose_of(o: &Bound<'_, PyAny>) -> PyResult<Pose3> {
    let v: Vec<f64> = vec_any(o, "float64")?;
    v.try_into()
        .map_err(|v: Vec<f64>| err(format!("a pose has 3 values, got {}", v.len())))
}

pub fn tuple3(p: Pose3) -> (f64, f64, f64) {
    (p[0], p[1], p[2])
}

/// A 1-D numpy array of the values.
pub fn vec_py<'py, T: numpy::Element + Copy>(py: Python<'py>, v: &[T]) -> Bound<'py, PyAny> {
    PyArray1::from_slice(py, v).into_any()
}

/// A Python object as JSON (json.dumps then parsed).
pub fn json_of(o: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    crate::rt::wrappers::json_from_py(o)
}

/// JSON as a Python object (json.loads).
pub fn json_py<'py>(py: Python<'py>, v: &serde_json::Value) -> PyResult<Bound<'py, PyAny>> {
    let text = serde_json::to_string(v).map_err(|e| err(e.to_string()))?;
    py.import("json")?.call_method1("loads", (text,))
}

/// Python equality as the dataclasses' `__eq__` needs it with numpy fields: arrays compared exactly
/// (np.array_equal: same shape and values), lists / tuples / dicts element by element, the rest with `==`.
pub fn py_eq(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = a.py();
    let np = py.import("numpy")?;
    let nd = np.getattr("ndarray")?;
    if a.is_instance(&nd)? || b.is_instance(&nd)? {
        return np.call_method1("array_equal", (a, b))?.extract();
    }
    let seq = |o: &Bound<'_, PyAny>| o.cast::<PyList>().is_ok() || o.cast::<PyTuple>().is_ok();
    if seq(a) && seq(b) {
        if a.len()? != b.len()? {
            return Ok(false);
        }
        for (x, y) in a.try_iter()?.zip(b.try_iter()?) {
            if !py_eq(&x?, &y?)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if let (Ok(da), Ok(db)) = (a.cast::<PyDict>(), b.cast::<PyDict>()) {
        if da.len() != db.len() {
            return Ok(false);
        }
        for (k, v) in da.iter() {
            match db.get_item(&k)? {
                Some(w) if py_eq(&v, &w)? => {}
                _ => return Ok(false),
            }
        }
        return Ok(true);
    }
    a.eq(b)
}

// ---------------------------------------------------------------------------------------------- backends

/// Reaches a Rust value someone else owns (stage B: a SLAM shadow's chunk front end / place database, its saved
/// map's places). `access` runs `f` on it under its owner's lock; Err when it is gone (a chunk dropped).
pub trait Access<T>: Send + Sync {
    fn access(&self, f: &mut dyn FnMut(&mut T)) -> Result<(), String>;
}

/// Where a bound object's Rust value lives (see the module docs).
pub enum Backend<T> {
    Owned(Arc<Mutex<T>>),
    Shared(Arc<dyn Access<T>>),
}

impl<T> Clone for Backend<T> {
    fn clone(&self) -> Self {
        match self {
            Backend::Owned(a) => Backend::Owned(a.clone()),
            Backend::Shared(a) => Backend::Shared(a.clone()),
        }
    }
}

impl<T: Send> Backend<T> {
    pub fn owned(v: T) -> Self {
        Backend::Owned(Arc::new(Mutex::new(v)))
    }

    /// f on the value, without the GIL while waiting for its lock and running (f must not touch Python).
    pub fn with<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut T) -> R + Send) -> PyResult<R> {
        py.detach(|| self.with_nogil(f)).map_err(PyRuntimeError::new_err)
    }

    /// f on the value from a thread without the GIL (or holding it, when no other thread can hold the lock
    /// while calling Python).
    pub fn with_nogil<R>(&self, f: impl FnOnce(&mut T) -> R) -> Result<R, String> {
        match self {
            Backend::Owned(m) => {
                let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
                Ok(f(&mut g))
            }
            Backend::Shared(a) => {
                let mut f = Some(f);
                let mut out = None;
                a.access(&mut |v: &mut T| {
                    if let Some(f) = f.take() {
                        out = Some(f(v));
                    }
                })?;
                out.ok_or_else(|| "not reached".to_string())
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------- dataclasses

/// A pyclass with a Python dataclass's surface:
///
/// ```ignore
/// dataclass! {
///     #[derive(Clone)]
///     pub struct PyRelocResult as "RelocResult" in "navette.slam.reloc" (py) {
///         accepted: bool,                    // required
///         pose: Option<(f64, f64, f64)> = None,
///         entries: Py<PyAny> = PyList::empty(py).into_any().unbind(),  // `py` is the name given above
///     }
///     // more #[pymethods] items here
/// }
/// ```
///
/// Fields are attributes (get / set); the constructor takes them positionally in order and by keyword, with
/// the defaults given (`py` in scope); `__eq__` compares field by field with [`py_eq`] (NotImplemented for
/// another class); `__repr__` is the dataclass's; `__dict__` gives the fields (tests do `Keyframe(**f.__dict__)`).
/// A raw identifier (`r#ref`) is the Python name without `r#`.
macro_rules! dataclass {
    (@default $pyname:literal, $f:ident) => {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{}() missing required argument: '{}'",
            $pyname,
            stringify!($f).trim_start_matches("r#")
        )))
    };
    (@default $pyname:literal, $f:ident, $d:expr) => {
        $d
    };
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident as $pyname:literal in $module:literal ($py:ident) {
            $( $f:ident : $t:ty $(= $d:expr)? ),* $(,)?
        }
        $($methods:tt)*
    ) => {
        $(#[$meta])*
        #[pyo3::pyclass(name = $pyname, module = $module, get_all, set_all)]
        $vis struct $name {
            $( pub $f: $t ),*
        }

        #[pyo3::pymethods]
        impl $name {
            #[new]
            #[pyo3(signature = (*args, **kwargs))]
            fn __new__(
                $py: pyo3::Python<'_>,
                args: &pyo3::Bound<'_, pyo3::types::PyTuple>,
                kwargs: Option<&pyo3::Bound<'_, pyo3::types::PyDict>>,
            ) -> pyo3::PyResult<Self> {
                #[allow(unused_imports)]
                use pyo3::prelude::*;
                let _ = &$py;
                let names: Vec<&str> = vec![$(stringify!($f).trim_start_matches("r#")),*];
                if args.len() > names.len() {
                    return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                        "{}() takes {} positional arguments but {} were given",
                        $pyname,
                        names.len(),
                        args.len()
                    )));
                }
                $( #[allow(non_snake_case)] let mut $f: Option<$t> = None; )*
                {
                    let mut set = |name: &str, v: &pyo3::Bound<'_, pyo3::PyAny>| -> pyo3::PyResult<()> {
                        $(
                            if name == stringify!($f).trim_start_matches("r#") {
                                if $f.is_some() {
                                    return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                                        "{}() got multiple values for argument '{}'", $pyname, name
                                    )));
                                }
                                $f = Some(v.extract()?);
                                return Ok(());
                            }
                        )*
                        Err(pyo3::exceptions::PyTypeError::new_err(format!(
                            "{}() got an unexpected keyword argument '{}'", $pyname, name
                        )))
                    };
                    for (k, v) in args.iter().enumerate() {
                        set(names[k], &v)?;
                    }
                    if let Some(kw) = kwargs {
                        for (k, v) in kw.iter() {
                            let k: String = k.extract()?;
                            set(&k, &v)?;
                        }
                    }
                }
                Ok(Self {
                    $( $f: match $f {
                        Some(v) => v,
                        None => $crate::slamrt::conv::dataclass!(@default $pyname, $f $(, $d)?),
                    } ),*
                })
            }

            fn __eq__(
                &self,
                py: pyo3::Python<'_>,
                other: &pyo3::Bound<'_, pyo3::PyAny>,
            ) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
                use pyo3::IntoPyObjectExt;
                let Ok(o) = other.cast::<Self>() else {
                    return Ok(py.NotImplemented());
                };
                let o = o.borrow();
                $(
                    let a = (&self.$f).into_bound_py_any(py)?;
                    let b = (&o.$f).into_bound_py_any(py)?;
                    if !$crate::slamrt::conv::py_eq(&a, &b)? {
                        return false.into_py_any(py);
                    }
                )*
                true.into_py_any(py)
            }

            fn __repr__(&self, py: pyo3::Python<'_>) -> pyo3::PyResult<String> {
                use pyo3::IntoPyObjectExt;
                let mut parts: Vec<String> = Vec::new();
                $(
                    parts.push(format!(
                        "{}={}",
                        stringify!($f).trim_start_matches("r#"),
                        (&self.$f).into_bound_py_any(py)?.repr()?
                    ));
                )*
                Ok(format!("{}({})", $pyname, parts.join(", ")))
            }

            /// copy / deepcopy / pickle: the class called with the fields (as a dataclass's).
            fn __reduce__<'py>(
                slf: &pyo3::Bound<'py, Self>,
            ) -> pyo3::PyResult<(pyo3::Bound<'py, pyo3::types::PyType>, pyo3::Bound<'py, pyo3::types::PyTuple>)> {
                use pyo3::IntoPyObjectExt;
                let py = slf.py();
                let me = slf.borrow();
                let vals: Vec<pyo3::Bound<'py, pyo3::PyAny>> = vec![$( (&me.$f).into_bound_py_any(py)? ),*];
                Ok((slf.get_type(), pyo3::types::PyTuple::new(py, vals)?))
            }

            #[getter(__dict__)]
            fn dataclass_dict<'py>(
                &self,
                py: pyo3::Python<'py>,
            ) -> pyo3::PyResult<pyo3::Bound<'py, pyo3::types::PyDict>> {
                use pyo3::IntoPyObjectExt;
                use pyo3::types::PyDictMethods;
                let d = pyo3::types::PyDict::new(py);
                $( d.set_item(stringify!($f).trim_start_matches("r#"), (&self.$f).into_bound_py_any(py)?)?; )*
                Ok(d)
            }

            $($methods)*
        }
    };
}
pub(crate) use dataclass;

/// to_rust / from_rust between a dataclass of parameters and its Rust struct, field by field (same names and
/// types).
macro_rules! params_conv {
    ($py:ident, $rs:path; $($f:ident),* $(,)?) => {
        impl $py {
            pub fn to_rust(&self) -> $rs {
                let mut r = <$rs>::default();
                $( r.$f = self.$f.clone(); )*
                r
            }

            pub fn from_rust(r: &$rs) -> Self {
                Self { $( $f: r.$f.clone() ),* }
            }

            /// None: the defaults; a bound instance; or any object with the fields as attributes.
            pub fn rust_of(o: Option<&pyo3::Bound<'_, pyo3::PyAny>>) -> pyo3::PyResult<$rs> {
                use pyo3::prelude::*;
                let Some(o) = o.filter(|o| !o.is_none()) else {
                    return Ok(<$rs>::default());
                };
                if let Ok(p) = o.cast::<Self>() {
                    return Ok(p.borrow().to_rust());
                }
                let mut r = <$rs>::default();
                $( r.$f = o.getattr(stringify!($f))?.extract()?; )*
                Ok(r)
            }
        }
    };
}
pub(crate) use params_conv;
