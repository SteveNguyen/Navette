//! Bindings of navette-runtime (the Python module `navette._core._rt`): the runtime's interfaces, config,
//! loop, controller and helpers, and the wrappers that let a Python robot adapter (the `navette.interfaces`
//! contract) drive the Rust runtime. `python/navette/{config,interfaces,rays}.py`, `python/navette/runtime/*`
//! and `python/navette/testing/*` re-export from here.

use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = m;
    Ok(())
}
