//! Bindings of navette-runtime's SLAM (the Python module `navette._core._slam`): `python/navette/slam/*`,
//! `runtime/slam_shadow.py`, `slam_live.py`, `reloc_worker.py` and `slam_view.py` re-export from here.

use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = m;
    Ok(())
}
