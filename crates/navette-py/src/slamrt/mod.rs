//! Bindings of navette-runtime's SLAM (the Python module `navette._core._slam`): `python/navette/slam/*`,
//! `runtime/slam_shadow.py`, `slam_live.py`, `reloc_worker.py` and `slam_view.py` re-export from here.
//!
//! One file per Python module, each with a `register` adding its names to the one flat module (a name two
//! Python modules share with the same meaning, `wrap`, is bound once: metrics'). Shared conversions, the
//! dataclass macro and the [`conv::Backend`] (a Rust value owned by the binding or reached in someone else's,
//! e.g. a SLAM shadow chunk's front end or place database) are in `conv.rs`.

use pyo3::prelude::*;

pub mod conv;
pub mod data;
pub mod extract;
pub mod frontend;
pub mod georeloc;
pub mod live;
pub mod mapstore;
pub mod metrics;
pub mod places;
pub mod reloc;
pub mod reloc_worker;
pub mod shadow;
pub mod view;
pub mod xfeat;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    metrics::register(m)?;
    data::register(m)?;
    frontend::register(m)?;
    reloc::register(m)?;
    places::register(m)?;
    mapstore::register(m)?;
    xfeat::register(m)?;
    georeloc::register(m)?;
    extract::register(m)?;
    live::register(m)?;
    reloc_worker::register(m)?;
    view::register(m)?;
    shadow::register(m)?;
    Ok(())
}
