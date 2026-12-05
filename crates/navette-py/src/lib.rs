//! Python bindings of navette-core: the extension module `navette._core`.
//!
//! One file per core module, each with a `register` function adding its classes and functions to the Python
//! module. To bind a new class, edit that module's file only.
//!
//! The GIL: the calls that can take long (FreeSpace.scan, Navigator.step / step_mask / observe,
//! OccupancyGrid.update / replay, FrontierPlanner.plan, FrontierExplore's steps) release it while the core
//! works (`Python::detach`), so that a slow plan does not stall the runtime's command thread (the base's
//! dead-man is fed from it) or the status page. The object stays mutably borrowed meanwhile: using it, or
//! the grid / planner it lends itself, from another thread during such a call raises RuntimeError
//! ("Already borrowed") instead of waiting. One thread per navigator.

use pyo3::prelude::*;

mod collision_monitor;
mod controller;
mod convert;
mod exploration;
mod geometry;
mod navigator;
mod occupancy_grid;
mod pose_graph;
mod rt;
mod scan;
mod scan_matcher;
mod slam_image;
mod slam_scan;
mod slam_shadow_py;
mod slamrt;
mod state_estimation;
mod velocity_smoother;
mod vision;
mod vision_b;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    geometry::register(m)?;
    scan::register(m)?;
    occupancy_grid::register(m)?;
    collision_monitor::register(m)?;
    velocity_smoother::register(m)?;
    state_estimation::register(m)?;
    exploration::register(m)?;
    controller::register(m)?;
    navigator::register(m)?;
    pose_graph::register(m)?;
    scan_matcher::register(m)?;
    // the runtime and its SLAM, as submodules (not re-exported by navette/__init__.py's `import *`: their names
    // start with "_"); the python/navette modules re-export from them
    let rtm = PyModule::new(m.py(), "_rt")?;
    rt::register(&rtm)?;
    m.add_submodule(&rtm)?;
    let slm = PyModule::new(m.py(), "_slam")?;
    slamrt::register(&slm)?;
    m.add_submodule(&slm)?;
    // hidden: the image relocalisation's port, for its equivalence tests (tests/equivalence/test_image_reloc.py)
    let sim = PyModule::new(m.py(), "_slam_image")?;
    slam_image::register(&sim)?;
    m.add_submodule(&sim)?;
    // hidden: navette-vision's geometry estimators, for the equivalence tests against cv2
    let vbm = PyModule::new(m.py(), "_vision_b")?;
    vision_b::register(&vbm)?;
    m.add_submodule(&vbm)?;
    // hidden: the floor-scan SLAM port's equivalence-test bindings (tests/equivalence/test_scan_slam.py)
    let ssm = PyModule::new(m.py(), "_slam_scan")?;
    slam_scan::register(&ssm)?;
    m.add_submodule(&ssm)?;
    // hidden: the SLAM shadow's port, for its equivalence test (tests/equivalence/test_shadow.py)
    let shm = PyModule::new(m.py(), "_slam_shadow")?;
    slam_shadow_py::register(&shm)?;
    m.add_submodule(&shm)?;
    // navette-vision, hidden: for the equivalence tests against cv2 (tests/equivalence/test_vision_a.py)
    let vim = PyModule::new(m.py(), "_vision")?;
    vision::register(&vim)?;
    m.add_submodule(&vim)?;
    // importable as navette._core._rt (`from navette._core._rt import ...`)
    let modules = m.py().import("sys")?.getattr("modules")?;
    modules.set_item("navette._core._rt", &rtm)?;
    modules.set_item("navette._core._slam", &slm)?;
    Ok(())
}
