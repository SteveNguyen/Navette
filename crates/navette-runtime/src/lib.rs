//! navette-runtime: the Navette runtime in Rust, a faithful port of the Python runtime
//! (`python/navette/runtime`, `interfaces.py`, `config.py`, `rays.py`, `navette.testing`) for robots without
//! Python. See README.md: the trait contract, how to embed it, what is not ported.

pub mod clock;
pub mod config;
pub mod controller;
pub mod glance;
pub mod handling;
pub mod interfaces;
pub mod keyframes;
pub mod localization;
pub mod nav_loop;
pub mod numpy;
pub mod page;
pub mod pitch_check;
pub mod preview;
pub mod rays;
pub mod replay;
pub mod runtime;
pub mod slam;
pub mod stuck_check;
pub mod survey;
pub mod testing;
pub mod up;
pub mod wall;
