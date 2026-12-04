//! Shared test support (the Python tests' sim2d.py).
pub mod sim2d;
pub mod sim_slam;

/// A fresh temporary directory for one test (Python's tmp_path).
#[allow(dead_code)]
pub fn tmp_dir(name: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!(
        "navette-slam-test-{}-{}-{name}",
        std::process::id(),
        N.fetch_add(1, Ordering::SeqCst)
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("tmp dir");
    d
}
