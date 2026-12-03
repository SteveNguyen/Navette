//! Helpers shared by the ported integration tests (Python: conftest.py and the helpers the test files import
//! from one another).
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use navette_runtime::config::{self, Config};

/// robots/reachy_poussah.toml
pub fn robot_toml() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../robots/reachy_poussah.toml")
}

/// A fresh empty folder under the system's temp dir (pytest's tmp_path).
pub fn tmp_dir(name: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let d = std::env::temp_dir().join(format!(
        "navette-runtime-test-{}-{}-{name}",
        std::process::id(),
        N.fetch_add(1, Ordering::SeqCst)
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("tmp dir");
    d
}

/// test_runtime_loop.fake_config: the reference robot's config on the fake robot.
pub fn fake_config() -> Config {
    let mut cfg = config::load(robot_toml()).expect("robot config");
    cfg.camera.body_z = 0.35; // the fake camera's height
    cfg.page.timeout_s = 0.0; // no page in these tests
    cfg.perception.up_g_s = 0.2;
    cfg
}

/// A deterministic random source with numpy's distributions' shapes (not numpy's streams: PCG64 and its
/// ziggurat normals are not reproduced; the tests' assertions hold for any seed).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    /// splitmix64
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform in [0, 1)
    pub fn uniform01(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform01()
    }
    /// normal(mean, sd), Box-Muller
    pub fn normal(&mut self, mean: f64, sd: f64) -> f64 {
        let u1 = 1.0 - self.uniform01();
        let u2 = self.uniform01();
        mean + sd * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// numpy's arange(t0, t1, step): ceil((t1 - t0) / step) values t0 + k * step.
pub fn arange(t0: f64, t1: f64, step: f64) -> Vec<f64> {
    let n = ((t1 - t0) / step).ceil().max(0.0) as usize;
    (0..n).map(|k| t0 + k as f64 * step).collect()
}

/// pytest.approx(b) for a scalar (rel 1e-6, abs 1e-12).
pub fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() <= (1e-6 * b.abs()).max(1e-12)
}

/// pytest.approx(b, abs=tol)
pub fn approx_abs(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}
