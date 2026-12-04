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

/// conftest.camera: R_wc (columns = camera axes in the world: z up, x forward, y left) and 'up' in the camera
/// frame, for a camera pitched down then rolled about the world x axis.
pub fn camera(pitch_down_deg: f64, roll_deg: f64) -> ([[f64; 3]; 3], [f64; 3]) {
    let (p, r) = (pitch_down_deg.to_radians(), roll_deg.to_radians());
    let ry = [[p.cos(), 0.0, p.sin()], [0.0, 1.0, 0.0], [-p.sin(), 0.0, p.cos()]];
    let rx = [[1.0, 0.0, 0.0], [0.0, r.cos(), -r.sin()], [0.0, r.sin(), r.cos()]];
    // x_c = -y_w, y_c = -z_w, z_c = x_w
    let level = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]];
    let r_wc = matmul(&matmul(&rx, &ry), &level);
    let up = mat_t_vec(&r_wc, &[0.0, 0.0, 1.0]);
    (r_wc, up)
}

/// a @ b (3x3)
pub fn matmul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}

/// m @ v
pub fn mat_vec(m: &[[f64; 3]; 3], v: &[f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

/// m.T @ v
pub fn mat_t_vec(m: &[[f64; 3]; 3], v: &[f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|j| m[0][j] * v[0] + m[1][j] * v[1] + m[2][j] * v[2])
}

/// m.T
pub fn transpose(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| m[j][i]))
}

/// numpy's isclose(a, b, rtol=1e-5, atol) (np.allclose's element test): NaN never close.
pub fn isclose(a: f64, b: f64, atol: f64) -> bool {
    if a == b {
        return true; // equal infinities
    }
    (a - b).abs() <= atol + 1e-5 * b.abs()
}

/// conftest.ideal_calib: the calibration file of an ideal lens with the robot camera's focal length, 1280x720.
pub fn ideal_calib(dir: &Path) -> PathBuf {
    let p = dir.join("calib.json");
    std::fs::write(
        &p,
        r#"{"image_resolution": [1280, 720], "K": [[822.0, 0, 640.0], [0, 822.0, 360.0], [0, 0, 1]], "D": [0.0, 0.0, 0.0, 0.0, 0.0]}"#,
    )
    .expect("calib.json");
    p
}

/// A CSV file as csv.DictReader reads it: the header, and each row by column name.
pub fn read_csv(path: &Path) -> (Vec<String>, Vec<std::collections::HashMap<String, String>>) {
    let text = std::fs::read_to_string(path).expect("a csv file");
    let mut lines = text.split("\r\n").filter(|l| !l.is_empty()).map(split_csv_line);
    let header = lines.next().expect("a header");
    let rows = lines
        .map(|fields| header.iter().cloned().zip(fields).collect())
        .collect();
    (header, rows)
}

/// One csv.writer line (minimal quoting) back into its fields.
fn split_csv_line(line: &str) -> Vec<String> {
    let (mut out, mut field, mut quoted) = (Vec::new(), String::new(), false);
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            ('"', _) => quoted = !quoted,
            (',', false) => out.push(std::mem::take(&mut field)),
            (c, _) => field.push(c),
        }
    }
    out.push(field);
    out
}
