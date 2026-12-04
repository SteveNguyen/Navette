//! Viewing rays of an OpenCV-calibrated camera: the lens model, kept outside the core (an adapter utility).
//! Port of `python/navette/rays.py`, with `cv2.undistortPoints` replicated (no OpenCV here).
//!
//! The Camera contract has the adapter provide its rays ([`crate::interfaces::Camera::rays`]); this module is
//! a helper for an adapter whose lens is calibrated with OpenCV's plain model: 4, 5, 8 or 12 distortion
//! coefficients (k1 k2 p1 p2 [k3 [k4 k5 k6 [s1 s2 s3 s4]]]). The tilted model (14 coefficients) is refused.
//!
//! `undistort_points` follows OpenCV's `cvUndistortPointsInternal` (modules/calib3d/src/undistort.dispatch.cpp)
//! step by step: the same fixed-point iteration, the same termination test (iteration count, and with EPS the
//! reprojection error in pixels), the same early exit on a negative inverse distortion. OpenCV's compiled
//! code may fuse a multiply and an add (FMA) where this does not: results agree to a few ulps, not bit for bit
//! (see tools/differential).

use std::fmt;
use std::path::Path;

/// Floor model output: the default mask size.
pub const MASK_W: usize = 320;
pub const MASK_H: usize = 192;

/// OpenCV's termination criteria (cv::TermCriteria): at most `max_count` iterations (if `count`), and stop
/// once the reprojection error is below `epsilon` pixels (if `eps`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Criteria {
    pub count: bool,
    pub eps: bool,
    pub max_count: usize,
    pub epsilon: f64,
}

/// The default of `cv2.undistortPoints` without criteria: 5 iterations (TermCriteria(COUNT, 5, 0.01)).
pub const DEFAULT_CRITERIA: Criteria = Criteria {
    count: true,
    eps: false,
    max_count: 5,
    epsilon: 0.01,
};

/// mask_rays' criteria: a strong rational lens needs more iterations than the default 5, or the image
/// corners stay distorted (COUNT | EPS, 50, 1e-9).
pub const MASK_CRITERIA: Criteria = Criteria {
    count: true,
    eps: true,
    max_count: 50,
    epsilon: 1e-9,
};

#[derive(Clone, Debug, PartialEq)]
pub struct RaysError(pub String);

impl fmt::Display for RaysError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RaysError {}

/// Distortion coefficients padded to OpenCV's 14 (k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4 tx ty).
fn coefficients(d: &[f64]) -> Result<[f64; 14], RaysError> {
    if ![0, 4, 5, 8, 12].contains(&d.len()) {
        return Err(RaysError(format!(
            "{} distortion coefficients: expected 4, 5, 8 or 12 (the tilted model, 14, is not supported)",
            d.len()
        )));
    }
    let mut k = [0.0; 14];
    k[..d.len()].copy_from_slice(d);
    Ok(k)
}

/// `cv2.undistortPoints(uv, K, D, criteria=...)` without R and P: normalised image coordinates (x, y) of
/// pixels uv.
pub fn undistort_points(
    uv: &[[f64; 2]],
    k_mat: &[[f64; 3]; 3],
    d: &[f64],
    criteria: Criteria,
) -> Result<Vec<[f64; 2]>, RaysError> {
    let k = coefficients(d)?;
    let (fx, fy, cx, cy) = (k_mat[0][0], k_mat[1][1], k_mat[0][2], k_mat[1][2]);
    let (ifx, ify) = (1.0 / fx, 1.0 / fy);
    let has_dist = d.iter().any(|&c| c != 0.0) || !d.is_empty();
    Ok(uv
        .iter()
        .map(|&[u, v]| {
            let mut x = (u - cx) * ifx;
            let mut y = (v - cy) * ify;
            if has_dist {
                // no tilt: OpenCV's untilt is the identity here (x0 = x, y0 = y)
                let (x0, y0) = (x, y);
                let mut error = f64::MAX;
                let mut j = 0;
                loop {
                    if criteria.count && j >= criteria.max_count {
                        break;
                    }
                    if criteria.eps && error < criteria.epsilon {
                        break;
                    }
                    let r2 = x * x + y * y;
                    let icdist = (1.0 + ((k[7] * r2 + k[6]) * r2 + k[5]) * r2)
                        / (1.0 + ((k[4] * r2 + k[1]) * r2 + k[0]) * r2);
                    if icdist < 0.0 {
                        // OpenCV: test undistortPoints.regression_14583
                        x = (u - cx) * ifx;
                        y = (v - cy) * ify;
                        break;
                    }
                    let delta_x = 2.0 * k[2] * x * y + k[3] * (r2 + 2.0 * x * x) + k[8] * r2 + k[9] * r2 * r2;
                    let delta_y =
                        k[2] * (r2 + 2.0 * y * y) + 2.0 * k[3] * x * y + k[10] * r2 + k[11] * r2 * r2;
                    x = (x0 - delta_x) * icdist;
                    y = (y0 - delta_y) * icdist;
                    if criteria.eps {
                        let r2 = x * x + y * y;
                        let r4 = r2 * r2;
                        let r6 = r4 * r2;
                        let a1 = 2.0 * x * y;
                        let a2 = r2 + 2.0 * x * x;
                        let a3 = r2 + 2.0 * y * y;
                        let cdist = 1.0 + k[0] * r2 + k[1] * r4 + k[4] * r6;
                        let icdist2 = 1.0 / (1.0 + k[5] * r2 + k[6] * r4 + k[7] * r6);
                        let xd = x * cdist * icdist2 + k[2] * a1 + k[3] * a2 + k[8] * r2 + k[9] * r4;
                        let yd = y * cdist * icdist2 + k[2] * a3 + k[3] * a1 + k[10] * r2 + k[11] * r4;
                        let x_proj = xd * fx + cx;
                        let y_proj = yd * fy + cy;
                        error = ((x_proj - u).powi(2) + (y_proj - v).powi(2)).sqrt();
                    }
                    j += 1;
                }
            }
            [x, y]
        })
        .collect())
}

/// A calibration file: {"image_resolution": [W, H], "K": 3x3, "D": OpenCV distortion coefficients}.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub struct Calib {
    pub image_resolution: [f64; 2],
    #[serde(rename = "K")]
    pub k: [[f64; 3]; 3],
    #[serde(rename = "D")]
    pub d: Vec<f64>,
}

impl Calib {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, RaysError> {
        let path = path.as_ref();
        let text =
            std::fs::read_to_string(path).map_err(|e| RaysError(format!("{}: {e}", path.display())))?;
        let v: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| RaysError(format!("{}: {e}", path.display())))?;
        // D may be nested ([[k1, ...]]) as numpy writes a (1, n) array: flatten it, as np.array(D) does for
        // cv2
        let mut v = v;
        if let Some(d) = v.get_mut("D") {
            if let Some(rows) = d.as_array() {
                if rows.iter().all(|r| r.is_array()) {
                    let flat: Vec<serde_json::Value> = rows
                        .iter()
                        .flat_map(|r| r.as_array().cloned().unwrap_or_default())
                        .collect();
                    *d = serde_json::Value::Array(flat);
                }
            }
        }
        serde_json::from_value(v).map_err(|e| RaysError(format!("{}: {e}", path.display())))
    }
}

/// Undistorted viewing rays (h*w, z = 1), row-major, of every pixel of a w x h mask resized from the
/// calibrated image (the resize need not keep the aspect ratio). dv: offset in mask pixels from the pixel
/// centre (+0.5 = the pixel's lower edge). Python: `mask_rays(calib_path, w, h, dv)`.
pub fn mask_rays_calib(cal: &Calib, w: usize, h: usize, dv: f64) -> Result<Vec<[f64; 3]>, RaysError> {
    let [w0, h0] = cal.image_resolution;
    let mut pts = Vec::with_capacity(w * h);
    for vv in 0..h {
        for uu in 0..w {
            // mask pixel centre -> full-resolution pixel coordinates (numpy's order of operations)
            let u = (uu as f64 + 0.5) * w0 / w as f64 - 0.5;
            let v = (vv as f64 + 0.5 + dv) * h0 / h as f64 - 0.5;
            pts.push([u, v]);
        }
    }
    let xy = undistort_points(&pts, &cal.k, &cal.d, MASK_CRITERIA)?;
    Ok(xy.into_iter().map(|[x, y]| [x, y, 1.0]).collect())
}

/// [`mask_rays_calib`] from a calibration file.
pub fn mask_rays(
    calib_path: impl AsRef<Path>,
    w: usize,
    h: usize,
    dv: f64,
) -> Result<Vec<[f64; 3]>, RaysError> {
    mask_rays_calib(&Calib::load(calib_path)?, w, h, dv)
}

/// Undistorted viewing rays (N, z = 1) in the camera frame of pixels uv, with cv2.undistortPoints' default
/// criteria (5 iterations). Python: `pixel_rays(uv, K, D)`.
pub fn pixel_rays(uv: &[[f64; 2]], k: &[[f64; 3]; 3], d: &[f64]) -> Result<Vec<[f64; 3]>, RaysError> {
    let xy = undistort_points(uv, k, d, DEFAULT_CRITERIA)?;
    Ok(xy.into_iter().map(|[x, y]| [x, y, 1.0]).collect())
}
