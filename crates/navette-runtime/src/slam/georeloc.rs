//! Port of slam/georeloc.py: relocalisation by XFeat matches (slam::xfeat) of a look's views against the map's
//! keyframe images (docs/SLAM.md). Two solvers (GeoParams.solver): "pnp" (the default: each view's pose by
//! planar PnP against the map images' 3D landmarks, built at map save by `build_landmarks`) and "snap" (the
//! fallback: each view put at its best matched map image, heading from the planar relative pose). See the
//! Python module's docstring for the why and the offline measures.
//!
//! OpenCV's calls are navette-vision's (`essential`, `homography`) and `rays::undistort_points`; numpy's
//! random draws are `numpy::Generator`'s (bit for bit). Where the Python calls LAPACK (np.linalg.svd null
//! vectors, lstsq) this uses nalgebra's SVD: the null vector's sign is free (it only flips phi by pi, which the
//! points' depths fix later; E's sign does not change a Sampson error) and the rounding differs at 1e-16
//! (DIFFERENCES.md, "Image relocalisation").

use std::collections::{BTreeSet, HashMap, HashSet};

use nalgebra::{DMatrix, DVector, Matrix4};

use crate::numpy::{arange, argmax, argsort_quick, median, norm3, pairwise_sum, py_hypot, Generator};
use crate::slam::places::{
    median_pose, Attitude, Desc, FloorCamera, PlaceDB, PlaceResult, View, Vote, XFeatures,
};
use crate::slam::xfeat::mutual_matches;
use crate::slam::{wrap, Pose3};

/// The solver of relocalise_geo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    /// each view's pose from the map's 3D landmarks (relocalise_pnp; needs a map with landmarks and views with
    /// their camera attitude, else the snap)
    Pnp,
    /// each view AT its matched map image (solve_snap)
    Snap,
}

/// georeloc.py's GeoParams (the comments there give the offline measures behind each value).
#[derive(Clone, Debug, PartialEq)]
pub struct GeoParams {
    pub orb_top: usize,
    pub top_c: usize,
    pub min_cos: f64,
    pub min_matches: usize,
    pub ransac_px: f64,
    pub ransac_iters: usize,
    pub h_max: f64,
    pub tilt_max: f64,
    pub min_inliers: usize,
    pub cluster_deg: f64,
    pub min_views: usize,
    pub other_m: f64,
    pub solver: Solver,
    pub snap_m: f64,
    pub lm_partners: usize,
    pub lm_min_b: f64,
    pub lm_max_b: f64,
    pub lm_max_dh: f64,
    pub lm_min_par: f64,
    pub lm_max_d: f64,
    pub lm_max_z: f64,
    pub lm_px: f64,
    pub lm_min_obs: usize,
    pub lm_agree: f64,
    pub pnp_top: usize,
    pub pnp_step_deg: f64,
    pub view_kp: usize,
    pub view_min_orb: usize,
    pub pnp_coarse_deg: f64,
    pub pnp_coarse_factor: f64,
    pub pnp_coarse_keep: usize,
    pub pnp_stop_views: usize,
    pub pnp_hyp: usize,
    pub pnp_px: f64,
    pub pnp_min_v: f64,
    pub pnp_min_inliers: usize,
    pub pnp_cluster_m: f64,
    pub pnp_cluster_deg: f64,
    pub pnp_min_views: usize,
}

impl Default for GeoParams {
    fn default() -> Self {
        Self {
            orb_top: 30,
            top_c: 1,
            min_cos: 0.82,
            min_matches: 15,
            ransac_px: 2.0,
            ransac_iters: 200,
            h_max: 0.8,
            tilt_max: 6.0,
            min_inliers: 20,
            cluster_deg: 15.0,
            min_views: 3,
            other_m: 1.0,
            solver: Solver::Pnp,
            snap_m: 1.0,
            lm_partners: 8,
            lm_min_b: 0.25,
            lm_max_b: 2.0,
            lm_max_dh: 40.0,
            lm_min_par: 2.0,
            lm_max_d: 8.0,
            lm_max_z: 2.5,
            lm_px: 2.0,
            lm_min_obs: 1,
            lm_agree: 0.05,
            pnp_top: 3,
            pnp_step_deg: 1.0,
            view_kp: 0,
            view_min_orb: 100,
            pnp_coarse_deg: 4.0,
            pnp_coarse_factor: 6.0,
            pnp_coarse_keep: 3,
            pnp_stop_views: 3,
            pnp_hyp: 80,
            pnp_px: 3.0,
            pnp_min_v: 0.02,
            pnp_min_inliers: 8,
            pnp_cluster_m: 0.3,
            pnp_cluster_deg: 5.0,
            pnp_min_views: 2,
        }
    }
}

/// What the relocalisation and the landmarks need of a map's images (a PlaceDB; a test's fake).
pub trait GeoSource {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn pose(&self, e: usize) -> Pose3;
    fn xf(&self, e: usize) -> Option<&XFeatures>;
    fn att(&self, e: usize) -> Option<Attitude>;
    fn lm(&self, e: usize) -> Option<&[[f32; 3]]>;
    fn set_lm(&mut self, e: usize, lm: Vec<[f32; 3]>);
    /// The top_k images by ORB words (PlaceDB::retrieve).
    fn retrieve(&self, desc: &[Desc], top_k: usize, mask: Option<&[bool]>) -> Vec<usize>;
    fn has_landmarks(&self) -> bool {
        (0..self.len()).any(|e| self.lm(e).is_some())
    }
}

impl GeoSource for PlaceDB {
    fn len(&self) -> usize {
        PlaceDB::len(self)
    }
    fn pose(&self, e: usize) -> Pose3 {
        self.poses[e]
    }
    fn xf(&self, e: usize) -> Option<&XFeatures> {
        self.xfs[e].as_ref()
    }
    fn att(&self, e: usize) -> Option<Attitude> {
        self.atts[e]
    }
    fn lm(&self, e: usize) -> Option<&[[f32; 3]]> {
        self.lms[e].as_deref()
    }
    fn set_lm(&mut self, e: usize, lm: Vec<[f32; 3]>) {
        self.lms[e] = Some(lm);
    }
    fn retrieve(&self, desc: &[Desc], top_k: usize, mask: Option<&[bool]>) -> Vec<usize> {
        PlaceDB::retrieve(self, desc, top_k, mask)
    }
    fn has_landmarks(&self) -> bool {
        PlaceDB::has_landmarks(self)
    }
}

/// (n, 3) @ M.T of homogeneous rows (x, y, 1), each output summed left to right (numpy: a BLAS product).
fn rotate_rows(n: &[[f64; 2]], m: &[[f64; 3]; 3]) -> Vec<[f64; 2]> {
    n.iter()
        .map(|p| {
            let v = [p[0], p[1], 1.0];
            let r = [
                v[0] * m[0][0] + v[1] * m[0][1] + v[2] * m[0][2],
                v[0] * m[1][0] + v[1] * m[1][1] + v[2] * m[1][2],
                v[0] * m[2][0] + v[1] * m[2][1] + v[2] * m[2][2],
            ];
            [r[0] / r[2], r[1] / r[2]]
        })
        .collect()
}

/// Image pixels (n, 2) -> level normalised coordinates (x right, y down, z forward with the camera's nav pitch
/// undone): undistorted with the calibration (scaled to image_width), rotated by the pitch.
pub fn level_points(px: &[[f32; 2]], camera: &FloorCamera, image_width: usize) -> Vec<[f64; 2]> {
    let n = camera.undistort(px, image_width);
    let p = camera.pitch_deg.to_radians();
    let level = [[1.0, 0.0, 0.0], [0.0, p.cos(), p.sin()], [0.0, -p.sin(), p.cos()]];
    rotate_rows(&n, &level)
}

/// Homogeneous rows (x, y, 1).
fn homog(n: &[[f64; 2]]) -> Vec<[f64; 3]> {
    n.iter().map(|p| [p[0], p[1], 1.0]).collect()
}

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Ry(a): rotation about the camera's y (down) axis.
fn ry(a: f64) -> [[f64; 3]; 3] {
    [[a.cos(), 0.0, a.sin()], [0.0, 1.0, 0.0], [-a.sin(), 0.0, a.cos()]]
}

/// Relative pose of camera 2 (a map image) to camera 1 (a view) from matched level coordinates n1, n2: (yaw:
/// camera 2 heading - camera 1 heading, bearing: direction from camera 1 to camera 2 in camera 1's level frame,
/// both rad, left +; planar inliers), or None. See georeloc.py for the method.
pub fn planar_pose(n1: &[[f64; 2]], n2: &[[f64; 2]], thr: f64, p: &GeoParams) -> Option<(f64, f64, usize)> {
    if n1.len() < 8 {
        return None;
    }
    let (x1, x2) = (homog(n1), homog(n2));
    let best = planar_ransac(&x1, &x2, thr, p.ransac_iters, 0)?;
    let thr2 = thr * thr;
    let inl: Vec<usize> = sampson(&x1, &x2, &planar_e(best.0, best.1))
        .iter()
        .enumerate()
        .filter(|(_, &e)| e < thr2)
        .map(|(i, _)| i)
        .collect();
    let (s1, s2): (Vec<[f64; 3]>, Vec<[f64; 3]>) = inl.iter().map(|&i| (x1[i], x2[i])).unzip();
    let (a, phi) = match planar_fit(&s1, &s2) {
        Some((a, t)) => (a, t[0].atan2(t[2])),
        None => best,
    };
    let (a, phi) = refine_planar(&s1, &s2, a, phi, 10);
    let inl: Vec<usize> = sampson(&x1, &x2, &planar_e(a, phi))
        .iter()
        .enumerate()
        .filter(|(_, &e)| e < thr2)
        .map(|(i, _)| i)
        .collect();
    if inl.len() < 8 {
        return None;
    }
    let (m1, m2): (Vec<[f64; 2]>, Vec<[f64; 2]>) = inl.iter().map(|&i| (n1[i], n2[i])).unzip();
    if homography_share(&m1, &m2, thr) > p.h_max {
        return None; // the matches on one plane (a wall): several motions explain them
    }
    if p.tilt_max > 0.0 && tilt_deg(n1, n2, thr) > p.tilt_max {
        return None; // the matches' best free motion is not a floor motion
    }
    let r = ry(a);
    let mut t = [phi.sin(), 0.0, phi.cos()];
    // depth of each inlier in camera 1 for x2 ~ Ry x1 l1 + t; the sign of t puts most points in front
    let (mut front, mut back) = (0usize, 0usize);
    for &i in &inl {
        let (a1, b2) = (x1[i], x2[i]);
        let rx1 = [
            a1[0] * r[0][0] + a1[1] * r[0][1] + a1[2] * r[0][2],
            a1[0] * r[1][0] + a1[1] * r[1][1] + a1[2] * r[1][2],
            a1[0] * r[2][0] + a1[1] * r[2][1] + a1[2] * r[2][2],
        ];
        let u = cross(&b2, &rx1);
        let xt = cross(&b2, &t);
        let num = xt[0] * u[0] + xt[1] * u[1] + xt[2] * u[2];
        let den = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).max(1e-18);
        let depth = -num / den;
        if depth > 0.0 {
            front += 1;
        } else if depth < 0.0 {
            back += 1;
        }
    }
    if front < back {
        t = t.map(|v| -v);
    }
    // camera 2's centre in camera 1's frame: -Ry^T t
    let c = [
        -(r[0][0] * t[0] + r[1][0] * t[1] + r[2][0] * t[2]),
        -(r[0][1] * t[0] + r[1][1] * t[1] + r[2][1] * t[2]),
        -(r[0][2] * t[0] + r[1][2] * t[1] + r[2][2] * t[2]),
    ];
    Some((a, (-c[0]).atan2(c[2]), inl.len()))
}

/// How far the free rotation between the cameras (the essential matrix of all the matches, USAC_FAST) is from a
/// pure yaw, deg; 180 when none is found.
pub fn tilt_deg(n1: &[[f64; 2]], n2: &[[f64; 2]], thr: f64) -> f64 {
    let (e, mask) = match navette_vision::essential::find_essential_usac(n1, n2, 0.999, thr) {
        Ok(Some(r)) => r,
        _ => return 180.0,
    };
    let r = navette_vision::essential::recover_pose(&e, n1, n2, &mask);
    let a = r[0][2].atan2(r[2][2]);
    let y = ry(a);
    // trace(Ry^T R)
    let mut tr = 0.0;
    for i in 0..3 {
        tr += y[0][i] * r[0][i] + y[1][i] * r[1][i] + y[2][i] * r[2][i];
    }
    ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Share of the matches a RANSAC homography explains (1: all on one plane, or a pure rotation).
pub fn homography_share(n1: &[[f64; 2]], n2: &[[f64; 2]], thr: f64) -> f64 {
    match navette_vision::homography::find_homography_ransac(n1, n2, thr) {
        Some((_, mask)) => mask.iter().filter(|&&m| m).count() as f64 / n1.len() as f64,
        None => 0.0,
    }
}

/// The planar model's linear system's row of a match: (x2_0 x1_1, x2_1 x1_0, x2_1 x1_2, x2_2 x1_1).
fn planar_row(a: &[f64; 3], b: &[f64; 3]) -> [f64; 4] {
    [b[0] * a[1], b[1] * a[0], b[1] * a[2], b[2] * a[1]]
}

/// The right singular vector of the smallest singular value of rows (k x 4, k >= 1; numpy: the last row of
/// np.linalg.svd's Vt; fewer than 4 rows are padded with zero rows, which keeps the null space).
pub fn null_vector(rows: &[[f64; 4]]) -> [f64; 4] {
    let svd = if rows.len() <= 4 {
        let mut m = Matrix4::<f64>::zeros();
        for (i, r) in rows.iter().enumerate() {
            for j in 0..4 {
                m[(i, j)] = r[j];
            }
        }
        let s = m.svd(false, true);
        let vt = s.v_t.expect("v_t");
        let k = argmin(s.singular_values.as_slice());
        return [vt[(k, 0)], vt[(k, 1)], vt[(k, 2)], vt[(k, 3)]];
    } else {
        DMatrix::from_fn(rows.len(), 4, |i, j| rows[i][j]).svd(false, true)
    };
    let vt = svd.v_t.expect("v_t");
    let k = argmin(svd.singular_values.as_slice());
    [vt[(k, 0)], vt[(k, 1)], vt[(k, 2)], vt[(k, 3)]]
}

fn argmin(v: &[f64]) -> usize {
    let mut k = 0;
    for (i, &x) in v.iter().enumerate() {
        if x < v[k] {
            k = i;
        }
    }
    k
}

/// (a, phi) of the planar model with the most Sampson inliers among iters 3-match linear fits, or None. The
/// samples are numpy's (default_rng(seed).integers(0, n, (iters, 3))).
pub fn planar_ransac(
    x1: &[[f64; 3]],
    x2: &[[f64; 3]],
    thr: f64,
    iters: usize,
    seed: u64,
) -> Option<(f64, f64)> {
    let a_rows: Vec<[f64; 4]> = x1.iter().zip(x2).map(|(a, b)| planar_row(a, b)).collect();
    let mut rng = Generator::new(seed as u128);
    let idx = rng.integers(0, x1.len() as i64, iters * 3);
    let mut hyps: Vec<(f64, f64)> = Vec::new();
    for k in 0..iters {
        let rows: Vec<[f64; 4]> = (0..3).map(|j| a_rows[idx[3 * k + j] as usize]).collect();
        let e = null_vector(&rows);
        let (tx, tz) = (e[3], -e[0]);
        let n2 = tx * tx + tz * tz;
        if n2 <= 1e-12 {
            continue;
        }
        let (c, s) = ((tz * e[1] - tx * e[2]) / n2, (tx * e[1] + tz * e[2]) / n2);
        hyps.push((s.atan2(c), tx.atan2(tz)));
    }
    if hyps.is_empty() {
        return None;
    }
    let thr2 = thr * thr;
    let counts: Vec<usize> = hyps
        .iter()
        .map(|&(a, phi)| {
            sampson(x1, x2, &planar_e_vec(a, phi))
                .iter()
                .filter(|&&e| e < thr2)
                .count()
        })
        .collect();
    let k = argmax(&counts);
    Some(hyps[k])
}

/// E of a hypothesis as planar_ransac's vectorised form builds it (cos, sin of a and phi as numpy arrays).
fn planar_e_vec(a: f64, phi: f64) -> [[f64; 3]; 3] {
    let (ca, sa, sp, cp) = (a.cos(), a.sin(), phi.sin(), phi.cos());
    [
        [0.0, -cp, 0.0],
        [cp * ca + sp * sa, 0.0, cp * sa - sp * ca],
        [0.0, sp, 0.0],
    ]
}

/// Least-squares planar essential matrix E = [t]x Ry(a), t = (tx, 0, tz), of matched homogeneous level points
/// -> (a, unit t) up to t's sign, or None (fewer than 4 points).
pub fn planar_fit(x1: &[[f64; 3]], x2: &[[f64; 3]]) -> Option<(f64, [f64; 3])> {
    if x1.len() < 4 {
        return None;
    }
    let rows: Vec<[f64; 4]> = x1.iter().zip(x2).map(|(a, b)| planar_row(a, b)).collect();
    let [e01, e10, e12, e21] = null_vector(&rows);
    let (tx, tz) = (e21, -e01);
    let n2 = tx * tx + tz * tz;
    if n2 < 1e-12 {
        return None;
    }
    let (c, s) = ((tz * e10 - tx * e12) / n2, (tx * e10 + tz * e12) / n2);
    let r = n2.sqrt();
    Some((s.atan2(c), [tx / r, 0.0, tz / r]))
}

/// E = [t]x Ry(a), t = (sin phi, 0, cos phi).
pub fn planar_e(a: f64, phi: f64) -> [[f64; 3]; 3] {
    let (tx, tz, c, s) = (phi.sin(), phi.cos(), a.cos(), a.sin());
    [
        [0.0, -tz, 0.0],
        [tz * c + tx * s, 0.0, tz * s - tx * c],
        [0.0, tx, 0.0],
    ]
}

/// (E x1, E^T x2) of a match, each component summed left to right.
fn ex(e: &[[f64; 3]; 3], a: &[f64; 3], b: &[f64; 3]) -> ([f64; 3], [f64; 3]) {
    let mut ex1 = [0.0; 3];
    let mut etx2 = [0.0; 3];
    for i in 0..3 {
        ex1[i] = e[i][0] * a[0] + e[i][1] * a[1] + e[i][2] * a[2];
        etx2[i] = e[0][i] * b[0] + e[1][i] * b[1] + e[2][i] * b[2];
    }
    (ex1, etx2)
}

/// Squared Sampson error of each match under E.
pub fn sampson(x1: &[[f64; 3]], x2: &[[f64; 3]], e: &[[f64; 3]; 3]) -> Vec<f64> {
    x1.iter()
        .zip(x2)
        .map(|(a, b)| {
            let (ex1, etx2) = ex(e, a, b);
            let num = b[0] * ex1[0] + b[1] * ex1[1] + b[2] * ex1[2];
            let den = ex1[0] * ex1[0] + ex1[1] * ex1[1] + etx2[0] * etx2[0] + etx2[1] * etx2[1];
            num * num / den.max(1e-18)
        })
        .collect()
}

/// np.linalg.lstsq(J, b, rcond=None)[0] of a tall J (m x k, row-major rows): nalgebra's SVD, singular values
/// below eps * max(m, k) * the largest cut, as LAPACK's gelsd with numpy's default rcond.
fn lstsq(j: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let (m, k) = (j.len(), j.first().map_or(0, Vec::len));
    let a = DMatrix::from_fn(m, k, |r, c| j[r][c]);
    let svd = a.svd(true, true);
    let smax = svd.singular_values.iter().cloned().fold(0.0, f64::max);
    let eps = f64::EPSILON * m.max(k) as f64 * smax;
    match svd.solve(&DVector::from_column_slice(b), eps) {
        Ok(x) => x.iter().copied().collect(),
        Err(_) => vec![0.0; k],
    }
}

/// Gauss-Newton on the Sampson errors of the matches over (a, phi) (numeric Jacobian) -> (a, phi).
pub fn refine_planar(x1: &[[f64; 3]], x2: &[[f64; 3]], a: f64, phi: f64, iters: usize) -> (f64, f64) {
    if x1.len() < 4 {
        return (a, phi);
    }
    let res = |q: [f64; 2]| -> Vec<f64> {
        let e = planar_e(q[0], q[1]);
        x1.iter()
            .zip(x2)
            .map(|(a, b)| {
                let (ex1, etx2) = ex(&e, a, b);
                let num = b[0] * ex1[0] + b[1] * ex1[1] + b[2] * ex1[2];
                num / (ex1[0] * ex1[0] + ex1[1] * ex1[1] + etx2[0] * etx2[0] + etx2[1] * etx2[1])
                    .max(1e-18)
                    .sqrt()
            })
            .collect()
    };
    let sumsq = |r: &[f64]| pairwise_sum(&r.iter().map(|v| v * v).collect::<Vec<_>>());
    let mut q = [a, phi];
    for _ in 0..iters {
        let r = res(q);
        let cols: Vec<Vec<f64>> = (0..2)
            .map(|d| {
                let mut qd = q;
                qd[d] += 1e-6;
                res(qd).iter().zip(&r).map(|(a, b)| (a - b) / 1e-6).collect()
            })
            .collect();
        let jm: Vec<Vec<f64>> = (0..r.len()).map(|i| vec![cols[0][i], cols[1][i]]).collect();
        let neg: Vec<f64> = r.iter().map(|v| -v).collect();
        let step = lstsq(&jm, &neg);
        if sumsq(&res([q[0] + step[0], q[1] + step[1]])) >= sumsq(&r) {
            break;
        }
        q = [q[0] + step[0], q[1] + step[1]];
        if step[0].abs().max(step[1].abs()) < 1e-7 {
            break;
        }
    }
    (q[0], q[1])
}

/// A relative pose of a view to a map image as a ray (georeloc.py's tuple (anchor heading, qx, qy, ux, uy,
/// view index, entry, inliers)): the anchor lies at q - s u, s >= 0; solve_snap takes s = 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub h: f64,
    pub qx: f64,
    pub qy: f64,
    pub ux: f64,
    pub uy: f64,
    pub view: usize,
    pub entry: usize,
    pub inliers: usize,
}

/// The map images of a view by ORB words (top orb_top) with >= min_matches XFeat mutual matches: (count, entry,
/// i1, i2), most matches first (stable).
fn scored_candidates(
    db: &dyn GeoSource,
    desc: &[Desc],
    xd: &[crate::slam::places::XDesc],
    p: &GeoParams,
    mask: Option<&[bool]>,
    need_lm: bool,
) -> Vec<(usize, usize, Vec<usize>, Vec<usize>)> {
    let mut scored = Vec::new();
    for e in db.retrieve(desc, p.orb_top, mask) {
        let Some(xf) = db.xf(e) else { continue };
        if need_lm && db.lm(e).is_none() {
            continue;
        }
        let (i1, i2) = mutual_matches(xd, &xf.descs, p.min_cos);
        if i1.len() >= p.min_matches {
            scored.push((i1.len(), e, i1, i2));
        }
    }
    scored.sort_by_key(|s| std::cmp::Reverse(s.0));
    scored
}

/// The relative poses of one view to its best matched map images, as rays.
pub fn view_rays(
    db: &dyn GeoSource,
    view: &View,
    vi: usize,
    camera: &FloorCamera,
    p: &GeoParams,
    mask: Option<&[bool]>,
    image_width: usize,
) -> Vec<Ray> {
    let Some(vx) = &view.xf else { return Vec::new() };
    let [dx, dy, dth] = view.rel.as_pose();
    let f = camera.k[0][0] * image_width as f64 / camera.calib_width as f64;
    let mut rays = Vec::new();
    for (_, e, i1, i2) in scored_candidates(db, &view.desc, &vx.descs, p, mask, false)
        .into_iter()
        .take(p.top_c)
    {
        let mx = db.xf(e).expect("scored");
        let a: Vec<[f32; 2]> = i1.iter().map(|&i| vx.kps[i]).collect();
        let b: Vec<[f32; 2]> = i2.iter().map(|&i| mx.kps[i]).collect();
        let r = planar_pose(
            &level_points(&a, camera, image_width),
            &level_points(&b, camera, image_width),
            p.ransac_px / f,
            p,
        );
        let Some((yaw, bearing, inliers)) = r else {
            continue;
        };
        if inliers < p.min_inliers {
            continue;
        }
        let [xm, ym, hm] = db.pose(e);
        let hv = hm - yaw; // the view camera's heading in the map
        let h = hv - dth; // the anchor's
        let qx = xm - (h.cos() * dx - h.sin() * dy);
        let qy = ym - (h.sin() * dx + h.cos() * dy);
        rays.push(Ray {
            h: wrap(h),
            qx,
            qy,
            ux: (hv + bearing).cos(),
            uy: (hv + bearing).sin(),
            view: vi,
            entry: e,
            inliers,
        });
    }
    rays
}

fn nviews(rs: &[Ray]) -> usize {
    rs.iter().map(|r| r.view).collect::<HashSet<_>>().len()
}

/// (anchor pose, supporting rays, distinct views of the best other place), or (None, [], 0) without rays. Each
/// ray taken at its origin; the place: the origins within snap_m and cluster_deg of one origin with the most
/// distinct views (the first of equal ones); pose = their median (heading: median offset from the circular
/// mean).
pub fn solve_snap(rays: &[Ray], p: &GeoParams) -> (Option<Pose3>, Vec<Ray>, usize) {
    let around = |r0: &Ray| -> Vec<Ray> {
        rays.iter()
            .filter(|r| {
                py_hypot(r.qx - r0.qx, r.qy - r0.qy) <= p.snap_m
                    && wrap(r.h - r0.h).to_degrees().abs() <= p.cluster_deg
            })
            .copied()
            .collect()
    };
    let mut sup: Vec<Ray> = Vec::new();
    let mut best_n = 0;
    for (i, r) in rays.iter().enumerate() {
        let a = around(r);
        let n = nviews(&a);
        if i == 0 || n > best_n {
            best_n = n;
            sup = a;
        }
    }
    if sup.is_empty() {
        return (None, Vec::new(), 0);
    }
    let pose = median_pose(sup.iter().map(|r| (r.qx, r.qy, r.h)));
    // the best other place: a cluster around a ray other_m away, or of another heading
    let second = rays
        .iter()
        .filter(|r| {
            py_hypot(r.qx - pose[0], r.qy - pose[1]) > p.other_m
                || wrap(r.h - pose[2]).to_degrees().abs() > p.cluster_deg
        })
        .map(|r| nviews(&around(r)))
        .max()
        .unwrap_or(0);
    (Some(pose), sup, second)
}

fn votes_of(rays: &[Ray]) -> Vec<Vote> {
    rays.iter()
        .map(|r| Vote {
            x: r.qx,
            y: r.qy,
            theta: r.h,
            weight: r.inliers as f64,
            entry: r.entry,
            view: r.view,
        })
        .collect()
}

/// The anchor pose of a look in the map frame, or not accepted (votes = rays, cluster = supporting views,
/// entries = their map images). views: ORB features, rel, XFeat features (and the attitude for the PnP); db:
/// with XFeat features. Python's default image_width: 640.
pub fn relocalise_geo(
    db: &dyn GeoSource,
    views: &[View],
    camera: &FloorCamera,
    p: &GeoParams,
    mask: Option<&[bool]>,
    image_width: usize,
) -> PlaceResult {
    if p.solver == Solver::Pnp && db.has_landmarks() && views.iter().all(|v| v.att.is_some()) {
        return relocalise_pnp(db, views, camera, p, mask, image_width);
    }
    // the snap: asked for, or a map without landmarks, or views without their camera attitude
    let rays: Vec<Ray> = views
        .iter()
        .enumerate()
        .flat_map(|(vi, v)| view_rays(db, v, vi, camera, p, mask, image_width))
        .collect();
    let (pose, sup, second) = solve_snap(&rays, p);
    let n = nviews(&sup);
    let mut res = PlaceResult {
        votes: rays.len(),
        cluster: n,
        second,
        entries: sup.iter().map(|r| r.entry).collect(),
        all_votes: votes_of(&rays),
        ..PlaceResult::default()
    };
    if n < p.min_views {
        res.reason = format!(
            "{n} agreeing views < {} ({} matched images)",
            p.min_views,
            rays.len()
        );
        return res;
    }
    res.pose = pose;
    res.accepted = true;
    res.reason = "ok".into();
    res
}

// --- structure-based relocalisation: the map images' 3D points (landmarks), each view's pose from them (planar
// PnP). See georeloc.py for the why.

/// (3, 3): camera coordinates (x right, y down, z forward) -> level ones: y along -up, z the optical axis made
/// horizontal, x = y cross z.
pub fn level_rotation(up: &[f64; 3]) -> [[f64; 3]; 3] {
    let nu = norm3(up);
    let d = [-up[0] / nu, -up[1] / nu, -up[2] / nu];
    let mut z = [-d[2] * d[0], -d[2] * d[1], 1.0 - d[2] * d[2]];
    let nz = norm3(&z);
    z = z.map(|v| v / nz);
    [cross(&d, &z), d, z]
}

/// Image pixels (n, 2) -> level normalised coordinates, levelled with the image's own attitude att.
pub fn level_points_att(
    px: &[[f32; 2]],
    camera: &FloorCamera,
    image_width: usize,
    att: &Attitude,
) -> Vec<[f64; 2]> {
    let n = camera.undistort(px, image_width);
    rotate_rows(&n, &level_rotation(&[att[0], att[1], att[2]]))
}

/// The camera centre (x, y, z) in the map of an image at pose (x, y, camera heading) with attitude att.
pub fn camera_centre(pose: &Pose3, att: &Attitude) -> [f64; 3] {
    let [x, y, h] = *pose;
    let (c, s) = (h.cos(), h.sin());
    [x + c * att[4] - s * att[5], y + s * att[4] + c * att[5], att[3]]
}

/// World unit rays of level coordinates n of a camera heading h.
fn rays_of(h: f64, n: &[[f64; 2]]) -> Vec<[f64; 3]> {
    let (c, s) = (h.cos(), h.sin());
    n.iter()
        .map(|p| {
            let d = [c + p[0] * s, s - p[0] * c, -p[1]];
            let nd = norm3(&d);
            [d[0] / nd, d[1] / nd, d[2] / nd]
        })
        .collect()
}

/// Level coordinates and forward depth of world points X seen from centre with heading h.
fn project(centre: &[f64; 3], h: f64, x: &[[f64; 3]]) -> (Vec<[f64; 2]>, Vec<f64>) {
    let (c, s) = (h.cos(), h.sin());
    x.iter()
        .map(|p| {
            let d = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
            let f = c * d[0] + s * d[1];
            let lf = -s * d[0] + c * d[1];
            let f = if f.abs() < 1e-6 { 1e-6 } else { f };
            ([-lf / f, -d[2] / f], f)
        })
        .unzip()
}

/// The images build_landmarks uses (XFeat features and an attitude), and of those the ones it builds (only:
/// these indices; None: all).
fn landmark_images(db: &dyn GeoSource, only: Option<&[usize]>) -> (Vec<usize>, BTreeSet<usize>) {
    let use_: Vec<usize> = (0..db.len())
        .filter(|&i| db.xf(i).is_some() && db.att(i).is_some())
        .collect();
    let todo: BTreeSet<usize> = match only {
        None => use_.iter().copied().collect(),
        Some(o) => {
            let o: HashSet<usize> = o.iter().copied().collect();
            use_.iter().copied().filter(|i| o.contains(i)).collect()
        }
    };
    (use_, todo)
}

/// The image pairs (i, j), i < j, build_landmarks matches: each image to build with its lm_partners nearest
/// usable images (baseline lm_min_b-lm_max_b, turned < lm_max_dh), each pair once (additive: what the Python
/// test counted by patching mutual_matches).
pub fn landmark_pairs(db: &dyn GeoSource, p: &GeoParams, only: Option<&[usize]>) -> Vec<(usize, usize)> {
    let (use_, todo) = landmark_images(db, only);
    let poses: Vec<Pose3> = use_.iter().map(|&i| db.pose(i)).collect();
    pairs_of(&use_, &todo, &poses, p).into_iter().collect()
}

fn pairs_of(
    use_: &[usize],
    todo: &BTreeSet<usize>,
    poses: &[Pose3],
    p: &GeoParams,
) -> BTreeSet<(usize, usize)> {
    let mut pairs: BTreeSet<(usize, usize)> = BTreeSet::new(); // (i, j), i < j
    for (a, &i) in use_.iter().enumerate() {
        if !todo.contains(&i) {
            continue;
        }
        let b: Vec<f64> = poses
            .iter()
            .map(|q| (q[0] - poses[a][0]).hypot(q[1] - poses[a][1]))
            .collect();
        let dh: Vec<f64> = poses
            .iter()
            .map(|q| wrap(q[2] - poses[a][2]).abs().to_degrees())
            .collect();
        let near: Vec<usize> = (0..poses.len())
            .filter(|&k| b[k] >= p.lm_min_b && b[k] <= p.lm_max_b && dh[k] < p.lm_max_dh)
            .collect();
        let bn: Vec<f64> = near.iter().map(|&k| b[k]).collect();
        for o in argsort_quick(&bn).into_iter().take(p.lm_partners) {
            let j = use_[near[o]];
            pairs.insert((i.min(j), i.max(j)));
        }
    }
    pairs
}

/// The landmarks (lms) of the images with XFeat features and an attitude (only: of these indices, the others'
/// kept as they are; None: all): each keypoint's 3D point, triangulated with the lm_partners nearest such
/// images; see georeloc.py. Returns the number of landmarks built.
pub fn build_landmarks(
    db: &mut dyn GeoSource,
    camera: &FloorCamera,
    p: &GeoParams,
    image_width: usize,
    only: Option<&[usize]>,
) -> usize {
    let (use_, todo) = landmark_images(db, only);
    let f_px = camera.k[0][0] * image_width as f64 / camera.calib_width as f64;
    let poses: Vec<Pose3> = use_.iter().map(|&i| db.pose(i)).collect();
    let mut lev: HashMap<usize, Vec<[f64; 2]>> = HashMap::new();
    let mut ctr: HashMap<usize, [f64; 3]> = HashMap::new();
    for &i in &use_ {
        let att = db.att(i).expect("use");
        lev.insert(
            i,
            level_points_att(&db.xf(i).expect("use").kps, camera, image_width, &att),
        );
        ctr.insert(i, camera_centre(&db.pose(i), &att));
    }
    let mut tri: HashMap<usize, Vec<Vec<[f64; 3]>>> = todo
        .iter()
        .map(|&i| (i, vec![Vec::new(); db.xf(i).expect("use").len()]))
        .collect();
    let pairs = pairs_of(&use_, &todo, &poses, p);
    for &(i, j) in &pairs {
        let (xi, xj) = (db.xf(i).expect("use"), db.xf(j).expect("use"));
        let (i1, i2) = mutual_matches(&xi.descs, &xj.descs, p.min_cos);
        if i1.len() < 8 {
            continue;
        }
        let (hi, hj) = (db.pose(i)[2], db.pose(j)[2]);
        let (li, lj) = (&lev[&i], &lev[&j]);
        let l1: Vec<[f64; 2]> = i1.iter().map(|&k| li[k]).collect();
        let l2: Vec<[f64; 2]> = i2.iter().map(|&k| lj[k]).collect();
        let d1 = rays_of(hi, &l1);
        let d2 = rays_of(hj, &l2);
        let (ci, cj) = (ctr[&i], ctr[&j]);
        let w = [ci[0] - cj[0], ci[1] - cj[1], ci[2] - cj[2]];
        let dot = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let x: Vec<[f64; 3]> = d1
            .iter()
            .zip(&d2)
            .map(|(a, b)| {
                let bb = dot(a, b);
                let (d, e) = (dot(a, &w), dot(b, &w));
                let den = (1.0 - bb * bb).max(1e-12); // closest points of the two rays
                let (s, t) = ((bb * e - d) / den, (e - bb * d) / den);
                let mut out = [0.0; 3];
                for k in 0..3 {
                    out[k] = 0.5 * ((ci[k] + s * a[k]) + (cj[k] + t * b[k]));
                }
                out
            })
            .collect();
        let (p1, f1) = project(&ci, hi, &x);
        let (p2, f2) = project(&cj, hj, &x);
        for k in 0..x.len() {
            let bb = dot(&d1[k], &d2[k]);
            // np.maximum: NaN propagates
            let (e1, e2) = (
                (p1[k][0] - l1[k][0]).hypot(p1[k][1] - l1[k][1]),
                (p2[k][0] - l2[k][0]).hypot(p2[k][1] - l2[k][1]),
            );
            let err = if e1.is_nan() || e2.is_nan() {
                f64::NAN
            } else {
                e1.max(e2)
            } * f_px;
            let ok = bb.clamp(-1.0, 1.0).acos().to_degrees() >= p.lm_min_par
                && f1[k] > 0.2
                && f2[k] > 0.2
                && f1[k] < p.lm_max_d
                && f2[k] < p.lm_max_d
                && x[k][2] >= -0.05
                && x[k][2] <= p.lm_max_z
                && err <= p.lm_px;
            if !ok {
                continue;
            }
            if let Some(t) = tri.get_mut(&i) {
                t[i1[k]].push(x[k]);
            }
            if let Some(t) = tri.get_mut(&j) {
                t[i2[k]].push(x[k]);
            }
        }
    }
    let mut total = 0;
    for &i in &todo {
        let pts = &tri[&i];
        let c = ctr[&i];
        let mut lm = vec![[f32::NAN; 3]; pts.len()];
        for (k, xs) in pts.iter().enumerate() {
            if xs.len() < p.lm_min_obs || xs.is_empty() {
                continue;
            }
            let med: [f64; 3] = std::array::from_fn(|a| median(&xs.iter().map(|v| v[a]).collect::<Vec<_>>()));
            let dist: Vec<f64> = xs
                .iter()
                .map(|v| norm3(&[v[0] - med[0], v[1] - med[1], v[2] - med[2]]))
                .collect();
            if median(&dist) <= p.lm_agree * (med[0] - c[0]).hypot(med[1] - c[1]) {
                lm[k] = med.map(|v| v as f32);
                total += 1;
            }
        }
        db.set_lm(i, lm);
    }
    total
}

/// A landmark coordinate (float32 in a map, float64 in a test): numpy computes `X[:, 2] - h` (h a Python float)
/// in the array's own precision.
pub trait Coord: Copy {
    fn f64(self) -> f64;
    /// self - h in self's precision, as f64.
    fn minus(self, h: f64) -> f64;
}

impl Coord for f32 {
    fn f64(self) -> f64 {
        self as f64
    }
    fn minus(self, h: f64) -> f64 {
        (self - h as f32) as f64
    }
}

impl Coord for f64 {
    fn f64(self) -> f64 {
        self
    }
    fn minus(self, h: f64) -> f64 {
        self - h
    }
}

/// (camera pose (x, y, heading), inlier mask) of a level camera at height h seeing world points X at level
/// coordinates n, or None (f_px: the focal length in the image's pixels). See georeloc.py for the method; the
/// hypotheses' points are numpy's sample (default_rng(0).choice).
pub fn planar_pnp<T: Coord>(
    n: &[[f64; 2]],
    x: &[[T; 3]],
    h: f64,
    p: &GeoParams,
    f_px: f64,
) -> Option<(Pose3, Vec<bool>)> {
    let thr = p.pnp_px / f_px;
    let mut use_: Vec<usize> = (0..n.len()).filter(|&i| n[i][1].abs() >= p.pnp_min_v).collect();
    if use_.len() < 3 {
        return None;
    }
    if use_.len() > p.pnp_hyp {
        // deterministic sample (the same look gives the same answer)
        let mut rng = Generator::new(0);
        let idx = rng.choice_without_replacement(use_.len(), p.pnp_hyp);
        let mut s: Vec<usize> = idx.iter().map(|&i| use_[i]).collect();
        s.sort_unstable();
        use_ = s;
    }
    let xf: Vec<[f64; 3]> = x.iter().map(|v| [v[0].f64(), v[1].f64(), v[2].f64()]).collect();
    let dz: Vec<f64> = x.iter().map(|v| -v[2].minus(h)).collect(); // -(X[:, 2] - h)
                                                                   // (inliers, camera x, y) of the best hypothesis at heading t, inliers within th
    let score = |t: f64, th: f64| -> (usize, f64, f64) {
        let (c, s) = (t.cos(), t.sin());
        let mut best = (0usize, 0.0, 0.0);
        for (u, &k) in use_.iter().enumerate() {
            let f = dz[k] / n[k][1];
            let lf = -n[k][0] * f;
            let cx = xf[k][0] - (f * c - lf * s);
            let cy = xf[k][1] - (f * s + lf * c);
            let mut cnt = 0usize;
            if f > 0.1 {
                for j in 0..n.len() {
                    let (ddx, ddy) = (xf[j][0] - cx, xf[j][1] - cy);
                    let ff = c * ddx + s * ddy;
                    let ll = -s * ddx + c * ddy;
                    let ff = if ff.abs() < 1e-6 { 1e-6 } else { ff };
                    let e = (-ll / ff - n[j][0]).hypot(dz[j] / ff - n[j][1]);
                    if e < th && ff > 0.1 {
                        cnt += 1;
                    }
                }
            }
            if u == 0 || cnt > best.0 {
                best = (cnt, cx, cy);
            }
        }
        best
    };
    let headings: Vec<f64> = if p.pnp_coarse_deg > 0.0 {
        // coarse headings with a loose threshold, then the fine grid around the best few
        let mut coarse: Vec<(usize, f64)> = arange(-180.0, 180.0, p.pnp_coarse_deg)
            .into_iter()
            .map(|d| {
                let t = d.to_radians();
                (score(t, thr * p.pnp_coarse_factor).0, t)
            })
            .collect();
        coarse.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
        let step = p.pnp_step_deg.to_radians();
        let half = p.pnp_coarse_deg.to_radians();
        let mut hs: Vec<f64> = coarse
            .iter()
            .take(p.pnp_coarse_keep)
            .flat_map(|&(_, t)| arange(t - half, t + half + 1e-9, step))
            .collect();
        hs.sort_by(f64::total_cmp);
        hs.dedup();
        hs
    } else {
        arange(-180.0, 180.0, p.pnp_step_deg)
            .into_iter()
            .map(f64::to_radians)
            .collect()
    };
    let mut best: (usize, Option<[f64; 3]>) = (0, None);
    for t in headings {
        let (cnt, cx, cy) = score(t, thr);
        if cnt > best.0 {
            best = (cnt, Some([cx, cy, t]));
        }
    }
    let mut q = best.1?;
    let res = |q: &[f64; 3], sel: &[usize]| -> Vec<f64> {
        let xs: Vec<[f64; 3]> = sel.iter().map(|&i| xf[i]).collect();
        let (pr, _) = project(&[q[0], q[1], h], q[2], &xs);
        sel.iter()
            .zip(&pr)
            .flat_map(|(&i, r)| [r[0] - n[i][0], r[1] - n[i][1]])
            .collect()
    };
    let inliers = |q: &[f64; 3]| -> Vec<bool> {
        let (pr, f) = project(&[q[0], q[1], h], q[2], &xf);
        (0..n.len())
            .map(|i| (pr[i][0] - n[i][0]).hypot(pr[i][1] - n[i][1]) < thr && f[i] > 0.1)
            .collect()
    };
    for _ in 0..2 {
        let inl: Vec<usize> = inliers(&q)
            .iter()
            .enumerate()
            .filter(|(_, &b)| b)
            .map(|(i, _)| i)
            .collect();
        if inl.len() < 3 {
            return None;
        }
        for _ in 0..10 {
            let r = res(&q, &inl);
            let cols: Vec<Vec<f64>> = (0..3)
                .map(|d| {
                    let mut qd = q;
                    qd[d] += 1e-6;
                    res(&qd, &inl)
                        .iter()
                        .zip(&r)
                        .map(|(a, b)| (a - b) / 1e-6)
                        .collect()
                })
                .collect();
            let jm: Vec<Vec<f64>> = (0..r.len())
                .map(|i| vec![cols[0][i], cols[1][i], cols[2][i]])
                .collect();
            let neg: Vec<f64> = r.iter().map(|v| -v).collect();
            let step = lstsq(&jm, &neg);
            q = [q[0] + step[0], q[1] + step[1], q[2] + step[2]];
            if step.iter().fold(0.0f64, |m, v| m.max(v.abs())) < 1e-7 {
                break;
            }
        }
    }
    Some(([q[0], q[1], wrap(q[2])], inliers(&q)))
}

/// (base pose (x, y, camera heading) of one view, its inliers, its best map image) or None.
pub fn view_pnp(
    db: &dyn GeoSource,
    view: &View,
    camera: &FloorCamera,
    p: &GeoParams,
    mask: Option<&[bool]>,
    image_width: usize,
) -> Option<(Pose3, usize, usize)> {
    let vx = view.xf.as_ref()?;
    let att = view.att?;
    if p.view_min_orb > 0 {
        if let Some(kp) = &view.kp {
            if kp.len() < p.view_min_orb {
                return None; // a featureless view (a blank wall, the floor): nothing to match
            }
        }
    }
    let nk = if p.view_kp > 0 {
        p.view_kp.min(vx.len())
    } else {
        vx.len()
    };
    let (xk, xd) = (&vx.kps[..nk], &vx.descs[..nk]);
    let scored = scored_candidates(db, &view.desc, xd, p, mask, true);
    if scored.is_empty() {
        return None;
    }
    let lev = level_points_att(xk, camera, image_width, &att);
    let (mut n, mut x) = (Vec::new(), Vec::new());
    for (_, e, i1, i2) in scored.iter().take(p.pnp_top) {
        let lm = db.lm(*e).expect("scored");
        for (&a, &b) in i1.iter().zip(i2) {
            if lm[b][0].is_finite() {
                n.push(lev[a]);
                x.push(lm[b]);
            }
        }
    }
    let f_px = camera.k[0][0] * image_width as f64 / camera.calib_width as f64;
    if n.len() < 3 {
        return None;
    }
    let (pose, inl) = planar_pnp(&n, &x, att[3], p, f_px)?;
    let ninl = inl.iter().filter(|&&b| b).count();
    if ninl < p.pnp_min_inliers {
        return None;
    }
    let [cx, cy, t] = pose;
    let (c, s) = (t.cos(), t.sin()); // the base pose: the camera centre minus its offset
    Some((
        [cx - c * att[4] + s * att[5], cy - s * att[4] - c * att[5], t],
        ninl,
        scored[0].1,
    ))
}

/// The look's anchor from each view's PnP pose moved back by its rel; the anchors of one place: within
/// pnp_cluster_m / pnp_cluster_deg (solve_snap's clustering), >= pnp_min_views views -> their median.
pub fn relocalise_pnp(
    db: &dyn GeoSource,
    views: &[View],
    camera: &FloorCamera,
    p: &GeoParams,
    mask: Option<&[bool]>,
    image_width: usize,
) -> PlaceResult {
    let q = GeoParams {
        snap_m: p.pnp_cluster_m,
        cluster_deg: p.pnp_cluster_deg,
        ..p.clone()
    };
    let mut anchors: Vec<Ray> = Vec::new();
    for (vi, v) in views.iter().enumerate() {
        let Some((pose, inl, e)) = view_pnp(db, v, camera, p, mask, image_width) else {
            continue;
        };
        let rel = v.rel.as_pose();
        // anchor = view o rel^-1
        let (c, s) = ((pose[2] - rel[2]).cos(), (pose[2] - rel[2]).sin());
        anchors.push(Ray {
            h: wrap(pose[2] - rel[2]),
            qx: pose[0] - (c * rel[0] - s * rel[1]),
            qy: pose[1] - (s * rel[0] + c * rel[1]),
            ux: 0.0,
            uy: 0.0,
            view: vi,
            entry: e,
            inliers: inl,
        });
        if p.pnp_stop_views > 0 && nviews(&solve_snap(&anchors, &q).1) >= p.pnp_stop_views {
            break; // enough views agree: the rest would not change the place
        }
    }
    let (pose, sup, second) = solve_snap(&anchors, &q);
    let n = nviews(&sup);
    let mut res = PlaceResult {
        votes: anchors.len(),
        cluster: n,
        second,
        entries: sup.iter().map(|a| a.entry).collect(),
        all_votes: votes_of(&anchors),
        ..PlaceResult::default()
    };
    if n < p.pnp_min_views {
        res.reason = format!(
            "{n} agreeing views < {} (PnP: {} of {} views solved)",
            p.pnp_min_views,
            anchors.len(),
            views.len()
        );
        return res;
    }
    res.pose = pose;
    res.accepted = true;
    res.reason = "ok".into();
    res
}
