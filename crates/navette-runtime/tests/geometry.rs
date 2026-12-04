//! Port of tests/test_geometry.py (read side by side): floor-plane geometry against a synthetic camera, with
//! the pixels going through the port's lens model (`rays::pixel_rays`, Python's navette.rays.pixel_rays) first.
//!
//! Not ported: what tests navette-core alone through its Python bindings, which belongs to the core's own
//! tests: test_up_from_pitch_matches_a_pitched_camera (geometry::up_from_pitch),
//! test_gravity_frame_matches_the_numpy_formula (geometry::gravity_frame),
//! test_pose_transforms_match_the_numpy_formulas (Pose2::to_fixed / to_robot) and
//! test_wrap_angle_is_the_floored_modulo (geometry::wrap_angle). None of them goes through the runtime.

mod helpers;

use helpers::{camera, isclose, mat_t_vec};
use navette_core::geometry::{horizontal_range, rays_to_floor};
use navette_runtime::rays::pixel_rays;

const K: [[f64; 3]; 3] = [[333.6, 0.0, 320.0], [0.0, 333.6, 180.0], [0.0, 0.0, 1.0]];
const D: [f64; 5] = [0.0; 5];

/// World: z up, x forward. Camera at (0, 0, h), looking forward, pitched down.
fn synthetic_camera(pitch_down_deg: f64, roll_deg: f64, h: f64) -> ([[f64; 3]; 3], [f64; 3]) {
    (camera(pitch_down_deg, roll_deg).0, [0.0, 0.0, h])
}

/// World points -> pixels (cv2.projectPoints with no rotation, no translation and no distortion: the pinhole)
/// and the points in the camera frame.
fn project(points_w: &[[f64; 3]], r_wc: &[[f64; 3]; 3], c_w: &[f64; 3]) -> (Vec<[f64; 2]>, Vec<[f64; 3]>) {
    let p_c: Vec<[f64; 3]> = points_w
        .iter()
        .map(|p| mat_t_vec(r_wc, &[p[0] - c_w[0], p[1] - c_w[1], p[2] - c_w[2]])) // (p - c) @ R_wc
        .collect();
    let uv = p_c
        .iter()
        .map(|p| {
            let (x, y) = (p[0] / p[2], p[1] / p[2]);
            [K[0][0] * x + K[0][2], K[1][1] * y + K[1][2]]
        })
        .collect();
    (uv, p_c)
}

fn pixels_to_floor(uv: &[[f64; 2]], up_c: &[f64; 3], h: f64) -> Vec<[f64; 2]> {
    rays_to_floor(&pixel_rays(uv, &K, &D).expect("rays"), up_c, h)
}

#[test]
fn test_floor_projection_recovers_ground_points() {
    let (r_wc, c_w) = synthetic_camera(25.0, 0.0, 0.30);
    let pts = [
        [0.6, 0.0, 0.0],
        [1.0, 0.2, 0.0],
        [1.5, -0.3, 0.0],
        [2.0, 0.1, 0.0],
    ];
    let (uv, _) = project(&pts, &r_wc, &c_w);
    let up_c = mat_t_vec(&r_wc, &[0.0, 0.0, 1.0]);
    let est = pixels_to_floor(&uv, &up_c, 0.30);
    // No roll and the camera looks along world x, so g frame == world frame here.
    for (e, p) in est.iter().zip(&pts) {
        assert!(isclose(e[0], p[0], 1e-6) && isclose(e[1], p[1], 1e-6), "{est:?}");
    }
}

#[test]
fn test_points_above_horizon_are_nan() {
    let (r_wc, _) = synthetic_camera(5.0, 0.0, 0.30);
    let up_c = mat_t_vec(&r_wc, &[0.0, 0.0, 1.0]);
    let est = pixels_to_floor(&[[320.0, 0.0]], &up_c, 0.30); // top row, above horizon
    assert!(est.iter().all(|p| p[0].is_nan() && p[1].is_nan()));
}

#[test]
fn test_range_is_invariant_to_roll() {
    let (r_wc, c_w) = synthetic_camera(30.0, 8.0, 0.30);
    let pts = [[0.8, 0.1, 0.0], [1.2, -0.2, 0.0]];
    let (uv, p_c) = project(&pts, &r_wc, &c_w);
    let up_c = mat_t_vec(&r_wc, &[0.0, 0.0, 1.0]);
    let est = pixels_to_floor(&uv, &up_c, 0.30);
    let ranges = horizontal_range(&p_c, &up_c);
    for k in 0..pts.len() {
        let truth = pts[k][0].hypot(pts[k][1]);
        assert!(isclose(est[k][0].hypot(est[k][1]), truth, 1e-6), "{est:?}");
        assert!(isclose(ranges[k], truth, 1e-9), "{ranges:?}");
    }
}
