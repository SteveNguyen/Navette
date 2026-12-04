//! Port of tests/test_freespace.py (read side by side): the scan of rendered synthetic scenes (ideal lens),
//! with the viewing rays from the port's lens model (`rays::mask_rays`, Python's navette.rays.mask_rays) and
//! the core's FreeSpace on them.
//!
//! Not ported: what tests navette-core alone or its Python bindings, which belongs to the core's own tests:
//! test_seg_probs_floor_uses_channels_0_1_only (scan::seg_probs, no rays involved),
//! test_scan_built_by_hand_behaves_like_a_dataclass (the Python Scan object: array holding, coercion) and
//! test_wrong_shapes_raise (the bindings' ValueError on shapes).

// numpy's boolean masks, as per-sector loops
#![allow(clippy::needless_range_loop)]

mod helpers;

use std::path::Path;

use helpers::{camera, ideal_calib, mat_vec, tmp_dir};
use navette_core::scan::{drive_mask, FreeSpace, Scan, ScanParams};
use navette_runtime::rays::{mask_rays, MASK_H, MASK_W};

/// m
const H_CAM: f64 = 0.25;

/// conftest.free_space: the core's FreeSpace on the rays of a calibration file.
fn free_space(cal: &Path, params: ScanParams) -> FreeSpace {
    FreeSpace::new(
        mask_rays(cal, MASK_W, MASK_H, 0.0).expect("rays"),
        mask_rays(cal, MASK_W, MASK_H, 0.5).expect("rays_low"),
        (MASK_H, MASK_W),
        params,
    )
    .expect("FreeSpace")
}

/// Floor mask of a scene: a pixel is floor if its ray hits the floor at a point where is_floor(x, y).
fn render(cal: &Path, r_wc: &[[f64; 3]; 3], is_floor: impl Fn(f64, f64) -> bool) -> Vec<bool> {
    mask_rays(cal, MASK_W, MASK_H, 0.0)
        .expect("rays")
        .iter()
        .map(|ray| {
            let rw = mat_vec(r_wc, ray); // rays @ R_wc.T
            let t = -H_CAM / rw[2];
            let down = rw[2] < 0.0;
            let (x, y) = if down { (rw[0] * t, rw[1] * t) } else { (0.0, 0.0) };
            down && is_floor(x, y)
        })
        .collect()
}

fn scan(fs: &mut FreeSpace, floor: &[bool], up: &[f64; 3]) -> Scan {
    fs.scan(floor, up, H_CAM).expect("scan")
}

#[test]
fn test_wall_distance_per_bearing() {
    let cal = ideal_calib(&tmp_dir("freespace"));
    for (pitch, roll) in [(20.0, 0.0), (25.0, 8.0), (15.0, -10.0)] {
        let (r_wc, up) = camera(pitch, roll);
        let d = 1.2; // wall perpendicular to the forward direction
        let mut fs = free_space(&cal, ScanParams::default());
        let sc = scan(&mut fs, &render(&cal, &r_wc, |x, _| x < d), &up);
        // Scan bearings are relative to the camera heading (optical axis on the floor); the roll applied about
        // the world x axis after the pitch turns that heading by yaw0 from the world x axis.
        let opt = [r_wc[0][2], r_wc[1][2], r_wc[2][2]];
        let yaw0 = opt[1].atan2(opt[0]).to_degrees();
        let free = sc.free();
        let m: Vec<usize> = (0..sc.len())
            .filter(|&k| sc.seen[k] && sc.obstacle[k].is_finite())
            .collect();
        assert!(m.len() >= 20, "{pitch} {roll} {}", m.len()); // wall seen over a wide range of bearings
        for k in m {
            let (lo, hi) = (sc.bearing_deg[k] - 1.0 + yaw0, sc.bearing_deg[k] + 1.0 + yaw0); // sector, world bearings
            let nearest = if lo < 0.0 && hi > 0.0 {
                0.0
            } else {
                lo.abs().min(hi.abs())
            }; // wall point nearest
            let expect = d / nearest.to_radians().cos();
            let err = sc.obstacle[k] - expect; // 1 mask row = 2.6 cm of floor at 1.2 m
            assert!(err.abs() < 0.02, "{pitch} {roll} {err}");
            assert!(!sc.near[k]);
            // last floor pixel centre: up to half a pixel short of the obstacle (conservative)
            assert!(
                free[k] <= sc.obstacle[k] && free[k] > sc.obstacle[k] - 0.03,
                "{pitch} {roll}"
            );
        }
    }
}

#[test]
fn test_empty_floor_is_free_to_max_range() {
    let cal = ideal_calib(&tmp_dir("freespace"));
    let (r_wc, up) = camera(20.0, 0.0); // horizon in view: pixels above it are not floor but must not count
    let sc = scan(
        &mut free_space(&cal, ScanParams::default()),
        &render(&cal, &r_wc, |_, _| true),
        &up,
    );
    assert!(sc.obstacle.iter().all(|o| o.is_infinite()));
    let free = sc.free();
    for k in 0..sc.len() {
        let b = sc.bearing_deg[k].abs();
        if b < 30.0 {
            // at the view edges only the image bottom corners see floor, nearby
            assert!(helpers::isclose(free[k], 2.5, 1e-8), "{}", free[k]);
            assert!(sc.seen[k]); // ~76 deg horizontal field of view
        }
        if b > 60.0 {
            assert!(!sc.seen[k]);
        }
        if !sc.seen[k] {
            assert!(free[k].is_nan());
        }
    }
}

#[test]
fn test_box_on_the_left_is_at_positive_bearings() {
    let cal = ideal_calib(&tmp_dir("freespace"));
    let (r_wc, up) = camera(20.0, 0.0);
    // near face at x = 0.8, left side
    let is_box = |x: f64, y: f64| !((x > 0.8) && (x < 1.0) && (y > 0.2) && (y < 0.5));
    let sc = scan(
        &mut free_space(&cal, ScanParams::default()),
        &render(&cal, &r_wc, is_box),
        &up,
    );
    let b: Vec<f64> = (0..sc.len())
        .filter(|&k| sc.obstacle[k].is_finite())
        .map(|k| sc.bearing_deg[k])
        .collect();
    let (b_min, b_max) = (
        b.iter().copied().fold(f64::INFINITY, f64::min),
        b.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
    assert!(!b.is_empty() && b_min > 9.0 && b_max < 33.0, "{b:?}"); // atan2(0.2, 1.0) = 11 deg .. atan2(0.5, 0.8) = 32 deg
    for k in 0..sc.len() {
        let bk = sc.bearing_deg[k];
        if bk > 16.0 && bk < 30.0 {
            let expect = 0.8 / (bk - 1.0).to_radians().cos();
            assert!((sc.obstacle[k] - expect).abs() < 0.02, "{bk} {}", sc.obstacle[k]);
        }
    }
}

#[test]
fn test_obstacle_filling_the_image_bottom_is_near() {
    let cal = ideal_calib(&tmp_dir("freespace"));
    let (r_wc, up) = camera(20.0, 0.0);
    let sc = scan(
        &mut free_space(&cal, ScanParams::default()),
        &render(&cal, &r_wc, |_, y| y.abs() >= 0.1), // a strip ahead: ~(|y| < 0.1)
        &up,
    );
    for k in 0..sc.len() {
        let b = sc.bearing_deg[k].abs();
        if b < 1.5 {
            assert!(sc.near[k] && sc.obstacle[k].is_finite());
        }
        if sc.seen[k] && b > 30.0 {
            assert!(!sc.near[k]);
        }
    }
}

#[test]
fn test_small_blobs_are_ignored() {
    let cal = ideal_calib(&tmp_dir("freespace"));
    let (r_wc, up) = camera(20.0, 0.0);
    let mut floor = render(&cal, &r_wc, |_, _| true);
    for r in 150..152 {
        for c in 100..103 {
            floor[r * MASK_W + c] = false; // 6-pixel speck on the floor
        }
    }
    let sc = scan(&mut free_space(&cal, ScanParams::default()), &floor, &up);
    assert!(sc.obstacle.iter().all(|o| o.is_infinite()));
    let one_px = ScanParams {
        min_blob_px: 1,
        ..Default::default()
    };
    let sc = scan(&mut free_space(&cal, one_px), &floor, &up);
    assert!(sc.obstacle.iter().any(|o| o.is_finite()));
}

#[test]
fn test_under_band_becomes_an_obstacle_at_its_near_edge() {
    // open floor; the model says 'under' for the floor 0.8-1.5 m ahead (e.g. under a bed): the scan puts the
    // obstacle at 0.8 m, where the overhang starts; ignoring the under output leaves the floor free
    let cal = ideal_calib(&tmp_dir("freespace"));
    let (r_wc, up) = camera(20.0, 0.0);
    let floor = render(&cal, &r_wc, |_, _| true);
    let under = render(&cal, &r_wc, |x, _| (x > 0.8) && (x < 1.5));
    let p_floor: Vec<f32> = floor.iter().map(|&f| f as u8 as f32).collect();
    let p_under: Vec<f32> = under.iter().map(|&f| f as u8 as f32).collect();
    let mut fs = free_space(&cal, ScanParams::default());
    let sc = scan(
        &mut fs,
        &drive_mask(&p_floor, Some(&p_under), 0.8, Some(0.5)),
        &up,
    );
    let ahead: Vec<usize> = (0..sc.len())
        .filter(|&k| sc.bearing_deg[k].abs() < 10.0)
        .collect();
    for &k in &ahead {
        let expect = 0.8 / (sc.bearing_deg[k].abs() - 1.0).to_radians().cos();
        assert!((sc.obstacle[k] - expect).abs() < 0.03, "{}", sc.obstacle[k]);
    }
    let sc = scan(&mut fs, &drive_mask(&p_floor, Some(&p_under), 0.8, None), &up);
    assert!(ahead.iter().all(|&k| sc.obstacle[k].is_infinite()));
    let sc = scan(&mut fs, &drive_mask(&p_floor, None, 0.8, Some(0.5)), &up);
    assert!(ahead.iter().all(|&k| sc.obstacle[k].is_infinite()));
}
