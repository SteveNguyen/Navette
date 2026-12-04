//! Port of tests/test_slam_metrics.py: navette.slam.metrics on trajectories with known errors.
use std::f64::consts::PI;

use navette_runtime::slam::metrics as m;
use navette_runtime::slam::{compose, Pose3};

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn approx3(a: Pose3, b: Pose3, tol: f64) {
    for k in 0..3 {
        assert!(close(a[k], b[k], tol), "{a:?} != {b:?}");
    }
}

/// A side x side square driven counter-clockwise, heading along the motion, ending at the start.
fn square_loop(n_side: usize, side: f64) -> Vec<Pose3> {
    let s: Vec<f64> = (0..n_side).map(|i| i as f64 * (side / n_side as f64)).collect();
    let mut out = Vec::new();
    for &v in &s {
        out.push([v, 0.0, 0.0]);
    }
    for &v in &s {
        out.push([side, v, PI / 2.0]);
    }
    for &v in &s {
        out.push([side - v, side, PI]);
    }
    for &v in &s {
        out.push([0.0, side - v, -PI / 2.0]);
    }
    out.push([0.0; 3]);
    out
}

fn reintegrate(r: &[Pose3], f: impl Fn(Pose3) -> Pose3) -> Vec<Pose3> {
    let mut est = vec![r[0]];
    for w in r.windows(2) {
        let d = f(m::relative(w[0], w[1]));
        est.push(compose(*est.last().unwrap(), d));
    }
    est
}

fn odometry_with_yaw_drift(r: &[Pose3], rad_per_m: f64) -> Vec<Pose3> {
    reintegrate(r, |mut d| {
        d[2] += rad_per_m * d[0].hypot(d[1]);
        d
    })
}

#[test]
fn compose_inverse_relative() {
    let (a, b) = ([1.0, 2.0, 0.7], [-0.3, 0.5, -2.0]);
    approx3(compose(a, m::inverse(a)), [0.0; 3], 1e-12);
    approx3(compose(a, m::relative(a, b)), b, 1e-12);
    approx3(
        compose([0.0, 0.0, PI / 2.0], [1.0, 0.0, 0.0]),
        [0.0, 1.0, PI / 2.0],
        1e-12,
    );
}

#[test]
fn identical_trajectories_have_no_error() {
    let r = square_loop(50, 2.0);
    let s = m::summary(&r, &r, 1.0);
    assert!(close(s.path_m, 8.0, 1e-9));
    for v in [
        s.ate_rmse,
        s.ate_max,
        s.ate_anchored_rmse,
        s.rpe_trans_mean,
        s.rpe_rot_deg_per_m,
        s.end_m,
        s.end_rot_deg,
    ] {
        assert!(close(v, 0.0, 1e-9), "{s:?}");
    }
    let (d, a) = m::return_to_start(&r, None);
    assert!(close(d, 0.0, 1e-9) && close(a, 0.0, 1e-9));
}

#[test]
fn rigidly_moved_copy_has_no_error_after_alignment() {
    let r = square_loop(50, 2.0);
    let t = [3.0, -1.5, 2.1];
    let est = m::transform(t, &r);
    let a = m::ate(&est, &r, true);
    assert!(close(a.rmse, 0.0, 1e-9) && close(a.rot_rmse, 0.0, 1e-9));
    approx3(compose(a.t, t), [0.0; 3], 1e-9);
    assert!(m::ate(&est, &r, false).rmse > 1.0);
    assert!(close(m::rpe(&est, &r, 0.5).trans_max, 0.0, 1e-9));
    assert!(close(m::drift(&est, &r).end_m, 0.0, 1e-9));
}

#[test]
fn alignment_is_least_squares_without_scale() {
    let r = square_loop(50, 2.0);
    let est: Vec<Pose3> = r.iter().map(|p| [p[0] * 1.1, p[1] * 1.1, p[2]]).collect();
    let a = m::ate(&est, &r, true);
    assert!(close(a.t[2], 0.0, 1e-9));
    let xy: Vec<[f64; 2]> = r.iter().map(|p| [p[0], p[1]]).collect();
    let c = m::mean_rows(&xy);
    let d2: Vec<f64> = xy
        .iter()
        .map(|p| (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2))
        .collect();
    let want = 0.1 * m::np_mean(&d2).sqrt();
    assert!(close(a.rmse, want, 1e-6 * want));
}

#[test]
fn known_scale_error_gives_the_expected_rpe_and_drift() {
    let r = square_loop(200, 2.0);
    let est = reintegrate(&r, |d| [d[0] * 1.02, d[1] * 1.02, d[2]]);
    let rp = m::rpe(&est, &r, 0.5);
    assert!(close(rp.trans_max, 0.02 * 0.5, 0.05 * 0.01));
    assert!(close(rp.rot_mean, 0.0, 1e-9));
    assert!(close(m::drift(&est, &r).end_m, 0.0, 1e-6));
    let (d, a) = m::return_to_start(&est, None);
    assert!(close(d, 0.0, 1e-6) && close(a, 0.0, 1e-6));
}

#[test]
fn known_heading_drift_gives_the_expected_rotation_rpe() {
    let r = square_loop(200, 2.0);
    let rate = 2f64.to_radians();
    let est = odometry_with_yaw_drift(&r, rate);
    let rp = m::rpe(&est, &r, 1.0);
    assert!(close(rp.rot_mean, rate, 0.02 * rate));
    assert!(close(rp.rot_per_m, rate, 0.02 * rate));
    let d = m::drift(&est, &r);
    assert!(close(d.end_rot.to_degrees(), 16.0, 0.16));
    assert!(close(d.pct, 100.0 * d.end_m / 8.0, 1e-9));
    assert!(d.end_m > 0.1);
    let (e, a) = m::return_to_start(&est, None);
    assert!(close(e, d.end_m, 1e-6 * d.end_m) && close(a, d.end_rot, 1e-6 * d.end_rot.abs()));
}

#[test]
fn rpe_pairs_follow_the_reference_distance() {
    let r: Vec<Pose3> = (0..11).map(|i| [i as f64 * 0.1, 0.0, 0.0]).collect();
    let (i, j) = m::rpe_pairs(&r, 0.25);
    assert_eq!(i, (0..8).collect::<Vec<_>>());
    assert!(i.iter().zip(&j).all(|(a, b)| b - a == 3));
    assert_eq!(m::rpe(&r, &r, 5.0).n, 0);
}
