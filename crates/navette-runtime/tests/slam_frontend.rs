//! Port of tests/test_slam_frontend.py: the SLAM front end on synthetic data only, the simulated loop of
//! common/sim_slam.rs (ground truth, drifting odometry) and scripted runs on common/sim2d.rs worlds.
//!
//! Thresholds (the Python's): the SLAM must beat odometry by a wide margin, and an accepted loop edge further
//! than 0.1 m / 5 deg from the true relative pose is a false match.
mod common;

use std::f64::consts::PI;

use common::sim2d::{rect, CAM_H};
use common::sim_slam::{scenario_default, scripted, DT};
use navette_core::scan::Scan;
use navette_runtime::slam::data::Sequence;
use navette_runtime::slam::frontend::{heading_span, SlamFrontEnd, SlamParams};
use navette_runtime::slam::metrics as m;
use navette_runtime::slam::{compose, Pose3};

const FALSE_M: f64 = 0.1;
const FALSE_DEG: f64 = 5.0;

fn run(seq: &Sequence, params: Option<SlamParams>, loops: bool) -> SlamFrontEnd {
    let mut fe = SlamFrontEnd::new(params, loops).unwrap();
    for i in 0..seq.len() {
        fe.add(
            seq.t[i],
            seq.odom[i],
            &seq.scan(i),
            seq.cam_h[i],
            seq.cam_heading[i],
            seq.glance[i],
        )
        .unwrap();
    }
    fe.finish().unwrap();
    fe
}

/// (m, deg) error of an accepted loop edge's z against the true relative pose.
fn edge_error(fe: &SlamFrontEnd, gt: &[Pose3], base: usize, query: usize, z: Pose3) -> (f64, f64) {
    let zt = m::relative(
        gt[fe.submaps[base].first as usize],
        gt[fe.submaps[query].first as usize],
    );
    let e = m::relative(zt, z);
    (e[0].hypot(e[1]), e[2].to_degrees().abs())
}

fn edge_errors(fe: &SlamFrontEnd, seq: &Sequence) -> Vec<(f64, f64)> {
    let gt = m::anchor(seq.gt.as_ref().unwrap(), &seq.odom);
    fe.matches
        .iter()
        .filter(|x| x.edge.is_some())
        .map(|x| edge_error(fe, &gt, x.base.unwrap(), x.query, x.z.unwrap()))
        .collect()
}

/// Equal poses, headings compared modulo 2 pi.
fn same_poses(a: &[Pose3], b: &[Pose3], tol: f64) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(p, q)| {
            (p[0] - q[0]).abs() <= tol && (p[1] - q[1]).abs() <= tol && m::wrap(p[2] - q[2]).abs() <= tol
        })
}

#[test]
fn loop_closure_beats_odometry_without_false_match() {
    for seed in 0..5 {
        let seq = scenario_default(seed, 1);
        let mut fe = run(&seq, None, true);
        let gt = seq.gt.as_ref().unwrap();
        let (odo, slam) = (m::summary(&seq.odom, gt, 1.0), m::summary(&fe.poses(), gt, 1.0));
        assert!(slam.end_m < 0.08 && slam.end_m < 0.25 * odo.end_m, "seed {seed}");
        assert!(slam.ate_rmse < 0.05 && slam.ate_rmse < 0.4 * odo.ate_rmse);
        assert!(slam.ate_anchored_rmse < 0.15 && slam.ate_anchored_rmse < 0.6 * odo.ate_anchored_rmse);
        let errs = edge_errors(&fe, &seq);
        assert!(!errs.is_empty());
        assert!(
            errs.iter().all(|&(a, b)| a < FALSE_M && b < FALSE_DEG),
            "{errs:?}"
        );
        assert!(fe.loop_scales().iter().all(|&s| s > 0.9));
        let t = fe.map_to_odom();
        assert!(same_poses(
            &[compose(t, seq.odom[seq.len() - 1])],
            &[fe.pose().unwrap()],
            1e-9
        ));
    }
}

#[test]
fn partial_overlap_is_accepted_with_the_observed_score_only() {
    let seq = scenario_default(6, 1);
    let fe = run(&seq, None, true);
    let refs: Vec<usize> = (8..13).collect();
    let x = fe
        .matches
        .iter()
        .find(|x| x.query == 15 && x.refs == refs)
        .expect("the match");
    assert!(x.edge.is_some() && x.reason == "ok", "{}", x.reason);
    assert!((x.n_obs as f64) < 0.8 * x.n as f64 && x.score > 0.65);
    let gt = m::anchor(seq.gt.as_ref().unwrap(), &seq.odom);
    let (e_m, e_deg) = edge_error(&fe, &gt, x.base.unwrap(), x.query, x.z.unwrap());
    assert!(e_m < FALSE_M && e_deg < FALSE_DEG);
    let p = SlamParams {
        observed_score: false,
        min_score: 0.5,
        ..Default::default()
    };
    let plain = run(&seq, Some(p), true);
    let mp = plain
        .matches
        .iter()
        .find(|y| y.query == 15 && y.refs == refs)
        .expect("the plain match");
    assert!(mp.edge.is_none() && mp.reason.starts_with("score") && mp.n_obs == mp.n);
}

#[test]
fn no_loops_is_odometry() {
    let seq = scenario_default(0, 1);
    let mut fe = run(&seq, None, false);
    assert!(fe.matches.is_empty() && fe.stats().spins == 5);
    assert!(same_poses(&fe.poses(), &seq.odom, 1e-9));
}

#[test]
fn deterministic() {
    let seq = scenario_default(1, 1);
    let (a, b) = (run(&seq, None, true), run(&seq, None, true));
    assert_eq!(a.poses(), b.poses());
    let key = |f: &SlamFrontEnd| -> Vec<(usize, String, Option<Pose3>)> {
        f.matches
            .iter()
            .map(|x| (x.query, x.reason.clone(), x.pose))
            .collect()
    };
    assert_eq!(key(&a), key(&b));
}

#[test]
fn no_spin_is_odometry() {
    let plan = [
        ("drive", 3.0),
        ("turn", PI / 2.0),
        ("drive", 1.5),
        ("turn", PI / 2.0),
        ("drive", 3.0),
        ("turn", PI / 2.0),
        ("drive", 1.5),
    ];
    let seq = scripted(rect(0.0, 0.0, 5.0, 3.5), [1.0, 0.8, 0.0], &plan, 0);
    let mut fe = run(&seq, None, true);
    assert!(fe.stats().spins == 0 && fe.matches.is_empty());
    assert!(same_poses(&fe.poses(), &seq.odom, 1e-9));
}

#[test]
fn corridor_gets_no_wrong_lateral_correction() {
    let plan = [
        ("turn", 2.0 * PI),
        ("drive", 3.0),
        ("turn", 2.0 * PI),
        ("turn", PI),
        ("drive", 3.0),
        ("turn", 2.0 * PI),
    ];
    let seq = scripted(rect(0.0, 0.0, 12.0, 1.2), [4.0, 0.6, 0.0], &plan, 3);
    let mut fe = run(&seq, None, true);
    assert!(fe.stats().spins >= 3);
    let gt = m::anchor(seq.gt.as_ref().unwrap(), &seq.odom);
    let lat = |p: &[Pose3]| {
        p.iter()
            .zip(&gt)
            .map(|(a, b)| (a[1] - b[1]).abs())
            .fold(0.0, f64::max)
    };
    let poses = fe.poses();
    assert!(lat(&poses) <= lat(&seq.odom) + 0.03);
    for (e_m, e_deg) in edge_errors(&fe, &seq) {
        assert!(e_m < FALSE_M && e_deg < FALSE_DEG);
    }
    let g = seq.gt.as_ref().unwrap();
    assert!(m::drift(&poses, g).end_m <= m::drift(&seq.odom, g).end_m + 0.05);
}

/// An empty scan (nothing seen): the segmentation tests need poses only.
fn still_scan() -> Scan {
    Scan {
        bearing_deg: vec![-1.0, 1.0],
        seen: vec![false; 2],
        obstacle: vec![f64::INFINITY; 2],
        near: vec![false; 2],
        floor: vec![0.0; 2],
        closest: vec![f64::INFINITY; 2],
    }
}

fn feed(fe: &mut SlamFrontEnd, poses: &[Pose3]) {
    let s = still_scan();
    for (k, &p) in poses.iter().enumerate() {
        fe.add(k as f64 * DT, p, &s, CAM_H, 0.0, false).unwrap();
    }
}

fn turn(x: f64, y: f64, th0: f64, dth: f64, n: usize) -> Vec<Pose3> {
    (0..n)
        .map(|k| [x, y, th0 + dth * (k + 1) as f64 / n as f64])
        .collect()
}

fn drive(x0: f64, y0: f64, th: f64, dist: f64, n: usize) -> Vec<Pose3> {
    (0..n)
        .map(|k| {
            let d = dist * (k + 1) as f64 / n as f64;
            [x0 + d * th.cos(), y0 + d * th.sin(), th]
        })
        .collect()
}

#[test]
fn heading_span_of_headings() {
    assert!((heading_span(&[0.0, 1.0, -0.5, 0.2]) - 1.5).abs() < 1e-12);
    assert_eq!(heading_span(&[]), 0.0);
}

#[test]
fn spin_detection() {
    let p = SlamParams {
        spin_deg: 180.0,
        travel_m: 1.0,
        ..Default::default()
    };
    let mut fe = SlamFrontEnd::new(Some(p), true).unwrap();
    let mut poses = vec![[0.0; 3]];
    poses.extend(drive(0.0, 0.0, 0.0, 0.5, 10));
    poses.extend(turn(0.5, 0.0, 0.0, 2.0 * PI, 80));
    poses.extend(drive(0.5, 0.0, 2.0 * PI, 0.8, 16));
    poses.extend(turn(1.3, 0.0, 2.0 * PI, 150f64.to_radians(), 30));
    poses.extend(drive(1.3, 0.0, 2.0 * PI + 150f64.to_radians(), 0.5, 10));
    feed(&mut fe, &poses);
    fe.finish().unwrap();
    let kinds: Vec<(String, i64, Option<i64>)> = fe
        .submaps
        .iter()
        .map(|s| (s.kind.clone(), s.first, s.last))
        .collect();
    assert_eq!(kinds[0], ("travel".to_string(), 0, Some(9)));
    assert_eq!(kinds[1], ("spin".to_string(), 10, Some(90)));
    assert_eq!(kinds.iter().filter(|k| k.0 == "spin").count(), 1);
    let sub = fe.frame_submaps();
    assert_eq!(sub.len(), poses.len());
    assert!(sub.windows(2).all(|w| w[1] >= w[0]));
    for s in &fe.submaps {
        let (a, b) = (s.first as usize, s.last.unwrap() as usize);
        assert!(sub[a..=b].iter().all(|&i| i == s.index));
    }
}

#[test]
fn partial_turn_closes_when_leaving_and_roundabout_is_no_spin() {
    let p = SlamParams {
        spin_deg: 180.0,
        ..Default::default()
    };
    let mut fe = SlamFrontEnd::new(Some(p), true).unwrap();
    let th0 = 200f64.to_radians();
    let mut poses = vec![[0.0; 3]];
    poses.extend(turn(0.0, 0.0, 0.0, th0, 40));
    poses.extend(drive(0.0, 0.0, th0, 0.6, 12));
    let [x0, y0, _] = *poses.last().unwrap();
    for k in 0..60 {
        let a = 0.05 + (2.0 * PI - 0.05) * k as f64 / 59.0;
        poses.push([
            x0 + 0.3 * ((th0 + a).cos() - th0.cos()),
            y0 + 0.3 * ((th0 + a).sin() - th0.sin()),
            th0 + a,
        ]);
    }
    feed(&mut fe, &poses);
    fe.finish().unwrap();
    let spins: Vec<_> = fe.submaps.iter().filter(|s| s.kind == "spin").collect();
    assert!(spins.len() == 1 && spins[0].first == 0 && spins[0].last == Some(44));
}
