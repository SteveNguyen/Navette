//! Port of tests/test_slam_data.py: Sequence save / load, Scan rebuild, the simulated SLAM scenario
//! (common/sim_slam.rs). Synthetic data only. (test_extract_from_a_synthetic_run: slam/extract.py, not ported here.)
mod common;

use std::f64::consts::PI;
use std::sync::OnceLock;

use common::sim_slam::{scenario, scenario_default, OdomKw, V_MAX};
use navette_runtime::slam::data::{scan_dict, to_scan, Sequence};
use navette_runtime::slam::metrics as m;
use serde_json::json;

fn seq() -> &'static Sequence {
    static S: OnceLock<Sequence> = OnceLock::new();
    S.get_or_init(|| scenario_default(0, 1))
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn assert_same(a: &Sequence, b: &Sequence) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.meta, b.meta);
    assert_eq!(bits(&a.t), bits(&b.t));
    assert_eq!(a.odom, b.odom);
    assert_eq!(bits(&a.cam_h), bits(&b.cam_h));
    assert_eq!(bits(&a.cam_heading), bits(&b.cam_heading));
    assert_eq!(a.glance, b.glance);
    assert_eq!(bits(&a.bearing_deg), bits(&b.bearing_deg));
    assert_eq!(a.gt, b.gt);
    assert_eq!(a.scans.seen, b.scans.seen);
    assert_eq!(a.scans.near, b.scans.near);
    assert_eq!(bits(&a.scans.obstacle), bits(&b.scans.obstacle));
    assert_eq!(bits(&a.scans.floor), bits(&b.scans.floor));
    assert_eq!(bits(&a.scans.closest), bits(&b.scans.closest));
}

#[test]
fn save_load_round_trip() {
    let p = common::tmp_dir("data").join("s.npz");
    seq().save(&p).unwrap();
    assert_same(&Sequence::load(&p).unwrap(), seq());
}

#[test]
fn round_trip_without_ground_truth() {
    let mut frames: Vec<_> = seq().iter().take(20).collect();
    for f in &mut frames {
        f.gt = None;
    }
    frames[3].glance = true;
    frames[4].cam_heading = 0.05;
    let a = Sequence::from_keyframes(&frames, Some(json!({"source": "test"}))).unwrap();
    let p = common::tmp_dir("data").join("a.npz");
    a.save(&p).unwrap();
    let b = Sequence::load(&p).unwrap();
    assert!(b.gt.is_none() && b.glance[3] && b.get(4).cam_heading == 0.05);
    assert!((b.scan_poses()[4][2] - (b.odom[4][2] + 0.05)).abs() < 1e-12);
    assert_eq!(b.get(4).scan_pose(), b.scan_poses()[4]);
}

#[test]
fn frames_rebuild_a_navette_scan() {
    let scan = seq().scan(100);
    let n = seq().bearing_deg.len();
    let row = |v: &[f64]| bits(&v[100 * n..101 * n]);
    assert_eq!(bits(&scan.bearing_deg), bits(&seq().bearing_deg));
    assert_eq!(scan.seen, seq().scans.seen[100 * n..101 * n]);
    assert_eq!(scan.near, seq().scans.near[100 * n..101 * n]);
    assert_eq!(bits(&scan.obstacle), row(&seq().scans.obstacle));
    assert_eq!(bits(&scan.floor), row(&seq().scans.floor));
    assert_eq!(bits(&scan.closest), row(&seq().scans.closest));
    assert_eq!(
        bits(&scan.free()),
        bits(&to_scan(&scan_dict(&scan)).unwrap().free())
    );
}

#[test]
fn scenario_is_deterministic() {
    assert_same(&scenario_default(0, 1), seq());
    let other = scenario_default(1, 1);
    assert_ne!(other.odom[..100], seq().odom[..100]);
}

#[test]
fn scenario_ground_truth_drive() {
    let s = seq();
    let gt = s.gt.as_ref().unwrap();
    assert!(s.t.windows(2).all(|w| (w[1] - w[0] - 0.125).abs() < 1e-9));
    assert!(gt
        .windows(2)
        .all(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]) <= V_MAX * 0.125 + 1e-9));
    let len = m::path_length(gt);
    assert!(10.0 < len && len < 14.0);
    let (a, b) = (gt[0], gt[gt.len() - 1]);
    assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 0.1);
    let spins = s.meta["spins"].as_array().unwrap();
    assert!(spins.len() >= 4 && spins[0][0] == 0);
    for sp in spins {
        let (a, b) = (sp[0].as_u64().unwrap() as usize, sp[1].as_u64().unwrap() as usize);
        let d: Vec<f64> = gt[a..=b].windows(2).map(|w| w[1][2] - w[0][2]).collect();
        let turned: f64 = m::wrap_all(&d).iter().sum();
        assert!(turned > 2.0 * PI * 0.99, "{a} {b}");
        assert!(m::path_length(&gt[a..=b]) < 0.1);
    }
    assert!(s.meta["min_clearance"].as_f64().unwrap() > 0.2);
}

#[test]
fn scenario_scans_see_the_walls() {
    let s = seq();
    let n = s.bearing_deg.len();
    let mut n_obst = Vec::new();
    for i in 0..s.len() {
        let r = i * n..(i + 1) * n;
        assert_eq!(s.scans.seen[r.clone()].iter().filter(|&&x| x).count(), 34);
        let obst: Vec<f64> = s.scans.obstacle[r.clone()]
            .iter()
            .copied()
            .filter(|x| x.is_finite())
            .collect();
        assert!(!obst.is_empty() && obst.iter().all(|&x| x >= 0.34));
        n_obst.push(obst.len());
        for (k, &seen) in s.scans.seen[r.clone()].iter().enumerate() {
            if seen {
                assert!(s.scans.floor[i * n + k] <= 2.5);
            }
        }
    }
    n_obst.sort();
    assert!(n_obst[n_obst.len() / 2] > 10);
}

#[test]
fn scenario_odometry_drifts_plausibly() {
    let s = seq();
    let sm = m::summary(&s.odom, s.gt.as_ref().unwrap(), 1.0);
    assert!(0.5 < sm.end_pct && sm.end_pct < 10.0);
    assert!(0.03 < sm.ate_rmse && sm.ate_rmse < 0.5);
    assert!(2.0 < sm.end_rot_deg && sm.end_rot_deg < 30.0);
    let perfect = scenario(0, 1, Some(OdomKw::perfect()), 0.01, 20000);
    assert!(m::summary(&perfect.odom, perfect.gt.as_ref().unwrap(), 1.0).ate_anchored_max < 1e-9);
}
