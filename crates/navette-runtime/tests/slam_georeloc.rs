//! Port of tests/test_slam_georeloc.py's relocalisation tests (slam::georeloc): relative poses, the snap, the
//! landmarks and the planar PnP on a synthetic room seen by the robot's camera. The XFeat parts are in
//! slam_xfeat.rs; the map file's storage (mapstore) is covered there through PlaceDB::arrays.

mod image_reloc;

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use image_reloc::*;
use navette_runtime::slam::georeloc::{self, GeoParams, GeoSource, Ray};
use navette_runtime::slam::places::{Rel, View};
use navette_runtime::slam::wrap;
use navette_runtime::slam::xfeat::mutual_matches;

fn deg(a: f64) -> f64 {
    a.to_degrees()
}

/// Two views' matched level coordinates (a: the view, b: the map image).
fn matched(
    a: &navette_runtime::slam::places::XFeatures,
    b: &navette_runtime::slam::places::XFeatures,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>, usize) {
    let (i1, i2) = mutual_matches(&a.descs, &b.descs, 0.82);
    let cam = camera();
    let pa: Vec<[f32; 2]> = i1.iter().map(|&i| a.kps[i]).collect();
    let pb: Vec<[f32; 2]> = i2.iter().map(|&i| b.kps[i]).collect();
    (
        georeloc::level_points(&pa, &cam, 640),
        georeloc::level_points(&pb, &cam, 640),
        i1.len(),
    )
}

#[test]
fn planar_pose_of_a_known_motion() {
    let mut r = Rng::new(3);
    let (pts, desc) = room(0, 3000, 1500);
    let (a, b) = ([4.0, 3.0, 0.3], [4.8, 3.5, 0.6]); // camera b: 0.94 m away, turned 0.3 rad left
    let fa = features_at(&pts, &desc, a, &mut r, 0.0);
    let fb = features_at(&pts, &desc, b, &mut r, 0.0);
    let (n1, n2, m) = matched(&fa, &fb);
    let (yaw, bearing, inliers) =
        georeloc::planar_pose(&n1, &n2, 2.0 / 400.0, &GeoParams::default()).expect("a pose");
    assert!((yaw - 0.3).abs() < 1.5f64.to_radians(), "yaw {yaw}");
    let want = (b[1] - a[1]).atan2(b[0] - a[0]) - a[2];
    assert!(
        wrap(bearing - want).abs() < 4f64.to_radians(),
        "bearing {bearing} vs {want}"
    );
    assert!(inliers as f64 > 0.8 * m as f64);
}

#[test]
fn planar_pose_rejects_a_tilted_camera() {
    let mut r = Rng::new(4);
    let (pts, desc) = room(0, 3000, 1500);
    let fa = features_at(&pts, &desc, [4.0, 3.0, 0.3], &mut r, 0.0);
    let fb = features_at(&pts, &desc, [4.8, 3.5, 0.6], &mut r, 12.0);
    let (n1, n2, _) = matched(&fa, &fb);
    let p = GeoParams::default();
    let res = georeloc::planar_pose(&n1, &n2, 2.0 / 400.0, &p);
    assert!(res.is_none_or(|r| r.2 < p.min_inliers)); // no floor motion explains the matches
}

#[test]
fn snap_puts_a_look_at_the_nearby_map_spot_heading_right() {
    let mut r = Rng::new(5);
    let (pts, desc) = room(0, 3000, 1500);
    let m = map_ref(&pts, &desc, &mut r, &[[4.5, 3.0], [1.5, 1.5], [7.5, 6.0]], false);
    let anchor = [4.6, 3.1, 0.4]; // map spot (4.5, 3.0)
    let views = look(&pts, &desc, anchor, &mut r, 12);
    let res = georeloc::relocalise_geo(&m, &views, &camera(), &GeoParams::default(), None, 640);
    assert!(res.accepted, "{}", res.reason);
    let p = res.pose.unwrap();
    assert!((p[0] - 4.5).hypot(p[1] - 3.0) < 0.05);
    assert!(deg(wrap(p[2] - anchor[2])).abs() < 3.0);
}

#[test]
fn snap_counts_distinct_views_and_reports_the_other_place() {
    let ray = |x: f64, y: f64, vi: usize| Ray {
        h: 0.0,
        qx: x,
        qy: y,
        ux: 1.0,
        uy: 0.0,
        view: vi,
        entry: vi,
        inliers: 50,
    };
    let rays = [
        ray(1.0, 1.0, 0),
        ray(1.2, 1.1, 1),
        ray(0.9, 1.3, 2),
        ray(1.1, 0.9, 2),
        ray(4.0, 1.0, 3),
        ray(4.1, 1.0, 4),
    ];
    let (pose, sup, second) = georeloc::solve_snap(&rays, &GeoParams::default());
    let views: std::collections::HashSet<usize> = sup.iter().map(|r| r.view).collect();
    assert_eq!((views.len(), second), (3, 2));
    let pose = pose.unwrap();
    assert!((pose[0] - 1.05).abs() < 1e-9 && (pose[1] - 1.05).abs() < 1e-9);
}

#[test]
fn no_place_when_the_map_never_saw_it() {
    let mut r = Rng::new(7);
    let (pts, desc) = room(0, 3000, 1500);
    let (opts, odesc) = room(1, 3000, 1500);
    let m = map_ref(&pts, &desc, &mut r, &grid_spots(), false);
    let views = look(&opts, &odesc, [5.0, 4.0, 0.0], &mut r, 12);
    let res = georeloc::relocalise_geo(&m, &views, &camera(), &GeoParams::default(), None, 640);
    assert!(!res.accepted && res.cluster == 0);
}

type Room = (Vec<[f64; 3]>, Vec<navette_runtime::slam::places::XDesc>);

/// The Python test's `lm_map(pts, desc, rng)` of np.random.default_rng(seed): map images every 1.5 m (8 headings
/// each), their landmarks built, and the generator after it (the Python tests go on drawing from it). Built once
/// per seed (debug builds are slow); the room's points and descriptors with it.
type LmMap = (Ref, Room, Rng);

fn lm_map(seed: u64) -> &'static LmMap {
    static M: OnceLock<Mutex<HashMap<u64, &'static LmMap>>> = OnceLock::new();
    let mut maps = M.get_or_init(Default::default).lock().unwrap();
    maps.entry(seed).or_insert_with(|| {
        let (pts, desc) = room(0, 3000, 1500);
        let mut r = Rng::new(seed);
        let mut m = map_ref(&pts, &desc, &mut r, &grid_spots(), true);
        georeloc::build_landmarks(&mut m, &camera(), &lm_params(), 640, None);
        Box::leak(Box::new((m, (pts, desc), r)))
    })
}

fn lm_params() -> GeoParams {
    GeoParams {
        lm_max_b: 2.2, // the grid's diagonal neighbours too
        ..GeoParams::default()
    }
}

fn same_bits(a: &Option<Vec<[f32; 3]>>, b: &Option<Vec<[f32; 3]>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(x, y)| (0..3).all(|k| x[k].to_bits() == y[k].to_bits()))
        }
        (None, None) => true,
        _ => false,
    }
}

fn percentile(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    let k = q / 100.0 * (v.len() - 1) as f64;
    let (lo, hi) = (k.floor() as usize, k.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (k - lo as f64)
}

#[test]
fn landmarks_are_the_world_points() {
    let (m, (pts, _), _) = lm_map(10);
    let mut err = Vec::new();
    for (lm, idx) in m.lms.iter().zip(&m.idx) {
        for (p, &i) in lm.as_ref().unwrap().iter().zip(idx) {
            if p[0].is_finite() {
                let d: f64 = (0..3).map(|k| (p[k] as f64 - pts[i][k]).powi(2)).sum();
                err.push(d.sqrt());
            }
        }
    }
    assert!(err.len() > 20 * m.lms.len(), "{} landmarks", err.len());
    assert!(percentile(&mut err.clone(), 50.0) < 0.03);
    assert!(percentile(&mut err, 95.0) < 0.15);
}

#[test]
fn landmarks_only_build_the_new_images() {
    // with only=, the other images keep their landmarks and the new ones get the full build's
    let (m0, _, _) = lm_map(10);
    let mut m = Ref {
        poses: m0.poses.clone(),
        xfs: m0.xfs.clone(),
        atts: m0.atts.clone(),
        lms: m0.lms.clone(),
        idx: Vec::new(),
    };
    let full = m.lms.clone();
    let n = m.lms.len();
    let new: Vec<usize> = (n - 3..n).collect();
    for &i in &new {
        m.lms[i] = None;
    }
    georeloc::build_landmarks(&mut m, &camera(), &lm_params(), 640, Some(&new));
    for (a, b) in m.lms.iter().zip(&full).take(n - 3) {
        assert!(same_bits(a, b)); // untouched
    }
    for &i in &new {
        let (a, b) = (m.lms[i].as_ref().unwrap(), full[i].as_ref().unwrap());
        let ok: Vec<usize> = (0..b.len()).filter(|&k| b[k][0].is_finite()).collect();
        assert!(ok.len() >= 10);
        for k in ok {
            for c in 0..3 {
                assert!((a[k][c] - b[k][c]).abs() <= 1e-6);
            }
        }
    }
}

fn pnp_half_outliers(coarse_deg: f64) {
    let mut r = Rng::new(11);
    let (pts, _) = room(0, 3000, 1500);
    let truth = [4.3, 3.1, 0.7];
    let (px, ok) = project(&pts, truth, 0.0);
    let vis: Vec<usize> = (0..pts.len()).filter(|&i| ok[i]).collect();
    let pick: Vec<usize> = r.choice(vis.len(), 60).iter().map(|&i| vis[i]).collect();
    let mut n = georeloc::level_points_att(
        &pick.iter().map(|&i| px[i]).collect::<Vec<_>>(),
        &camera(),
        640,
        &att(),
    );
    for v in n.iter_mut().skip(30) {
        // half wrong matches
        v[0] += r.uniform(-0.3, 0.3);
        v[1] += r.uniform(-0.3, 0.3);
    }
    let x: Vec<[f64; 3]> = pick.iter().map(|&i| pts[i]).collect();
    let p = GeoParams {
        pnp_coarse_deg: coarse_deg,
        ..GeoParams::default()
    };
    let (pose, inl) = georeloc::planar_pnp(&n, &x, CAM_H, &p, 400.0).expect("a pose");
    assert!((pose[0] - truth[0]).hypot(pose[1] - truth[1]) < 0.01);
    assert!(deg(pose[2] - truth[2]).abs() < 0.1);
    assert!(inl[..30].iter().all(|&b| b));
    assert!(inl[30..].iter().filter(|&&b| b).count() <= 2);
}

#[test]
fn planar_pnp_recovers_the_camera_with_half_outliers_fine_grid() {
    pnp_half_outliers(0.0);
}

#[test]
fn planar_pnp_recovers_the_camera_with_half_outliers_coarse_to_fine() {
    pnp_half_outliers(4.0);
}

fn with_att(views: Vec<View>) -> Vec<View> {
    views
        .into_iter()
        .map(|mut v| {
            v.att = Some(att());
            v
        })
        .collect()
}

#[test]
fn pnp_relocalises_a_look_between_the_map_images() {
    let (m, (pts, desc), r) = lm_map(12);
    let mut r = r.clone();
    let anchor = [3.7, 3.6, 0.4];
    let views = with_att(look(pts, desc, anchor, &mut r, 12));
    let cam = camera();
    let res = georeloc::relocalise_geo(m, &views, &cam, &GeoParams::default(), None, 640);
    assert!(res.accepted, "{}", res.reason);
    let p = res.pose.unwrap();
    assert!((p[0] - anchor[0]).hypot(p[1] - anchor[1]) < 0.05);
    assert!(deg(wrap(p[2] - anchor[2])).abs() < 0.5);
    assert!(res.cluster == 3 && res.votes == 3); // stopped once 3 views agreed (pnp_stop_views)
    let fp = GeoParams {
        pnp_stop_views: 0,
        ..GeoParams::default()
    };
    let full = georeloc::relocalise_geo(m, &views, &cam, &fp, None, 640);
    let q = full.pose.unwrap();
    assert!(full.cluster >= 6 && (q[0] - p[0]).hypot(q[1] - p[1]) < 0.05);
    // featureless views (too few ORB keypoints) are not matched at all
    let mut blank = views[0].clone();
    blank.kp = Some(vec![[0.0, 0.0]; 50]);
    assert!(georeloc::view_pnp(m, &blank, &cam, &GeoParams::default(), None, 640).is_none());
    let p0 = GeoParams {
        view_min_orb: 0,
        ..GeoParams::default()
    };
    assert!(georeloc::view_pnp(m, &blank, &cam, &p0, None, 640).is_some());
}

#[test]
fn pnp_views_without_their_attitude_snap_instead() {
    // the same look as pnp_relocalises_a_look_between_the_map_images, without attitudes: the snap
    let (m, (pts, desc), r) = lm_map(12);
    let mut r = r.clone();
    let anchor = [3.7, 3.6, 0.4];
    let views = with_att(look(pts, desc, anchor, &mut r, 12));
    let cam = camera();
    let no_att: Vec<View> = views
        .iter()
        .map(|v| View {
            att: None,
            ..v.clone()
        })
        .collect();
    let snap = georeloc::relocalise_geo(m, &no_att, &cam, &GeoParams::default(), None, 640);
    let s = snap.pose.unwrap();
    assert!(snap.reason.starts_with("ok") && (s[0] - anchor[0]).hypot(s[1] - anchor[1]) > 0.3);
}

#[test]
fn pnp_relocalises_while_driving_views_placed_by_odometry() {
    let (m, (pts, desc), r) = lm_map(6);
    let mut r = r.clone();
    let anchor = [5.2, 4.1, 2.0];
    let views = with_att(drive_views(pts, desc, anchor, &mut r, 6));
    assert!(matches!(views[1].rel, Rel::Pose(_)));
    let res = georeloc::relocalise_geo(m, &views, &camera(), &GeoParams::default(), None, 640);
    assert!(res.accepted, "{}", res.reason);
    let p = res.pose.unwrap();
    assert!((p[0] - anchor[0]).hypot(p[1] - anchor[1]) < 0.05);
    assert!(deg(wrap(p[2] - anchor[2])).abs() < 0.5);
}

#[test]
fn level_rotation_of_the_nav_pitch_is_the_pitch() {
    let l = georeloc::level_rotation(&[att()[0], att()[1], att()[2]]);
    let p = 15f64.to_radians();
    let want = [[1.0, 0.0, 0.0], [0.0, p.cos(), p.sin()], [0.0, -p.sin(), p.cos()]];
    for i in 0..3 {
        for j in 0..3 {
            assert!((l[i][j] - want[i][j]).abs() < 1e-12);
        }
    }
    let r = Ref {
        poses: vec![[0.0, 0.0, 0.0]],
        xfs: vec![None],
        atts: vec![None],
        lms: vec![Some(vec![])],
        idx: vec![],
    };
    assert!(r.has_landmarks());
}
