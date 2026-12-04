//! Port of tests/test_slam_places.py (slam::places): place recognition on synthetic images (rendered here, not
//! with cv2) and the voting on preset answers. Not ported: the scan relocalisation (slam::reloc) and map file
//! (slam::mapstore) tests, the map store's port's own.

mod image_reloc;

use std::cell::Cell;
use std::sync::{Arc, OnceLock};

use image_reloc::*;
use navette_runtime::slam::places::{
    cluster_votes, floor_relpose, orb_features, relocalise_views, train_vocabulary, verify, Desc, Entry,
    FloorCamera, Kp, PlaceDB, PlaceParams, Rel, View, Vocabulary, Vote, VoteSource, XFeatures, N_FEATURES,
};
use navette_runtime::slam::{compose, inverse, Pose3};

fn feats(seed: u64) -> (Vec<Kp>, Vec<Desc>) {
    orb_features(&scene(seed, 640, 360), N_FEATURES)
}

fn feats_moved(seed: u64, noise: u64) -> (Vec<Kp>, Vec<Desc>) {
    orb_features(&moved(&scene(seed, 640, 360), 12.0, 6.0, 3.0, noise), N_FEATURES)
}

fn vocab() -> Arc<Vocabulary> {
    static V: OnceLock<Arc<Vocabulary>> = OnceLock::new();
    V.get_or_init(|| {
        let d: Vec<Desc> = (100..110).flat_map(|s| feats(s).1).collect();
        Arc::new(Vocabulary::new(train_vocabulary(&d, 64, 5, 0)))
    })
    .clone()
}

/// Six places; place k's image at (k, 0) m, camera heading k x 30 deg.
fn db() -> PlaceDB {
    let mut db = PlaceDB::new(vocab());
    for k in 0..6 {
        let (kp, d) = feats(k);
        db.add(Entry::new([k as f64, 0.0, (30.0 * k as f64).to_radians()], kp, d));
    }
    db
}

#[test]
fn vocabulary_is_binary_and_saved() {
    let v = vocab();
    assert_eq!(v.k, 64);
    let dir = std::env::temp_dir().join(format!("navette-vocab-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("v.npz");
    v.save(&path).unwrap();
    let v2 = Vocabulary::load(&path).unwrap();
    assert_eq!(v2.words, v.words);
    let h = v.histogram(&feats(1).1);
    assert_eq!(h.len(), 64);
    assert!(h.iter().sum::<f32>() > 100.0);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn verify_tells_the_same_scene_from_another() {
    let (ka, da) = feats(1);
    let p = PlaceParams::default();
    let (kb, db_) = feats_moved(1, 0);
    assert!(verify(&ka, &da, &kb, &db_, &p) >= 60);
    let (kc, dc) = feats(2);
    assert!(verify(&ka, &da, &kc, &dc, &p) < 30);
}

#[test]
fn query_finds_the_place_first() {
    let db = db();
    let p = PlaceParams::default();
    for k in 0..6 {
        let (kp, d) = feats_moved(k, k);
        let c = db.query(&kp, &d, &p, None);
        assert!(c[0].0 == k as usize && c[0].1 >= 60, "{k}: {c:?}");
    }
    let (kp, d) = feats_moved(3, 0);
    let mut mask = vec![true; db.len()];
    mask[3] = false; // place 3 excluded: whatever comes first is weak
    assert!(db.query(&kp, &d, &p, Some(&mask))[0].1 < p.min_inliers);
}

#[test]
fn votes_give_the_anchor_pose() {
    let db = db();
    let views: Vec<View> = [1u64, 2, 3, 4]
        .iter()
        .map(|&k| {
            let (kp, d) = feats_moved(k, k);
            View::new(kp, d, Rel::Heading((30.0 * (k as f64 - 1.0)).to_radians()))
        })
        .collect();
    let p = PlaceParams {
        cluster_m: 5.0,
        min_votes: 4,
        ..PlaceParams::default()
    };
    let r = relocalise_views(&db, &views, &p, None, None);
    assert!(r.accepted && r.cluster == 4);
    let pose = r.pose.unwrap();
    assert!((pose[2].to_degrees() - 30.0).abs() < 1e-6 && 1.0 < pose[0] && pose[0] < 4.0);
    // the default cluster (1 m): views 3 m apart are not one place
    let r = relocalise_views(&db, &views, &PlaceParams::default(), None, None);
    assert!(!r.accepted && r.reason.contains("agreeing"));
}

fn vote(x: f64, y: f64, t: f64, w: f64, e: usize) -> Vote {
    Vote {
        x,
        y,
        theta: t,
        weight: w,
        entry: e,
        view: 0,
    }
}

#[test]
fn cluster_votes_and_ambiguity() {
    let a = [
        vote(0.0, 0.0, 0.0, 50.0, 0),
        vote(0.3, 0.1, 0.1, 40.0, 1),
        vote(0.2, -0.2, -0.1, 40.0, 2),
    ];
    let b = [vote(5.0, 5.0, 2.0, 60.0, 3), vote(5.2, 5.0, 2.1, 60.0, 4)];
    let p = PlaceParams::default();
    let all: Vec<Vote> = a.iter().chain(&b).copied().collect();
    let (best, second) = cluster_votes(&all, &p);
    assert_eq!((best.len(), second), (3, 2));
    let some: Vec<Vote> = a[..2].iter().chain(&b).copied().collect();
    let (best, second) = cluster_votes(&some, &p);
    assert_eq!((best.len(), second), (2, 2)); // a tie: relocalise_views calls it ambiguous
}

#[test]
fn place_db_arrays_round_trip() {
    let db = db();
    let db2 = PlaceDB::from_arrays(vocab(), &db.arrays().into_iter().collect()).unwrap();
    assert_eq!(db2.len(), db.len());
    assert_eq!(db2.poses, db.poses);
    assert_eq!(db2.descs, db.descs);
    assert_eq!(db2.hists, db.hists);
}

/// Landmarks of another length than their image's XFeat keypoints (a caller's bug): written as numpy's vstack
/// wrote them (no panic) and read back as numpy's slices read them.
#[test]
fn place_db_arrays_keep_mismatched_landmarks_as_python() {
    let mut db = PlaceDB::new(vocab());
    let xf = |n: usize| XFeatures {
        kps: vec![[1.0, 2.0]; n],
        descs: vec![[0i8; 64]; n],
    };
    for (n, lm) in [(3, vec![[1.0f32, 2.0, 0.5]]), (2, vec![[3.0, 4.0, 0.5]; 2])] {
        let (kp, d) = feats(0);
        let mut e = Entry::new([0.0; 3], kp, d);
        e.xf = Some(xf(n));
        e.lm = Some(lm);
        db.add(e);
    }
    let a: std::collections::BTreeMap<_, _> = db.arrays().into_iter().collect();
    assert_eq!(a["place_xlms"].shape, vec![3, 3]); // 1 + 2 rows, not the 5 keypoints
    let db2 = PlaceDB::from_arrays(vocab(), &a).unwrap();
    // image 0: rows 0..3 of 3: its row and image 1's first two (numpy's slice); image 1: rows 3..5, none
    assert_eq!(db2.lms[0].as_ref().map(Vec::len), Some(3));
    assert_eq!(db2.lms[1], None);
}

/// Pixels of world points (x fwd, y left, z up) in a camera at (x, y, yaw) and height h, pitched down.
fn project_floor(
    pts: &[[f64; 3]],
    cam: Pose3,
    h: f64,
    pitch: f64,
    k: &[[f64; 3]; 3],
) -> (Vec<[f64; 2]>, Vec<f64>) {
    let [x, y, yaw] = cam;
    let (c, s) = (yaw.cos(), yaw.sin());
    pts.iter()
        .map(|p| {
            let d = [p[0] - x, p[1] - y, p[2] - h];
            let lv = [c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]];
            let right = [0.0, -1.0, 0.0];
            let down = [-pitch.sin(), 0.0, -pitch.cos()];
            let fwd = [pitch.cos(), 0.0, -pitch.sin()];
            let dot = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let cm = [dot(&lv, &right), dot(&lv, &down), dot(&lv, &fwd)];
            (
                [
                    k[0][0] * cm[0] / cm[2] + k[0][2],
                    k[1][1] * cm[1] / cm[2] + k[1][2],
                ],
                cm[2],
            )
        })
        .unzip()
}

#[test]
fn floor_relpose_recovers_a_metric_motion() {
    let mut r = Rng::new(3);
    let k = [[400.0, 0.0, 320.0], [0.0, 400.0, 180.0], [0.0, 0.0, 1.0]];
    let mut cam = FloorCamera::new(k, vec![0.0; 5], 640);
    cam.pitch_deg = 15.0;
    cam.height_m = 0.27;
    let pts: Vec<[f64; 3]> = (0..300)
        .map(|_| [r.uniform(0.4, 2.5), r.uniform(-1.0, 1.0), 0.0])
        .collect();
    let pitch = 15f64.to_radians();
    let (a, za) = project_floor(&pts, [0.0, 0.0, 0.0], 0.27, pitch, &k);
    let (b, zb) = project_floor(&pts, [0.22, 0.08, 9f64.to_radians()], 0.27, pitch, &k);
    let inside = |u: &[f64; 2]| u[0] > 0.0 && u[0] < 640.0 && u[1] > 0.0 && u[1] < 360.0;
    let desc: Vec<Desc> = (0..pts.len()).map(|_| r.desc()).collect();
    let ok: Vec<usize> = (0..pts.len())
        .filter(|&i| za[i] > 0.0 && zb[i] > 0.0 && inside(&a[i]) && inside(&b[i]))
        .collect();
    let f32s = |v: &[[f64; 2]]| -> Vec<Kp> { ok.iter().map(|&i| [v[i][0] as f32, v[i][1] as f32]).collect() };
    let d: Vec<Desc> = ok.iter().map(|&i| desc[i]).collect();
    let (fw, lf, yaw, n) = floor_relpose(&f32s(&a), &d, &f32s(&b), &d, &cam, 640, 0.8).expect("a pose");
    assert!(n >= 100);
    assert!((fw - 0.22).abs() < 0.01 && (lf - 0.08).abs() < 0.01 && (yaw.to_degrees() - 9.0).abs() < 0.3);
}

/// A database whose query answers per view a preset (entry, inliers): the voting logic alone.
struct VoteDB {
    poses: Vec<Pose3>,
    answers: Vec<Option<(usize, usize)>>,
    n: Cell<usize>,
}

impl VoteSource for VoteDB {
    fn query(&self, _: &[Kp], _: &[Desc], _: &PlaceParams, _: Option<&[bool]>) -> Vec<(usize, usize)> {
        let a = self.answers[self.n.get()];
        self.n.set(self.n.get() + 1);
        a.into_iter().collect()
    }
    fn pose(&self, e: usize) -> Pose3 {
        self.poses[e]
    }
    fn orb(&self, _: usize) -> (&[Kp], &[Desc]) {
        (&[], &[])
    }
}

fn empty_views(rels: &[Rel]) -> Vec<View> {
    rels.iter().map(|&r| View::new(vec![], vec![], r)).collect()
}

#[test]
fn vote_margin_and_median_pose() {
    // entries 0-3 at one place (one stray heading), 4-5 at another
    let poses = vec![
        [1.0, 2.0, 0.0],
        [1.1, 2.0, 0.05],
        [0.9, 2.1, 0.1],
        [1.0, 1.9, 0.38],
        [5.0, 5.0, 2.0],
        [5.1, 5.0, 2.0],
    ];
    let views = empty_views(&[Rel::Heading(0.0); 6]);
    let p = PlaceParams::default();
    let db = VoteDB {
        poses: poses.clone(),
        answers: vec![
            Some((0, 50)),
            Some((1, 50)),
            Some((2, 50)),
            Some((3, 50)),
            Some((4, 50)),
            None,
        ],
        n: Cell::new(0),
    };
    let ok = relocalise_views(&db, &views, &p, None, None);
    assert!(ok.accepted && ok.cluster == 4 && ok.second == 1);
    let pose = ok.pose.unwrap();
    assert!((pose[0] - 1.0).abs() < 0.06 && (pose[1] - 2.0).abs() < 0.06);
    assert!((pose[2] - 0.075).abs() < 0.03); // the median heading, not pulled by the 0.38 rad vote
    assert_eq!(ok.all_votes.len(), 5);
    let db = VoteDB {
        poses,
        answers: (0..6).map(|k| Some((k, 50))).collect(),
        n: Cell::new(0),
    };
    let amb = relocalise_views(&db, &views, &p, None, None);
    assert!(!amb.accepted && amb.reason.contains("ambiguous") && amb.cluster == 4 && amb.second == 2);
    assert_eq!(amb.reason, "ambiguous: 4 vs 2 views (margin 2x)");
}

#[test]
fn views_taken_while_driving_vote_for_the_anchor() {
    let a = [2.0, 1.0, 0.7]; // the anchor in the map
    let rels = [
        [-1.5, 0.2, -0.3],
        [-1.0, 0.1, -0.1],
        [-0.5, 0.0, 0.2],
        [0.0, 0.0, 0.0],
    ];
    let poses: Vec<Pose3> = rels.iter().map(|&r| compose(a, r)).collect(); // each view's camera in the map
    let db = VoteDB {
        poses: poses.clone(),
        answers: (0..4).map(|k| Some((k, 50))).collect(),
        n: Cell::new(0),
    };
    let views = empty_views(&rels.map(Rel::Pose));
    let r = relocalise_views(&db, &views, &PlaceParams::default(), None, None);
    assert!(r.accepted && r.cluster == 4);
    let pose = r.pose.unwrap();
    for i in 0..3 {
        assert!((pose[i] - a[i]).abs() < 1e-9);
    }
    let back = compose(inverse(a), poses[0]);
    for i in 0..3 {
        assert!((back[i] - rels[0][i]).abs() < 1e-9);
    }
}

#[test]
fn extend_moves_entries_and_keeps_histograms() {
    let db = db();
    let mut d2 = PlaceDB::new(vocab());
    d2.extend(&db, [1.0, 2.0, std::f64::consts::FRAC_PI_2]);
    let [x, y, h] = db.poses[1]; // (1, 0, 30 deg)
    let want = [1.0 - y, 2.0 + x, h + std::f64::consts::FRAC_PI_2];
    for (g, w) in d2.poses[1].iter().zip(want) {
        assert!((g - w).abs() < 1e-12);
    }
    assert!(d2.hists.iter().zip(&db.hists).all(|(a, b)| Arc::ptr_eq(a, b)));
}
