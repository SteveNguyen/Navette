//! Port of tests/test_slam_georeloc.py's XFeat tests (slam::xfeat: the keypoints from the network's outputs, the
//! int8 matching, the map's storage of the features, attitudes and landmarks, the features of recorded frames).
//! The network itself (an ONNX file) is run in tests/equivalence/test_image_reloc.py on a synthetic model.

mod image_reloc;

use std::sync::Arc;

use image_reloc::*;
use navette_runtime::slam::places::{Entry, PlaceDB, Vocabulary, XFeatures};
use navette_runtime::slam::xfeat::{self, FeatureExtractor};
use navette_vision::image::Gray;

/// Network outputs of a 160 x 320 input with a keypoint at each pixel of peaks (x, y): its cell's logit for it
/// high, the dustbin elsewhere; a constant reliability; random descriptors.
fn outputs(peaks: &[(usize, usize)], h: usize, w: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let hw = h * w;
    let mut kp = vec![0f32; 65 * hw];
    kp[64 * hw..].fill(5.0); // dustbin: no keypoint
    for &(x, y) in peaks {
        kp[(8 * (y % 8) + x % 8) * hw + (y / 8) * w + x / 8] = 12.0;
    }
    let mut r = Rng::new(seed);
    let feats = (0..64 * hw).map(|_| r.normal() as f32).collect();
    (feats, kp, vec![0.8; hw])
}

#[test]
fn keypoints_are_the_peaks_of_the_cells_best_first() {
    let peaks = [(13, 21), (100, 50), (250, 140)];
    let (h, w) = (20, 40);
    let (feats, mut kp, rel) = outputs(&peaks, h, w, 0);
    kp[(8 * (50 % 8) + 100 % 8) * h * w + (50 / 8) * w + 100 / 8] = 14.0; // the strongest
    let (k, d) = xfeat::keypoints(&feats, &kp, &rel, h, w, 10, 0.05);
    let mut got: Vec<(usize, usize)> = k.iter().map(|p| (p[0] as usize, p[1] as usize)).collect();
    assert_eq!(got[0], (100, 50));
    got.sort();
    let mut want = peaks.to_vec();
    want.sort();
    assert_eq!(got, want);
    for v in &d {
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-5);
    }
    assert_eq!(xfeat::keypoints(&feats, &kp, &rel, h, w, 2, 0.05).0.len(), 2);
}

#[test]
fn nms_keeps_one_of_two_close_peaks() {
    let (h, w) = (20, 40);
    let (feats, mut kp, rel) = outputs(&[(16, 16)], h, w, 0);
    kp[(8 + 2) * h * w + 2 * w + 2] = 11.0; // (18, 17), weaker, same cell: suppressed (5 x 5 max)
    let (k, _) = xfeat::keypoints(&feats, &kp, &rel, h, w, 10, 0.05);
    assert_eq!(k, vec![[16.0, 16.0]]);
}

#[test]
fn sample_is_bilinear_in_xfeats_coordinates() {
    let m: Vec<f32> = (0..2 * 4 * 6).map(|v| v as f32).collect();
    let (nh, nw) = (32usize, 48usize);
    let (xs, ys) = ([10i64, 30], [5i64, 20]);
    let got = xfeat::sample(&m, 2, 4, 6, &xs, &ys, nh, nw);
    for k in 0..2 {
        let u = xs[k] as f64 * 6.0 / (nw as f64 - 1.0) - 0.5;
        let v = ys[k] as f64 * 4.0 / (nh as f64 - 1.0) - 0.5;
        let (x0, y0) = (u.floor() as usize, v.floor() as usize);
        let (ax, ay) = (u - x0 as f64, v - y0 as f64);
        for c in 0..2 {
            let at = |y: usize, x: usize| m[c * 24 + y * 6 + x] as f64;
            let want = at(y0, x0) * (1.0 - ax) * (1.0 - ay)
                + at(y0, x0 + 1) * ax * (1.0 - ay)
                + at(y0 + 1, x0) * (1.0 - ax) * ay
                + at(y0 + 1, x0 + 1) * ax * ay;
            assert!((got[k][c] - want).abs() <= 1e-5 * want.abs());
        }
    }
}

#[test]
fn int8_mutual_matches() {
    let mut r = Rng::new(1);
    let d: Vec<_> = (0..50).map(|_| r.xdesc()).collect();
    let perm = r.choice(50, 50);
    let dp: Vec<_> = perm.iter().map(|&i| d[i]).collect();
    let (i1, i2) = xfeat::mutual_matches(&d, &dp, 0.82);
    assert_eq!(i1.len(), 50);
    assert!(i1.iter().zip(&i2).all(|(&a, &b)| perm[b] == a));
    let neg: Vec<_> = d.iter().map(|v| v.map(|x| x.saturating_neg())).collect();
    assert!(xfeat::mutual_matches(&d, &neg, 0.82).0.is_empty());
}

#[test]
fn quantise_rounds_half_to_even_and_clips() {
    let mut d = [0f32; 64];
    d[0] = 0.5; // 63.5 -> 64
    d[1] = -0.5;
    d[2] = 1.5; // clipped
    d[3] = -1.5;
    let q = xfeat::quantise(&[d])[0];
    assert_eq!(&q[..4], &[64, -64, 127, -127]);
}

fn vocab() -> Arc<Vocabulary> {
    let mut r = Rng::new(0);
    Arc::new(Vocabulary::new((0..16).map(|_| r.desc()).collect()))
}

fn xf_of(n: usize, seed: u64) -> XFeatures {
    let mut r = Rng::new(seed);
    XFeatures {
        kps: (0..n)
            .map(|_| [r.uniform(0.0, 300.0) as f32, r.uniform(0.0, 300.0) as f32])
            .collect(),
        descs: (0..n)
            .map(|_| std::array::from_fn(|_| (r.int(255) as i32 - 127) as i8))
            .collect(),
    }
}

fn entry(x: f64) -> Entry {
    Entry::new([x, 0.0, 0.0], vec![[0.0, 0.0]; 3], vec![[0u8; 32]; 3])
}

#[test]
fn map_keeps_the_xfeat_features() {
    let mut db = PlaceDB::new(vocab());
    db.add(Entry {
        tag: 1.0,
        xf: Some(xf_of(5, 0)),
        ..entry(0.0)
    });
    db.add(Entry {
        tag: 2.0,
        ..entry(1.0)
    }); // no features (an old image)
    db.add(Entry {
        tag: 3.0,
        xf: Some(xf_of(7, 1)),
        ..entry(2.0)
    });
    assert!(!db.has_xfeat());
    let back = PlaceDB::from_arrays(vocab(), &db.arrays().into_iter().collect()).unwrap();
    assert!(back.xfs[1].is_none());
    assert_eq!(back.xfs[0], db.xfs[0]);
    assert_eq!(back.xfs[2], db.xfs[2]);
    assert_eq!(back.tags, db.tags);
    let mut db2 = PlaceDB::new(vocab());
    db2.extend(&back, [1.0, 2.0, 0.5]);
    assert_eq!(db2.xfs[2], back.xfs[2]);
}

#[test]
fn old_map_without_xfeat_loads() {
    let mut db = PlaceDB::new(vocab());
    db.add(entry(0.0));
    let a: std::collections::BTreeMap<_, _> = db.arrays().into_iter().collect();
    assert!(!a.contains_key("place_xcounts"));
    assert_eq!(PlaceDB::from_arrays(vocab(), &a).unwrap().xfs, vec![None]);
}

#[test]
fn map_keeps_attitudes_and_landmarks_and_moves_them() {
    let mut db = PlaceDB::new(vocab());
    let lm = vec![[1.0, 0.0, 0.5], [f32::NAN; 3], [2.0, 1.0, 0.2]];
    db.add(Entry {
        xf: Some(xf_of(3, 0)),
        att: Some(att()),
        lm: Some(lm.clone()),
        ..entry(0.0)
    });
    db.add(Entry {
        xf: Some(xf_of(2, 1)),
        ..entry(1.0)
    }); // no attitude, no landmarks
    db.add(entry(2.0)); // no features at all
    let a: std::collections::BTreeMap<_, _> = db.arrays().into_iter().collect();
    assert_eq!(a["place_xlms"].shape, vec![5, 3]);
    let back = PlaceDB::from_arrays(vocab(), &a).unwrap();
    assert_eq!(back.atts[0], Some(att()));
    assert!(back.atts[1].is_none() && back.atts[2].is_none());
    let l0 = back.lms[0].as_ref().unwrap();
    assert!(l0[0] == lm[0] && l0[2] == lm[2] && l0[1][0].is_nan());
    assert!(back.lms[1].is_none() && back.has_landmarks());
    let mut moved = PlaceDB::new(vocab());
    moved.extend(&back, [1.0, 2.0, std::f64::consts::FRAC_PI_2]); // landmarks are map points: moved with T
    let m0 = moved.lms[0].as_ref().unwrap()[0];
    for (g, w) in m0.iter().zip([1.0f32, 3.0, 0.5]) {
        assert!((g - w).abs() < 1e-6);
    }
}

struct Fake;

impl FeatureExtractor for Fake {
    fn features(&mut self, gray: &Gray) -> Result<XFeatures, String> {
        Ok(XFeatures {
            kps: vec![[gray.at(0, 0) as f32, 0.0]],
            descs: vec![[0i8; 64]],
        })
    }
}

#[test]
fn add_to_map_from_recorded_frames() {
    let dir = std::env::temp_dir().join(format!("navette-xfeat-run-{}", std::process::id()));
    let run = dir.join("run");
    std::fs::create_dir_all(run.join("frames")).unwrap();
    std::fs::write(run.join("frames.csv"), "idx,t\n0,10.00\n1,10.12\n").unwrap();
    for i in 0..2u8 {
        let g = Gray::new(64, 36, vec![100 + i; 64 * 36]);
        let jpg = navette_vision::jpeg::encode_gray(&g, 95);
        std::fs::write(run.join("frames").join(format!("{i:06}.jpg")), jpg).unwrap();
    }
    let mut db = PlaceDB::new(vocab());
    for tag in [10.04, 10.15, 11.0] {
        // the third: no frame within MAX_DT_S
        db.add(Entry {
            tag,
            ..Entry::new([0.0; 3], vec![[0.0, 0.0]], vec![[0u8; 32]])
        });
    }
    let missing = xfeat::add_to_map(&mut db, &mut Fake, &[run], &mut |_| {}, false, None).unwrap();
    assert_eq!(missing, 1);
    assert_eq!(db.xfs[0].as_ref().unwrap().kps[0][0], 100.0);
    assert_eq!(db.xfs[1].as_ref().unwrap().kps[0][0], 101.0);
    assert!(db.xfs[2].is_none());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn map_file_keeps_the_place_database() {
    // the map store writes PlaceDB.arrays() and hands back raw arrays; the database is rebuilt from them
    use navette_runtime::slam::mapstore::{self, SavedMap};
    let mut db = PlaceDB::new(vocab());
    db.add(Entry {
        tag: 1.5,
        xf: Some(xf_of(4, 0)),
        att: Some(att()),
        lm: Some(vec![
            [1.0, 2.0, 0.5],
            [f32::NAN; 3],
            [0.0, 1.0, 0.2],
            [3.0, 3.0, 0.1],
        ]),
        ..entry(0.0)
    });
    db.add(entry(1.0));
    let path = std::env::temp_dir().join(format!("navette-places-map-{}.npz", std::process::id()));
    mapstore::save(
        &path,
        &SavedMap::new(Vec::new(), Vec::new(), Some(db.clone()), serde_json::json!({})),
    )
    .unwrap();
    let raw = mapstore::load(&path).unwrap();
    std::fs::remove_file(&path).ok();
    assert_eq!(raw.places.as_ref().unwrap().stored_vocab_k(), Some(16));
    let back = raw
        .map_places(|r| PlaceDB::from_arrays(vocab(), &r.arrays))
        .unwrap()
        .places
        .unwrap();
    assert_eq!(
        (&back.poses, &back.kps, &back.descs),
        (&db.poses, &db.kps, &db.descs)
    );
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&back.tags), bits(&db.tags)); // NaN: no tag
    assert_eq!((&back.xfs, &back.atts), (&db.xfs, &db.atts));
    let (l0, w0) = (back.lms[0].as_ref().unwrap(), db.lms[0].as_ref().unwrap());
    assert!(l0
        .iter()
        .zip(w0)
        .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())));
    assert!(back.lms[1].is_none());
}
