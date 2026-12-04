//! Port of tests/test_reloc_worker.py: relocalisations in the lowest-priority worker (slam::reloc_worker; a
//! thread, not a process: see DIFFERENCES.md): the same result as in the shadow's thread, the run's placed
//! stretches carried along, a dead worker failing cleanly and restarted, the lowest CPU priority.
//! (test_a_spawned_worker_does_not_start_another_navette is about multiprocessing's spawn: no Rust counterpart.)

mod helpers;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use helpers::{robot_toml, tmp_dir};
use navette_runtime::config;
use navette_runtime::controller::Log;
use navette_runtime::numpy::Generator;
use navette_runtime::slam::mapstore::{self, SavedMap};
use navette_runtime::slam::places::{
    orb_features, Entry, FloorCamera, PlaceDB, Rel, View, Vocabulary, XFeatures, XDESC_DIM,
};
use navette_runtime::slam::reloc_worker::{
    entries_info, load_map, relocalise_reference, Answer, Extras, RelocWorker, Relocaliser, WorkerPaths, NICE,
};
use navette_vision::image::Gray;

struct Setup {
    vocab: Arc<Vocabulary>,
    paths: WorkerPaths,
    extras: Extras,
    views: Vec<View>,
}

/// A textured grey image: uniform noise, blurred (a separable 7-tap box blur, twice; GaussianBlur's role).
fn texture(rng: &mut Generator) -> Gray {
    let (w, h) = (640usize, 360usize);
    let mut a: Vec<f64> = rng
        .integers(0, 255, w * h)
        .into_iter()
        .map(|v| v as f64)
        .collect();
    for _ in 0..2 {
        let mut b = a.clone();
        for y in 0..h {
            for x in 0..w {
                let (lo, hi) = (x.saturating_sub(3), (x + 3).min(w - 1));
                b[y * w + x] = (lo..=hi).map(|u| a[y * w + u]).sum::<f64>() / (hi - lo + 1) as f64;
            }
        }
        for y in 0..h {
            for x in 0..w {
                let (lo, hi) = (y.saturating_sub(3), (y + 3).min(h - 1));
                a[y * w + x] = (lo..=hi).map(|v| b[v * w + x]).sum::<f64>() / (hi - lo + 1) as f64;
            }
        }
    }
    let lo = a.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = a.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Gray::new(
        w,
        h,
        a.iter()
            .map(|v| ((v - lo) / (hi - lo) * 255.0).round() as u8)
            .collect(),
    )
}

fn xfeat(rng: &mut Generator) -> XFeatures {
    let kps = rng
        .integers(0, 600, 600)
        .chunks(2)
        .map(|p| [p[0] as f32, p[1] as f32])
        .collect();
    let descs = rng
        .integers(-127, 128, 300 * XDESC_DIM)
        .chunks(XDESC_DIM)
        .map(|d| std::array::from_fn(|i| d[i] as i8))
        .collect();
    XFeatures { kps, descs }
}

/// A saved map of 12 textured images (ORB + random XFeat features), and an in-run stretch of 4 more.
fn setup() -> &'static Setup {
    static S: OnceLock<Setup> = OnceLock::new();
    S.get_or_init(|| {
        let cfg = config::load(robot_toml()).unwrap();
        let vocab = Arc::new(Vocabulary::load(&cfg.slam.vocab).unwrap());
        let mut rng = Generator::new(0);
        let mut image_db = |n: usize, x0: f64| {
            let (mut db, mut grays) = (PlaceDB::new(vocab.clone()), Vec::new());
            for k in 0..n {
                let g = texture(&mut rng);
                let xf = xfeat(&mut rng);
                let (kp, desc) = orb_features(&g, 1000);
                let mut e = Entry::new([x0 + 0.5 * k as f64, 0.0, 0.3 * k as f64], kp, desc);
                e.tag = k as f64;
                e.xf = Some(xf.clone());
                db.add(e);
                grays.push((g, xf));
            }
            (db, grays)
        };
        let (saved, grays) = image_db(12, 0.0);
        let path = tmp_dir("reloc-worker").join("flat.npz");
        mapstore::save(
            &path,
            &SavedMap::new(Vec::new(), Vec::new(), Some(saved), serde_json::json!({})),
        )
        .unwrap();
        let (stretch, _) = image_db(4, 10.0);
        // views: three of the map's images seen again (their own features), a turn in place
        let views = grays[..3]
            .iter()
            .enumerate()
            .map(|(k, (g, xf))| {
                let (kp, desc) = orb_features(g, 1000);
                let mut v = View::new(kp, desc, Rel::Heading(0.5 * k as f64));
                v.xf = Some(xf.clone());
                v
            })
            .collect();
        let calib = cfg
            .adapter
            .get("calib")
            .and_then(|v| v.as_str())
            .map(PathBuf::from);
        Setup {
            paths: WorkerPaths {
                map: Some(path),
                vocab: PathBuf::from(&cfg.slam.vocab),
                calib,
            },
            vocab,
            extras: vec![(stretch.arrays(), [1.0, 2.0, 0.5])],
            views,
        }
    })
}

fn quiet() -> Log {
    Arc::new(|_: &str| {})
}

/// The relocalisation in the caller's thread, and the reference's size.
fn in_process(s: &Setup) -> (Answer, usize) {
    let mut reference = PlaceDB::new(s.vocab.clone());
    reference.extend(
        load_map(s.paths.map.as_ref().unwrap(), &s.vocab)
            .unwrap()
            .places
            .as_ref()
            .unwrap(),
        [0.0; 3],
    );
    for (arrays, t) in &s.extras {
        let a: BTreeMap<_, _> = arrays.iter().cloned().collect();
        reference.extend(&PlaceDB::from_arrays(s.vocab.clone(), &a).unwrap(), *t);
    }
    let camera = FloorCamera::from_calib(s.paths.calib.as_ref().unwrap()).unwrap();
    let (r, note) =
        relocalise_reference(&reference, &s.views, Some(&camera), true, &Default::default()).unwrap();
    let info = entries_info(&reference, &r).unwrap();
    ((r, note, info), reference.len())
}

#[test]
fn test_the_worker_gives_the_shadows_result() {
    let s = setup();
    let mut w = RelocWorker::new(s.paths.clone(), quiet());
    let got = w.relocalise(&s.views, s.extras.clone(), true);
    w.close();
    let (r, note, info) = got.unwrap();
    let ((r0, note0, info0), n_ref) = in_process(s);
    assert_eq!(n_ref, 16); // the saved map's 12 images and the stretch's 4
    assert_eq!(
        (r.accepted, &r.reason, r.pose, r.cluster, r.votes),
        (r0.accepted, &r0.reason, r0.pose, r0.cluster, r0.votes)
    );
    assert!(r.all_votes == r0.all_votes && info == info0 && note == note0);
}

#[test]
fn test_a_dead_worker_is_restarted_and_a_silent_one_fails_the_request() {
    let s = setup();
    let logs: Arc<Mutex<Vec<String>>> = Arc::default();
    let l = logs.clone();
    let mut w = RelocWorker::new(
        s.paths.clone(),
        Arc::new(move |m: &str| l.lock().unwrap().push(m.into())),
    );
    w.kill_for_test();
    let (r, _, _) = w.relocalise(&s.views, s.extras.clone(), true).unwrap(); // dead: restarted for this request
    assert!(logs.lock().unwrap().iter().any(|m| m.contains("restarted")) && !r.reason.is_empty());
    w.stall_for_test(Duration::from_secs(5)); // alive but never answering
    let e = w
        .relocalise_timeout(&s.views, s.extras.clone(), true, 1.0)
        .unwrap_err();
    assert!(e.contains("silent"), "{e}");
    assert!(!w.has_proc()); // stopped; the next request starts a new one
    let (r, _, _) = w.relocalise(&s.views, s.extras.clone(), true).unwrap();
    assert!(!r.reason.is_empty());
    w.close();
}

#[test]
fn test_the_worker_runs_at_the_lowest_priority() {
    let s = setup();
    let mut w = RelocWorker::new(s.paths.clone(), quiet());
    w.relocalise(&s.views, s.extras.clone(), true).unwrap(); // answered: the worker has set its priority
    assert_eq!(w.nice(), Some(NICE));
    w.close();
}
