//! Port of tests/test_slam_shadow.py (read side by side): the map of a home across runs, relocalisation at START,
//! chunks split by a handling, refinement, retries, saving, and the loop with [slam] on. The image voting itself
//! is tested in slam_places; here it is replaced by its result where a test needs one. What the Python tests
//! monkeypatch (places.relocalise_views, georeloc.relocalise_geo / build_landmarks, TRIM, refine_agree,
//! SlamShadow._refine / _locate, reloc_worker.RelocWorker) is a hook of the shadow (shadow::Hooks, core.trim).
//! The map tests of the helpers (trim, MapCheck, consistent_part) are in slam_maps.rs.

mod common;
mod helpers;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use common::sim_slam::{scenario, OdomKw};
use helpers::{arange, fake_config, read_csv, robot_toml, tmp_dir};
use navette_runtime::config::{self, Config};
use navette_runtime::controller::{Controller, CtrlState, Log};
use navette_runtime::interfaces::ImuSample;
use navette_runtime::nav_loop::{self, Nav, RunArgs};
use navette_runtime::runtime::{self as rt, Control, Options, Page};
use navette_runtime::slam::data::Sequence;
use navette_runtime::slam::mapstore;
use navette_runtime::slam::places::{
    FloorCamera, PlaceDB, PlaceResult, Rel, View, Vocabulary, Vote, XFeatures, XDESC_DIM,
};
use navette_runtime::slam::reloc_worker::{load_map, Answer, Extras, Relocaliser, WorkerPaths};
use navette_runtime::slam::shadow::{
    place_keyframe, refine_agree, ShadowOptions, SlamShadow, StepArgs, FIX_MIN_VIEWS, MATCH_COLS, RETRY_M,
    RETRY_VIEWS,
};
use navette_runtime::slam::xfeat::FeatureExtractor;
use navette_runtime::slam::{compose, inverse, wrap, Pose3, Slam};
use navette_runtime::testing::fakes::{
    CameraOptions, FakeBase, FakeNavigator, FakeRobot, FakeUpFilter, FakeWorld,
};
use navette_vision::image::Gray;
use std::sync::OnceLock;

type Logs = Arc<Mutex<Vec<String>>>;

fn slam_cfg(tmp: &Path) -> Config {
    let mut cfg = config::load(robot_toml()).expect("robot config");
    cfg.slam.enabled = true;
    cfg.slam.maps_dir = tmp.join("maps").display().to_string();
    cfg
}

fn logger() -> (Logs, Log) {
    let logs: Logs = Arc::default();
    let l = logs.clone();
    (
        logs,
        Arc::new(move |m: &str| l.lock().unwrap().push(m.to_owned())),
    )
}

fn quiet() -> Log {
    Arc::new(|_: &str| {})
}

fn shadow(cfg: &Config, run: &str, log: Log) -> SlamShadow {
    shadow_with(cfg, run, log, ShadowOptions::default())
}

fn shadow_with(cfg: &Config, run: &str, log: Log, mut o: ShadowOptions) -> SlamShadow {
    o.run = run.into();
    SlamShadow::new(cfg, "flat", log, o).expect("a shadow")
}

/// The scenario with perfect odometry (shared: built once).
fn seq() -> &'static Sequence {
    static S: OnceLock<Sequence> = OnceLock::new();
    S.get_or_init(|| scenario(0, 1, Some(OdomKw::perfect()), 0.01, 20000))
}

fn args(
    s: &Sequence,
    i: usize,
    odom: Pose3,
    cam_heading: f64,
    gray: Option<Gray>,
    driving: bool,
) -> StepArgs {
    StepArgs {
        t: s.t[i],
        odom,
        scan: s.scan(i),
        cam_h: s.cam_h[i],
        cam_heading,
        gray,
        driving,
        up_c: None,
        cam_offset: (0.0, 0.0),
        full_look: false,
    }
}

/// Frames lo..hi of the scenario into the shadow, their odometry moved by `offset`; no images.
fn feed_off(sh: &SlamShadow, lo: usize, hi: Option<usize>, offset: Pose3, driving: bool) {
    let s = seq();
    for i in lo..hi.unwrap_or(s.len()) {
        let odom = compose(offset, s.odom[i]);
        sh.step(args(s, i, odom, 0.0, None, driving)).expect("a step");
    }
}

fn feed(sh: &SlamShadow, lo: usize, hi: Option<usize>) {
    feed_off(sh, lo, hi, [0.0; 3], true)
}

fn gray(w: usize, h: usize, v: u8) -> Gray {
    Gray::new(w, h, vec![v; w * h])
}

/// Frames lo..hi with a grey image each (keyframes while driving).
fn drive_images(sh: &SlamShadow, lo: usize, hi: usize, cam_heading: impl Fn(usize) -> f64, driving: bool) {
    let s = seq();
    for i in lo..hi {
        sh.step(args(
            s,
            i,
            s.odom[i],
            cam_heading(i),
            Some(gray(64, 36, 128)),
            driving,
        ))
        .expect("a step");
    }
}

fn result(accepted: bool, reason: &str, pose: Option<Pose3>, votes: usize, cluster: usize) -> PlaceResult {
    PlaceResult {
        accepted,
        reason: reason.into(),
        pose,
        votes,
        cluster,
        ..PlaceResult::default()
    }
}

/// places.relocalise_views monkeypatched to answer `r`.
fn set_votes(sh: &SlamShadow, r: PlaceResult) {
    sh.with_core(|c| {
        c.hooks.relocalisers.votes = Some(Arc::new(
            move |_: &PlaceDB, _: &[View], _: Option<&FloorCamera>| Ok(r.clone()),
        ))
    });
}

fn chunk_t(sh: &SlamShadow) -> Option<Pose3> {
    sh.with_core(|c| c.chunk().t)
}

fn n_submaps(path: &Path) -> usize {
    mapstore::load(path).expect("a map").submaps.len()
}

fn sub_runs(path: &Path) -> Vec<String> {
    mapstore::load(path).expect("a map").sub_runs.expect("runs")
}

fn close(a: Pose3, b: Pose3, tol: f64) -> bool {
    (a[0] - b[0]).abs() <= tol && (a[1] - b[1]).abs() <= tol && wrap(a[2] - b[2]).abs() <= tol
}

fn home_path(tmp: &Path) -> PathBuf {
    tmp.join("maps").join("flat.npz")
}

#[test]
fn test_slam_table_is_optional_and_the_cli_switch() {
    let tmp = tmp_dir("slam-table");
    let cfg = config::load(robot_toml()).unwrap();
    assert!(
        !cfg.slam.enabled
            && cfg.slam.vocab.ends_with("orb_vocab_k1000.npz")
            && Path::new(&cfg.slam.vocab).is_absolute()
    );
    let text = std::fs::read_to_string(robot_toml()).unwrap();
    let (i, j) = (text.find("[slam]").unwrap(), text.find("[adapter]").unwrap());
    let p = tmp.join("noslam.toml");
    std::fs::write(&p, format!("{}{}", &text[..i], &text[j..])).unwrap();
    std::os::unix::fs::symlink(robot_toml().parent().unwrap().join("calib"), tmp.join("calib")).unwrap();
    assert_eq!(config::load(&p).unwrap().slam, config::slam_off());
    let mut o = Options::new("o");
    o.slam = true;
    let e = rt::load_config(&p, &o).unwrap_err();
    assert!(e.0.contains("no [slam]"), "{}", e.0);
    o.home = "flat-2".into();
    assert!(rt::load_config(robot_toml(), &o).unwrap().slam.enabled && o.home == "flat-2");
}

#[test]
fn test_first_run_makes_the_map_second_relocalises_and_merges() {
    let tmp = tmp_dir("first-second");
    let cfg = slam_cfg(&tmp);
    let mut a = shadow(&cfg, "run1", quiet());
    assert!(!a.needs_reloc() && chunk_t(&a) == Some([0.0; 3])); // no map: this run's frame is the map's
    feed(&a, 0, None);
    let paths = a.save().unwrap();
    assert_eq!(paths, vec![home_path(&tmp)]);
    let m1 = mapstore::load(&paths[0]).unwrap();
    assert!(m1.submaps.len() > 5 && m1.meta["runs"] == serde_json::json!(["run1"]));

    // run 2: its odometry frame is another one (started elsewhere): map <- odom2 = T
    let t = [1.5, -0.4, 30f64.to_radians()];
    let mut b = shadow(&cfg, "run2", quiet());
    assert!(b.needs_reloc() && b.with_core(|c| c.saved.as_ref().unwrap().submaps.len()) == m1.submaps.len());
    let odom2 = inverse(t);
    let anchor = compose(inverse(t), [1.1, 2.0, 0.0]); // the scenario's start, in odom2
    b.begin_look(anchor).unwrap();
    feed_off(&b, 0, Some(40), odom2, true);
    let truth = compose(t, anchor); // = (1.1, 2.0, 0): the anchor in the map
    set_votes(&b, result(true, "ok", Some(truth), 6, 6));
    let r = b.end_look().unwrap().unwrap();
    assert!(r.accepted && !b.needs_reloc() && b.status().starts_with("relocalised"));
    assert!(close(chunk_t(&b).unwrap(), t, 1e-9));
    feed_off(&b, 40, Some(200), odom2, true);
    b.save().unwrap();
    let m2 = mapstore::load(home_path(&tmp)).unwrap();
    assert!(m2.submaps.len() > m1.submaps.len() && m2.meta["runs"] == serde_json::json!(["run1", "run2"]));
    // run 2's submaps land on run 1's: same anchors in the map frame
    let new = m2.poses[m1.submaps.len()];
    assert!((new[0] - m1.poses[0][0]).abs() < 1e-6 && (new[1] - m1.poses[0][1]).abs() < 1e-6);
}

#[test]
fn test_the_map_is_saved_at_each_stop_once_and_mapping_goes_on() {
    let tmp = tmp_dir("stop-saves");
    let cfg = slam_cfg(&tmp);
    let path = home_path(&tmp);
    let full = shadow(&cfg, "full", quiet()); // the same frames without a checkpoint
    feed(&full, 0, None);
    let n_full = full.with_core(|c| c.chunk_mut().as_map(None).unwrap().submaps.len());

    let (logs, log) = logger();
    let mut a = shadow(&cfg, "run1", log);
    a.request_checkpoint().unwrap(); // nothing driven yet: nothing to save
    assert!(!a.saving() && !path.exists());
    feed(&a, 0, Some(150));
    a.request_checkpoint().unwrap();
    assert!(!a.saving() && path.exists() && a.status().starts_with("map saved"));
    let n1 = n_submaps(&path);
    let mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
    a.request_checkpoint().unwrap(); // stopped again, nothing new: not written again
    assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), mtime);
    feed(&a, 150, None); // driving on after the save
    a.request_checkpoint().unwrap();
    let n2 = n_submaps(&path);
    assert!(n2 > n1);
    assert!(
        a.save().unwrap().is_empty() && logs.lock().unwrap().last().unwrap() == "slam: saved nothing new"
    );
    assert!(n_full <= n2 && n2 <= n_full + 2, "{n_full} {n2}");
}

#[test]
fn test_every_matching_attempt_is_recorded_and_accepted_loops_are_logged() {
    let tmp = tmp_dir("matches");
    let (logs, log) = logger();
    let o = ShadowOptions {
        out_dir: Some(tmp.join("run")),
        ..Default::default()
    };
    let a = shadow_with(&slam_cfg(&tmp), "run1", log, o);
    feed(&a, 0, None);
    let (header, rows) = read_csv(&tmp.join("run").join("slam").join("matches.csv"));
    assert_eq!(header, MATCH_COLS.to_vec());
    let matches = a.with_core(|c| c.chunk().fe.matches.clone());
    assert!(rows.len() == matches.len() && !rows.is_empty());
    let accepted = rows.iter().filter(|r| r["accepted"] == "1").count();
    assert_eq!(accepted, matches.iter().filter(|m| m.accepted).count());
    let n_logged = logs
        .lock()
        .unwrap()
        .iter()
        .filter(|x| x.starts_with("slam: loop closure:"))
        .count();
    assert_eq!(n_logged, accepted);
    for (r, m) in rows.iter().zip(&matches) {
        assert!(r["query"].parse::<usize>().unwrap() == m.query && r["kind"] == m.kind);
        if let (Some(p), Some(g)) = (m.pose, m.guess) {
            assert!((r["dx"].parse::<f64>().unwrap() - (p[0] - g[0])).abs() <= 1e-3);
        }
    }
}

#[test]
fn test_saves_do_not_trim_while_trim_is_off() {
    let tmp = tmp_dir("no-trim");
    let cfg = slam_cfg(&tmp);
    let mut n = Vec::new();
    for run in ["run1", "run2", "run3"] {
        let s = shadow(&cfg, run, quiet());
        assert!(!s.with_core(|c| c.trim));
        s.with_core(|c| {
            if c.saved.is_some() {
                c.chunk_mut().t = Some([0.0; 3]);
                c.chunk_mut().confirmed = true;
            }
        });
        feed(&s, 0, None);
        s.request_checkpoint().unwrap();
        n.push(sub_runs(&home_path(&tmp)).iter().filter(|r| *r == "run1").count());
    }
    assert!(n[0] == n[1] && n[1] == n[2] && n[0] > 0);
}

#[test]
fn test_each_run_trims_the_map_the_previous_one_kept() {
    let tmp = tmp_dir("trim");
    let cfg = slam_cfg(&tmp);
    let (path, backup) = (home_path(&tmp), tmp.join("maps").join("flat.before-trim.npz"));
    let (logs, log) = logger();
    let mut counts: Vec<HashMap<String, usize>> = Vec::new();
    let count = |p: &Path| {
        let mut m = HashMap::new();
        for r in sub_runs(p) {
            *m.entry(r).or_insert(0) += 1;
        }
        m
    };
    for run in ["run1", "run2", "run3"] {
        let s = shadow(&cfg, run, log.clone());
        s.with_core(|c| {
            c.trim = true; // TRIM on for this test
            if c.saved.is_some() {
                c.chunk_mut().t = Some([0.0; 3]); // placed (the scenario's frame)
                c.chunk_mut().confirmed = true;
            }
        });
        feed(&s, 0, None);
        s.request_checkpoint().unwrap();
        counts.push(count(&path));
        if run == "run2" {
            // run1 protected: nothing trimmed, no backup
            assert!(counts[1].len() == 2 && counts[1]["run1"] == counts[0]["run1"]);
            assert!(!backup.exists());
        }
        if run == "run3" {
            let mtime = std::fs::metadata(&backup).unwrap().modified().unwrap();
            s.with_core(|c| c.chunk_mut().t = Some([0.0, 0.0, 1e-4])); // a refined place: written again
            s.request_checkpoint().unwrap();
            assert_eq!(std::fs::metadata(&backup).unwrap().modified().unwrap(), mtime);
        }
    }
    let c2 = &counts[2];
    assert!(
        c2.len() == 2 && c2.contains_key("run3") && c2["run2"] == counts[1]["run2"],
        "{counts:?}"
    );
    let b: std::collections::BTreeSet<String> = sub_runs(&backup).into_iter().collect();
    assert_eq!(b, ["run1".to_string(), "run2".to_string()].into());
    assert!(logs
        .lock()
        .unwrap()
        .iter()
        .any(|m| m.starts_with("slam: map trimmed:")));
}

/// navette.slam.xfeat.XFeat's interface: features of a frame.
struct FakeXFeat(usize);

impl FeatureExtractor for FakeXFeat {
    fn features(&mut self, _: &Gray) -> Result<XFeatures, String> {
        self.0 += 1;
        Ok(XFeatures {
            kps: vec![[0.0; 2]; 3],
            descs: vec![[(self.0 % 100) as i8; XDESC_DIM]; 3],
        })
    }
}

fn some_camera() -> FloorCamera {
    FloorCamera::new(
        [[300.0, 0.0, 320.0], [0.0, 300.0, 180.0], [0.0, 0.0, 1.0]],
        vec![0.0; 4],
        640,
    )
}

#[test]
fn test_a_later_save_builds_only_the_images_since_the_last_one() {
    let tmp = tmp_dir("lms");
    type Call = (Vec<usize>, Vec<Option<Vec<[f32; 3]>>>, Vec<Pose3>);
    let calls: Arc<Mutex<Vec<Call>>> = Arc::default();
    let mut cfg = slam_cfg(&tmp);
    cfg.slam.reloc = "geo".into();
    let a = shadow(&cfg, "run1", quiet());
    let c2 = calls.clone();
    a.with_core(|c| {
        c.xfeat = Some(Box::new(FakeXFeat(0)));
        c.camera = Some(some_camera()); // only its presence matters here
        c.hooks.build_landmarks = Some(Arc::new(
            move |db: &mut PlaceDB, _: Option<&FloorCamera>, only: &[usize]| {
                // each image's landmark: one point at its pose (x, y) and z 0.5
                c2.lock()
                    .unwrap()
                    .push((only.to_vec(), db.lms.clone(), db.poses.clone()));
                for &i in only {
                    // one row per keypoint (FakeXFeat: 3): Python's one row is a (1, 3) array numpy saves as is
                    db.lms[i] = Some(vec![[db.poses[i][0] as f32, db.poses[i][1] as f32, 0.5]; 3]);
                }
                only.len()
            },
        ));
    });
    drive_images(&a, 0, 300, |_| 0.0, true);
    a.request_checkpoint().unwrap();
    let n1 = calls.lock().unwrap()[0].0.len();
    assert!(calls.lock().unwrap()[0].0 == (0..n1).collect::<Vec<_>>() && n1 > 2);
    a.with_core(|c| c.chunk_mut().t = Some([0.3, -0.2, 10f64.to_radians()])); // refined before the next save
    drive_images(&a, 300, 600, |_| 0.0, true);
    a.request_checkpoint().unwrap();
    let (only, lms, poses) = calls.lock().unwrap()[1].clone();
    assert!(only == (n1..lms.len()).collect::<Vec<_>>() && !only.is_empty());
    for i in 0..n1 {
        // built at the first save, moved with their image
        let l = lms[i].as_ref().unwrap()[0];
        assert!(
            ((l[0] as f64) - poses[i][0]).abs() < 1e-5
                && ((l[1] as f64) - poses[i][1]).abs() < 1e-5
                && l[2] == 0.5
        );
    }
}

#[test]
#[ignore = "needs navette_vision::draw (re-vision-a, in progress): the map view logs a failure"]
fn test_a_stop_save_onto_a_saved_map_leaves_the_live_chunk_intact() {
    let tmp = tmp_dir("stop-intact");
    let cfg = slam_cfg(&tmp);
    let mut a = shadow(&cfg, "run1", quiet());
    feed(&a, 0, None);
    a.save().unwrap();
    let (logs, log) = logger();
    let b = shadow(&cfg, "run2", log);
    let anchor = [1.1, 2.0, 0.0]; // the same frame as the map's (T = 0)
    b.begin_look(anchor).unwrap();
    feed(&b, 0, Some(40));
    set_votes(&b, result(true, "ok", Some(anchor), 6, 6));
    assert!(b.end_look().unwrap().unwrap().accepted);
    feed(&b, 40, Some(150));
    b.with_core(|c| c.chunk_mut().confirmed = true); // merged at the checkpoint
    b.request_checkpoint().unwrap();
    assert!(b.status().starts_with("map saved"));
    feed(&b, 150, None); // driving on after the save
    let l = logs.lock().unwrap().clone();
    assert!(!l.iter().any(|m| m.contains("failed")), "{l:?}");
    assert!(!b.with_core(|c| c.chunk_mut().as_map(None).unwrap().submaps.is_empty()));
}

/// A full look of the explorer: turning in place at the scenario's first pose, one frame per 31 deg (a
/// keyframe each: view_deg 30), then one frame of driving on (the look is over).
fn full_look(sh: &SlamShadow, t0: f64, n_views: usize, full: bool) -> Pose3 {
    let s = seq();
    let [x, y, th] = s.odom[0];
    for k in 0..n_views {
        let mut a = args(
            s,
            0,
            [x, y, th + (31.0 * k as f64).to_radians()],
            0.0,
            Some(gray(160, 90, 0)),
            true,
        );
        a.t = t0 + k as f64;
        a.full_look = full;
        sh.step(a).unwrap();
    }
    let mut a = args(
        s,
        0,
        [x, y, th + (31.0 * n_views as f64).to_radians()],
        0.0,
        Some(gray(160, 90, 0)),
        true,
    );
    a.t = t0 + n_views as f64;
    sh.step(a).unwrap();
    [x, y, th]
}

fn full_look_refines(fix_off: Pose3, moves: bool) {
    let tmp = tmp_dir("full-look");
    let cfg = slam_cfg(&tmp);
    let mut a = shadow(&cfg, "run1", quiet());
    feed(&a, 0, None);
    a.save().unwrap();
    let (logs, log) = logger();
    let b = shadow(&cfg, "run2", log);
    let t_true = [1.0, -0.5, 20f64.to_radians()];
    let t_off = compose(t_true, [0.3, 0.0, 3f64.to_radians()]);
    let seen: Arc<Mutex<Vec<Vec<Rel>>>> = Arc::default();
    let s2 = seen.clone();
    b.with_core(|c| {
        c.chunk_mut().t = Some(t_off);
        c.chunk_mut().fixes = vec![t_off];
        c.chunk_mut().confirmed = true;
        c.hooks.locate = Some(Arc::new(move |look| {
            s2.lock()
                .unwrap()
                .push(look.views.iter().map(|v| v.rel).collect());
            let pose = compose(fix_off, compose(t_true, look.anchor));
            Ok(result(true, "ok", Some(pose), 6, 6))
        }));
    });
    full_look(&b, 100.0, 12, true);
    let seen = seen.lock().unwrap().clone();
    assert!(seen.len() == 1 && seen[0].len() == 12); // one fix, its views the look's keyframes
    for r in &seen[0] {
        let p = r.as_pose();
        assert!(p[0].abs() < 1e-9 && p[1].abs() < 1e-9 && matches!(r, Rel::Pose(_)));
    }
    let last = seen[0][11].as_pose()[2];
    assert!((wrap(last).to_degrees() - wrap((31.0f64 * 11.0).to_radians()).to_degrees()).abs() < 1e-6);
    let (t, fixes, confirmed) =
        b.with_core(|c| (c.chunk().t.unwrap(), c.chunk().fixes.len(), c.chunk().confirmed));
    let last_log = logs.lock().unwrap().last().unwrap().clone();
    if moves {
        assert!(fixes == 2 && confirmed);
        let want = [
            (t_off[0] + t_true[0]) / 2.0,
            (t_off[1] + t_true[1]) / 2.0,
            (t_off[2] + t_true[2]) / 2.0,
        ];
        assert!(close(t, want, 1e-6), "{t:?} {want:?}");
        assert!(
            last_log.contains("placement refined by 1 full look"),
            "{last_log}"
        );
    } else {
        assert!(
            close(t, t_off, 1e-9) && fixes == 1 && last_log.contains("not used"),
            "{last_log}"
        );
    }
}

#[test]
fn test_a_full_look_refines_the_placement_when_it_agrees_0() {
    full_look_refines([0.0; 3], true);
}

#[test]
fn test_a_full_look_refines_the_placement_when_it_agrees_1() {
    full_look_refines([2.0, 0.0, 0.0], false);
}

#[test]
fn test_a_short_look_or_an_unplaced_chunk_gives_no_fix() {
    let tmp = tmp_dir("short-look");
    let cfg = slam_cfg(&tmp);
    let mut a = shadow(&cfg, "run1", quiet());
    feed(&a, 0, None);
    a.save().unwrap();
    let b = shadow(&cfg, "run2", quiet());
    let calls = Arc::new(Mutex::new(0usize));
    let c2 = calls.clone();
    b.with_core(|c| {
        c.hooks.locate = Some(Arc::new(move |_| {
            *c2.lock().unwrap() += 1;
            Err("not expected".into())
        }))
    });
    full_look(&b, 100.0, 12, true); // not placed yet: nothing to refine
    b.with_core(|c| c.chunk_mut().t = Some([0.0; 3]));
    full_look(&b, 200.0, FIX_MIN_VIEWS - 1, true); // placed, but the look stopped early
    full_look(&b, 300.0, 12, false); // turning, not a full look
    assert_eq!(*calls.lock().unwrap(), 0);
}

#[test]
fn test_refine_agree() {
    let vote = [0.0; 3];
    assert_eq!(
        refine_agree(vote, Some([0.3, 0.1, 0.1]), Some([0.35, 0.05, 0.12])),
        (true, "ok".to_string())
    );
    assert!(!refine_agree(vote, Some([0.3, 0.1, 0.1]), Some([0.6, 0.1, 0.1])).0);
    assert!(
        !refine_agree(
            vote,
            Some([0.3, 0.1, 0.1]),
            Some([0.3, 0.1, 0.1 + 8f64.to_radians()])
        )
        .0
    );
    assert!(!refine_agree(vote, Some([1.2, 0.0, 0.0]), Some([1.25, 0.0, 0.0])).0);
    assert_eq!(
        refine_agree(vote, None, Some([0.0; 3])),
        (false, "no fit".to_string())
    );
}

#[test]
fn test_an_accepted_vote_is_refined_by_the_floor_scan_after_a_metre() {
    let tmp = tmp_dir("refine");
    let cfg = slam_cfg(&tmp);
    let s = seq();
    let mut a = shadow(&cfg, "run1", quiet());
    feed(&a, 0, None);
    a.save().unwrap();

    let t = [1.5, -0.4, 30f64.to_radians()]; // map <- odom2
    let odom2 = inverse(t);
    let out = tmp.join("run");
    let b = shadow_with(
        &cfg,
        "run2",
        quiet(),
        ShadowOptions {
            out_dir: Some(out.clone()),
            ..Default::default()
        },
    );
    let spins = &s.meta["spins"][0];
    let (s0, s1) = (
        spins[0].as_u64().unwrap() as usize,
        spins[1].as_u64().unwrap() as usize,
    );
    let anchor = compose(odom2, s.odom[s0]);
    let truth = compose(t, anchor);
    let vote = [truth[0] + 0.3, truth[1] - 0.18, truth[2] + 12f64.to_radians()];
    b.begin_look(anchor).unwrap();
    feed_off(&b, s0, Some(s1), odom2, true);
    set_votes(&b, result(true, "ok", Some(vote), 6, 6));
    assert!(b.end_look().unwrap().unwrap().accepted && b.with_core(|c| c.chunk().refine.is_some()));
    let t_vote = chunk_t(&b).unwrap();
    let mut i = s1;
    while b.with_core(|c| c.chunk().refine.is_some()) && i < s.len() {
        feed_off(&b, i, Some(i + 1), odom2, true);
        i += 1;
    }
    let driven: f64 = (s1 + 1..i)
        .map(|k| (s.odom[k][0] - s.odom[k - 1][0]).hypot(s.odom[k][1] - s.odom[k - 1][1]))
        .sum();
    assert!(
        b.with_core(|c| c.chunk().refine.is_none()) && (1.0..=3.0).contains(&driven),
        "{driven}"
    );
    assert!(b.status().starts_with("relocalised, refined"), "{}", b.status());
    assert!((t_vote[0] - t[0]).hypot(t_vote[1] - t[1]) > 0.3);
    let tb = chunk_t(&b).unwrap();
    assert!((tb[0] - t[0]).hypot(tb[1] - t[1]) < 0.05 && (tb[2] - t[2]).abs() < 1f64.to_radians());
    let r: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("slam/look_1/refine.json")).unwrap()).unwrap();
    assert!(r["used"].as_bool().unwrap() && r["look_submaps"].as_u64().unwrap() >= 1);
    assert!(r["driven_submaps"].as_u64().unwrap() > r["look_submaps"].as_u64().unwrap());
}

#[test]
fn test_only_confirmed_chunks_are_merged() {
    let tmp = tmp_dir("confirmed");
    let cfg = slam_cfg(&tmp);
    let s = seq();
    let mut a = shadow(&cfg, "run1", quiet());
    feed(&a, 0, None);
    a.save().unwrap();
    let n1 = n_submaps(&home_path(&tmp));
    let spins = &s.meta["spins"][0];
    let (s0, s1) = (
        spins[0].as_u64().unwrap() as usize,
        spins[1].as_u64().unwrap() as usize,
    );
    for trusted in [false, true] {
        let mut b = shadow(&cfg, "run2", quiet());
        set_votes(&b, result(true, "ok", Some(s.odom[s0]), 6, 6));
        b.with_core(|c| {
            c.hooks.refine_agree = Some(Arc::new(move |_, _, _| {
                (trusted, if trusted { "ok" } else { "disagree" }.to_string())
            }))
        });
        b.begin_look(s.odom[s0]).unwrap();
        feed(&b, s0, Some(s1));
        b.end_look().unwrap();
        feed(&b, s1, Some(s1 + 150));
        assert!(b.with_core(|c| c.chunk().refine.is_none()
            && c.chunk().t.is_some()
            && c.chunk().confirmed == trusted));
        let written = b.save().unwrap();
        let n = n_submaps(&home_path(&tmp));
        if trusted {
            assert!(n > n1 && written.contains(&home_path(&tmp)));
        } else {
            assert!(n == n1 && written.len() == 1 && written[0].display().to_string().contains(".unmerged-"));
            assert!(!mapstore::load(&written[0]).unwrap().meta["T"].is_null());
        }
    }
}

#[test]
fn test_a_failed_look_is_retried_while_driving() {
    let tmp = tmp_dir("retry");
    let cfg = slam_cfg(&tmp);
    let s = seq();
    let mut a = shadow(&cfg, "run1", quiet());
    feed(&a, 0, Some(200));
    a.save().unwrap();
    let b = shadow(&cfg, "run2", quiet());
    let calls: Arc<Mutex<Vec<Vec<Rel>>>> = Arc::default();
    let c2 = calls.clone();
    b.with_core(|c| {
        c.hooks.relocalisers.votes = Some(Arc::new(
            move |_: &PlaceDB, views: &[View], _: Option<&FloorCamera>| {
                let mut c = c2.lock().unwrap();
                c.push(views.iter().map(|v| v.rel).collect());
                let ok = c.len() == 3; // the look, a failed retry, then an accepted one
                Ok(if ok {
                    result(true, "ok", Some([1.0, 2.0, 0.5]), 6, 6)
                } else {
                    result(false, "1 agreeing views < 4", None, 6, 1)
                })
            },
        ))
    });
    b.begin_look(s.odom[0]).unwrap();
    feed(&b, 0, Some(30));
    b.end_look().unwrap();
    assert!(chunk_t(&b).is_none() && calls.lock().unwrap().len() == 1); // the look failed
    let mut i = 30;
    while i < s.len() {
        b.step(args(s, i, s.odom[i], 0.0, Some(gray(64, 36, 128)), true))
            .unwrap();
        if chunk_t(&b).is_some() {
            break;
        }
        i += 1;
    }
    assert!(calls.lock().unwrap().len() == 3 && b.status().starts_with("relocalised while driving"));
    let rel = calls.lock().unwrap()[2].clone();
    assert!(rel.len() == RETRY_VIEWS && close(rel[RETRY_VIEWS - 1].as_pose(), [0.0; 3], 1e-12)); // relative to the newest
    let (refine, confirmed, cum) = b.with_core(|c| {
        (
            c.chunk().refine.clone(),
            c.chunk().confirmed,
            *c.chunk().cum.last().unwrap(),
        )
    });
    assert!(refine.unwrap().retry && !confirmed && cum >= 2.0 * RETRY_M);
    type Fit = (Vec<usize>, Vec<usize>);
    let fits: Arc<Mutex<Vec<Fit>>> = Arc::default();
    let f2 = fits.clone();
    b.with_core(|c| {
        c.hooks.refine = Some(Arc::new(move |_, _, s1, s2| {
            f2.lock().unwrap().push((
                s1.iter().map(|s| s.index).collect(),
                s2.iter().map(|s| s.index).collect(),
            ))
        }))
    });
    let n = calls.lock().unwrap().len();
    feed(&b, i + 1, Some((i + 200).min(s.len())));
    assert_eq!(calls.lock().unwrap().len(), n); // placed: no more retries
                                                // the retry's two fits: independent (the stretch's two halves, the second with the drive)
    let fits = fits.lock().unwrap().clone();
    assert!(fits.len() == 1 && !fits[0].0.is_empty() && !fits[0].1.is_empty());
    assert!(!fits[0].0.iter().any(|k| fits[0].1.contains(k)));
    assert!(fits[0].0.iter().max() < fits[0].1.iter().min());
}

struct FakeWorker {
    calls: Arc<Mutex<Vec<String>>>,
}

impl Relocaliser for FakeWorker {
    fn relocalise(&mut self, views: &[View], extras: Extras, use_geo: bool) -> Result<Answer, String> {
        let mut c = self.calls.lock().unwrap();
        c.push(format!("{} {} {use_geo}", views.len(), extras.len()));
        if c.len() == 2 {
            return Err("relocalisation worker silent for 180 s".into());
        }
        Ok((
            result(false, "0 agreeing views < 2", None, 0, 0),
            None,
            Default::default(),
        ))
    }
    fn close(&mut self) {
        self.calls.lock().unwrap().push("closed".into());
    }
}

#[test]
fn test_with_reloc_process_the_worker_relocalises_and_a_failure_is_clean() {
    let tmp = tmp_dir("reloc-process");
    let cfg = slam_cfg(&tmp);
    let s = seq();
    let mut a = shadow(&cfg, "run1", quiet());
    feed(&a, 0, Some(200));
    a.save().unwrap();
    let calls: Arc<Mutex<Vec<String>>> = Arc::default();
    let paths: Arc<Mutex<Option<WorkerPaths>>> = Arc::default();
    let (c2, p2) = (calls.clone(), paths.clone());
    let mut o = ShadowOptions {
        reloc_process: true,
        ..Default::default()
    };
    o.hooks.reloc_worker = Some(Arc::new(move |p: WorkerPaths, _: Log| {
        *p2.lock().unwrap() = Some(p);
        Box::new(FakeWorker { calls: c2.clone() }) as Box<dyn Relocaliser>
    }));
    let mut b = shadow_with(&cfg, "run2", quiet(), o);
    assert_eq!(paths.lock().unwrap().as_ref().unwrap().map, Some(home_path(&tmp)));
    let mut r = None;
    for _ in 0..2 {
        b.begin_look(s.odom[0]).unwrap();
        for i in 0..30 {
            b.step(args(
                s,
                i,
                s.odom[i],
                0.3 * i as f64,
                Some(gray(64, 36, 128)),
                false,
            ))
            .unwrap();
        }
        r = b.end_look().unwrap();
        assert!(!r.as_ref().unwrap().accepted);
    }
    let c = calls.lock().unwrap().clone();
    assert!(c[0] != "0 0 false" && c[0].ends_with(" 0 false"), "{c:?}"); // views, no placed stretch
    assert!(r.unwrap().reason.starts_with("relocalisation worker silent"));
    assert!(b
        .status()
        .starts_with("not relocalised: relocalisation worker silent"));
    b.save().unwrap();
    assert_eq!(calls.lock().unwrap().last().unwrap(), "closed");
}

#[test]
fn test_the_camera_attitude_goes_with_keyframes_and_views_and_is_saved() {
    let tmp = tmp_dir("attitude");
    let mut cfg = slam_cfg(&tmp);
    cfg.slam.reloc = "geo".into();
    let s = seq();
    let mut a = shadow(&cfg, "run1", quiet());
    a.with_core(|c| c.xfeat = Some(Box::new(FakeXFeat(0))));
    let up = [0.01, -0.92, -0.39]; // ~23 deg down
    for i in 0..200 {
        let mut x = args(s, i, s.odom[i], 0.0, Some(gray(64, 36, 128)), true);
        x.up_c = Some(up);
        x.cam_offset = (0.057, 0.0);
        a.step(x).unwrap();
    }
    let atts = a.with_core(|c| c.chunk().db.atts.clone());
    let att = atts[0].unwrap();
    assert!(att[..3] == up && (att[3] - s.cam_h[0]).abs() < 1e-12 && att[4..] == [0.057, 0.0]);
    a.save().unwrap();
    let vocab = Arc::new(Vocabulary::load(&cfg.slam.vocab).unwrap());
    let saved = load_map(&home_path(&tmp), &vocab).unwrap().places.unwrap();
    assert_eq!(saved.atts, atts);

    let calls: Arc<Mutex<Vec<Vec<View>>>> = Arc::default();
    let c2 = calls.clone();
    let b = shadow(&cfg, "run2", quiet());
    b.with_core(|c| {
        c.xfeat = Some(Box::new(FakeXFeat(0)));
        c.hooks.relocalisers.geo = Some(Arc::new(
            move |_: &PlaceDB, v: &[View], _: Option<&FloorCamera>| {
                c2.lock().unwrap().push(v.to_vec());
                Ok(result(false, "no", None, 0, 0))
            },
        ));
    });
    b.begin_look(s.odom[0]).unwrap();
    for i in 0..30 {
        let mut x = args(s, i, s.odom[i], 0.3 * i as f64, Some(gray(64, 36, 128)), false);
        x.up_c = Some(up);
        b.step(x).unwrap();
    }
    b.end_look().unwrap();
    assert_eq!(calls.lock().unwrap().last().unwrap()[0].att.unwrap()[..3], up);
}

#[test]
fn test_geo_relocalisation_keeps_xfeat_features_and_uses_them() {
    let tmp = tmp_dir("geo");
    let mut cfg = slam_cfg(&tmp);
    cfg.slam.reloc = "geo".into();
    let s = seq();
    let (logs, log) = logger();
    let mut a = shadow(&cfg, "run1", log);
    assert!(
        a.with_core(|c| c.xfeat.is_none())
            && logs
                .lock()
                .unwrap()
                .iter()
                .any(|m| m.contains("ORB votes instead"))
    );
    a.with_core(|c| c.xfeat = Some(Box::new(FakeXFeat(0))));
    drive_images(&a, 0, 200, |_| 0.0, true);
    let n = a.with_core(|c| {
        assert!(c.chunk().db.len() > 3 && c.chunk().db.has_xfeat());
        c.chunk().db.len()
    });
    a.save().unwrap();
    let vocab = Arc::new(Vocabulary::load(&cfg.slam.vocab).unwrap());
    let saved = load_map(&home_path(&tmp), &vocab).unwrap().places.unwrap();
    assert!(saved.has_xfeat() && saved.len() == n);

    let calls: Arc<Mutex<Vec<(&'static str, Vec<View>)>>> = Arc::default();
    let (c2, c3) = (calls.clone(), calls.clone());
    let b = shadow(&cfg, "run2", quiet());
    b.with_core(|c| {
        c.xfeat = Some(Box::new(FakeXFeat(0)));
        c.hooks.relocalisers.geo = Some(Arc::new(
            move |_: &PlaceDB, v: &[View], _: Option<&FloorCamera>| {
                c2.lock().unwrap().push(("geo", v.to_vec()));
                Ok(result(false, "no", None, 0, 0))
            },
        ));
        c.hooks.relocalisers.votes = Some(Arc::new(
            move |_: &PlaceDB, v: &[View], _: Option<&FloorCamera>| {
                c3.lock().unwrap().push(("votes", v.to_vec()));
                Ok(result(false, "no", None, 0, 0))
            },
        ));
    });
    let look = |b: &SlamShadow| {
        b.begin_look(s.odom[0]).unwrap();
        for i in 0..30 {
            b.step(args(
                s,
                i,
                s.odom[i],
                0.3 * i as f64,
                Some(gray(64, 36, 128)),
                false,
            ))
            .unwrap();
        }
        b.end_look().unwrap();
    };
    look(&b);
    {
        let c = calls.lock().unwrap();
        let (kind, views) = c.last().unwrap();
        assert!(*kind == "geo" && views[0].xf.is_some() && views[0].att.is_none());
    }
    // an image saved before XFeat: the votes
    b.with_core(|c| {
        let mut m = (**c.saved.as_ref().unwrap()).clone();
        m.places.as_mut().unwrap().xfs[0] = None;
        c.saved = Some(Arc::new(m));
    });
    look(&b);
    assert_eq!(calls.lock().unwrap().last().unwrap().0, "votes");
}

#[test]
fn test_saved_images_follow_the_loop_corrections() {
    // Python replaces fe.corrections by a made-up correction; here a drifting run's own loop corrections
    let tmp = tmp_dir("images-follow");
    let s2 = scenario(0, 2, None, 0.01, 20000);
    let a = shadow(&slam_cfg(&tmp), "run1", quiet());
    for i in 0..s2.len() {
        a.step(args(&s2, i, s2.odom[i], 0.0, Some(gray(64, 36, 128)), true))
            .unwrap();
    }
    a.with_core(|c| {
        let ch = c.chunk_mut();
        assert!(ch.db.len() >= 2 && ch.kf_frames.len() == ch.db.len());
        let corr = ch.fe.corrections();
        assert!(corr.iter().any(|t| t[0].abs() + t[1].abs() > 0.01)); // loops closed: corrections
        let poses: Vec<Pose3> = ch.db.poses.clone();
        let kf = ch.kf_frames.clone();
        let m = ch.as_map(Some([0.0; 3])).unwrap();
        for k in 0..poses.len() {
            let want = compose(corr[kf[k] as usize], poses[k]);
            assert!(close(m.places.as_ref().unwrap().poses[k], want, 1e-9));
        }
    });
}

#[test]
fn test_not_relocalised_is_saved_apart() {
    let tmp = tmp_dir("apart");
    let cfg = slam_cfg(&tmp);
    let mut a = shadow(&cfg, "run1", quiet());
    feed(&a, 0, Some(200));
    a.save().unwrap();
    let n1 = n_submaps(&home_path(&tmp));
    let mut b = shadow(&cfg, "run2", quiet());
    b.begin_look([0.0; 3]).unwrap();
    set_votes(&b, result(false, "1 agreeing views < 4", None, 1, 1));
    b.end_look().unwrap();
    assert!(b.needs_reloc() && b.status().starts_with("not relocalised"));
    feed(&b, 0, Some(100));
    let written = b.save().unwrap();
    assert!(written.len() == 1 && written[0].display().to_string().contains(".unmerged-"));
    assert_eq!(n_submaps(&home_path(&tmp)), n1); // the home map untouched
}

fn rest(t0: f64, t1: f64) -> Vec<ImuSample> {
    arange(t0, t1, 0.01)
        .into_iter()
        .map(|t| ImuSample::new(t, [0.0; 3], [0.0, 0.0, 9.742]))
        .collect()
}

fn lift_samples(t0: f64) -> Vec<ImuSample> {
    let (dur, g, hz) = (4.0, 9.742, 100.0);
    arange(t0, t0 + dur, 1.0 / hz)
        .into_iter()
        .map(|t| {
            let z = g + 2.0 * (2.0 * std::f64::consts::PI * (t - t0) / dur * 2.0).sin();
            ImuSample::new(t, [0.0; 3], [0.0, 0.0, z])
        })
        .collect()
}

#[test]
fn test_a_handling_starts_a_new_chunk_to_relocalise() {
    let tmp = tmp_dir("handling");
    let mut a = shadow(&slam_cfg(&tmp), "run1", quiet());
    a.add_imu(&rest(0.0, 10.0));
    feed(&a, 0, Some(150));
    assert!(!a.needs_reloc());
    a.add_imu(&lift_samples(20.0));
    a.add_imu(&rest(24.0, 30.0));
    assert!(a.needs_reloc()); // before the worker processed it
    feed(&a, 150, Some(250));
    assert!(a.with_core(|c| c.chunks.len()) == 2 && a.has_reference(false) && a.needs_reloc());
    let written = a.save().unwrap();
    assert!(written.iter().any(|p| p.ends_with("flat.npz")));
    assert!(written
        .iter()
        .any(|p| p.display().to_string().contains(".unmerged-")));
}

#[test]
fn test_idle_frames_and_handling_before_any_drive_keep_the_first_run_the_map() {
    let tmp = tmp_dir("idle");
    let mut a = shadow(&slam_cfg(&tmp), "run1", quiet());
    feed_off(&a, 0, Some(50), [0.0; 3], false); // idle before START: not mapped
    assert_eq!(a.with_core(|c| c.chunk().frames), 0);
    a.add_imu(&rest(0.0, 10.0));
    a.add_imu(&lift_samples(20.0));
    a.add_imu(&rest(24.0, 30.0));
    assert!(!a.needs_reloc() && a.with_core(|c| c.chunks.len()) == 1 && chunk_t(&a) == Some([0.0; 3]));
    feed(&a, 50, Some(250));
    assert_eq!(a.save().unwrap(), vec![home_path(&tmp)]);
}

#[test]
fn test_place_keyframes_every_half_metre_and_every_view_while_turning() {
    assert!(place_keyframe(None, 0.0, 0.0, 0.0, 0.0, 30.0));
    let last = Some((0.0, 0.0, 0.0, 0.0));
    assert!(!place_keyframe(last, 1.0, 0.3, 0.0, 0.0, 30.0));
    assert!(place_keyframe(last, 1.0, 0.5, 0.0, 0.0, 30.0));
    assert!(place_keyframe(last, 1.0, 0.0, 0.0, 31f64.to_radians(), 30.0));
    assert!(!place_keyframe(last, 0.1, 0.0, 0.0, 31f64.to_radians(), 30.0));
    // a 380 deg spin at 0.4 rad/s seen at 7.5 Hz: ~12-13 keyframes
    let (mut n, mut last) = (0, None);
    for k in 0..((380f64.to_radians() / 0.4 * 7.5) as usize) {
        let t = k as f64 / 7.5;
        let cam = 0.4 * t;
        if place_keyframe(last, t, 0.0, 0.0, cam, 30.0) {
            n += 1;
            last = Some((t, 0.0, 0.0, cam));
        }
    }
    assert!((12..=14).contains(&n), "{n}");
}

#[test]
fn test_reference_has_every_located_chunk_and_inspection_files() {
    use navette_runtime::slam::places::Entry;
    let tmp = tmp_dir("reference");
    let s = seq();
    let out = tmp.join("run");
    let mut sh = shadow_with(
        &slam_cfg(&tmp),
        "run1",
        quiet(),
        ShadowOptions {
            out_dir: Some(out.clone()),
            ..Default::default()
        },
    );
    let mut rng = navette_runtime::numpy::Generator::new(0);
    let d: Vec<[u8; 32]> = rng
        .integers(0, 256, 320)
        .chunks(32)
        .map(|c| {
            c.iter()
                .map(|&v| v as u8)
                .collect::<Vec<u8>>()
                .try_into()
                .unwrap()
        })
        .collect();
    let add_image = |sh: &SlamShadow, tag: f64| {
        let d = d.clone();
        sh.with_core(move |c| {
            let ch = c.chunk_mut();
            let mut e = Entry::new([1.0, 0.0, 0.0], vec![[0.0f32; 2]; 10], d);
            e.tag = tag;
            ch.db.add(e);
            let f = ch.frames as i64 - 1;
            ch.kf_frames.push(f); // as _step: every image with its front-end frame
        });
    };
    feed(&sh, 0, Some(60));
    add_image(&sh, 5.0);
    let lift = |sh: &SlamShadow, t0: f64| {
        sh.add_imu(&rest(t0, t0 + 10.0));
        sh.add_imu(&lift_samples(t0 + 10.0));
        sh.add_imu(&rest(t0 + 14.0, t0 + 20.0));
    };
    lift(&sh, 100.0);
    assert!(sh.needs_reloc());
    feed(&sh, 60, Some(61)); // the worker's next step ends chunk 0
    assert!(sh.with_core(|c| c.chunks.len() == 2 && c.reference().len() == 1));
    let t1 = [0.5, 0.0, std::f64::consts::FRAC_PI_2];
    sh.begin_look([0.0; 3]).unwrap();
    for k in 0..3 {
        let mut a = args(
            s,
            0,
            [0.0, 0.0, (40.0 * k as f64).to_radians()],
            0.0,
            Some(gray(64, 36, 128)),
            true,
        );
        a.t = 200.0 + k as f64;
        sh.step(a).unwrap();
    }
    let mut r = result(true, "ok", Some(t1), 1, 1);
    r.entries = vec![0];
    r.all_votes = vec![Vote {
        x: 0.5,
        y: 0.0,
        theta: std::f64::consts::FRAC_PI_2,
        weight: 40.0,
        entry: 0,
        view: 1,
    }];
    set_votes(&sh, r);
    assert!(sh.end_look().unwrap().unwrap().accepted && close(chunk_t(&sh).unwrap(), t1, 1e-9));
    let look = out.join("slam").join("look_1");
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(look.join("votes.json")).unwrap()).unwrap();
    let n_jpg = std::fs::read_dir(&look)
        .unwrap()
        .filter(|e| {
            e.as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with("view_")
        })
        .count();
    assert!(n_jpg == 3 && v["accepted"].as_bool().unwrap() && v["votes"][0]["entry_tag"] == 5.0);
    feed(&sh, 61, Some(120));
    add_image(&sh, 7.0);
    lift(&sh, 300.0);
    feed(&sh, 120, Some(121));
    let (n, r) = sh.with_core(|c| (c.chunks.len(), c.reference()));
    let mut tags = r.tags.clone();
    tags.sort_by(f64::total_cmp);
    assert!(n == 3 && r.len() == 2 && tags == [5.0, 7.0]);
    assert!(close(r.poses[1], [0.5, 1.0, std::f64::consts::FRAC_PI_2], 1e-9)); // chunk 1's (1, 0, 0) moved by T1
    sh.save().unwrap();
    let metas: Vec<serde_json::Value> = (0..3)
        .map(|k| {
            mapstore::load(out.join("slam").join(format!("chunk_{k}.npz")))
                .unwrap()
                .meta
        })
        .collect();
    assert_eq!(metas[0]["T"], serde_json::json!([0.0, 0.0, 0.0]));
    let m1: Vec<f64> = metas[1]["T"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    assert!(close([m1[0], m1[1], m1[2]], t1, 1e-9) && metas[2]["T"].is_null());
}

// ------------------------------------------------------------------ the loop with [slam] on

type GoalSteps = Arc<Mutex<Vec<Arc<Mutex<Vec<bool>>>>>>;

/// test_a_goto_navigator_has_its_goal_from_its_first_step's GoalNavigator: a FakeNavigator with a goal.
struct GoalNavigator {
    nav: FakeNavigator,
    goal: Option<(f64, f64, f64)>,
    goal_at_step: Arc<Mutex<Vec<bool>>>,
}

impl GoalNavigator {
    fn new(nav: FakeNavigator, all: &GoalSteps) -> Self {
        let goal_at_step: Arc<Mutex<Vec<bool>>> = Arc::default();
        all.lock().unwrap().push(goal_at_step.clone());
        Self {
            nav,
            goal: None,
            goal_at_step,
        }
    }
}

impl Nav for GoalNavigator {
    fn step(
        &mut self,
        t: f64,
        dt: f64,
        pose: [f64; 3],
        scan: &navette_core::scan::Scan,
        cam_h: f64,
        a: f64,
        v: f64,
        w: f64,
        v_prev: f64,
    ) -> navette_runtime::nav_loop::NavOut {
        self.goal_at_step.lock().unwrap().push(self.goal.is_some());
        self.nav.step(t, dt, pose, scan, cam_h, a, v, w, v_prev)
    }
    fn observe(&mut self, t: f64, pose: [f64; 3], scan: &navette_core::scan::Scan, cam_h: f64) {
        self.nav.observe(t, pose, scan, cam_h)
    }
    fn set_request(&mut self, v: f64, w: f64, t: f64) {
        self.nav.set_request(v, w, t)
    }
    fn set_goal(&mut self, x: f64, y: f64, theta: f64) {
        self.goal = Some((x, y, theta));
    }
    fn goal_state(&self) -> String {
        "going".into()
    }
    fn grid(&self) -> Option<&navette_core::occupancy_grid::OccupancyGrid> {
        self.nav.grid()
    }
    fn frontier(&self) -> Option<&[[f64; 2]]> {
        self.nav.frontier()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

type NavRecords = Arc<Mutex<Vec<Arc<Mutex<navette_runtime::testing::fakes::NavRecord>>>>>;

struct LoopRun {
    world: FakeWorld,
    navs: NavRecords,
    logs: Logs,
    page: Arc<Mutex<Option<Page>>>,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl LoopRun {
    fn new(
        cfg: Config,
        out: &Path,
        slam: Arc<Mutex<Box<dyn Slam>>>,
        logs: Logs,
        start_s: Option<f64>,
    ) -> Self {
        Self::with(cfg, out, slam, logs, start_s, None)
    }

    /// goals: GoalNavigator navigators, each recording there whether it had its goal at each step.
    fn with(
        cfg: Config,
        out: &Path,
        slam: Arc<Mutex<Box<dyn Slam>>>,
        logs: Logs,
        start_s: Option<f64>,
        goals: Option<GoalSteps>,
    ) -> Self {
        let world = FakeWorld::realtime(Some(3.0), None, (0.0, 0.0, 0.0));
        let fake = FakeRobot::new(&world, CameraOptions::default());
        let mut fake = fake;
        if let Some(s) = start_s {
            // the base takes a while to get ready: STARTING for start_s
            fake.base = Some(Arc::new(FakeBase::with(&world, 0.5, s, false, 1.0, 1.0, true)));
        }
        let mut robot = fake.robot();
        let navs: NavRecords = Arc::default();
        let page: Arc<Mutex<Option<Page>>> = Arc::default();
        let stop = Arc::new(AtomicBool::new(false));
        let goals2 = goals;
        let (navs2, logs2, page2, stop2, out2) = (
            navs.clone(),
            logs.clone(),
            page.clone(),
            stop.clone(),
            out.to_path_buf(),
        );
        let thread = thread::spawn(move || {
            let _keep = fake;
            let make_navigator = Box::new(move |odometry: bool, _b: &str| {
                let nav = FakeNavigator::new(odometry, 0.3, 1.0);
                navs2.lock().unwrap().push(nav.record.clone());
                match &goals2 {
                    Some(g) => Box::new(GoalNavigator::new(nav, g)) as Box<dyn Nav>,
                    None => Box::new(nav) as Box<dyn Nav>,
                }
            });
            let args = RunArgs {
                on_page: Some(Box::new(move |ctrl, status, joystick| {
                    *page2.lock().unwrap() = Some(Page {
                        ctrl,
                        status,
                        joystick,
                    });
                })),
                log: Arc::new(move |m: &str| logs2.lock().unwrap().push(m.to_owned())),
                slam: Some(slam),
                ..Default::default()
            };
            nav_loop::run(
                &mut robot,
                &cfg,
                &out2,
                &stop2,
                make_navigator,
                Box::new(FakeUpFilter::make),
                args,
            )
            .expect("the loop");
        });
        let r = Self {
            world,
            navs,
            logs,
            page,
            stop,
            thread: Some(thread),
        };
        r.wait(
            || r.page.lock().unwrap().is_some() && r.steps(0) > 0,
            "the first step",
            5.0,
        );
        r
    }
    fn ctrl(&self) -> Arc<Controller> {
        self.page.lock().unwrap().as_ref().unwrap().ctrl.clone()
    }
    fn control(&self, c: Control) -> bool {
        self.page.lock().unwrap().as_ref().unwrap().control(c).ok
    }
    fn steps(&self, i: usize) -> usize {
        let n = self.navs.lock().unwrap();
        n.get(i).map_or(0, |r| r.lock().unwrap().steps.len())
    }
    fn alive(&self) -> bool {
        self.thread.as_ref().is_some_and(|t| !t.is_finished())
    }
    fn wait(&self, cond: impl Fn() -> bool, what: &str, timeout_s: f64) {
        let t_end = Instant::now() + Duration::from_secs_f64(timeout_s);
        while !cond() {
            assert!(
                Instant::now() < t_end && self.alive(),
                "waiting for {what}: {:?}",
                self.logs.lock().unwrap()
            );
            thread::sleep(Duration::from_millis(20));
        }
    }
    fn end(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let t_end = Instant::now() + Duration::from_secs(8);
        while self.alive() && Instant::now() < t_end {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!self.alive());
        self.thread.take().unwrap().join().expect("the loop");
    }
}

fn loop_cfg(tmp: &Path) -> Config {
    let mut cfg = fake_config();
    cfg.slam.enabled = true;
    cfg.slam.maps_dir = tmp.join("maps").display().to_string();
    cfg
}

fn threaded(cfg: &Config, log: Log) -> (Arc<Mutex<Box<dyn Slam>>>, navette_runtime::slam::live::SharedLive) {
    let o = ShadowOptions {
        run: "run".into(),
        threaded: true,
        ..Default::default()
    };
    let sh = SlamShadow::new(cfg, "flat", log, o).unwrap();
    let live = sh.live_shared();
    (Arc::new(Mutex::new(Box::new(sh) as Box<dyn Slam>)), live)
}

#[test]
fn test_the_loop_with_slam_on_saves_a_map() {
    let tmp = tmp_dir("loop-slam");
    let cfg = loop_cfg(&tmp);
    let (logs, log) = logger();
    let (sh, live) = threaded(&cfg, log);
    let out = tmp.join("run");
    std::fs::create_dir_all(&out).unwrap();
    let mut r = LoopRun::new(cfg, &out, sh, logs.clone(), None);
    r.ctrl().start();
    r.wait(
        || r.ctrl().state() == CtrlState::Driving && r.world.x() > 1.0,
        "driving 1 m",
        20.0,
    );
    r.end();
    assert!(home_path(&tmp).exists(), "{:?}", logs.lock().unwrap());
    assert!(logs.lock().unwrap().iter().any(|m| m.contains("slam: saved")));
    assert_eq!(live.lock().unwrap().n_chunks, 1);
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("meta.json")).unwrap()).unwrap();
    assert!(meta["args"]["behaviour"].is_string());
}

#[test]
fn test_the_relocalise_mode_turns_relocalises_and_stops() {
    let tmp = tmp_dir("reloc-mode");
    let mut cfg = loop_cfg(&tmp);
    cfg.slam.look_deg = 60.0;
    let (logs, log) = logger();
    let (sh, _) = threaded(&cfg, log);
    let out = tmp.join("run");
    std::fs::create_dir_all(&out).unwrap();
    let mut r = LoopRun::new(cfg, &out, sh, logs.clone(), None);
    let modes = r
        .page
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .status
        .lock()
        .unwrap()
        .modes
        .clone();
    assert_eq!(modes, ["explore", "relocalise", "goto", "teleop"]);
    assert!(r.control(Control::Start {
        mode: Some("relocalise".into())
    }));
    r.wait(
        || r.ctrl().state() == CtrlState::Idle && !r.ctrl().reason().is_empty(),
        "the stop",
        20.0,
    );
    assert!(r.ctrl().reason() == "exploration finished" && r.world.x() < 0.05);
    assert!(logs
        .lock()
        .unwrap()
        .iter()
        .any(|m| m.contains("relocalisation: no reference") || m.contains("slam:")));
    r.end();
    let (_, rows) = read_csv(&out.join("steps.csv"));
    let modes: std::collections::BTreeSet<&str> = rows
        .iter()
        .filter(|r| r["ctrl"] != "IDLE")
        .map(|r| r["mode"].as_str())
        .collect();
    assert_eq!(modes, ["relocalise"].into());
}

#[test]
fn test_the_loop_with_slam_live_moves_the_pose_with_a_correction() {
    use navette_runtime::slam::live::Correction;
    let tmp = tmp_dir("loop-live");
    let mut cfg = loop_cfg(&tmp);
    cfg.slam.live = true;
    let (logs, log) = logger();
    let (sh, live) = threaded(&cfg, log);
    let out = tmp.join("run");
    std::fs::create_dir_all(&out).unwrap();
    let mut r = LoopRun::new(cfg, &out, sh, logs.clone(), None);
    r.ctrl().start();
    r.wait(
        || r.ctrl().state() == CtrlState::Driving && r.world.x() > 0.5,
        "driving",
        20.0,
    );
    // as the worker publishes it
    live.lock().unwrap().correction = Some(Arc::new(Correction::new(
        Some(0),
        1,
        vec![0.0],
        vec![[0.0, 2.0, 0.0]],
    )));
    r.wait(
        || logs.lock().unwrap().iter().any(|m| m.contains("slam live")),
        "the correction",
        5.0,
    );
    let last = r.navs.lock().unwrap().len() - 1;
    let n = r.steps(last);
    r.wait(|| r.steps(last) >= n + 3, "steps", 5.0);
    r.end();
    let rec = r.navs.lock().unwrap()[last].clone();
    let ys: Vec<f64> = rec.lock().unwrap().steps.iter().map(|s| s.pose[1]).collect();
    assert!(
        ys[0].abs() < 1e-6 && (ys.last().unwrap() - 2.0).abs() < 1e-6,
        "{ys:?}"
    ); // the corrected pose: y + 2 m
}

#[test]
fn test_a_misplaced_run_is_not_merged_and_does_not_trim() {
    let tmp = tmp_dir("misplaced");
    let cfg = slam_cfg(&tmp);
    let path = home_path(&tmp);
    let mut a = shadow(&cfg, "run1", quiet());
    feed(&a, 0, None);
    a.save().unwrap();
    let n1 = n_submaps(&path);
    let run1 = std::fs::read(&path).unwrap();
    let (logs, log) = logger();
    let b = shadow(&cfg, "run2", log.clone());
    b.with_core(|c| {
        c.chunk_mut().t = Some([1.0, 0.0, 20f64.to_radians()]);
        c.chunk_mut().confirmed = true;
    });
    feed(&b, 0, None);
    b.request_checkpoint().unwrap();
    let runs = sub_runs(&path);
    let count = |r: &str| runs.iter().filter(|x| *x == r).count();
    assert!(count("run2") < n1 / 2 && count("run1") == n1); // nothing of run1 trimmed
    assert!(logs
        .lock()
        .unwrap()
        .iter()
        .any(|x| x.contains("disagree with the saved map")));
    std::fs::write(&path, run1).unwrap(); // the control: the same run well placed
    let c = shadow(&cfg, "run2", log);
    c.with_core(|c| {
        c.chunk_mut().t = Some([0.0; 3]);
        c.chunk_mut().confirmed = true;
    });
    feed(&c, 0, None);
    c.request_checkpoint().unwrap();
    assert_eq!(sub_runs(&path).iter().filter(|x| *x == "run2").count(), n1);
}

/// (grey-ish, orange-ish) pixel masks of the page picture (JPEG's chroma subsampling washes 2 px dots out:
/// loose tests), and its width and height.
fn colours(jpg: &[u8]) -> (Vec<bool>, Vec<bool>, usize, usize) {
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let o = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(jpg), o);
    let px = dec.decode().expect("a JPEG");
    let (w, h) = dec.dimensions().unwrap();
    let (mut grey, mut orange) = (Vec::new(), Vec::new());
    for p in px.chunks(3) {
        let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
        grey.push(r < 215 && (r - b).abs() < 25 && (r - g).abs() < 25);
        orange.push(r - b > 50 && r > 150);
    }
    (grey, orange, w, h)
}

#[test]
#[ignore = "needs navette_vision::draw (re-vision-a, in progress)"]
fn test_the_page_picture_shows_the_stretch_on_the_saved_map() {
    let tmp = tmp_dir("picture");
    let cfg = slam_cfg(&tmp);
    let s = seq();
    let mut a = shadow(&cfg, "run1", quiet());
    feed(&a, 0, Some(200));
    assert!(a.view_jpg().is_some()); // a new home: the chunk is the map
    a.save().unwrap();
    let b = shadow(&cfg, "run2", quiet());
    feed_off(&b, 0, Some(1), [0.0; 3], false);
    b.with_core(|c| c.update_view());
    let count = |m: &[bool]| m.iter().filter(|x| **x).count();
    let (map_only, orange, w, h) = colours(&b.view_jpg().unwrap());
    assert!(count(&map_only) > 100 && count(&orange) < 10); // not placed: the saved map only
    set_votes(&b, result(true, "ok", Some(s.odom[0]), 6, 6));
    b.begin_look(s.odom[0]).unwrap();
    feed(&b, 0, Some(200));
    b.end_look().unwrap();
    b.with_core(|c| c.update_view());
    let (_, orange, w2, h2) = colours(&b.view_jpg().unwrap());
    assert!(count(&orange) > 100 && (w, h) == (w2, h2));
    // orange within ~3 px of the saved map's walls (drawn over them): a 7x7 dilation
    let near = |i: usize| {
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        (-3..=3).any(|dy| {
            (-3..=3).any(|dx| {
                let (u, v) = (x + dx, y + dy);
                u >= 0
                    && v >= 0
                    && (u as usize) < w
                    && (v as usize) < h
                    && map_only[v as usize * w + u as usize]
            })
        })
    };
    let n_near = (0..orange.len()).filter(|&i| orange[i] && near(i)).count();
    assert!(n_near as f64 > 0.7 * count(&orange) as f64);
}

#[test]
#[ignore = "needs navette_vision::draw (re-vision-a, in progress)"]
fn test_the_saved_map_is_drawn_at_launch() {
    let tmp = tmp_dir("launch-view");
    let cfg = slam_cfg(&tmp);
    let mut a = shadow(&cfg, "run1", quiet());
    feed(&a, 0, Some(200));
    a.save().unwrap();
    let b = shadow(&cfg, "run2", quiet()); // no frame fed: launched, idle
    assert!(b.view_jpg().is_some() && b.view_frame().is_some());
    let other = SlamShadow::new(&cfg, "other", quiet(), ShadowOptions::default()).unwrap();
    assert!(other.view_jpg().is_none()); // new map: nothing to show yet
}

#[test]
#[ignore = "needs navette_vision::draw (re-vision-a, in progress)"]
fn test_the_picture_grows_to_show_a_chunk_off_the_saved_map() {
    use navette_runtime::slam::view::{SlamView, ORANGE, ROBOT};
    let mut v = SlamView::new(vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]);
    let chunk = [[8.0, 9.0], [9.0, 9.0], [9.0, 10.0]]; // 7 m away: a misplaced stretch
    let img = v.draw(Some(&chunk), Some([9.5, 9.5, 0.0]), "", "", None);
    let px = |c: [u8; 3]| img.data.chunks(3).filter(|p| *p == c).count();
    assert!(px(ORANGE) >= 3 * 4 && px(ROBOT) > 0);
    assert!(img.w.max(img.h) <= 480 + 40 + 1); // still the page's size: the scale changed
    let inside = v.draw(Some(&[[1.0, 1.0]]), Some([1.0, 1.0, 0.0]), "", "", None); // back inside: the frame is kept
    assert!(inside.w == img.w && inside.h == img.h);
}

/// The SLAM shadow's side of RelocLook (test_reloc_look_turns_then_hands_over's `Shadow`).
struct LookShadow {
    relocalising: Arc<AtomicBool>,
    calls: Arc<Mutex<Vec<String>>>,
}

impl Slam for LookShadow {
    fn chunk_id(&self) -> u64 {
        0
    }
    fn request_checkpoint(&mut self) {}
    fn add_imu(&mut self, _: &[ImuSample]) {}
    fn set_moving(&mut self, _: bool, _: f64) {}
    fn needs_reloc(&self) -> bool {
        true
    }
    fn relocalising(&self) -> bool {
        self.relocalising.load(Ordering::SeqCst)
    }
    fn mark_stuck(&mut self, _: f64) {}
    fn step(
        &mut self,
        _: f64,
        _: (f64, f64, f64),
        _: &navette_core::scan::Scan,
        _: f64,
        _: f64,
        _: Option<(usize, usize, Vec<u8>)>,
        _: bool,
        _: [f64; 3],
        _: (f64, f64),
        _: bool,
    ) {
    }
    fn status(&self) -> String {
        String::new()
    }
    fn view_jpg(&self) -> Option<Arc<Vec<u8>>> {
        None
    }
    fn view_frame(&self) -> Option<serde_json::Value> {
        None
    }
    fn goal(&self) -> Option<Pose3> {
        None
    }
    fn set_goal(&mut self, _: Option<Pose3>) {}
    fn save(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn chunk_placement(&self) -> Option<Pose3> {
        None
    }
    fn chunk_correction(&self) -> Option<Pose3> {
        None
    }
    fn prior_points(&self) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
        (Vec::new(), Vec::new())
    }
    fn begin_look(&mut self, pose: Pose3) {
        self.calls.lock().unwrap().push(format!("begin {pose:?}"));
    }
    fn request_end_look(&mut self) {
        // the relocalisation takes time: the wrapper holds meanwhile
        self.relocalising.store(true, Ordering::SeqCst);
        self.calls.lock().unwrap().push("end".into());
    }
    fn make_live(&mut self) -> Box<dyn navette_runtime::slam::SlamLive> {
        unreachable!()
    }
}

#[test]
fn test_reloc_look_turns_then_hands_over() {
    use navette_runtime::slam::RelocLook;
    let tmp = tmp_dir("reloc-look");
    let cfg = slam_cfg(&tmp);
    let driving = Arc::new(AtomicBool::new(false));
    let relocalising = Arc::new(AtomicBool::new(false));
    let calls: Arc<Mutex<Vec<String>>> = Arc::default();
    let sh: Arc<Mutex<Box<dyn Slam>>> = Arc::new(Mutex::new(Box::new(LookShadow {
        relocalising: relocalising.clone(),
        calls: calls.clone(),
    })));
    let nav = FakeNavigator::new(true, 0.1, 0.0);
    let rec = nav.record.clone();
    let d2 = driving.clone();
    let mut look = RelocLook::new(
        Box::new(nav),
        sh,
        &cfg.slam,
        Box::new(move || d2.load(Ordering::SeqCst)),
        false,
    );
    let scan = seq().scan(0);
    let out = look.step(0.0, 0.1, [0.0, 0.0, 0.0], &scan, 0.3, 0.0, 0.0, 0.0, 0.0);
    assert!((out.v, out.w, out.state.as_str()) == (0.0, 0.0, "RELOC") && calls.lock().unwrap().is_empty()); // standing up: hold
    driving.store(true, Ordering::SeqCst);
    let (mut th, mut t, mut n) = (0.3, 1.0, 0usize);
    while !look.done {
        let out = look.step(t, 0.1, [0.0, 0.0, th], &scan, 0.3, 0.0, 0.0, 0.0, 0.0);
        if !look.done {
            assert!(out.w == cfg.slam.look_w && out.v == 0.0);
        }
        th += 0.04;
        t += 0.1;
        n += 1;
    }
    assert_eq!(*calls.lock().unwrap(), ["begin [0.0, 0.0, 0.3]", "end"]); // relocalising in the worker
    let out = look.step(t, 0.1, [0.0, 0.0, th], &scan, 0.3, 0.0, 0.0, 0.0, 0.0);
    assert!(
        (out.v, out.w, out.state.as_str()) == (0.0, 0.0, "RELOC") && rec.lock().unwrap().steps.is_empty()
    ); // holds
    relocalising.store(false, Ordering::SeqCst);
    assert!((n as f64 * 0.04 - cfg.slam.look_deg.to_radians()).abs() < 0.1);
    assert!(rec.lock().unwrap().observed.len() + 1 >= n && rec.lock().unwrap().steps.is_empty());
    look.step(t, 0.1, [0.0, 0.0, th], &scan, 0.3, 0.0, 0.0, 0.0, 0.0);
    assert_eq!(rec.lock().unwrap().steps.len(), 1); // the navigator drives now
}

#[test]
fn test_a_goto_navigator_has_its_goal_from_its_first_step() {
    let tmp = tmp_dir("goto-goal");
    let cfg = loop_cfg(&tmp);
    let (logs, log) = logger();
    let (sh, _) = threaded(&cfg, log); // no saved map: placed (T = 0)
    let out = tmp.join("run");
    std::fs::create_dir_all(&out).unwrap();
    let goals: GoalSteps = Arc::default();
    let mut r = LoopRun::with(cfg, &out, sh, logs, Some(1.0), Some(goals.clone()));
    assert!(r.control(Control::Goal {
        x: 2.0,
        y: 0.0,
        theta: 0.0
    }));
    assert!(r.control(Control::Start {
        mode: Some("goto".into())
    }));
    r.wait(
        || {
            r.ctrl().state() == CtrlState::Driving
                && r.navs.lock().unwrap().len() > 1
                && r.steps(r.navs.lock().unwrap().len() - 1) > 5
        },
        "the goto navigator driving",
        20.0,
    );
    r.end();
    let g = goals.lock().unwrap().last().unwrap().lock().unwrap().clone();
    assert!(
        !g.is_empty() && g.iter().all(|x| *x),
        "{:?}",
        &g[..g.len().min(10)]
    );
}
