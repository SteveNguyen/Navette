//! Port of tests/test_keyframes.py: keyframe recording (record = keyframes): the selector and the loop calling
//! Camera::save.
//!
//! Not ported (not in the Rust runtime): the Reachy camera's save, disk guard and writer thread
//! (test_reachy_camera_saves_kept_frames_with_their_arrival_time,
//! test_reachy_camera_stops_saving_when_the_disk_is_nearly_full, test_a_slow_disk_never_blocks_the_loop,
//! test_reachy_camera_checks_the_disk_at_start: the Reachy adapter, python/navette/robots), cli.close_robot's
//! deadline (test_a_hanging_robot_shutdown_is_cut_with_the_stacks_in_the_log: the embedding daemon owns the
//! process), and the argparse command line with cli.recorded_keyframes_only
//! (test_record_option_and_the_replay_skips_a_keyframes_run: runtime::Options has `record`, there is no
//! command line).

mod helpers;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use helpers::{approx, approx_abs, arange, fake_config, tmp_dir};
use navette_runtime::controller::{Controller, CtrlState};
use navette_runtime::keyframes::{heading_diff_deg, KeyframeSelector};
use navette_runtime::nav_loop::{self, Nav, RunArgs};
use navette_runtime::testing::fakes::{
    CameraOptions, FakeNavigator, FakeRobot, FakeUpFilter, FakeWorld, NavRecord,
};

/// Times of the frames sel keeps between t0 and t1 at hz, pose_at(t) -> (x, y, heading rad).
fn drive(
    sel: &mut KeyframeSelector,
    t0: f64,
    t1: f64,
    hz: f64,
    pose_at: impl Fn(f64) -> [f64; 3],
) -> Vec<f64> {
    arange(t0, t1, 1.0 / hz)
        .into_iter()
        .filter(|&t| sel.want(t, pose_at(t)))
        .collect()
}

fn diff(v: &[f64]) -> Vec<f64> {
    v.windows(2).map(|p| p[1] - p[0]).collect()
}

#[test]
fn test_heading_diff_wraps() {
    assert!(approx(heading_diff_deg(10.0, 350.0), 20.0));
    assert!(approx(heading_diff_deg(350.0, 10.0), -20.0));
}

#[test]
fn test_straight_drive_keeps_a_frame_every_half_metre() {
    let mut sel = KeyframeSelector::default();
    let kept = drive(&mut sel, 0.0, 20.0, 8.0, |t| [0.15 * t, 0.0, 0.0]); // 3 m at 0.15 m/s
    assert_eq!(kept[0], 0.0); // the first frame
    let gaps = diff(&kept.iter().map(|t| 0.15 * t).collect::<Vec<_>>());
    // 0, 0.51, ..., 2.53 m (the next one would be past 3 m)
    assert!(
        kept.len() == 6 && gaps.iter().all(|g| (0.5..0.5 + 0.15 / 8.0 + 1e-9).contains(g)),
        "{kept:?}"
    );
    assert_eq!(sel.n, kept.len() as u64);
}

#[test]
fn test_no_frame_while_turning_in_place_then_one_after_the_turn() {
    let mut sel = KeyframeSelector::default();
    assert!(sel.want(0.0, [0.0, 0.0, 0.0]));
    // in-place turn of 90 deg at 25 deg/s: nothing kept, although the heading changed by > 20 deg
    let turn = drive(&mut sel, 0.125, 3.6, 8.0, |t| [0.0, 0.0, (25.0 * t).to_radians()]);
    assert!(turn.is_empty());
    // stopped at 90 deg: the first still frame is kept (turned 90 deg since the last kept), then none
    let still = drive(&mut sel, 3.6, 6.0, 8.0, |_| [0.0, 0.0, 90f64.to_radians()]);
    assert!(still.len() == 1 && approx(still[0], 3.725), "{still:?}");
}

#[test]
fn test_slow_arc_is_kept_and_the_gap_is_respected() {
    let mut sel = KeyframeSelector::default();
    // an arc at 5 deg/s (below the 10 deg/s limit): kept on the heading change every 20 deg = 4 s
    let kept = drive(&mut sel, 0.0, 13.0, 8.0, |t| [0.0, 0.0, (5.0 * t).to_radians()]);
    assert!(
        kept.len() == 4 && diff(&kept).iter().all(|&d| approx_abs(d, 4.0, 0.13)),
        "{kept:?}"
    );
    // big jumps of pose between frames: still at most one frame per 1.5 s
    let mut sel = KeyframeSelector::default();
    let kept = drive(&mut sel, 0.0, 6.0, 8.0, |t| [t, 0.0, 0.0]);
    assert!(diff(&kept).iter().all(|&d| approx_abs(d, 1.5, 0.13)), "{kept:?}");
}

#[test]
fn test_same_time_twice_is_not_kept() {
    let mut sel = KeyframeSelector::default();
    assert!(sel.want(1.0, [0.0, 0.0, 0.0]));
    assert!(!sel.want(1.0, [5.0, 0.0, 0.0]));
}

/// nav_loop::run on a FakeRobot in a thread (test_runtime_loop.Run, with the keyframes argument).
struct Run {
    fake: FakeRobot,
    navs: Arc<Mutex<Vec<Arc<Mutex<NavRecord>>>>>,
    ctrl: Arc<Mutex<Option<Arc<Controller>>>>,
    logs: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
    out: std::path::PathBuf,
}

impl Run {
    fn new(world: &FakeWorld, keyframes: Option<KeyframeSelector>, v: f64, stop_m: f64) -> Self {
        let fake = FakeRobot::new(world, CameraOptions::default());
        let out = tmp_dir("keyframes");
        let navs: Arc<Mutex<Vec<Arc<Mutex<NavRecord>>>>> = Arc::default();
        let ctrl: Arc<Mutex<Option<Arc<Controller>>>> = Arc::default();
        let logs: Arc<Mutex<Vec<String>>> = Arc::default();
        let stop = Arc::new(AtomicBool::new(false));
        let (navs2, ctrl2, logs2, stop2, out2) = (
            navs.clone(),
            ctrl.clone(),
            logs.clone(),
            stop.clone(),
            out.clone(),
        );
        let mut robot = fake.robot();
        let thread = thread::spawn(move || {
            let make_navigator = Box::new(move |odometry: bool, _b: &str| {
                let nav = FakeNavigator::new(odometry, v, stop_m);
                navs2.lock().unwrap().push(nav.record.clone());
                Box::new(nav) as Box<dyn Nav>
            });
            let args = RunArgs {
                on_controller: Some(Box::new(move |c| *ctrl2.lock().unwrap() = Some(c))),
                log: Arc::new(move |m: &str| logs2.lock().unwrap().push(m.to_owned())),
                keyframes,
                ..Default::default()
            };
            nav_loop::run(
                &mut robot,
                &fake_config(),
                &out2,
                &stop2,
                make_navigator,
                Box::new(FakeUpFilter::make),
                args,
            )
            .expect("the loop");
        });
        Self {
            fake,
            navs,
            ctrl,
            logs,
            stop,
            thread: Some(thread),
            out,
        }
    }

    fn ctrl(&self) -> Option<Arc<Controller>> {
        self.ctrl.lock().unwrap().clone()
    }

    fn wait(&self, cond: impl Fn() -> bool, what: &str, timeout_s: f64) {
        let t_end = Instant::now() + Duration::from_secs_f64(timeout_s);
        while !cond() {
            let alive = !self.thread.as_ref().unwrap().is_finished();
            assert!(
                Instant::now() < t_end && alive,
                "timeout waiting for {what}: {:?}",
                self.logs.lock().unwrap()
            );
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn first_step(&self) {
        self.wait(
            || {
                self.ctrl().is_some()
                    && self
                        .navs
                        .lock()
                        .unwrap()
                        .first()
                        .is_some_and(|n| !n.lock().unwrap().steps.is_empty())
            },
            "the first step",
            5.0,
        );
    }

    /// Stop the loop; meta.json.
    fn end(&mut self) -> serde_json::Value {
        self.stop.store(true, Ordering::SeqCst);
        self.thread.take().unwrap().join().expect("the loop thread");
        serde_json::from_str(&std::fs::read_to_string(self.out.join("meta.json")).unwrap()).unwrap()
    }
}

#[test]
fn test_loop_saves_the_keyframes_through_the_camera() {
    let world = FakeWorld::realtime(Some(3.0), None, (0.0, 0.0, 0.0));
    let mut r = Run::new(&world, Some(KeyframeSelector::default()), 0.3, 1.0);
    r.first_step();
    let ctrl = r.ctrl().unwrap();
    ctrl.start();
    // driven, stopped at the wall
    r.wait(
        || {
            world.advance();
            ctrl.state() == CtrlState::Driving && world.x() > 0.3 && world.v() == 0.0
        },
        "the stop at the wall",
        20.0,
    );
    let meta = r.end();
    let saved = r.fake.camera.saved();
    let xs: Vec<f64> = saved
        .iter()
        .map(|&i| r.fake.camera.truth(i).expect("where it was taken").0)
        .collect();
    assert!(xs.len() >= 3 && xs[0] < 0.1, "{xs:?}"); // the first DRIVING frame (none before START), then every >= 0.5 m
    assert!(diff(&xs).iter().all(|&d| d >= 0.5 - 0.02), "{xs:?}"); // 0.02: the pose read at the frame (fake base, no lag)
    assert_eq!(meta["record"], "keyframes");
    // Python also checks sel.n: the selector was moved into the loop here, meta.json holds its n
    assert_eq!(meta["keyframes"].as_u64(), Some(saved.len() as u64));
}

#[test]
fn test_loop_without_keyframes_records_all() {
    let world = FakeWorld::realtime(None, None, (0.0, 0.0, 0.0));
    let mut r = Run::new(&world, None, 0.1, 0.6);
    r.first_step();
    let meta = r.end();
    assert!(meta["record"] == "all" && meta.get("keyframes").is_none());
}
