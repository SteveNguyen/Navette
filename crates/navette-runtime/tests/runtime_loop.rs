//! Port of tests/test_runtime_loop.py (read side by side): the generic loop and its parts without hardware:
//! 'up' from the IMU, head glance, camera pose, and the whole loop on the fake robot (real threads, real
//! clock) with the test doubles of the core's Navigator and UpFilter (testing::fakes).
//!
//! Python's parametrized tests: test_roll_from_up_in_the_camera_frame runs its 20 (pitch, roll) cases in one
//! test; test_loop_takes_no_step_on_non_finite_inputs_and_the_watchdog_halts is one test per case, named with
//! the pytest id as a suffix. What Python does by replacing a method or a module constant (`imu.read = ...`,
//! `base.odometry = ...`, monkeypatching `FakeRobot.__init__` or `loop.IDLE_SAVE_S`) is a hook on the fake's
//! handle or a RunArgs field here.

mod helpers;

use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use helpers::{approx, approx_abs, arange, fake_config, matmul, read_csv, robot_toml, tmp_dir};
use navette_core::collision_monitor::SafetyParams;
use navette_core::controller::dwa::ExploreParams;
use navette_core::exploration::frontier::FrontierParams;
use navette_core::navigator::{Behaviour, NavigatorParams};
use navette_core::occupancy_grid::{OccupancyGrid, OccupancyGridParams};
use navette_runtime::config::{self, Config};
use navette_runtime::controller::{Controller, CtrlState};
use navette_runtime::glance::{Glance, GlanceFrame};
use navette_runtime::interfaces::{Head, ImuSample, Mat4, Odometry, IDENTITY4};
use navette_runtime::localization::OdometryLocalization;
use navette_runtime::nav_loop::{self, Nav, RunArgs};
use navette_runtime::testing::fakes::{
    camera_rotation, Call, CameraOptions, FakeNavigator, FakeRobot, FakeUpFilter, FakeWorld, NavRecord,
};
use navette_runtime::up::{LiveUp, UpFilter};
use serde_json::{json, Value};

const IMU_MAX_AGE_S: f64 = 0.1;

fn samples(ts: &[f64], acc: impl Fn(f64) -> [f64; 3]) -> Vec<ImuSample> {
    ts.iter().map(|&t| ImuSample::new(t, [0.0; 3], acc(t))).collect()
}

/// pytest.approx(b) of a vector
fn approx3(a: Option<[f64; 3]>, b: [f64; 3]) -> bool {
    a.is_some_and(|a| (0..3).all(|k| approx(a[k], b[k])))
}

fn approx3_abs(a: Option<[f64; 3]>, b: [f64; 3], tol: f64) -> bool {
    a.is_some_and(|a| (0..3).all(|k| approx_abs(a[k], b[k], tol)))
}

// ------------------------------------------------------------------ up

#[test]
fn test_live_up_waits_for_g() {
    let mut up = LiveUp::new(Box::new(FakeUpFilter::make), 1.0, IMU_MAX_AGE_S, None);
    let acc = [0.0, 0.0, 9.7];
    up.add(samples(&arange(0.0, 0.5, 0.01), |_| acc));
    assert!(up.up_at(0.4).is_none());
    up.add(samples(&arange(0.5, 1.2, 0.01), |_| acc));
    assert!(approx(up.upf.as_ref().unwrap().g(), 9.7) && approx3(up.up_at(1.1), [0.0, 0.0, 1.0]));
}

/// The interpolation clamps; LiveUp refuses a query more than max_age_s past the newest sample.
#[test]
fn test_live_up_is_none_when_the_imu_is_stale() {
    let mut up = LiveUp::new(Box::new(FakeUpFilter::make), 1.0, IMU_MAX_AGE_S, None);
    up.add(samples(&arange(0.0, 1.5, 0.0025), |_| [0.0, 0.0, 9.8]));
    assert!(up.up_at(1.5 + IMU_MAX_AGE_S - 0.01).is_some());
    assert!(up.up_at(1.5 + IMU_MAX_AGE_S + 0.01).is_none());
    assert!(up.up_at(60.0).is_none());
}

/// A frame is captured before it arrives: 'up' is taken in the history, not at the newest sample.
#[test]
fn test_live_up_interpolates_at_the_capture_time_and_takes_a_given_g() {
    // g given (replay): the filter starts at the first sample
    let mut up = LiveUp::new(Box::new(FakeUpFilter::make), 1.0, 0.1, Some(9.8));
    let tilt = |t: f64| [0.0, t.sin() * 9.8, t.cos() * 9.8]; // 'up' turning at 1 rad/s
    up.add(samples(&arange(0.0, 0.3, 0.005), tilt));
    assert_eq!(up.upf.as_ref().unwrap().g(), 9.8);
    assert!(approx3_abs(
        up.up_at(0.2),
        [0.0, 0.2f64.sin(), 0.2f64.cos()],
        1e-4
    ));
    assert!(approx3_abs(
        up.up_at(0.262),
        [0.0, 0.262f64.sin(), 0.262f64.cos()],
        1e-4
    ));
}

/// A filter without an 'up' yet.
struct NoUp(f64);

impl UpFilter for NoUp {
    fn update(&mut self, _t: f64, _gyro: [f64; 3], _acc: [f64; 3]) -> Option<[f64; 3]> {
        None
    }
    fn g(&self) -> f64 {
        self.0
    }
}

/// Samples that are not measurements (zero, NaN) neither spoil the measure of g nor reach the history,
/// whatever the filter answers (FakeUpFilter divides by |acc|; the core's UpFilter answers None).
#[test]
fn test_live_up_never_gives_a_non_finite_up() {
    let (acc, zero, nan) = ([0.0, 0.0, 9.7], [0.0; 3], [f64::NAN; 3]);
    let mut up = LiveUp::new(Box::new(FakeUpFilter::make), 0.2, IMU_MAX_AGE_S, None);
    let mut s = vec![ImuSample::new(0.0, zero, zero), ImuSample::new(0.01, zero, nan)];
    s.extend(samples(&arange(0.02, 0.3, 0.01), |_| acc));
    up.add(s);
    assert!(approx(up.upf.as_ref().unwrap().g(), 9.7) && approx3(up.up_at(0.25), [0.0, 0.0, 1.0]));
    // garbage only from now on: the last valid 'up' ages, and is refused after max_age_s
    up.add(samples(&arange(0.3, 0.6, 0.01), |_| nan));
    assert!(approx3(up.up_at(0.3), [0.0, 0.0, 1.0]) && up.up_at(0.5).is_none());

    let mut up = LiveUp::new(
        Box::new(|g| Box::new(NoUp(g)) as Box<dyn UpFilter>),
        1.0,
        0.1,
        Some(9.8),
    );
    up.add(samples(&arange(0.0, 0.3, 0.01), |_| acc));
    assert!(up.up_at(0.29).is_none());
    // a window with no usable sample at all: g is measured on the next one
    let mut up = LiveUp::new(Box::new(FakeUpFilter::make), 0.2, IMU_MAX_AGE_S, None);
    up.add(samples(&arange(0.0, 0.3, 0.01), |_| nan));
    assert!(up.upf.is_none() && up.up_at(0.29).is_none());
    up.add(samples(&arange(0.3, 0.6, 0.01), |_| acc));
    assert!(approx(up.upf.as_ref().unwrap().g(), 9.7) && approx3(up.up_at(0.59), [0.0, 0.0, 1.0]));
}

// ------------------------------------------------------------------ glance

/// The test's Head: records its moves (shared, the loop owns the head once given).
#[derive(Clone)]
struct TestHead {
    move_s: f64,
    moves: Arc<Mutex<Vec<&'static str>>>,
    back: bool,
}

impl TestHead {
    fn new(back: bool) -> Self {
        Self {
            move_s: 0.5,
            moves: Arc::default(),
            back,
        }
    }
    fn moves(&self) -> Vec<&'static str> {
        self.moves.lock().unwrap().clone()
    }
}

impl Head for TestHead {
    fn move_s(&self) -> f64 {
        self.move_s
    }
    fn look_down(&mut self) {
        self.moves.lock().unwrap().push("down");
    }
    fn look_back(&mut self) {
        self.moves.lock().unwrap().push("back");
    }
    fn is_back(&mut self) -> bool {
        self.back
    }
}

/// Python's Glance(head) defaults: n_frames 2, settle_s 0.3, cooldown_s 5.0, moved_m 0.1, turned_deg 20,
/// retries 2.
fn glance(head: &TestHead, n_frames: i64, settle_s: f64, cooldown_s: f64, retries: i64) -> Glance {
    Glance::new(head, n_frames, settle_s, cooldown_s, 0.1, 20.0, retries)
}

#[test]
fn test_glance_sequence_hold_look_back_and_cooldown() {
    use GlanceFrame::{Look, Move};
    let mut head = TestHead::new(true);
    let mut g = glance(&head, 2, 0.3, 5.0, 2);
    let z = [0.0; 3];
    assert!(g.frame(&mut head, 0.0, None).is_none() && !g.active());
    assert!(g.begin(&mut head, 0.0, z, false) && head.moves() == ["down"]);
    assert_eq!(g.frame(&mut head, 0.4, None), Some(Move)); // head moving / settling
    assert_eq!(g.frame(&mut head, 0.85, None), Some(Look)); // settled: 1st frame into the map
    assert!(g.frame(&mut head, 0.95, None) == Some(Look) && head.moves() == ["down", "back"]); // 2nd: head back
    assert_eq!(g.frame(&mut head, 1.2, None), Some(Move));
    assert!(g.frame(&mut head, 1.8, Some(z)).is_none() && !g.active());
    assert!(!g.begin(&mut head, 3.0, [0.05, 0.0, 0.0], false)); // cooldown, not moved
    assert!(g.begin(&mut head, 3.0, [0.2, 0.0, 0.0], false)); // moved 0.2 m: again
    let mut head2 = TestHead::new(true);
    let mut g2 = glance(&head2, 2, 0.3, 5.0, 2);
    g2.begin(&mut head2, 0.0, z, false);
    assert!(!g2.begin(&mut head2, 0.1, [1.0, 0.0, 0.0], false)); // one at a time
    let mut head3 = TestHead::new(true);
    assert!(glance(&head3, 2, 0.3, 5.0, 2).begin(&mut head3, 0.0, z, true));
}

#[test]
fn test_glance_resends_the_move_back_until_the_head_is_back() {
    let mut head = TestHead::new(false);
    let mut g = glance(&head, 1, 0.3, 5.0, 2);
    g.begin(&mut head, 0.0, [0.0; 3], false);
    assert!(g.frame(&mut head, 0.9, None) == Some(GlanceFrame::Look) && head.moves() == ["down", "back"]);
    assert!(
        g.frame(&mut head, 1.8, None) == Some(GlanceFrame::Move)
            && g.frame(&mut head, 2.7, None) == Some(GlanceFrame::Move)
            && head.moves() == ["down", "back", "back", "back"]
    );
    // still not back after the retries: ends anyway
    assert!(g.frame(&mut head, 3.6, Some([0.0; 3])).is_none() && g.failed);
}

// ------------------------------------------------------------------ geometry and pose

fn set_rotation(t: &mut Mat4, r: &[[f64; 3]; 3]) {
    for i in 0..3 {
        t[i][..3].copy_from_slice(&r[i]);
    }
}

fn rotation(t: &Mat4) -> [[f64; 3]; 3] {
    [0, 1, 2].map(|i| [t[i][0], t[i][1], t[i][2]])
}

/// 'up' in the camera frame: R.T @ up
fn up_in(r: &[[f64; 3]; 3], up: [f64; 3]) -> [f64; 3] {
    helpers::mat_t_vec(r, &up)
}

const YAW_90: [[f64; 3]; 3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];

#[test]
fn test_camera_pose_height_along_up_and_heading() {
    let mut t = IDENTITY4;
    set_rotation(&mut t, &camera_rotation(20.0));
    (t[0][3], t[1][3], t[2][3]) = (0.04, 0.0, 0.05);
    let up_c = up_in(&rotation(&t), [0.0, 0.0, 1.0]);
    let (h, heading) = nav_loop::camera_pose(&t, &up_c, 0.3);
    assert!(approx(h, 0.35) && approx(heading, 0.0));
    assert!(approx(nav_loop::pitch_down_deg(&up_c), 20.0));
    // camera turned 90 deg to the left on the base
    let turned = matmul(&YAW_90, &rotation(&t));
    set_rotation(&mut t, &turned);
    assert!(approx(nav_loop::camera_pose(&t, &up_c, 0.3).1, PI / 2.0));
    // the body leaning 10 deg forward: the camera's 4 cm forward offset now lowers it
    let lean = 10f64.to_radians();
    let up_body = [-lean.sin(), 0.0, lean.cos()];
    set_rotation(&mut t, &camera_rotation(20.0));
    let (h, _) = nav_loop::camera_pose(&t, &up_in(&rotation(&t), up_body), 0.3);
    assert!(approx(h, 0.3 + 0.05 * lean.cos() - 0.04 * lean.sin()));
}

/// A camera pitched down then turned about its optical axis by roll (> 0: clockwise seen from behind, its
/// right side down): roll_deg gives the roll back whatever the pitch, pitch_down_deg the pitch. Python's
/// parametrized cases, all in one test.
#[test]
fn test_roll_from_up_in_the_camera_frame() {
    for pitch in [-10.0, 0.0, 20.0, 60.0] {
        for roll in [-30.0, -2.0, 0.0, 5.0, 170.0f64] {
            let (c, s) = (roll.to_radians().cos(), roll.to_radians().sin());
            let rz = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]; // about the optical axis: x (right) toward y (down)
            let r = matmul(&camera_rotation(pitch), &rz); // camera axes in the base frame (x forward, y left, z up)
                                                          // roll > 0: right side down
            assert!(
                approx(r[2][0], -s * f64::cos(f64::to_radians(pitch))),
                "{pitch} {roll}"
            );
            let up_c = up_in(&r, [0.0, 0.0, 1.0]);
            assert!(approx(nav_loop::roll_deg(&up_c), roll), "{pitch} {roll}");
            assert!(approx(nav_loop::pitch_down_deg(&up_c), pitch), "{pitch} {roll}");
            let row = nav_loop::attitude_row(&up_c);
            assert!(row.len() == nav_loop::ATT_COLS.len() && approx_abs(row[0].parse().unwrap(), roll, 0.01));
            for k in 0..3 {
                assert!(
                    approx_abs(row[k + 1].parse().unwrap(), up_c[k], 1e-6),
                    "{pitch} {roll}"
                );
            }
        }
    }
}

/// The loop's one-time check of the Camera contract's mounting limits: yaw off the base's forward axis,
/// horizontal offset against the footprint radius.
#[test]
fn test_camera_mount_warning() {
    let mut t = IDENTITY4;
    set_rotation(&mut t, &camera_rotation(20.0));
    (t[0][3], t[1][3], t[2][3]) = (0.04, 0.0, 0.3);
    assert!(nav_loop::camera_mount_warning(&t, 0.13).is_none()); // 4 cm ahead, looking forward: any height
    (t[0][3], t[1][3], t[2][3]) = (0.1, 0.0, 0.3);
    assert!(nav_loop::camera_mount_warning(&t, 0.13)
        .unwrap()
        .contains("0.10 m from the base centre"));
    assert!(nav_loop::camera_mount_warning(&t, 0.3).is_none()); // a larger robot
    let turned = matmul(&YAW_90, &rotation(&t));
    set_rotation(&mut t, &turned);
    assert!(nav_loop::camera_mount_warning(&t, 0.3)
        .unwrap()
        .contains("looks +90 deg off"));
}

#[test]
fn test_loop_warns_once_about_an_unsupported_camera_mounting() {
    let base = tmp_dir("mount");
    let r = Run::new(
        &base.join("ok"),
        &FakeWorld::realtime(None, None, (0.0, 0.0, 0.0)),
        Opts::default(),
    );
    r.end();
    assert!(!r.logs().iter().any(|m| m.contains("WARNING")));
    // the camera 0.4 m ahead of the base centre (Python: FakeRobot.__init__ monkeypatched)
    let opts = Opts {
        patch: Some(Box::new(|fake: &FakeRobot| {
            fake.camera.set_t_base_cam(|t| t[0][3] = 0.4)
        })),
        ..Default::default()
    };
    let r = Run::new(
        &base.join("off"),
        &FakeWorld::realtime(None, None, (0.0, 0.0, 0.0)),
        opts,
    );
    thread::sleep(Duration::from_millis(300)); // more frames: the warning is not repeated
    r.end();
    let warnings: Vec<String> = r.logs().into_iter().filter(|m| m.contains("WARNING")).collect();
    assert!(
        warnings.len() == 1 && warnings[0].contains("0.40 m from the base centre"),
        "{warnings:?}"
    );
}

#[test]
fn test_localization_is_the_odometry_pose() {
    let mut loc = OdometryLocalization::new(false);
    assert!(loc.pose().is_none());
    loc.update(Some(&Odometry::new(1.0, 0.5, -0.2, 0.3, 0.1, 0.0)), None);
    assert_eq!(loc.pose(), Some((0.5, -0.2, 0.3)));
    loc.update(None, None);
    assert!(loc.pose().is_none());
}

#[test]
fn test_localization_at_capture_interpolates_the_last_two_reads() {
    let odom = Odometry::new;
    let approx_pose = |p: Option<(f64, f64, f64)>, e: (f64, f64, f64)| {
        p.is_some_and(|p| approx(p.0, e.0) && approx(p.1, e.1) && approx(p.2, e.2))
    };
    // default: the latest odometry whatever the capture time (the prototype's)
    let mut loc = OdometryLocalization::new(false);
    loc.update(Some(&odom(1.0, 0.0, 0.0, 0.0, 0.1, 0.0)), Some(0.9));
    loc.update(Some(&odom(1.1, 0.1, 0.0, 0.2, 0.1, 0.0)), Some(1.06));
    assert_eq!(loc.pose(), Some((0.1, 0.0, 0.2)));
    let mut loc = OdometryLocalization::new(true);
    loc.update(Some(&odom(1.0, 0.0, 0.0, 0.0, 0.1, 0.0)), Some(0.96));
    assert_eq!(loc.pose(), Some((0.0, 0.0, 0.0))); // one sample: it, whatever the time
    loc.update(Some(&odom(1.1, 0.1, 0.0, 0.2, 0.1, 0.0)), Some(1.06)); // captured 40 ms before the read
    assert!(approx_pose(loc.pose(), (0.06, 0.0, 0.12)), "{:?}", loc.pose());
    // the same sample read again; capture after it
    loc.update(Some(&odom(1.1, 0.1, 0.0, 0.2, 0.1, 0.0)), Some(1.2));
    assert_eq!(loc.pose(), Some((0.1, 0.0, 0.2))); // not extrapolated
                                                   // heading across +-pi: the short way round
    loc.update(Some(&odom(1.2, 0.1, 0.0, PI - 0.1, 0.0, 1.0)), Some(1.2));
    loc.update(Some(&odom(1.3, 0.1, 0.0, -PI + 0.1, 0.0, 1.0)), Some(1.25));
    let th = loc.pose().unwrap().2;
    assert!(approx_abs(
        navette_runtime::numpy::remainder(th - PI, 2.0 * PI),
        0.0,
        1e-12
    ));
    // before the older sample: the older one
    loc.update(Some(&odom(1.4, 0.2, 0.0, 0.0, 0.0, 0.0)), Some(1.0));
    assert!(approx_pose(loc.pose(), (0.1, 0.0, -PI + 0.1)), "{:?}", loc.pose());
    loc.update(None, Some(1.5)); // no odometry: no pose, and the history is dropped
    assert!(loc.pose().is_none());
    loc.update(Some(&odom(2.0, 1.0, 1.0, 1.0, 0.0, 0.0)), Some(1.9));
    assert_eq!(loc.pose(), Some((1.0, 1.0, 1.0)));
}

#[test]
fn test_base_motion_low_passes_the_acceleration() {
    let mut m = nav_loop::BaseMotion::new(0.2);
    assert_eq!(
        m.update(Some(&Odometry::new(0.0, 0.0, 0.0, 0.0, 0.2, 0.5)), 0.1),
        (0.0, 0.2, 0.5)
    );
    let (a, v, w) = m.update(Some(&Odometry::new(0.1, 0.0, 0.0, 0.0, 0.0, 0.0)), 0.1);
    assert!((v, w) == (0.0, 0.0) && approx(a, -1.0)); // half of -2 m/s^2 (dt = tau / 2)
    assert_eq!(nav_loop::BaseMotion::default().update(None, 0.1), (0.0, 0.0, 0.0));
}

// ------------------------------------------------------------------ the navigator's parameters

/// [explore] keys the reference robot sets away from the core defaults, on purpose (see its config file);
/// recover_replan stays off (unproven). Set on a config and on ExploreParams.
fn reachy_switches_cfg(cfg: &mut Config, e: &ExploreParams) {
    let x = &mut cfg.explore;
    (x.near_known, x.spin_flip_deg, x.spin_lead_s, x.spin_accel) =
        (e.near_known, e.spin_flip_deg, e.spin_lead_s, e.spin_accel);
    (x.blocked_s, x.blocked_progress, x.look360_m, x.look_again_m) =
        (e.blocked_s, e.blocked_progress, e.look360_m, e.look_again_m);
}

fn reachy_switches(e: ExploreParams) -> ExploreParams {
    ExploreParams {
        near_known: true,
        spin_flip_deg: 45.0,
        spin_lead_s: 0.5,
        spin_accel: 0.5,
        blocked_s: 3.0,
        blocked_progress: true,
        look360_m: 5.0,
        look_again_m: 1.2,
        ..e
    }
}

/// Robot geometry and speeds now come from the config (navigator_params). For the reference robot they must
/// be, bit for bit, the core's defaults (the parameters of the golden sequences and of every recorded run),
/// plus what its config says of the collision monitor, and its resume gate: resume_n and resume_margin differ
/// from the core's defaults (2, 0.0) on purpose (restart hysteresis for the balancing base), and so do the
/// exploration switches of REACHY_SWITCHES (see the config file's comments).
#[test]
fn test_reachy_config_gives_the_core_defaults_exactly() {
    let cfg = config::load(robot_toml()).unwrap();
    let p = nav_loop::navigator_params(&cfg);
    // the core's defaults, plus the frontier choice of 2026-11-29 (gain_k, near_m, near_timeout_s: 0 in the core)
    assert_eq!(
        p.frontier,
        FrontierParams {
            gain_k: nav_loop::FRONTIER_GAIN_K,
            near_m: nav_loop::NEAR_M,
            near_timeout_s: nav_loop::NEAR_TIMEOUT_S,
            give_up_bans: nav_loop::GIVE_UP_BANS,
            ..Default::default()
        }
    );
    // the Navigator's own default, but the switches this robot turns on
    let navigator_default = ExploreParams {
        rotate_in_place: true,
        ..Default::default()
    };
    assert_eq!(p.explore, reachy_switches(navigator_default.clone()));
    let core = ExploreParams::default();
    let sw = reachy_switches(core.clone());
    // they do differ from the core's
    assert!(
        core.near_known != sw.near_known
            && core.spin_flip_deg != sw.spin_flip_deg
            && core.spin_lead_s != sw.spin_lead_s
            && core.spin_accel != sw.spin_accel
            && core.blocked_s != sw.blocked_s
            && core.blocked_progress != sw.blocked_progress
            && core.look360_m != sw.look360_m
            && core.look_again_m != sw.look_again_m
    );
    // pinned to the core's defaults, it is the Navigator's default exactly
    let mut pinned = cfg.clone();
    reachy_switches_cfg(&mut pinned, &core);
    assert_eq!(nav_loop::navigator_params(&pinned).explore, navigator_default);
    assert!(p.explore.v_set == [0.1, 0.2, 0.3] && p.explore.moving_v == 0.05);
    // the map's size: the robot's own (40 m, the core's 24 m was too small for an office), the rest the core's
    assert_eq!(
        p.grid,
        OccupancyGridParams {
            robot_radius: 0.13,
            size_m: 40.0,
            ..Default::default()
        }
    );
    assert_eq!(OccupancyGrid::new(p.grid).unwrap().n(), 800);
    let mut live_cfg = cfg.clone();
    (live_cfg.slam.enabled, live_cfg.slam.live) = (true, true);
    let live = nav_loop::navigator_params(&live_cfg).grid;
    assert_eq!(live.max_keyframes, nav_loop::LIVE_MAX_KEYFRAMES); // [slam] live: rebuilds keep a long run's start
    assert_eq!(
        p.safety,
        SafetyParams {
            radius: 0.13,
            margin: 0.05,
            v_max: 0.4,
            decel: 0.64,
            latency: 0.9 + 0.63,
            unseen_m: 0.35,
            reverse_max: 0.0,
            step: 0.02,
            n_speeds: 20,
        }
    );
    assert!(p.frontier.clear == 0.18 && 0.18 == p.safety.radius + p.safety.margin && p.frontier.blind == 0.5);
    let nav = nav_loop::new_navigator(&cfg, "explore", 0.15, true).unwrap();
    let np = nav.params();
    assert!(np.safety == p.safety && (np.behaviour, np.forward_v) == (Behaviour::Explore, 0.15));
    assert_eq!((np.resume_n, np.resume_margin), (4, 0.10));
    assert_eq!((np.near_k, np.near_n), (2, 3)); // near persistence on (floor-model flicker)
    let core = NavigatorParams::default();
    assert_eq!((core.resume_n, core.resume_margin), (2, 0.0));
    assert_eq!((core.near_k, core.near_n), (1, 1));
}

#[test]
fn test_a_bigger_slower_robot_gets_its_own_geometry_and_speeds() {
    let mut cfg = config::load(robot_toml()).unwrap();
    (cfg.footprint.radius, cfg.footprint.margin) = (0.3, 0.1);
    cfg.camera.blind_m = 0.8;
    cfg.safety.v_max = 0.08;
    cfg.controller.v_max = 0.06;
    let p = nav_loop::navigator_params(&cfg);
    assert_eq!(
        p.grid,
        OccupancyGridParams {
            robot_radius: 0.3,
            size_m: 40.0,
            ..Default::default()
        }
    );
    assert!(approx(p.frontier.clear, 0.4) && p.frontier.blind == 0.8);
    assert_eq!(p.frontier.clear, p.safety.radius + p.safety.margin); // the collision monitor's clearance
                                                                     // every candidate (0.1, 0.2, 0.3) is above what the collision monitor plans for: one is kept, its v_max
    assert_eq!(p.explore.v_set, [0.08]);
    // the robot is sent 0.06 m/s at most (controller.v_max): it counts as moving from half of that
    assert!(approx(p.explore.moving_v, 0.03));
    // candidates under safety.v_max are kept, those above dropped; the controller's cap does not remove any
    let mut cfg2 = cfg.clone();
    cfg2.explore.v_set = vec![0.02, 0.07, 0.2];
    let p = nav_loop::navigator_params(&cfg2);
    assert!(p.explore.v_set == [0.02, 0.07] && approx(p.explore.moving_v, 0.01));
    let nav = nav_loop::new_navigator(&cfg, "explore", 0.05, true).unwrap();
    assert!(nav.params().safety.radius == 0.3 && nav.params().safety.v_max == 0.08);
}

// ------------------------------------------------------------------ the loop on the fake robot

/// fake_config(stale_s=...)
fn fake_config_stale(stale_s: f64) -> Config {
    let mut cfg = fake_config();
    cfg.perception.stale_s = stale_s;
    cfg
}

/// Run's keyword arguments (Python's defaults; v and stop_m: FakeNavigator's).
struct Opts {
    cfg: Option<Config>,
    dry_run: bool,
    base: bool,
    head: Option<TestHead>,
    v: f64,
    stop_m: f64,
    /// Python: monkeypatch.setattr(loop, "IDLE_SAVE_S", ...)
    idle_save_s: f64,
    /// Python: monkeypatch.setattr(FakeRobot, "__init__", ...): changes the fake robot before the loop starts
    patch: Option<Patch>,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            cfg: None,
            dry_run: false,
            base: true,
            head: None,
            v: 0.1,
            stop_m: 0.6,
            idle_save_s: nav_loop::IDLE_SAVE_S,
            patch: None,
        }
    }
}

type Rows = Vec<HashMap<String, String>>;
/// The records of the navigators a run made.
type NavRecords = Arc<Mutex<Vec<Arc<Mutex<NavRecord>>>>>;
type Patch = Box<dyn FnOnce(&FakeRobot)>;

/// nav_loop::run on a FakeRobot in a thread; the navigators it made (their records), the controller it built.
struct Run {
    fake: FakeRobot,
    navs: NavRecords,
    logs: Arc<Mutex<Vec<String>>>,
    ctrl: Arc<Mutex<Option<Arc<Controller>>>>,
    out: PathBuf,
    stop: Arc<AtomicBool>,
    thread: Mutex<Option<thread::JoinHandle<()>>>,
}

impl Run {
    fn new(out: &Path, world: &FakeWorld, o: Opts) -> Self {
        let fake = FakeRobot::new(world, CameraOptions::default());
        if let Some(p) = o.patch {
            p(&fake);
        }
        let mut robot = fake.robot();
        if !o.base {
            robot.base = None;
        }
        robot.head = o.head.map(|h| Box::new(h) as Box<dyn Head>);
        std::fs::create_dir_all(out).unwrap();
        let navs: NavRecords = Arc::default();
        let logs: Arc<Mutex<Vec<String>>> = Arc::default();
        let ctrl: Arc<Mutex<Option<Arc<Controller>>>> = Arc::default();
        let stop = Arc::new(AtomicBool::new(false));
        let (navs2, logs2, ctrl2, stop2, out2) = (
            navs.clone(),
            logs.clone(),
            ctrl.clone(),
            stop.clone(),
            out.to_path_buf(),
        );
        let cfg = o.cfg.unwrap_or_else(fake_config);
        let (v, stop_m, dry_run, idle_save_s) = (o.v, o.stop_m, o.dry_run, o.idle_save_s);
        let thread = thread::spawn(move || {
            let make_navigator = Box::new(move |odometry: bool, _behaviour: &str| {
                let nav = FakeNavigator::new(odometry, v, stop_m);
                navs2.lock().unwrap().push(nav.record.clone());
                Box::new(nav) as Box<dyn Nav>
            });
            let args = RunArgs {
                dry_run,
                on_controller: Some(Box::new(move |c| *ctrl2.lock().unwrap() = Some(c))),
                log: Arc::new(move |m: &str| logs2.lock().unwrap().push(m.to_owned())),
                idle_save_s,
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
            fake,
            navs,
            logs,
            ctrl,
            out: out.to_path_buf(),
            stop,
            thread: Mutex::new(Some(thread)),
        };
        r.wait(
            || r.ctrl.lock().unwrap().is_some() && r.n_navs() > 0 && !r.nav(0).steps.is_empty(),
            "the first step",
            5.0,
        );
        r
    }

    fn ctrl(&self) -> Arc<Controller> {
        self.ctrl.lock().unwrap().clone().expect("the controller")
    }

    fn logs(&self) -> Vec<String> {
        self.logs.lock().unwrap().clone()
    }

    fn n_navs(&self) -> usize {
        self.navs.lock().unwrap().len()
    }

    /// The record of the i-th navigator (a copy).
    fn nav(&self, i: usize) -> NavRecord {
        let rec = self.navs.lock().unwrap()[i].clone();
        let r = rec.lock().unwrap().clone();
        r
    }

    fn n_steps(&self, i: usize) -> usize {
        let rec = self.navs.lock().unwrap()[i].clone();
        let n = rec.lock().unwrap().steps.len();
        n
    }

    fn n_observed(&self, i: usize) -> usize {
        let rec = self.navs.lock().unwrap()[i].clone();
        let n = rec.lock().unwrap().observed.len();
        n
    }

    fn total_steps(&self) -> usize {
        (0..self.n_navs()).map(|i| self.n_steps(i)).sum()
    }

    fn alive(&self) -> bool {
        self.thread
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|t| !t.is_finished())
    }

    fn wait(&self, cond: impl Fn() -> bool, what: &str, timeout_s: f64) {
        let t_end = Instant::now() + Duration::from_secs_f64(timeout_s);
        while !cond() {
            assert!(
                Instant::now() < t_end && self.alive(),
                "timeout waiting for {what}: {:?}",
                self.logs()
            );
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// Stop the loop (joined within 8 s); steps.csv (header, rows), commands.csv, meta.json.
    fn end(&self) -> (Vec<String>, Rows, Rows, Value) {
        self.stop.store(true, Ordering::SeqCst);
        let t_end = Instant::now() + Duration::from_secs(8);
        while self.alive() && Instant::now() < t_end {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!self.alive());
        if let Some(t) = self.thread.lock().unwrap().take() {
            t.join().expect("the loop thread");
        }
        let (header, steps) = read_csv(&self.out.join("steps.csv"));
        let (_, cmds) = read_csv(&self.out.join("commands.csv"));
        let meta =
            serde_json::from_str(&std::fs::read_to_string(self.out.join("meta.json")).unwrap()).unwrap();
        (header, steps, cmds, meta)
    }
}

fn f(row: &HashMap<String, String>, key: &str) -> f64 {
    row[key]
        .parse()
        .unwrap_or_else(|_| panic!("{key}: {:?}", row[key]))
}

fn set_of<'a>(rows: &'a Rows, key: &str) -> std::collections::BTreeSet<&'a str> {
    rows.iter().map(|r| r[key].as_str()).collect()
}

/// Closed loop on the fake world: START, the base drives, the scan sees the wall come closer at the right
/// distance (the loop's frames, signs and heights are right), the navigator double stops in front of it.
#[test]
fn test_loop_drives_to_the_wall_and_stops() {
    let world = FakeWorld::realtime(Some(1.6), None, (0.0, 0.0, 0.0));
    let r = Run::new(
        &tmp_dir("wall"),
        &world,
        Opts {
            v: 0.3,
            stop_m: 1.0,
            ..Default::default()
        },
    );
    let scan0 = r.nav(0).steps.last().unwrap().scan.clone();
    assert!(approx_abs(FakeNavigator::ahead(&scan0), 1.6, 0.15)); // the wall, seen from the start
    assert!(r.fake.fake_base().calls().is_empty()); // nothing before START
    let ctrl = r.ctrl();
    assert_eq!(ctrl.start(), (true, "starting".to_owned()));
    r.wait(|| r.n_navs() == 2, "a fresh navigator at START", 5.0);
    r.wait(
        || ctrl.state() == CtrlState::Driving && ctrl.sent().0 > 0.0,
        "driving",
        5.0,
    );
    r.wait(
        || ctrl.sent().0 == 0.0 && world.v() == 0.0,
        "the stop at the wall",
        15.0,
    );
    world.advance();
    let x = world.x();
    assert!(0.4 < x && x < 0.75, "{x}"); // stopped once the wall was 1 m ahead (0.15 m/s cap, ~10 Hz loop, base lag 0)
    let s = r.nav(1).steps.last().unwrap().clone();
    assert!(
        approx_abs(s.pose[0], x, 0.01) && s.pose[1].abs() < 1e-6 && s.pose[2].abs() < 1e-6,
        "{:?}",
        s.pose
    );
    assert!(approx_abs(FakeNavigator::ahead(&s.scan), 1.6 - x, 0.15));
    // not a balancing base: zeros
    assert!(approx_abs(s.cam_h, 0.35, 1e-6) && (s.a, s.v, s.w) == (0.0, 0.0, 0.0));
    assert_eq!(ctrl.state(), CtrlState::Driving); // held by the navigator, not halted
    r.fake.stop("button"); // the robot's own stop control
    r.wait(|| ctrl.state() == CtrlState::Idle, "idle after STOP", 5.0);
    let (header, steps, cmds, meta) = r.end();
    assert!(r.nav(0).odometry && (0..r.n_navs()).all(|i| r.nav(i).observed.is_empty()));
    // logs: the steps.csv columns, one row per step, both navigators
    let cols: Vec<&str> = nav_loop::STEP_COLS
        .iter()
        .chain(&nav_loop::LIVE_COLS)
        .chain(&nav_loop::ATT_COLS)
        .chain(&nav_loop::MODE_COLS)
        .chain(&nav_loop::TARGET_COLS) // new columns last
        .copied()
        .collect();
    assert_eq!(header, cols);
    assert!(steps.iter().all(|s| s["mode"] == "explore")); // the run's default mode (no mode chosen with START)
    assert!(steps.iter().all(|s| s["target_x"].is_empty())); // the fake navigator has no planner target
                                                             // the camera's attitude: 20 deg down, no roll; 'up' in the camera frame (x right, y down, z optical axis)
    let up = 20f64.to_radians();
    for s in &steps {
        assert!(approx_abs(f(s, "roll_deg"), 0.0, 0.05));
        let u = [f(s, "up_x"), f(s, "up_y"), f(s, "up_z")];
        assert!(approx3_abs(Some(u), [0.0, -up.cos(), -up.sin()], 1e-3), "{u:?}");
    }
    assert_eq!(steps.len(), r.n_steps(0) + r.n_steps(1));
    assert_eq!(steps.len() as u64, meta["steps"].as_u64().unwrap());
    assert!(set_of(&steps, "run") == ["0", "1"].into() && set_of(&steps, "imu") == ["fake"].into());
    let drive: Vec<_> = steps
        .iter()
        .filter(|s| s["ctrl"] == "DRIVING" && f(s, "v") > 0.0)
        .collect();
    assert!(
        !drive.is_empty()
            && steps
                .iter()
                .all(|s| approx_abs(f(s, "pitch_down_deg"), 20.0, 0.1))
    );
    assert!(steps
        .iter()
        .all(|s| 0.0 < f(s, "lat_ms") && f(s, "lat_ms") < 500.0));
    let v_prev = steps
        .iter()
        .map(|s| f(s, "v_prev"))
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(approx(v_prev, 0.15), "{v_prev}"); // the capped command that was sent
    let kinds: Vec<&str> = cmds.iter().map(|c| c["cmd"].as_str()).collect();
    assert!(
        kinds[0] == "start" && kinds[kinds.len() - 2..] == ["stop", "park"] && kinds.contains(&"command")
    );
    assert!(cmds.iter().any(|c| c["reason"] == "button") && set_of(&cmds, "dry") == ["0"].into());
    let v_max = cmds.iter().map(|c| f(c, "v")).fold(f64::NEG_INFINITY, f64::max);
    assert!(approx(v_max, 0.15));
    assert_eq!(
        meta["args"],
        json!({"behaviour": "explore", "forward_v": 0.15, "dry_run": false, "base": true})
    );
    assert!(meta["robot"] == json!({"fake": true}) && meta["config"]["perception"]["stale_s"] == 0.9);
    let calls = r.fake.fake_base().calls();
    assert_eq!(calls[calls.len() - 2..], [Call::Stop, Call::Park]);
}

#[test]
fn test_loop_exit_stops_and_parks_the_base() {
    let world = FakeWorld::realtime(None, None, (0.0, 0.0, 0.0));
    let r = Run::new(&tmp_dir("exit"), &world, Opts::default());
    r.ctrl().start();
    r.wait(|| world.v() > 0.0, "driving", 5.0);
    let (_, _, cmds, _) = r.end(); // the loop ends while driving
    let calls = r.fake.fake_base().calls();
    assert!(calls[calls.len() - 2..] == [Call::Stop, Call::Park] && world.v() == 0.0);
    let last = cmds.last().unwrap();
    assert!(last["cmd"] == "park" && last["reason"] == "exit");
}

#[test]
fn test_loop_base_fault_halts() {
    let world = FakeWorld::realtime(None, None, (0.0, 0.0, 0.0));
    let r = Run::new(&tmp_dir("fault"), &world, Opts::default());
    let ctrl = r.ctrl();
    ctrl.start();
    r.wait(|| world.v() > 0.0, "driving", 5.0);
    r.fake.fake_base().fault("event estop");
    r.wait(|| ctrl.state() == CtrlState::Idle, "the halt", 5.0);
    assert!(
        ctrl.reason() == "watchdog: event estop" && world.v() == 0.0,
        "{}",
        ctrl.reason()
    );
    r.end();
}

/// A camera with pause_saving: paused once IDLE for longer than IDLE_SAVE_S (logged once), saving again from
/// START.
#[test]
fn test_loop_pauses_frame_saving_after_a_long_idle_and_resumes_at_start() {
    let world = FakeWorld::realtime(None, None, (0.0, 0.0, 0.0));
    let r = Run::new(
        &tmp_dir("pause"),
        &world,
        Opts {
            idle_save_s: 0.3,
            ..Default::default()
        },
    );
    let camera = r.fake.camera.clone();
    camera.set_pause_saving_attr(Some(false));
    r.wait(
        || camera.pause_saving_attr() == Some(true),
        "the pause after 0.3 s idle",
        5.0,
    );
    r.ctrl().start();
    r.wait(
        || camera.pause_saving_attr() == Some(false),
        "saving again at START",
        5.0,
    );
    r.end();
    let frames: Vec<String> = r
        .logs()
        .into_iter()
        .filter(|m| m.starts_with("frames:"))
        .collect();
    assert_eq!(
        frames,
        [
            "frames: not saved (idle for > 0.3 s)",
            "frames: saved again (was idle > 0.3 s)"
        ]
    );
}

/// No IMU sample: no step, so no navigator output, so the stale-perception watchdog halts the drive.
#[test]
fn test_loop_stale_imu_stops_stepping_and_the_watchdog_halts() {
    let world = FakeWorld::realtime(None, None, (0.0, 0.0, 0.0));
    let r = Run::new(
        &tmp_dir("stale"),
        &world,
        Opts {
            cfg: Some(fake_config_stale(0.5)),
            ..Default::default()
        },
    );
    let ctrl = r.ctrl();
    ctrl.start();
    r.wait(|| world.v() > 0.0, "driving", 5.0);
    r.fake.imu.set_hook(Some(Box::new(|_| Vec::new()))); // the IMU goes silent
    r.wait(|| ctrl.state() == CtrlState::Idle, "the halt", 5.0);
    assert!(
        ctrl.reason().contains("no navigator output for 0.5 s") && world.v() == 0.0,
        "{}",
        ctrl.reason()
    );
    r.end();
}

/// A NaN in the base's odometry or in the camera pose: no step (the navigator never sees it), so no output,
/// so the stale-perception watchdog halts the drive.
fn non_finite_inputs(what: &str) {
    let world = FakeWorld::realtime(None, None, (0.0, 0.0, 0.0));
    let r = Run::new(
        &tmp_dir("nan"),
        &world,
        Opts {
            cfg: Some(fake_config_stale(0.5)),
            ..Default::default()
        },
    );
    let ctrl = r.ctrl();
    ctrl.start();
    r.wait(|| world.v() > 0.0, "driving", 5.0);
    if what == "odometry" {
        r.fake
            .fake_base()
            .set_odometry_hook(Some(Box::new(|o| o.map(|o| Odometry { v: f64::NAN, ..o }))));
    } else {
        r.fake.camera.set_t_base_cam(|t| t[2][3] = f64::NAN); // the camera height is then NaN
    }
    thread::sleep(Duration::from_millis(200)); // a step may be under way
    let n = r.total_steps();
    r.wait(|| ctrl.state() == CtrlState::Idle, "the halt", 5.0);
    assert!(
        ctrl.reason().contains("no navigator output for 0.5 s") && world.v() == 0.0,
        "{}",
        ctrl.reason()
    );
    assert_eq!(r.total_steps(), n);
    let (_, steps, _, _) = r.end();
    assert!(steps
        .iter()
        .all(|s| ["x", "cam_h", "v"].iter().all(|k| f(s, k).is_finite())));
}

#[test]
fn test_loop_takes_no_step_on_non_finite_inputs_and_the_watchdog_halts_odometry() {
    non_finite_inputs("odometry");
}

#[test]
fn test_loop_takes_no_step_on_non_finite_inputs_and_the_watchdog_halts_camera_pose() {
    non_finite_inputs("camera_pose");
}

/// The pose only follows a base that drives: a carried robot (dry run, no base) must not smear the map.
#[test]
fn test_loop_dry_run_and_no_base_have_no_odometry() {
    let dir = tmp_dir("dry");
    let r = Run::new(
        &dir.join("a"),
        &FakeWorld::realtime(None, None, (0.0, 0.0, 0.0)),
        Opts {
            dry_run: true,
            ..Default::default()
        },
    );
    r.ctrl().start();
    r.wait(|| r.n_navs() == 2 && r.n_steps(1) > 0, "a step after START", 5.0);
    let (_, _, cmds, meta) = r.end();
    assert!([r.nav(0).odometry, r.nav(1).odometry] == [false, false] && meta["args"]["dry_run"] == true);
    assert_eq!(set_of(&cmds, "dry"), ["1"].into());
    let r = Run::new(
        &dir.join("b"),
        &FakeWorld::realtime(None, None, (0.0, 0.0, 0.0)),
        Opts {
            base: false,
            ..Default::default()
        },
    );
    let ctrl = r.ctrl();
    ctrl.start();
    r.wait(
        || ctrl.state() == CtrlState::Driving && ctrl.sent().0 > 0.0,
        "driving (logged only)",
        5.0,
    );
    let (_, steps, cmds, meta) = r.end();
    assert!(!r.nav(0).odometry && meta["args"]["base"] == false);
    assert!(
        steps.iter().all(|s| f(s, "x") == 0.0 && f(s, "y") == 0.0) && set_of(&cmds, "dry") == ["1"].into()
    );
    assert!(cmds.iter().any(|c| c["cmd"] == "command" && f(c, "v") > 0.0));
}

/// With a Head: after START, once the base is DRIVING, the head looks down, the robot holds still (zero
/// commands, watchdog fed), the settled frames go to Navigator observe only, then it drives.
#[test]
fn test_loop_glance_at_start_holds_and_feeds_the_map() {
    let head = TestHead {
        move_s: 0.15, // QuickHead
        ..TestHead::new(true)
    };
    let world = FakeWorld::realtime(None, None, (0.0, 0.0, 0.0));
    let r = Run::new(
        &tmp_dir("glance"),
        &world,
        Opts {
            head: Some(head.clone()),
            ..Default::default()
        },
    );
    assert!(head.moves().is_empty());
    let ctrl = r.ctrl();
    ctrl.start();
    r.wait(|| r.n_navs() == 2 && r.n_observed(1) == 2, "the glance", 5.0);
    assert_eq!(head.moves(), ["down", "back"]);
    assert!(
        world.v() == 0.0 && ctrl.state() == CtrlState::Driving && r.n_observed(1) == 2 && r.n_steps(1) == 0
    );
    r.wait(|| world.v() > 0.0, "driving after the glance", 5.0);
    let (_, steps, cmds, _) = r.end();
    let glance: Vec<_> = steps.iter().filter(|s| s["state"] == "GLANCE").collect();
    assert!(glance.len() == 2 && glance.iter().all(|s| f(s, "v") == 0.0 && s["run"] == "1"));
    let i_first_go = cmds
        .iter()
        .position(|c| c["cmd"] == "command" && f(c, "v") > 0.0)
        .unwrap();
    // zeros during the glance
    assert!(i_first_go > 5 && cmds[..i_first_go].iter().all(|c| f(c, "v") == 0.0));
}

/// A FakeNavigator that panics in step() once `armed` is set (a bug in the core navigator, an index error).
struct PanicNav {
    inner: FakeNavigator,
    armed: Arc<AtomicBool>,
}

impl Nav for PanicNav {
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
    ) -> nav_loop::NavOut {
        assert!(!self.armed.load(Ordering::SeqCst), "navigator bug");
        Nav::step(&mut self.inner, t, dt, pose, scan, cam_h, a, v, w, v_prev)
    }
    fn observe(&mut self, t: f64, pose: [f64; 3], scan: &navette_core::scan::Scan, cam_h: f64) {
        Nav::observe(&mut self.inner, t, pose, scan, cam_h)
    }
    fn set_request(&mut self, v: f64, w: f64, t: f64) {
        Nav::set_request(&mut self.inner, v, w, t)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A panic in the loop's body while driving still runs the exit path (Python's `finally`): the run returns
/// an error, the base is stopped and parked, meta.json gets its end fields.
#[test]
fn test_a_panic_in_the_loop_still_stops_parks_and_writes_meta() {
    let world = FakeWorld::realtime(Some(3.0), None, (0.0, 0.0, 0.0));
    let fake = FakeRobot::new(&world, CameraOptions::default());
    let mut robot = fake.robot();
    let out = tmp_dir("panic");
    std::fs::create_dir_all(&out).unwrap();
    let armed = Arc::new(AtomicBool::new(false));
    let ctrl: Arc<Mutex<Option<Arc<Controller>>>> = Arc::default();
    let (armed2, ctrl2, out2) = (armed.clone(), ctrl.clone(), out.clone());
    let stop = Arc::new(AtomicBool::new(false));
    let handle = thread::spawn(move || {
        let make_navigator = Box::new(move |odometry: bool, _behaviour: &str| {
            Box::new(PanicNav {
                inner: FakeNavigator::new(odometry, 0.1, 0.6),
                armed: armed2.clone(),
            }) as Box<dyn Nav>
        });
        let args = RunArgs {
            on_controller: Some(Box::new(move |c| *ctrl2.lock().unwrap() = Some(c))),
            ..Default::default()
        };
        nav_loop::run(
            &mut robot,
            &fake_config(),
            &out2,
            &stop,
            make_navigator,
            Box::new(FakeUpFilter::make),
            args,
        )
    });
    let wait = |cond: &dyn Fn() -> bool, what: &str| {
        let t_end = Instant::now() + Duration::from_secs(5);
        while !cond() {
            assert!(Instant::now() < t_end, "timeout waiting for {what}");
            thread::sleep(Duration::from_millis(10));
        }
    };
    wait(&|| ctrl.lock().unwrap().is_some(), "the controller");
    let c = ctrl.lock().unwrap().clone().unwrap();
    assert!(c.start().0);
    wait(&|| c.state() == CtrlState::Driving && c.sent().0 > 0.0, "driving");
    armed.store(true, Ordering::SeqCst);
    let r = handle.join().expect("run() returns, it does not panic");
    assert!(
        matches!(r, Err(nav_loop::RunError::Panic(ref m)) if m.contains("navigator bug")),
        "{r:?}"
    );
    assert_eq!(c.state(), CtrlState::Idle); // stopped, then parked by the exit path
    let calls = fake.fake_base().calls();
    let i_stop = calls
        .iter()
        .rposition(|k| matches!(k, Call::Stop))
        .expect("a Stop");
    assert!(
        calls[i_stop..].iter().any(|k| matches!(k, Call::Park)),
        "{calls:?}"
    );
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(out.join("meta.json")).unwrap()).unwrap();
    assert!(meta.get("steps").is_some() && meta.get("frames").is_some());
}
