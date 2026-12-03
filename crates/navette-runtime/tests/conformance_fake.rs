//! Port of tests/test_conformance_fake.py: the conformance suite (testing::conformance) on the fake robot: it
//! passes, and fake robots that break the contract (wrong sign, wrong unit, no dead-man, bad clock...) are
//! caught. Every check that drives a base runs on a FakeBase only (no robot here).
//!
//! Python breaks a fake by replacing its methods; here a wrapper implements the trait with the broken method
//! and delegates the rest. Two Python cases cannot exist in Rust and are left out: a mask of uint8 and a
//! Fortran-ordered mask (segment() returns a Vec<bool>, row-major by its type).

use std::sync::{Arc, Mutex};

use navette_core::scan::{FreeSpace, ScanParams};
use navette_runtime::interfaces::{
    Base, BaseError, BaseState, BaseStatus, Camera, CameraError, Frame, Imu, ImuSample, Odometry,
};
use navette_runtime::testing::conformance::{self as conf, BaseCheck, CameraCheck, Timebase};
use navette_runtime::testing::fakes::{
    camera_rotation, matmul3, Call, CameraOptions, FakeBase, FakeCamera, FakeImu, FakeRobot, FakeWorld,
    ManualClock,
};

fn world(clock: &ManualClock) -> FakeWorld {
    FakeWorld::new(clock.clock(), None, None, (0.0, 0.0, 0.0))
}

/// FakeBase(world, deadman_s, start_s, balancing, v_sign, w_sign, deadman) on a ManualClock.
fn rig(
    deadman_s: f64,
    start_s: f64,
    v_sign: f64,
    w_sign: f64,
    deadman: bool,
) -> (ManualClock, FakeWorld, Arc<FakeBase>) {
    let clock = ManualClock::default();
    let world = world(&clock);
    let base = Arc::new(FakeBase::with(
        &world, deadman_s, start_s, false, v_sign, w_sign, deadman,
    ));
    (clock, world, base)
}

fn default_rig() -> (ManualClock, FakeWorld, Arc<FakeBase>) {
    rig(0.5, 0.2, 1.0, 1.0, true)
}

fn expect_err(r: Result<(), String>, message: &str) {
    match r {
        Ok(()) => panic!("passed, expected: {message}"),
        Err(e) => assert!(e.contains(message), "{e:?} does not say {message:?}"),
    }
}

// ------------------------------------------------------------------ the fake robot conforms

#[test]
fn test_fake_robot_passes_everything() {
    let clock = ManualClock::default();
    let fake = FakeRobot::new(
        &FakeWorld::new(clock.clock(), Some(2.0), None, (0.0, 0.0, 0.0)),
        CameraOptions::default(),
    );
    let mut robot = fake.robot();
    let base = fake.base.clone().unwrap();
    let inject = || base.fault("motor fault");
    conf::check_robot(
        &mut robot,
        Some(fake.imu.up_c),
        true,
        &BaseCheck::default(),
        Some(&inject),
        &Timebase::manual(&clock),
    )
    .unwrap();
    fake.world.advance();
    let w = fake.world.get();
    assert!(w.x > 0.05 && w.theta > 0.1 && w.v == 0.0, "{w:?}"); // it did drive and turn, and is stopped
    let calls = base.calls();
    assert!(
        matches!(calls[0], Call::Command(..)) && calls.contains(&Call::Start) && calls.contains(&Call::Park)
    );
}

#[test]
fn test_fake_robot_passes_on_the_real_clock() {
    // As a real adapter is checked: the system's clock and sleep (short drives).
    let world = FakeWorld::realtime(None, None, (0.0, 0.0, 0.0));
    let tb = Timebase::system();
    let mut cam = FakeCamera::new(&world, CameraOptions::default());
    conf::check_camera(
        &mut cam,
        &CameraCheck {
            n_frames: 3,
            ..Default::default()
        },
        &tb,
    )
    .unwrap();
    conf::check_imu(&mut FakeImu::new(&world, 20.0, 200.0), None, 0.2, &tb).unwrap();
    let base = FakeBase::with(&world, 0.2, 0.1, false, 1.0, 1.0, true);
    conf::check_base(
        &base,
        &BaseCheck {
            drive_s: 0.3,
            deadman_s: 0.3,
            ..Default::default()
        },
        None,
        &tb,
    )
    .unwrap();
}

#[test]
fn test_fake_camera_sees_the_wall_where_it_is() {
    // The fake world's own geometry: the floor mask ends where the wall is.
    let clock = ManualClock::default();
    let world = FakeWorld::new(clock.clock(), Some(1.5), None, (0.0, 0.0, 0.0));
    let mut cam = FakeCamera::new(&world, CameraOptions::default());
    let mut fs = FreeSpace::new(
        cam.rays().to_vec(),
        cam.rays_low().to_vec(),
        cam.mask_shape(),
        ScanParams::default(),
    )
    .unwrap();
    let up_c = FakeImu::new(&world, 20.0, 200.0).up_c;
    let mut scan_now = |cam: &mut FakeCamera| {
        let mut frame = cam.read().unwrap().expect("a frame");
        let floor = cam.segment(&mut frame).unwrap();
        fs.scan(&floor, &up_c, cam.height).unwrap()
    };
    let scan = scan_now(&mut cam);
    for (b, o) in scan.bearing_deg.iter().zip(&scan.obstacle) {
        if b.abs() < 3.0 {
            assert!((o - 1.5).abs() <= 0.1, "{b} {o}");
        }
    }
    // closer, and turned left: the wall is nearer on the right
    world.with(|s| {
        s.x = 0.5;
        s.theta = 20f64.to_radians();
    });
    clock.advance(0.1);
    let scan = scan_now(&mut cam);
    for (b, o) in scan.bearing_deg.iter().zip(&scan.obstacle) {
        if (b + 20.0).abs() < 1.5 {
            assert!((o - 1.0).abs() <= 0.1, "{b} {o}"); // straight at the wall: bearing -20 deg
        }
        if b.abs() < 1.5 {
            assert!((o - 1.0 / 20f64.to_radians().cos()).abs() <= 0.1, "{b} {o}");
        }
    }
}

// ------------------------------------------------------------------ broken bases are caught

#[test]
fn test_wrong_base_is_caught() {
    // (name, FakeBase's (deadman_s, start_s, v_sign, w_sign, deadman), message)
    type Case<'a> = (&'a str, (f64, f64, f64, f64, bool), &'a str);
    let cases: [Case; 6] = [
        ("v_sign -1", (0.5, 0.2, -1.0, 1.0, true), "forward must be +x"),
        (
            "w_sign -1",
            (0.5, 0.2, 1.0, -1.0, true),
            "counter-clockwise must be +theta",
        ),
        ("v_sign 100", (0.5, 0.2, 100.0, 1.0, true), "units are m, m/s"), // a base that takes cm/s
        ("w_sign 5", (0.5, 0.2, 1.0, 5.0, true), "units are rad, rad/s"), // another unit (5x: < half a turn)
        ("no dead-man", (0.5, 0.2, 1.0, 1.0, false), "dead-man"),
        (
            "start_s 60",
            (0.5, 60.0, 1.0, 1.0, true),
            "not DRIVING 10.0 s after start",
        ),
    ];
    for (name, (dm, st, vs, ws, d), message) in cases {
        let (clock, _, base) = rig(dm, st, vs, ws, d);
        let r = conf::check_base(
            base.as_ref(),
            &BaseCheck::default(),
            None,
            &Timebase::manual(&clock),
        );
        assert!(r.as_ref().is_err_and(|e| e.contains(message)), "{name}: {r:?}");
    }
}

/// What a broken base changes of the FakeBase (Python: the method it replaces).
enum Broken {
    /// command() without the session check
    CommandWithoutSession,
    /// stop() stops, but the session stays open
    StopNotLatched,
    /// stop() closes the session and sends nothing
    StopWithoutBrake,
    /// the base reports FAULT (this reason) after its dead-man fired
    FaultAfterDeadman(String),
    /// park() never done
    ParkNever,
}

struct BrokenBase {
    inner: Arc<FakeBase>,
    world: FakeWorld,
    how: Broken,
    /// StopWithoutBrake: the session the broken stop() closed (Python sets `_session = False`)
    latched: Mutex<bool>,
}

fn broken_base(how: Broken) -> (ManualClock, Arc<BrokenBase>) {
    let (clock, world, inner) = default_rig();
    (
        clock,
        Arc::new(BrokenBase {
            inner,
            world,
            how,
            latched: Mutex::new(false),
        }),
    )
}

impl BrokenBase {
    /// FaultAfterDeadman: the dead-man fired (a session open, the world past its zeroing time).
    fn fault_if_deadman(&self, reason: &str) {
        if self.inner.status_now() != BaseState::Stopped && self.world.advance() >= self.world.get().t_zero {
            self.inner.fault(reason);
        }
    }
}

impl Base for BrokenBase {
    fn balancing(&self) -> bool {
        self.inner.balancing()
    }
    fn odometry(&self) -> Option<Odometry> {
        self.inner.odometry()
    }
    fn start(&self) -> Result<(), BaseError> {
        *self.latched.lock().unwrap() = false;
        self.inner.start()?;
        if let Broken::FaultAfterDeadman(_) = self.how {
            self.world.with(|s| s.t_zero = f64::INFINITY); // a new session: the old dead-man is history
        }
        Ok(())
    }
    fn command(&self, v: f64, w: f64) -> Result<Option<i64>, BaseError> {
        match &self.how {
            Broken::CommandWithoutSession => {
                let now = self.world.advance();
                let dm = self.inner.deadman_s;
                self.world.with(|s| {
                    (s.v, s.w) = (v, w);
                    s.t_zero = now + dm;
                });
                Ok(None)
            }
            Broken::StopWithoutBrake if *self.latched.lock().unwrap() => Ok(None), // session closed: ignored
            Broken::FaultAfterDeadman(reason) => {
                if self.inner.status_now() == BaseState::Driving
                    && self.world.advance() >= self.world.get().t_zero
                {
                    self.inner.fault(reason); // the dead-man fired before this command
                }
                self.inner.command(v, w)
            }
            _ => self.inner.command(v, w),
        }
    }
    fn stop(&self) -> Result<(), BaseError> {
        match self.how {
            Broken::StopNotLatched => {
                self.world.advance();
                self.world.with(|s| (s.v, s.w) = (0.0, 0.0));
                Ok(())
            }
            Broken::StopWithoutBrake => {
                *self.latched.lock().unwrap() = true;
                Ok(())
            }
            _ => self.inner.stop(),
        }
    }
    fn park(&self) -> Result<bool, BaseError> {
        match self.how {
            Broken::ParkNever => Ok(false),
            _ => self.inner.park(),
        }
    }
    fn status(&self) -> Result<BaseStatus, BaseError> {
        if let Broken::FaultAfterDeadman(reason) = &self.how {
            self.fault_if_deadman(reason);
        }
        if matches!(self.how, Broken::StopWithoutBrake) && *self.latched.lock().unwrap() {
            return Ok(BaseStatus::new(BaseState::Stopped));
        }
        self.inner.status()
    }
}

fn check(clock: &ManualClock, base: &dyn Base) -> Result<(), String> {
    conf::check_base(base, &BaseCheck::default(), None, &Timebase::manual(clock))
}

#[test]
fn test_base_moving_before_start_is_caught() {
    let (clock, base) = broken_base(Broken::CommandWithoutSession);
    expect_err(check(&clock, base.as_ref()), "before start() moved");
}

#[test]
fn test_stop_not_latched_is_caught() {
    let (clock, base) = broken_base(Broken::StopNotLatched);
    expect_err(check(&clock, base.as_ref()), "not latched");
}

#[test]
fn test_stop_that_latches_but_does_not_brake_is_caught() {
    // stop() closes the session and sends nothing: the base rolls on until its dead-man fires.
    let (clock, base) = broken_base(Broken::StopWithoutBrake);
    expect_err(check(&clock, base.as_ref()), "stop() did not brake");
}

#[test]
fn test_a_base_that_faults_after_its_dead_man_conforms() {
    // The contract allows both: the session goes on after the dead-man (the fake), or the base reports FAULT
    // until the next start(). A FAULT without a reason is still caught.
    let (clock, base) = broken_base(Broken::FaultAfterDeadman("event deadman".into()));
    check(&clock, base.as_ref()).unwrap();
    assert_eq!(
        base.inner.calls().iter().filter(|c| **c == Call::Start).count(),
        2
    ); // a new session after the FAULT
    let (clock, base) = broken_base(Broken::FaultAfterDeadman(String::new()));
    expect_err(
        check(&clock, base.as_ref()),
        "FAULT after the dead-man without a reason",
    );
}

#[test]
fn test_commanded_velocity_reported_as_measured_is_caught() {
    let (clock, _, base) = default_rig();
    base.set_odometry_hook(Some(Box::new(|o| o.map(|o| Odometry { v: 0.0, ..o }))));
    expect_err(check(&clock, base.as_ref()), "Odometry.v");
}

#[test]
fn test_odometry_on_another_clock_is_caught() {
    let (clock, _, base) = default_rig();
    let wall = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs_f64()
    };
    base.set_odometry_hook(Some(Box::new(move |o| o.map(|o| Odometry { t: wall(), ..o }))));
    expect_err(check(&clock, base.as_ref()), "not on the loop's clock");
}

#[test]
fn test_park_never_done_and_fault_without_reason_are_caught() {
    let (clock, base) = broken_base(Broken::ParkNever);
    expect_err(check(&clock, base.as_ref()), "park() did not return True");
    let (clock, _, base) = default_rig();
    let b = base.clone();
    let inject = move || b.fault("");
    let r = conf::check_base(
        base.as_ref(),
        &BaseCheck::default(),
        Some(&inject),
        &Timebase::manual(&clock),
    );
    expect_err(r, "FAULT without a reason");
    let (clock, _, base) = default_rig();
    let r = conf::check_base(
        base.as_ref(),
        &BaseCheck::default(),
        Some(&|| {}),
        &Timebase::manual(&clock),
    );
    expect_err(r, "no FAULT 2 s after the fault");
}

#[test]
fn test_start_refused_is_a_base_error() {
    let (_, _, base) = default_rig();
    base.set_refuse(Some("not calibrated"));
    match base.start() {
        Err(e @ BaseError::Refused { .. }) => assert!(e.to_string().contains("not calibrated")),
        other => panic!("{other:?}"),
    }
    assert_eq!(base.status().unwrap().state, BaseState::Stopped);
}

// ------------------------------------------------------------------ broken cameras and IMUs are caught

/// A FakeCamera with some of its contract replaced (Python: attributes and methods reassigned).
struct BrokenCamera {
    cam: FakeCamera,
    rays: Option<Vec<[f64; 3]>>,
    rays_low: Option<Vec<[f64; 3]>>,
    mask_shape: Option<(usize, usize)>,
    no_frames: bool,
}

impl BrokenCamera {
    fn new(cam: FakeCamera) -> Self {
        Self {
            cam,
            rays: None,
            rays_low: None,
            mask_shape: None,
            no_frames: false,
        }
    }
}

impl Camera for BrokenCamera {
    fn rays(&self) -> &[[f64; 3]] {
        self.rays.as_deref().unwrap_or(self.cam.rays())
    }
    fn rays_low(&self) -> &[[f64; 3]] {
        self.rays_low.as_deref().unwrap_or(self.cam.rays_low())
    }
    fn mask_shape(&self) -> (usize, usize) {
        self.mask_shape.unwrap_or(self.cam.mask_shape())
    }
    fn read(&mut self) -> Result<Option<Frame>, CameraError> {
        if self.no_frames {
            return Ok(None);
        }
        self.cam.read()
    }
    fn segment(&mut self, frame: &mut Frame) -> Result<Vec<bool>, CameraError> {
        self.cam.segment(frame)
    }
}

fn camera_rig() -> (ManualClock, FakeCamera) {
    let clock = ManualClock::default();
    let cam = FakeCamera::new(&world(&clock), CameraOptions::default());
    (clock, cam)
}

fn check_cam(clock: &ManualClock, cam: &mut dyn Camera, p: CameraCheck) -> Result<(), String> {
    conf::check_camera(cam, &p, &Timebase::manual(clock))
}

#[test]
fn test_wrong_camera_is_caught() {
    let d = CameraCheck::default();
    let (clock, cam) = camera_rig();
    let mut b = BrokenCamera::new(cam);
    b.rays = Some(b.cam.rays().iter().map(|r| [r[1], r[0], r[2]]).collect()); // x and y swapped
    expect_err(check_cam(&clock, &mut b, d), "rays: y must grow with the row");
    let (clock, cam) = camera_rig();
    let mut b = BrokenCamera::new(cam);
    b.rays_low = Some(b.cam.rays().to_vec());
    expect_err(check_cam(&clock, &mut b, d), "rays_low");
    let (clock, cam) = camera_rig();
    let mut b = BrokenCamera::new(cam);
    let (h, w) = b.cam.mask_shape();
    b.mask_shape = Some((w, h));
    assert!(check_cam(&clock, &mut b, d).is_err());
    // (a uint8 mask and a column-major mask: not representable in Rust, see the module doc)
    let (clock, mut cam) = camera_rig();
    cam.latency_s = -5.0; // frames stamped in the future
    expect_err(check_cam(&clock, &mut cam, d), "not on the loop's clock");
    let (clock, cam) = camera_rig();
    let mut b = BrokenCamera::new(cam);
    b.no_frames = true;
    expect_err(check_cam(&clock, &mut b, d), "only 0 frames");
}

fn yaw(deg: f64) -> [[f64; 3]; 3] {
    let (c, s) = (deg.to_radians().cos(), deg.to_radians().sin());
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

fn set_pose(cam: &FakeCamera, r: Option<[[f64; 3]; 3]>, t: [f64; 3]) {
    cam.set_t_base_cam(|m| {
        for i in 0..3 {
            if let Some(r) = r {
                m[i][..3].copy_from_slice(&r[i]);
            }
            m[i][3] = t[i];
        }
    });
}

#[test]
fn test_camera_mounting_outside_the_supported_limits_is_caught() {
    // The navigator takes straight ahead in the scan for the driving direction and ignores the camera's
    // horizontal offset (the Camera contract): a camera looking sideways or far from the base centre fails.
    let d = CameraCheck::default();
    let (clock, mut cam) = camera_rig();
    set_pose(
        &cam,
        Some(matmul3(&yaw(90.0), &camera_rotation(20.0))),
        [0.4, 0.0, 0.0],
    ); // 90 deg left, 0.4 m
    expect_err(
        check_cam(&clock, &mut cam, d),
        "looks +90 deg off the base's forward",
    );
    let (clock, mut cam) = camera_rig();
    set_pose(&cam, None, [0.4, 0.0, 0.3]);
    expect_err(check_cam(&clock, &mut cam, d), "0.40 m from the base centre");
    check_cam(
        &clock,
        &mut cam,
        CameraCheck {
            max_offset_m: 0.5,
            ..d
        },
    )
    .unwrap(); // a large robot says so
               // what a head on a neck gives passes: a few degrees, a few centimetres, any height
    let (clock, mut cam) = camera_rig();
    set_pose(
        &cam,
        Some(matmul3(&yaw(-6.0), &camera_rotation(20.0))),
        [0.04, 0.01, 0.3],
    );
    check_cam(&clock, &mut cam, d).unwrap();
    set_pose(
        &cam,
        Some(matmul3(&yaw(-12.0), &camera_rotation(20.0))),
        [0.04, 0.01, 0.3],
    );
    expect_err(check_cam(&clock, &mut cam, d), "looks -12 deg off");
}

/// A FakeImu whose samples are scaled / biased.
fn imu_rig(scale_acc: f64, scale_gyro: f64, bias: f64) -> (ManualClock, FakeImu) {
    let clock = ManualClock::default();
    let imu = FakeImu::new(&world(&clock), 20.0, 200.0);
    imu.set_hook(Some(Box::new(move |s: Vec<ImuSample>| {
        s.into_iter()
            .map(|s| {
                ImuSample::new(
                    s.t,
                    s.gyro.map(|g| g * scale_gyro + bias),
                    s.acc.map(|a| a * scale_acc),
                )
            })
            .collect()
    })));
    (clock, imu)
}

fn check_imu(clock: &ManualClock, imu: &mut dyn Imu, up_c: Option<[f64; 3]>) -> Result<(), String> {
    conf::check_imu(imu, up_c, 0.5, &Timebase::manual(clock))
}

#[test]
fn test_wrong_imu_is_caught() {
    let (clock, mut imu) = imu_rig(1.0, 1.0, 0.0);
    check_imu(&clock, &mut imu, None).unwrap(); // no expected 'up' given: only "pointing up"
    let (clock, mut imu) = imu_rig(1.0 / 9.81, 1.0, 0.0); // in g
    expect_err(check_imu(&clock, &mut imu, None), "9.81 m/s^2");
    let (clock, mut imu) = imu_rig(-1.0, 1.0, 0.0); // gravity instead of the specific force
    expect_err(check_imu(&clock, &mut imu, None), "must point up");
    let (clock, mut imu) = imu_rig(1.0, 1.0, 30f64.to_radians()); // a gyro in deg/s: tens of "rad/s"
    expect_err(check_imu(&clock, &mut imu, None), "rad/s");
    let (clock, mut imu) = imu_rig(1.0, 1.0, 0.0);
    expect_err(
        check_imu(&clock, &mut imu, Some([0.0, 0.0, 1.0])),
        "deg from the expected 'up'",
    ); // not camera frame
    let clock = ManualClock::default();
    let imu = FakeImu::new(&world(&clock), 20.0, 200.0);
    let mut kept: Vec<ImuSample> = Vec::new();
    imu.set_hook(Some(Box::new(move |s| {
        kept.extend(s);
        kept.clone() // returns old samples again
    })));
    expect_err(check_imu(&clock, &mut imu.clone(), None), "returned twice");
    let clock = ManualClock::default();
    let imu = FakeImu::new(&world(&clock), 20.0, 200.0);
    imu.set_hook(Some(Box::new(|_| Vec::new())));
    expect_err(check_imu(&clock, &mut imu.clone(), None), "0 IMU samples");
}

#[test]
fn test_imu_samples_that_are_not_measurements_are_caught() {
    // The median over the check's samples hid them: one such sample made the attitude NaN for good.
    let cases: [(usize, [f64; 3], &str); 4] = [
        (
            0,
            [0.0; 3],
            "sample 0 of the first read(): |acc| = 0.00, not a measurement",
        ), // zero-filled first read
        (0, [f64::NAN; 3], "sample 0 of the first read() is not finite"),
        (30, [0.0; 3], "of read(): |acc| = 0.00"), // one bad sample later on
        (30, [0.0, f64::INFINITY, 0.0], "of read() is not finite"),
    ];
    for (which, bad, message) in cases {
        let clock = ManualClock::default();
        let imu = FakeImu::new(&world(&clock), 20.0, 200.0);
        let mut n = 0usize;
        imu.set_hook(Some(Box::new(move |mut out: Vec<ImuSample>| {
            for s in out.iter_mut() {
                if n == which {
                    s.acc = bad;
                }
                n += 1;
            }
            out
        })));
        let r = check_imu(&clock, &mut imu.clone(), None);
        assert!(
            r.as_ref().is_err_and(|e| e.contains(message)),
            "{which} {bad:?}: {r:?}"
        );
    }
}
