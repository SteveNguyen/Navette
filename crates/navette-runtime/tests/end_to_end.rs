//! Port of tests/test_end_to_end.py (read side by side): end to end without hardware, the runtime with the
//! REAL core (navette_core's Navigator, UpFilter, FreeSpace) driving the fake robot in a simulated room. The
//! fake camera gives the floor mask of a pinhole camera looking at a floor with walls and boxes from where the
//! fake base is, the fake IMU gives gravity (testing::fakes).
//!
//! Two ways:
//!   - nav_loop::run itself, with its threads, on the real clock (a few seconds each): START explores without
//!     touching anything, STOP stops, stale perception and a silent page halt, the forward behaviour stops
//!     before a box; the teleop test drives the run only through page.py's API, which the port exposes as
//!     RuntimeHandle (control / poll / snapshot / shutdown);
//!   - the same pieces called in the loop's order on a simulated clock (`simulate`): exploration runs to its
//!     end, the controller stops by itself.
//!
//! Python's `read(f)` calls f on the navigator the loop's thread steps; here the navigator is the loop's, so
//! the test hands f to it ([`Probed`]) and gets the answer after the navigator's next step.
//!
//! Not ported: test_preview_shows_the_frontier_and_the_path. It checks the colours of the picture
//! preview.py draws (OpenCV), and the preview renderer is not ported: the Rust loop keeps the picture's data
//! (nav_loop::View) instead. In test_teleop_driven_by_the_page_joystick, the check that the page's HTML has
//! the joystick (`'id="pad"' in GET /`) is left out for the same reason: the HTML page is not ported, only
//! its API.
//!
//! Python's parametrized tests are one test per case, named with the pytest id as a suffix.

mod helpers;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use helpers::{approx, approx_abs, read_csv, robot_toml, tmp_dir};
use navette_core::geometry::{Point2, Pose2};
use navette_core::navigator::{Behaviour, Navigator};
use navette_core::occupancy_grid::OccupancyGrid;
use navette_core::scan::Scan;
use navette_runtime::config::{self, Config};
use navette_runtime::controller::{Controller, ControllerParams, CtrlState};
use navette_runtime::interfaces::{Base, Head, Robot};
use navette_runtime::localization::OdometryLocalization;
use navette_runtime::nav_loop::{self, Nav, NavOut, RunArgs};
use navette_runtime::runtime::{Control, Options, Runtime};
use navette_runtime::testing::fakes::{
    box_, Call, CameraOptions, FakeRobot, FakeWorld, ManualClock, Segment,
};
use navette_runtime::up::{default_up_filter, LiveUp};

/// a 2.6 x 2.2 m room with a box in a corner area; the robot starts at the origin, looking along x
fn room() -> Vec<Segment> {
    [box_(-1.0, -1.1, 1.6, 1.1), box_(0.9, 0.5, 1.2, 0.8)].concat()
}

const BOX_AHEAD_X: f64 = 0.9;

/// a larger room with a box 0.9 m straight ahead
fn box_ahead() -> Vec<Segment> {
    [
        box_(-1.0, -1.5, 3.0, 1.5),
        box_(BOX_AHEAD_X, -0.3, BOX_AHEAD_X + 0.4, 0.3),
    ]
    .concat()
}

/// The reference robot's config (its collision monitor, speeds and watchdogs) on the fake robot.
fn fake_config(stale_s: Option<f64>, page_timeout_s: f64) -> Config {
    let mut cfg = config::load(robot_toml()).unwrap();
    cfg.camera.body_z = 0.35; // the fake camera's height
    cfg.page.timeout_s = page_timeout_s;
    cfg.perception.up_g_s = 0.2;
    if let Some(s) = stale_s {
        cfg.perception.stale_s = s;
    }
    cfg
}

fn realtime(walls: Option<Vec<Segment>>, wall_x: Option<f64>) -> FakeWorld {
    FakeWorld::realtime(wall_x, walls, (0.0, 0.0, 0.0))
}

fn moving(world: &FakeWorld) -> bool {
    world.v() != 0.0 || world.w() != 0.0
}

fn sleep(s: f64) {
    thread::sleep(Duration::from_secs_f64(s));
}

// ------------------------------------------------------------------ the loop, real clock

type Probe = Box<dyn FnOnce(&Navigator) + Send>;
/// What a test asks of one navigator.
type Probes = Arc<Mutex<Vec<Probe>>>;
/// Python: monkeypatch / patch(robot), changes the fake robot before the loop starts
type Patch = Box<dyn FnOnce(&FakeRobot)>;

/// The core's Navigator as the loop's navigator, with what a test asks of it run after each of its steps
/// (Python's `read(f)`).
struct Probed {
    nav: Navigator,
    probes: Probes,
}

impl Probed {
    fn run_probes(&mut self) {
        let probes = std::mem::take(&mut *self.probes.lock().unwrap());
        for p in probes {
            p(&self.nav);
        }
    }
}

impl Nav for Probed {
    fn step(
        &mut self,
        t: f64,
        dt: f64,
        pose: [f64; 3],
        scan: &Scan,
        cam_h: f64,
        a: f64,
        v: f64,
        w: f64,
        v_prev: f64,
    ) -> NavOut {
        let out = Nav::step(&mut self.nav, t, dt, pose, scan, cam_h, a, v, w, v_prev);
        self.run_probes();
        out
    }
    fn observe(&mut self, t: f64, pose: [f64; 3], scan: &Scan, cam_h: f64) {
        Nav::observe(&mut self.nav, t, pose, scan, cam_h);
        self.run_probes();
    }
    fn set_mapping(&mut self, on: bool) {
        Nav::set_mapping(&mut self.nav, on)
    }
    fn set_request(&mut self, v: f64, w: f64, t: f64) {
        Nav::set_request(&mut self.nav, v, w, t)
    }
    fn set_goal(&mut self, x: f64, y: f64, theta: f64) {
        Nav::set_goal(&mut self.nav, x, y, theta)
    }
    fn goal_state(&self) -> String {
        Nav::goal_state(&self.nav)
    }
    fn has_request_look(&self) -> bool {
        true
    }
    fn request_look(&mut self) {
        Nav::request_look(&mut self.nav)
    }
    fn grid(&self) -> Option<&OccupancyGrid> {
        Nav::grid(&self.nav)
    }
    fn grid_mut(&mut self) -> Option<&mut OccupancyGrid> {
        Nav::grid_mut(&mut self.nav)
    }
    fn target(&self) -> Option<Point2> {
        Nav::target(&self.nav)
    }
    fn frontier(&self) -> Option<&[Point2]> {
        Nav::frontier(&self.nav)
    }
    fn path(&self) -> Option<&[Point2]> {
        Nav::path(&self.nav)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// f() on the navigator the loop's thread is stepping, at its next step (2 s at most).
fn read<T: Send + 'static>(probes: &Probes, f: impl FnOnce(&Navigator) -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    probes.lock().unwrap().push(Box::new(move |nav| {
        let _ = tx.send(f(nav));
    }));
    rx.recv_timeout(Duration::from_secs(2))
        .expect("the navigator was not stepped for 2 s")
}

/// Live's keyword arguments: behaviour, patch(robot) (changes the fake robot before the loop starts) and
/// FakeRobot's own (the camera's pitch).
struct LiveOpts {
    behaviour: &'static str,
    patch: Option<Patch>,
    pitch_down_deg: f64,
    /// the robot's head (the fake robot has none)
    head: Option<Box<dyn Head>>,
}

impl Default for LiveOpts {
    fn default() -> Self {
        Self {
            behaviour: "explore",
            patch: None,
            pitch_down_deg: 20.0,
            head: None,
        }
    }
}

type Rows = Vec<HashMap<String, String>>;

/// nav_loop::run on a FakeRobot in a thread, with the navigator and the attitude filter the command line
/// builds (nav_loop::default_navigator's, up::default_up_filter).
struct Live {
    fake: FakeRobot,
    world: FakeWorld,
    cfg: Config,
    out: PathBuf,
    navs: Arc<Mutex<Vec<Probes>>>,
    logs: Arc<Mutex<Vec<String>>>,
    ctrl: Arc<Mutex<Option<Arc<Controller>>>>,
    page_status: Arc<Mutex<Option<nav_loop::SharedStatus>>>,
    stop: Arc<AtomicBool>,
    thread: Mutex<Option<thread::JoinHandle<()>>>,
}

impl Live {
    fn new(out: &Path, world: &FakeWorld, cfg: Config, o: LiveOpts) -> Self {
        let camera = CameraOptions {
            pitch_down_deg: o.pitch_down_deg,
            ..Default::default()
        };
        let fake = FakeRobot::new(world, camera);
        if let Some(p) = o.patch {
            p(&fake);
        }
        let mut robot = fake.robot();
        robot.head = o.head;
        let behaviour = o.behaviour.to_owned();
        let forward_v = cfg.behaviour.forward_v;
        // loop.default_navigator: a bad parameter fails here, before the loop starts
        let _ = nav_loop::default_navigator(&cfg, &behaviour, forward_v).expect("navigator parameters");
        let navs: Arc<Mutex<Vec<Probes>>> = Arc::default();
        let logs: Arc<Mutex<Vec<String>>> = Arc::default();
        let ctrl: Arc<Mutex<Option<Arc<Controller>>>> = Arc::default();
        let stop = Arc::new(AtomicBool::new(false));
        let (navs2, logs2, ctrl2, stop2) = (navs.clone(), logs.clone(), ctrl.clone(), stop.clone());
        let page_status: Arc<Mutex<Option<nav_loop::SharedStatus>>> = Arc::default();
        let status2 = page_status.clone();
        let (cfg2, out2) = (cfg.clone(), out.to_path_buf());
        let thread = thread::spawn(move || {
            let cfg_nav = cfg2.clone();
            let b = behaviour.clone();
            // default_navigator's make(odometry): the launch behaviour (Python's make(odometry) ignores the
            // loop's behaviour argument)
            let make_navigator = Box::new(move |odometry: bool, _behaviour: &str| {
                let probes: Probes = Arc::default();
                navs2.lock().unwrap().push(probes.clone());
                let nav = nav_loop::new_navigator(&cfg_nav, &b, forward_v, odometry).unwrap();
                Box::new(Probed { nav, probes }) as Box<dyn Nav>
            });
            let args = RunArgs {
                behaviour: Some(behaviour),
                on_controller: Some(Box::new(move |c| *ctrl2.lock().unwrap() = Some(c))),
                on_page: Some(Box::new(move |_, status, _| {
                    *status2.lock().unwrap() = Some(status)
                })),
                log: Arc::new(move |m: &str| logs2.lock().unwrap().push(m.to_owned())),
                ..Default::default()
            };
            nav_loop::run(
                &mut robot,
                &cfg2,
                &out2,
                &stop2,
                make_navigator,
                Box::new(default_up_filter),
                args,
            )
            .expect("the loop");
        });
        let r = Self {
            fake,
            world: world.clone(),
            cfg,
            out: out.to_path_buf(),
            navs,
            logs,
            ctrl,
            page_status,
            stop,
            thread: Mutex::new(Some(thread)),
        };
        r.wait(|| r.logs().iter().any(|m| m == "ready"), "the loop", 10.0);
        r
    }

    fn ctrl(&self) -> Arc<Controller> {
        self.ctrl.lock().unwrap().clone().expect("the controller")
    }

    /// Change the loop's status, as the page sets its goal and mode.
    fn with_status(&self, f: impl FnOnce(&mut nav_loop::Status)) {
        let s = self.page_status.lock().unwrap().clone().expect("the status");
        f(&mut s.lock().unwrap());
    }

    fn logs(&self) -> Vec<String> {
        self.logs.lock().unwrap().clone()
    }

    /// The probes of the latest navigator (Python: r.navs[-1]).
    fn nav(&self) -> Probes {
        self.navs.lock().unwrap().last().expect("a navigator").clone()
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

    fn start(&self) {
        let ctrl = self.ctrl();
        assert_eq!(ctrl.start(), (true, "starting".to_owned()));
        self.wait(|| ctrl.state() == CtrlState::Driving, "DRIVING", 10.0);
    }

    fn moving(&self) -> bool {
        moving(&self.world)
    }

    /// Stop the loop (joined within 8 s); steps.csv.
    fn end(&self) -> Rows {
        self.stop.store(true, Ordering::SeqCst);
        let t_end = Instant::now() + Duration::from_secs(8);
        while self.alive() && Instant::now() < t_end {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!self.alive());
        if let Some(t) = self.thread.lock().unwrap().take() {
            t.join().expect("the loop thread");
        }
        read_csv(&self.out.join("steps.csv")).1
    }
}

fn f(row: &HashMap<String, String>, key: &str) -> f64 {
    row[key]
        .parse()
        .unwrap_or_else(|_| panic!("{key}: {:?}", row[key]))
}

fn free_cells(grid: &OccupancyGrid) -> usize {
    grid.masks().1.iter().filter(|b| **b).count()
}

#[test]
fn test_start_explores_without_collision_and_stop_stops() {
    let world = realtime(Some(room()), None);
    let r = Live::new(
        &tmp_dir("e2e-explore"),
        &world,
        fake_config(None, 0.0),
        LiveOpts::default(),
    );
    assert!(r.fake.fake_base().calls().is_empty() && !r.moving()); // nothing before START
    r.start();
    r.wait(|| r.moving(), "the first motion", 10.0);
    sleep(4.0); // exploring
    let ctrl = r.ctrl();
    assert_eq!(ctrl.state(), CtrlState::Driving, "{}", ctrl.reason());
    let nav = r.nav();
    assert_eq!(
        read(&nav, |n| (n.params().behaviour, n.params().odometry)),
        (Behaviour::Explore, true)
    );
    assert!(approx(read(&nav, |n| n.params().safety.latency), 0.9 + 0.63));
    let free = read(&nav, |n| free_cells(n.grid()));
    assert!(free > 400, "{free}"); // > 1 m^2 of floor mapped (0.05 m cells)
    r.fake.stop("button"); // the robot's own stop control
    r.wait(|| ctrl.state() == CtrlState::Idle, "IDLE after STOP", 10.0);
    world.advance();
    let pose = (world.x(), world.y(), world.theta());
    let calls = r.fake.fake_base().calls();
    assert!(!r.moving() && calls[calls.len() - 2..] == [Call::Stop, Call::Park]);
    sleep(0.3);
    world.advance();
    assert_eq!((world.x(), world.y(), world.theta()), pose); // and it stays stopped
    let steps = r.end();
    let driven: Vec<_> = steps.iter().filter(|s| s["ctrl"] == "DRIVING").collect();
    assert!(
        driven
            .iter()
            .all(|s| ["SPIN", "LOOK", "DRIVE"].contains(&s["state"].as_str()))
            && driven.len() > 20,
        "{}",
        driven.len()
    );
    assert!(driven.iter().any(|s| f(s, "v") != 0.0 || f(s, "w") != 0.0));
    assert!(world.theta().abs() > 0.3 || world.x().hypot(world.y()) > 0.1); // it did turn or drive
    assert!(world.min_clearance() > r.cfg.footprint.radius); // no collision
    assert!(steps.iter().all(|s| approx_abs(f(s, "cam_h"), 0.35, 1e-3)));
    assert!(steps
        .iter()
        .all(|s| approx_abs(f(s, "pitch_down_deg"), 20.0, 0.2))); // the real UpFilter
}

/// The camera stops giving frames while the robot drives: no navigator output, the watchdog halts.
#[test]
fn test_stale_perception_halts() {
    let world = realtime(Some(room()), None);
    let r = Live::new(
        &tmp_dir("e2e-stale"),
        &world,
        fake_config(Some(0.5), 0.0),
        LiveOpts::default(),
    );
    r.start();
    r.wait(|| r.moving(), "the first motion", 10.0);
    r.fake.camera.freeze(true); // None: no new frame
    let ctrl = r.ctrl();
    r.wait(|| ctrl.state() == CtrlState::Idle, "the halt", 10.0);
    assert!(
        ctrl.reason() == "watchdog: no navigator output for 0.5 s" && !r.moving(),
        "{}",
        ctrl.reason()
    );
    assert_eq!(r.fake.fake_base().calls().last(), Some(&Call::Stop)); // halted, not parked
    r.end();
}

/// Page dead-man: the run goes on while the page polls, and halts when it goes silent. The page's poll is
/// RuntimeHandle::poll; here, as in Python, the controller's page_alive (what the poll calls).
#[test]
fn test_silent_page_halts() {
    let world = realtime(Some(room()), None);
    let r = Live::new(
        &tmp_dir("e2e-page"),
        &world,
        fake_config(None, 0.6),
        LiveOpts::default(),
    );
    r.start();
    let ctrl = r.ctrl();
    let t_end = Instant::now() + Duration::from_secs_f64(1.5);
    while Instant::now() < t_end {
        // the page's poll
        ctrl.page_alive();
        sleep(0.1);
    }
    assert!(ctrl.state() == CtrlState::Driving && r.moving());
    r.wait(|| ctrl.state() == CtrlState::Idle, "the halt", 10.0);
    assert!(
        ctrl.reason().contains("phone page silent") && !r.moving(),
        "{}",
        ctrl.reason()
    );
    r.end();
}

/// Not moving, and not moved for `seconds`.
fn at_rest(world: &FakeWorld, seconds: f64) -> bool {
    world.advance();
    let x = world.x();
    sleep(seconds);
    world.advance();
    world.x() == x && !moving(world)
}

#[test]
fn test_forward_stops_before_the_box() {
    let world = realtime(Some(box_ahead()), None);
    let opts = LiveOpts {
        behaviour: "forward",
        ..Default::default()
    };
    let r = Live::new(&tmp_dir("e2e-forward"), &world, fake_config(None, 0.0), opts);
    r.start();
    r.wait(|| world.x() > 0.3, "the drive", 15.0);
    assert!(approx(world.v(), 0.15), "{}", world.v()); // the requested speed, under the controller's cap

    // stopped for 1 s (a blind stop, then a short advance, come first); Python's at_rest reads world.x
    // without advancing it first
    let rest = || {
        let x = world.x();
        sleep(1.0);
        world.advance();
        world.x() == x && !r.moving()
    };
    r.wait(rest, "the stop", 20.0);
    let gap = BOX_AHEAD_X - world.x(); // base centre to the box's near face
    let sp = read(&r.nav(), |n| n.params().safety);
    // The box ends up filling the image bottom: no floor is seen in front of it any more, and the collision
    // monitor lets nothing closer. That is where the camera's view of the floor starts: 0.35 m for this
    // camera (0.35 m high, lower edge of the view 45 deg down), within a frame's travel.
    assert!(sp.radius + sp.margin < gap && gap < 0.42, "{gap}");
    assert!(world.y().abs() < 0.02 && approx_abs(world.min_clearance(), gap, 1e-6));
    assert_eq!(r.ctrl().state(), CtrlState::Driving); // held by the collision monitor, not halted
    let steps = r.end();
    assert!(steps.iter().all(|s| s["state"] == "FORWARD"));
    let last = steps.last().unwrap();
    assert!(f(last, "v") == 0.0 && f(last, "v_req") == 0.15);
}

/// --behaviour teleop, the real core, driven only through the page's API (RuntimeHandle) as the phone's
/// joystick does (~10 Hz posts while the thumb is down): it drives, stops by itself when the posts stop
/// (operator dead-man), is held by the collision monitor before the box while the joystick still says
/// forward, turns in place, and STOP stops. The session name is in meta.json.
#[test]
fn test_teleop_driven_by_the_page_joystick() {
    let world = realtime(Some(box_ahead()), None);
    let fake = FakeRobot::new(&world, CameraOptions::default());
    let cfg = fake_config(None, 0.0);
    let logs: Arc<Mutex<Vec<String>>> = Arc::default();
    let logs2 = logs.clone();
    let mut options = Options::new(tmp_dir("e2e-teleop"));
    options.behaviour = Some("teleop".into());
    options.session = Some("home-1".into());
    options.log = Some(Arc::new(move |m: &str| logs2.lock().unwrap().push(m.to_owned())));
    let c = Runtime::spawn(fake.robot(), &cfg, options).expect("the runtime");
    let ctrl = c.page().ctrl.clone();
    let wait = |cond: &dyn Fn() -> bool, what: &str, timeout_s: f64| {
        let t_end = Instant::now() + Duration::from_secs_f64(timeout_s);
        while !cond() {
            assert!(
                Instant::now() < t_end && !c.finished(),
                "timeout waiting for {what}: {:?}",
                logs.lock().unwrap()
            );
            thread::sleep(Duration::from_millis(10));
        }
    };
    wait(
        &|| logs.lock().unwrap().iter().any(|m| m == "ready"),
        "the loop",
        10.0,
    );
    assert_eq!(c.poll().run.behaviour, "teleop"); // joystick shown
    assert!(c.control(Control::Start { mode: None }).ok);
    wait(&|| ctrl.state() == CtrlState::Driving, "DRIVING", 10.0);

    let joystick = |v: f64, w: f64, seconds: f64, until: Option<&dyn Fn() -> bool>| {
        let t_end = Instant::now() + Duration::from_secs_f64(seconds);
        while Instant::now() < t_end && !until.is_some_and(|u| u()) {
            assert!(c.control(Control::Teleop { v, w }).ok);
            sleep(0.1);
        }
    };

    sleep(0.5);
    assert!(!moving(&world)); // no request yet
    joystick(0.15, 0.0, 1.5, None);
    world.advance();
    assert!(
        world.x() > 0.1 && approx(world.v(), 0.15),
        "{} {}",
        world.x(),
        world.v()
    );
    wait(&|| !moving(&world), "the operator's dead-man", 2.0); // thumb up: no more posts
    assert_eq!(ctrl.state(), CtrlState::Driving); // not halted, just no request

    let held = || {
        let s = c.poll().run;
        s.v_req == 0.15 && s.v_ok == 0.0 && !moving(&world)
    };
    joystick(0.15, 0.0, 10.0, Some(&held)); // toward the box until the collision monitor holds it
    assert!(held());
    world.advance();
    let gap = BOX_AHEAD_X - world.x();
    // Python reads the navigator's (r.navs[-1].safety); the handle does not expose the loop's navigator: the
    // same parameters, from the navigator the runtime builds for this config
    let sp = nav_loop::new_navigator(&cfg, "teleop", cfg.behaviour.forward_v, true)
        .unwrap()
        .params()
        .safety;
    assert!(sp.radius + sp.margin < gap && gap < 0.45, "{gap}");
    let theta = world.theta();
    joystick(0.0, 0.5, 1.0, None); // a turn in place is not held
    world.advance();
    assert!(world.theta() - theta > 0.2 && approx_abs(BOX_AHEAD_X - world.x(), gap, 0.01));
    assert!(c.control(Control::Stop).ok);
    wait(&|| ctrl.state() == CtrlState::Idle, "IDLE after STOP", 10.0);
    c.shutdown().expect("the run");
    let steps = read_csv(&c.out_dir().join("steps.csv")).1;
    let driven: Vec<_> = steps.iter().filter(|s| s["run"] == "1").collect();
    assert!(!driven.is_empty() && driven.iter().all(|s| s["state"] == "TELEOP"));
    assert!(world.min_clearance() > sp.radius + sp.margin);
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(c.out_dir().join("meta.json")).unwrap()).unwrap();
    assert!(meta["session"] == "home-1" && meta["args"]["behaviour"] == "teleop");
}

/// A wall 1 m ahead, forward behaviour, and an IMU whose very first sample is zero (a driver's first read)
/// or NaN. That one sample used to make 'up' NaN for good: the camera height NaN, a scan that sees nothing,
/// and the collision monitor granting ~0.1 m/s for ever: the robot drove through the wall, no watchdog
/// tripping. Now the sample is ignored and the robot stops before the wall as with a healthy IMU.
fn bad_first_imu_sample(bad: [f64; 3]) {
    let world = realtime(None, Some(1.0));
    let first = Arc::new(AtomicBool::new(true));
    let first2 = first.clone();
    let patch = Box::new(move |fake: &FakeRobot| {
        fake.imu.set_hook(Some(Box::new(move |mut out| {
            if !out.is_empty() && first2.load(Ordering::SeqCst) {
                first2.store(false, Ordering::SeqCst);
                out[0].acc = bad;
            }
            out
        })));
    });
    let opts = LiveOpts {
        behaviour: "forward",
        patch: Some(patch),
        ..Default::default()
    };
    let r = Live::new(&tmp_dir("e2e-imu"), &world, fake_config(None, 0.0), opts);
    r.start();
    r.wait(|| world.x() > 0.2, "the drive", 15.0);
    r.wait(|| at_rest(&world, 1.0), "the stop", 20.0);
    let sp = read(&r.nav(), |n| n.params().safety);
    let x = world.x();
    assert!(sp.radius + sp.margin < 1.0 - x && 1.0 - x < 0.5, "{x}"); // stopped before the wall
                                                                      // held by the collision monitor
    assert!(r.ctrl().state() == CtrlState::Driving && !first.load(Ordering::SeqCst));
    let steps = r.end();
    assert!(steps.iter().all(|s| approx_abs(f(s, "cam_h"), 0.35, 1e-3)));
    assert!(steps
        .iter()
        .all(|s| approx_abs(f(s, "pitch_down_deg"), 20.0, 0.2)));
}

#[test]
fn test_a_bad_first_imu_sample_does_not_blind_the_robot_zero() {
    bad_first_imu_sample([0.0; 3]);
}

#[test]
fn test_a_bad_first_imu_sample_does_not_blind_the_robot_nan() {
    bad_first_imu_sample([f64::NAN; 3]);
}

/// Only NaN samples from some moment on: no 'up', so no step and no output, and the stale-perception
/// watchdog halts.
#[test]
fn test_an_imu_that_turns_to_garbage_halts_the_drive() {
    let world = realtime(Some(box_ahead()), None);
    let opts = LiveOpts {
        behaviour: "forward",
        ..Default::default()
    };
    let r = Live::new(&tmp_dir("e2e-garbage"), &world, fake_config(Some(0.5), 0.0), opts);
    r.start();
    r.wait(|| r.moving(), "the first motion", 10.0);
    r.fake.imu.set_hook(Some(Box::new(|out| {
        out.into_iter()
            .map(|mut s| {
                s.acc = [f64::NAN; 3];
                s
            })
            .collect()
    })));
    let ctrl = r.ctrl();
    r.wait(|| ctrl.state() == CtrlState::Idle, "the halt", 10.0);
    assert!(
        ctrl.reason() == "watchdog: no navigator output for 0.5 s" && !r.moving(),
        "{}",
        ctrl.reason()
    );
    world.advance();
    assert!(world.x() < 0.3, "{}", world.x()); // within the watchdog's time of the first bad sample
    let steps = r.end();
    assert!(steps
        .iter()
        .all(|s| f(s, "cam_h").is_finite() && f(s, "v").is_finite()));
}

/// Camera pitched up (no ray below the horizon: the scan sees nothing at all) or straight down (it only sees
/// the floor under the robot). Open floor, forward behaviour: the robot must not advance. The collision
/// monitor alone let it creep at ~0.1 m/s on a scan that sees nothing.
fn no_floor_ahead(pitch_down_deg: f64) {
    let world = realtime(None, None);
    let opts = LiveOpts {
        behaviour: "forward",
        pitch_down_deg,
        ..Default::default()
    };
    let r = Live::new(&tmp_dir("e2e-nofloor"), &world, fake_config(None, 0.0), opts);
    r.start();
    sleep(2.5);
    world.advance();
    assert!(world.x() == 0.0 && world.v() == 0.0);
    let ctrl = r.ctrl();
    // fresh outputs, all holding still
    assert!(
        ctrl.state() == CtrlState::Driving && ctrl.sent().0 == 0.0,
        "{}",
        ctrl.reason()
    );
    let steps: Vec<_> = r.end().into_iter().filter(|s| s["ctrl"] == "DRIVING").collect();
    assert!(steps.len() > 10 && steps.iter().all(|s| f(s, "v") == 0.0 && f(s, "v_req") == 0.15));
}

#[test]
fn test_a_camera_that_sees_no_floor_ahead_gives_no_translation_up() {
    no_floor_ahead(-40.0);
}

#[test]
fn test_a_camera_that_sees_no_floor_ahead_gives_no_translation_straight_down() {
    no_floor_ahead(90.0);
}

// ------------------------------------------------------------------ simulated clock

/// What on_step sees: (nav, floor, scan, pose, out).
type OnStep<'a> = &'a mut dyn FnMut(&Navigator, &[bool], &Scan, [f64; 3], &NavOut);

/// The loop's pieces in its order, single-threaded on a ManualClock: perception at the camera's rate
/// (odometry, IMU -> LiveUp with the real UpFilter, mask -> scan -> real Navigator -> Controller::set_nav)
/// and Controller::tick at 20 Hz. START at the first step; runs `seconds` of robot time, or until the
/// controller is back to IDLE. Returns (controller, navigator, outputs).
fn simulate(
    world: &FakeWorld,
    clock: &ManualClock,
    cfg: &Config,
    behaviour: &str,
    seconds: f64,
    on_step: OnStep,
) -> (Controller, Navigator, Vec<NavOut>) {
    let camera_opts = CameraOptions {
        period_s: 0.1,
        ..Default::default()
    };
    let fake = FakeRobot::new(world, camera_opts);
    let Robot {
        mut camera,
        mut imu,
        base,
        ..
    } = fake.robot();
    let base: Arc<dyn Base> = base.expect("a base");
    let mut fs = nav_loop::free_space(camera.as_ref()).unwrap();
    let mut up = LiveUp::new(
        Box::new(default_up_filter),
        cfg.perception.up_g_s,
        cfg.perception.imu_max_age_s,
        None,
    );
    let mut loc = OdometryLocalization::new(false);
    let ctrl = Controller::new(
        Some(base.clone()),
        cfg.controller.v_max,
        cfg.controller.w_max,
        ControllerParams {
            stale_s: cfg.perception.stale_s,
            start_timeout_s: cfg.controller.start_timeout_s,
            clock: clock.clock(),
            log: Arc::new(|_: &str| {}),
            ..Default::default()
        },
    );
    let mut nav = nav_loop::new_navigator(cfg, behaviour, cfg.behaviour.forward_v, true).unwrap();
    let (mut outs, mut t_prev): (Vec<NavOut>, Option<f64>) = (Vec::new(), None);
    let t_end = clock.now() + seconds;
    while clock.now() < t_end && !(!outs.is_empty() && ctrl.state() == CtrlState::Idle) {
        clock.advance(0.05);
        if let Some(mut frame) = camera.read().unwrap() {
            loc.update(base.odometry().as_ref(), None);
            up.add(imu.read());
            if let Some(up_c) = up.up_at(frame.t) {
                if outs.is_empty() {
                    assert_eq!(ctrl.start(), (true, "starting".to_owned()));
                }
                let (cam_h, cam_heading) = nav_loop::camera_pose(&frame.t_base_cam, &up_c, cfg.camera.body_z);
                let (x, y, th) = loc.pose().unwrap();
                let pose = [x, y, th + cam_heading];
                let floor = camera.segment(&mut frame).unwrap();
                let scan = fs.scan(&floor, &up_c, cam_h).unwrap();
                let dt = t_prev.map_or(0.1, |tp| frame.t - tp);
                let out: NavOut = nav
                    .step(
                        frame.t,
                        dt,
                        Pose2::new(pose[0], pose[1], pose[2]),
                        &scan,
                        cam_h,
                        0.0,
                        0.0,
                        0.0,
                        ctrl.sent().0,
                    )
                    .into();
                ctrl.set_nav(&out, frame.t, ctrl.run());
                outs.push(out.clone());
                t_prev = Some(frame.t);
                on_step(&nav, &floor, &scan, pose, &out);
            }
        }
        ctrl.tick();
    }
    world.advance();
    (ctrl, nav, outs)
}

/// START -> the room is explored without touching anything -> the navigator says finished -> the controller
/// stops and parks the base. About a minute of robot time.
#[test]
fn test_exploration_runs_to_its_end() {
    let clock = ManualClock::default();
    let world = FakeWorld::new(clock.clock(), None, Some(room()), (0.0, 0.0, 0.0));
    // a step where the planner has a path (Python keeps it for the preview test)
    let mut planned: Option<(Vec<Point2>, Vec<Point2>, Option<Point2>)> = None;
    let mut on_step = |nav: &Navigator, _: &[bool], _: &Scan, _: [f64; 3], _: &NavOut| {
        if planned.is_none() && nav.path().is_some() && !nav.frontier().is_empty() {
            planned = Some((
                nav.frontier().to_vec(),
                nav.path().unwrap().to_vec(),
                nav.target(),
            ));
        }
    };
    let cfg = fake_config(None, 0.0);
    let (ctrl, nav, outs) = simulate(&world, &clock, &cfg, "explore", 180.0, &mut on_step);
    assert!(
        ctrl.state() == CtrlState::Idle && ctrl.reason() == "exploration finished",
        "{:?} {}",
        ctrl.state(),
        ctrl.reason()
    );
    assert!(world.v() == 0.0 && world.w() == 0.0);
    let last = outs.last().unwrap();
    assert!(last.finished && last.state == "DONE" && nav.target().is_none());
    let states: std::collections::BTreeSet<&str> = outs.iter().map(|o| o.state.as_str()).collect();
    assert_eq!(states, ["SPIN", "LOOK", "DRIVE", "DONE"].into());
    assert!(world.min_clearance() > cfg.footprint.radius + 0.1); // well clear of the walls and the box
    assert!(outs.iter().map(|o| o.v).fold(f64::NEG_INFINITY, f64::max) > 0.1);
    // the room is 2.6 x 2.2 m less the 0.3 x 0.3 m box and what lies within a cell of a wall: most of it is
    // mapped free
    let free_m2 = free_cells(nav.grid()) as f64 * nav.grid().params().res.powi(2);
    assert!(
        0.8 * (2.6 * 2.2 - 0.09) < free_m2 && free_m2 < 2.6 * 2.2,
        "{free_m2}"
    );
    // the planner's frontier cells, path and target are exposed for the preview, in the map frame (the room)
    let (frontier, path, target) = planned.expect("a step with a plan");
    assert!(path.len() >= 2 && target.is_some());
    for pts in [&frontier, &path] {
        // cell centres: within the room, to a few cells (range error at the far walls)
        assert!(
            pts.iter()
                .all(|p| p[0] > -1.15 && p[0] < 1.75 && p[1].abs() < 1.25),
            "{pts:?}"
        );
    }
}

/// `[survey]` (Rust runtime only): after START the robot holds still and maps before its first move; while it
/// drives, frames are not added to the map; it surveys again after every_m. The fake robot has no head, so a
/// survey looks straight ahead only.
#[test]
fn test_survey_maps_standing_still_and_holds_while_it_looks() {
    let world = realtime(Some(room()), None);
    let mut cfg = fake_config(None, 0.0);
    cfg.survey = config::Survey {
        enabled: true,
        still_s: 0.3,
        still_v: 0.02,
        still_w: 0.05,
        every_m: 0.3,
        every_deg: 45.0,
        yaw_deg: 0.0,
        n_frames: 3,
        settle_s: 0.0,
        ..config::survey_off()
    };
    let r = Live::new(&tmp_dir("e2e-survey"), &world, cfg, LiveOpts::default());
    r.start();
    r.wait(|| r.moving(), "the first motion", 10.0);
    sleep(6.0);
    let ctrl = r.ctrl();
    assert_eq!(ctrl.state(), CtrlState::Driving, "{}", ctrl.reason());
    let steps = r.end();
    let states: Vec<&str> = steps.iter().map(|s| s["state"].as_str()).collect();
    let first_drive = states.iter().position(|s| *s != "SURVEY").expect("it drove");
    assert!(first_drive >= 3, "the START survey's frames first: {states:?}");
    assert!(steps[..first_drive]
        .iter()
        .all(|s| f(s, "v") == 0.0 && f(s, "w") == 0.0));
    // surveyed again on the way: a SURVEY row after a driving one
    assert!(
        states[first_drive..].contains(&"SURVEY"),
        "no survey after every_m / every_deg: {states:?}"
    );
    assert!(world.min_clearance() > r.cfg.footprint.radius); // no collision
}

/// What a [`TurnHead`] was asked: its yaws, its moves back, its yaw now.
#[derive(Default)]
struct TurnLog {
    yaws: Vec<f64>,
    backs: usize,
    yaw: f64,
}

/// A head that turns and does not glance (the microduck's), its moves instant.
struct TurnHead(Arc<Mutex<TurnLog>>);

impl Head for TurnHead {
    fn move_s(&self) -> f64 {
        0.2
    }
    fn look_down(&mut self) {
        panic!("never called: glances false");
    }
    fn look_back(&mut self) {
        let mut l = self.0.lock().unwrap();
        l.backs += 1;
        l.yaw = 0.0;
    }
    fn is_back(&mut self) -> bool {
        self.0.lock().unwrap().yaw == 0.0
    }
    fn glances(&self) -> bool {
        false
    }
    fn look_yaw(&mut self, yaw: f64) -> bool {
        let mut l = self.0.lock().unwrap();
        l.yaws.push(yaw);
        l.yaw = yaw;
        true
    }
}

/// microduck-python's tests/test_survey.py ON, surveying at START only: a 30 deg sweep at 20 deg/s.
fn sweep_cfg() -> Config {
    let mut cfg = fake_config(None, 0.0);
    cfg.survey = config::Survey {
        enabled: true,
        still_s: 0.5,
        yaw_deg: 30.0,
        yaw_rate_dps: 20.0,
        settle_s: 0.5,
        ..config::survey_off()
    };
    cfg
}

fn known(nav: &Navigator) -> usize {
    let (obstacle, free) = nav.grid().masks();
    obstacle.iter().chain(free.iter()).filter(|b| **b).count()
}

/// Surveys at START (sweep), then explores for 3 s: (the cells known after the survey, how many more after).
fn sweep_then_drive(name: &str, map_moving: bool) -> (usize, usize) {
    let world = realtime(Some(room()), None);
    let mut cfg = sweep_cfg();
    cfg.survey.map_moving = map_moving;
    let head = Arc::new(Mutex::new(TurnLog::default()));
    let opts = LiveOpts {
        head: Some(Box::new(TurnHead(head.clone()))),
        ..Default::default()
    };
    let r = Live::new(&tmp_dir(name), &world, cfg, opts);
    r.start();
    let t_start = Instant::now();
    r.wait(|| r.moving(), "the first motion", 15.0);
    assert!(
        t_start.elapsed().as_secs_f64() > 0.5 + 0.5 + 6.0 * 0.9,
        "held through the survey"
    );
    {
        let h = head.lock().unwrap();
        let max = h.yaws.iter().cloned().fold(f64::MIN, f64::max);
        let min = h.yaws.iter().cloned().fold(f64::MAX, f64::min);
        assert!(max > 25f64.to_radians() && min < -25f64.to_radians());
        assert_eq!(h.backs, 1);
    }
    let after_survey = read(&r.nav(), known);
    assert!(after_survey > 0);
    sleep(3.0);
    let grew = read(&r.nav(), known) - after_survey;
    assert_eq!(r.ctrl().state(), CtrlState::Driving, "{}", r.ctrl().reason());
    let steps = r.end();
    let states: Vec<&str> = steps
        .iter()
        .filter(|s| s["ctrl"] == "DRIVING")
        .map(|s| s["state"].as_str())
        .collect();
    assert_eq!(states[0], "SURVEY");
    assert!(states.iter().any(|s| *s != "SURVEY"), "it drove");
    assert!(world.min_clearance() > r.cfg.footprint.radius);
    (after_survey, grew)
}

/// `[survey] yaw_rate_dps`: the START survey holds, maps ahead and through a continuous head sweep, sends the
/// head back; then explore drives on that map and adds nothing to it while it moves.
#[test]
fn test_explore_sweeps_first_then_drives_without_adding_to_the_map() {
    let (_, grew) = sweep_then_drive("e2e-sweep", false);
    assert_eq!(grew, 0, "mapped while moving");
}

/// `[survey] map_moving`: the same, and the frames taken while it drives go into the map too.
#[test]
fn test_map_moving_maps_while_it_drives() {
    let (_, grew) = sweep_then_drive("e2e-map-moving", true);
    assert!(grew > 0, "nothing mapped while moving");
}

/// `[survey] turn_deg`: a sweep, a half turn in place through the controller, a second sweep.
#[test]
fn test_explore_turns_by_half_between_its_two_sweeps() {
    let world = realtime(Some(room()), None);
    let mut cfg = sweep_cfg();
    cfg.survey.turn_deg = 180.0;
    cfg.survey.turn_w = 0.6;
    let head = Arc::new(Mutex::new(TurnLog::default()));
    let opts = LiveOpts {
        head: Some(Box::new(TurnHead(head.clone()))),
        ..Default::default()
    };
    let r = Live::new(&tmp_dir("e2e-survey-turn"), &world, cfg, opts);
    r.start();
    r.wait(|| head.lock().unwrap().backs == 1, "the first sweep", 15.0);
    r.wait(|| head.lock().unwrap().backs == 2, "the second sweep", 30.0);
    world.advance();
    let th = world.theta().to_degrees();
    let wrapped = th - 360.0 * (th / 360.0).round();
    assert!((wrapped.abs() - 180.0).abs() < 15.0, "{th}");
    assert!(world.x().abs() < 0.02 && world.y().abs() < 0.02, "in place");
    let steps = r.end();
    let turning: Vec<_> = steps
        .iter()
        .filter(|s| s["state"] == "SURVEY" && f(s, "w") > 0.0)
        .collect();
    assert!(!turning.is_empty(), "the turn's frames are logged");
    assert!(turning
        .iter()
        .all(|s| f(s, "v") == 0.0 && f(s, "w") <= 0.6 + 1e-9));
    assert!(
        !r.logs().iter().any(|m| m.contains("looking from there")),
        "{:?}",
        r.logs()
    );
}

/// Goto without a SLAM shadow (Rust runtime only): the goal in the navigator's odometry frame, reached.
#[test]
fn test_goto_without_slam_reaches_an_odometry_goal() {
    let world = realtime(Some(box_ahead()), None);
    let r = Live::new(
        &tmp_dir("e2e-goto"),
        &world,
        fake_config(None, 0.0),
        LiveOpts::default(),
    );
    let modes = nav_loop::run_modes("explore", false);
    assert!(modes.contains(&"goto".to_owned()) && !modes.contains(&"relocalise".to_owned()));
    // the page's goal, then START in the goto mode
    r.with_status(|st| {
        st.goal = Some([0.5, 0.0, 0.0]);
        st.behaviour = "goto".into();
    });
    r.start();
    r.wait(|| (world.x() - 0.5).hypot(world.y()) < 0.15, "the goal", 30.0);
    let steps = r.end();
    assert!(steps.iter().any(|s| s["mode"] == "goto"));
    assert!(
        r.logs().iter().any(|m| m.starts_with("goto: going")),
        "{:?}",
        r.logs()
    );
}
