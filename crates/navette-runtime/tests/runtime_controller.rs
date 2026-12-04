//! Port of tests/test_runtime_controller.py: the generic Controller against the fake base
//! (navette_runtime::testing::fakes): only the Base contract is visible.

mod helpers;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use navette_runtime::controller::{
    cap_speed, command_loop, CommandRecord, Controller, ControllerParams, CtrlState, Log, Tick,
};
use navette_runtime::interfaces::{Base, BaseError, BaseState, BaseStatus, Odometry};
use navette_runtime::nav_loop::NavOut;
use navette_runtime::testing::fakes::{Call, FakeBase, FakeWorld, ManualClock};

use helpers::approx;

fn out(v: f64, w: f64, finished: bool, state: &str) -> NavOut {
    NavOut::new(v, w, v, w, state, finished)
}

fn drive_out() -> NavOut {
    out(0.1, 0.0, false, "DRIVE")
}

type StartHook = Box<dyn Fn() -> Result<(), BaseError> + Send + Sync>;
type CommandHook = Box<dyn Fn(f64, f64) -> Result<Option<i64>, BaseError> + Send + Sync>;
type StopHook = Box<dyn Fn() -> Result<(), BaseError> + Send + Sync>;
type ParkHook = Box<dyn FnMut() -> Result<bool, BaseError> + Send + Sync>;

/// The FakeBase, with its methods replaceable as the Python tests replace them (`r.base.start = broken`).
struct HookBase {
    inner: FakeBase,
    start: Mutex<Option<StartHook>>,
    command: Mutex<Option<CommandHook>>,
    stop: Mutex<Option<StopHook>>,
    park: Mutex<Option<ParkHook>>,
    /// status() calls
    n_status: AtomicUsize,
    /// Python: `r.base._session = False` (the base dropped the session by itself): status() says STOPPED and
    /// command() is ignored from now on
    dropped: AtomicBool,
}

impl Base for HookBase {
    fn balancing(&self) -> bool {
        self.inner.balancing()
    }
    fn odometry(&self) -> Option<Odometry> {
        self.inner.odometry()
    }
    fn start(&self) -> Result<(), BaseError> {
        match &*self.start.lock().unwrap() {
            Some(h) => h(),
            None => self.inner.start(),
        }
    }
    fn command(&self, v: f64, w: f64) -> Result<Option<i64>, BaseError> {
        if let Some(h) = &*self.command.lock().unwrap() {
            return h(v, w);
        }
        if self.dropped.load(Ordering::SeqCst) {
            return Ok(None);
        }
        self.inner.command(v, w)
    }
    fn stop(&self) -> Result<(), BaseError> {
        match &*self.stop.lock().unwrap() {
            Some(h) => h(),
            None => self.inner.stop(),
        }
    }
    fn park(&self) -> Result<bool, BaseError> {
        match &mut *self.park.lock().unwrap() {
            Some(h) => h(),
            None => self.inner.park(),
        }
    }
    fn status(&self) -> Result<BaseStatus, BaseError> {
        self.n_status.fetch_add(1, Ordering::SeqCst);
        if self.dropped.load(Ordering::SeqCst) {
            return Ok(BaseStatus::new(BaseState::Stopped));
        }
        self.inner.status()
    }
}

/// A Controller on a FakeBase, on a manual clock.
struct Rig {
    clock: ManualClock,
    world: FakeWorld,
    base: Option<Arc<HookBase>>,
    ctrl: Controller,
    cmds: Arc<Mutex<Vec<CommandRecord>>>,
    logs: Arc<Mutex<Vec<String>>>,
}

struct RigArgs {
    base: bool,
    start_s: f64,
    dry_run: bool,
    start_timeout_s: f64,
    page_timeout_s: f64,
}

impl Default for RigArgs {
    fn default() -> Self {
        // ready at the 4th 50 ms tick
        Self {
            base: true,
            start_s: 0.175,
            dry_run: false,
            start_timeout_s: 10.0,
            page_timeout_s: 0.0,
        }
    }
}

impl Rig {
    fn new() -> Self {
        Self::with(RigArgs::default())
    }

    fn with(a: RigArgs) -> Self {
        let clock = ManualClock::default();
        let world = FakeWorld::new(clock.clock(), None, None, (0.0, 0.0, 0.0));
        let base = a.base.then(|| {
            Arc::new(HookBase {
                inner: FakeBase::with(&world, 0.5, a.start_s, false, 1.0, 1.0, true),
                start: Mutex::new(None),
                command: Mutex::new(None),
                stop: Mutex::new(None),
                park: Mutex::new(None),
                n_status: AtomicUsize::new(0),
                dropped: AtomicBool::new(false),
            })
        });
        let cmds = Arc::new(Mutex::new(Vec::new()));
        let logs = Arc::new(Mutex::new(Vec::<String>::new()));
        let (c2, l2) = (cmds.clone(), logs.clone());
        let ctrl = Controller::new(
            base.clone().map(|b| b as Arc<dyn Base>),
            0.15,
            1.0,
            ControllerParams {
                dry_run: a.dry_run,
                stale_s: 0.3,
                start_timeout_s: a.start_timeout_s,
                clock: clock.clock(),
                on_command: Some(Box::new(move |c: &CommandRecord| {
                    c2.lock().unwrap().push(c.clone())
                })),
                log: Arc::new(move |m: &str| l2.lock().unwrap().push(m.to_owned())),
                page_timeout_s: a.page_timeout_s,
            },
        );
        Self {
            clock,
            world,
            base,
            ctrl,
            cmds,
            logs,
        }
    }

    fn base(&self) -> &HookBase {
        self.base.as_deref().expect("a base")
    }

    /// dt later: the perception output (if any), one tick.
    fn step_out(&self, dt: f64, nav_out: Option<NavOut>) {
        self.clock.advance(dt);
        if let Some(o) = nav_out {
            self.ctrl.set_nav(&o, self.clock.now(), self.ctrl.run());
        }
        self.ctrl.tick();
    }

    fn step(&self) {
        self.step_out(0.05, None);
    }

    /// START and the first commands: DRIVING.
    fn drive(&self) {
        assert_eq!(self.ctrl.start(), (true, "starting".to_owned()));
        for _ in 0..6 {
            // the fake base needs 0.2 s to be ready
            self.step_out(0.05, Some(drive_out()));
        }
        assert_eq!(self.ctrl.state(), CtrlState::Driving);
    }

    fn calls(&self) -> Vec<Call> {
        self.base().inner.calls()
    }

    fn commands(&self) -> Vec<Call> {
        self.calls()
            .into_iter()
            .filter(|c| matches!(c, Call::Command(..)))
            .collect()
    }

    fn cmds(&self) -> Vec<CommandRecord> {
        self.cmds.lock().unwrap().clone()
    }

    fn logs(&self) -> Vec<String> {
        self.logs.lock().unwrap().clone()
    }
}

fn approx2(a: (f64, f64), b: (f64, f64)) -> bool {
    approx(a.0, b.0) && approx(a.1, b.1)
}

#[test]
fn test_cap_speed_keeps_the_arc() {
    assert!(approx2(cap_speed(0.3, 0.6, 0.15, 1.0), (0.15, 0.3)));
    assert!(approx2(cap_speed(-0.3, 0.6, 0.15, 1.0), (-0.15, 0.3)));
    assert_eq!(cap_speed(0.1, -0.5, 0.15, 1.0), (0.1, -0.5));
}

#[test]
fn test_cap_speed_bounds_the_turn_rate() {
    assert!(approx2(cap_speed(0.0, 0.8, 0.15, 0.5), (0.0, 0.5))); // turn in place
    assert!(approx2(cap_speed(0.0, -0.8, 0.15, 0.5), (0.0, -0.5)));
    assert!(approx2(cap_speed(0.1, 1.0, 0.15, 0.5), (0.05, 0.5))); // same arc, slower
    assert!(approx2(cap_speed(0.3, 1.5, 0.15, 0.5), (0.1, 0.5))); // the tighter cap wins
}

#[test]
fn test_nothing_reaches_the_base_before_start() {
    let r = Rig::new();
    for _ in 0..5 {
        r.step_out(0.05, Some(drive_out()));
    }
    assert!(r.ctrl.state() == CtrlState::Idle && r.calls().is_empty() && r.cmds().is_empty());
}

#[test]
fn test_start_holds_with_zeros_then_drives_capped() {
    let r = Rig::new();
    assert_eq!(r.ctrl.start(), (true, "starting".to_owned()));
    assert_eq!(r.ctrl.state(), CtrlState::Starting);
    assert!(!r.ctrl.start().0); // not idle
    for _ in 0..3 {
        // the base is STARTING: a zero command every tick (its dead-man must stay fed)
        r.step();
    }
    let mut expected = vec![Call::Start];
    expected.extend(vec![Call::Command(0.0, 0.0); 3]);
    assert!(r.ctrl.state() == CtrlState::Starting && r.calls() == expected);
    r.step(); // ready: DRIVING, nothing sent on the transition tick
    assert!(r.ctrl.state() == CtrlState::Driving && r.commands().len() == 3);
    r.step(); // no navigator output yet: still zeros
    assert!(*r.calls().last().unwrap() == Call::Command(0.0, 0.0) && r.commands().len() == 4);
    r.step_out(0.05, Some(out(0.3, 0.6, false, "DRIVE")));
    match r.calls().last().unwrap() {
        Call::Command(v, w) => assert!(approx(*v, 0.15) && approx(*w, 0.3)),
        c => panic!("{c:?}"),
    }
    assert!(approx2(r.ctrl.sent(), (0.15, 0.3)));
    r.step_out(0.5, None);
    assert!(r.world.x() > 0.05); // and the fake base moved
}

#[test]
fn test_hold_until_the_first_output_then_stale_halt() {
    let r = Rig::new();
    r.ctrl.start();
    for _ in 0..5 {
        r.step();
    }
    assert_eq!(r.ctrl.state(), CtrlState::Driving);
    let n = r.commands().len();
    for _ in 0..7 {
        r.step();
    }
    assert!(r.ctrl.state() == CtrlState::Idle && r.ctrl.reason().contains("navigator output"));
    assert!(r.commands().iter().all(|c| *c == Call::Command(0.0, 0.0)) && r.commands().len() > n);
    assert_eq!(*r.calls().last().unwrap(), Call::Stop); // a watchdog halt: stop, no park
}

#[test]
fn test_start_refused_changes_nothing() {
    let r = Rig::new();
    r.base().inner.set_refuse(Some("not calibrated"));
    assert_eq!(r.ctrl.start(), (false, "not calibrated".to_owned()));
    assert!(
        r.ctrl.state() == CtrlState::Idle && r.calls().is_empty() && r.cmds().is_empty() && r.ctrl.run() == 0
    );
}

#[test]
fn test_start_failure_stops_the_base() {
    let r = Rig::new();
    *r.base().start.lock().unwrap() = Some(Box::new(|| Err(BaseError::failed("link down"))));
    let (ok, msg) = r.ctrl.start();
    assert!(
        !ok && msg.contains("link down")
            && r.ctrl.state() == CtrlState::Idle
            && r.calls() == vec![Call::Stop]
    );
}

#[test]
fn test_start_timeout_halts() {
    let r = Rig::with(RigArgs {
        start_timeout_s: 1.0,
        start_s: 60.0,
        ..Default::default()
    });
    r.ctrl.start();
    for _ in 0..25 {
        r.step();
    }
    assert!(
        r.ctrl.state() == CtrlState::Idle && r.ctrl.reason().contains("not ready 1 s after START (STARTING)")
    );
    assert!(*r.calls().last().unwrap() == Call::Stop && !r.calls().contains(&Call::Park));
}

fn base_fault_halts_with_its_reason(starting: bool) {
    let r = Rig::new();
    if starting {
        r.ctrl.start();
        r.step();
    } else {
        r.drive();
    }
    r.base().inner.fault("event estop");
    r.step_out(0.05, Some(drive_out()));
    assert!(
        r.ctrl.state() == CtrlState::Idle && r.ctrl.reason() == "watchdog: event estop",
        "starting {starting}"
    );
    assert!(*r.calls().last().unwrap() == Call::Stop && !r.calls().contains(&Call::Park));
    for _ in 0..5 {
        // nothing moves until START
        r.step_out(0.05, Some(drive_out()));
    }
    assert!(*r.calls().last().unwrap() == Call::Stop && r.ctrl.sent() == (0.0, 0.0));
}

#[test]
fn test_base_fault_halts_with_its_reason_false() {
    base_fault_halts_with_its_reason(false);
}

#[test]
fn test_base_fault_halts_with_its_reason_true() {
    base_fault_halts_with_its_reason(true);
}

#[test]
fn test_base_leaving_driving_halts() {
    let r = Rig::new();
    r.drive();
    r.base().dropped.store(true, Ordering::SeqCst); // the base dropped the session by itself
    r.step_out(0.05, Some(drive_out()));
    assert!(r.ctrl.state() == CtrlState::Idle && r.ctrl.reason().contains("STOPPED while driving"));
}

#[test]
fn test_stale_perception_halts_and_stays_halted() {
    let r = Rig::new();
    r.drive();
    let n = r.commands().len();
    r.step_out(0.2, None); // no new output: 0.25 s since the last one, still fine
    assert!(r.ctrl.state() == CtrlState::Driving && r.commands().len() == n + 1);
    r.step_out(0.15, None); // 0.35 s
    assert!(
        r.ctrl.state() == CtrlState::Idle
            && *r.calls().last().unwrap() == Call::Stop
            && r.ctrl.reason().contains("navigator output")
    );
    let x = r.base().odometry().unwrap().x;
    for _ in 0..5 {
        // fresh perception again: nothing moves until START
        r.step_out(0.05, Some(drive_out()));
    }
    assert!(*r.calls().last().unwrap() == Call::Stop && r.base().odometry().unwrap().x == x && x > 0.0);
}

#[test]
fn test_page_dead_man() {
    let r = Rig::with(RigArgs {
        page_timeout_s: 2.0,
        ..Default::default()
    });
    r.drive();
    for _ in 0..60 {
        // 3 s of driving with the page polling every 0.5 s
        r.step_out(0.05, Some(drive_out()));
        if ((r.clock.now() * 20.0).round_ties_even() as i64) % 10 == 0 {
            r.ctrl.page_alive();
        }
    }
    assert_eq!(r.ctrl.state(), CtrlState::Driving);
    for _ in 0..45 {
        // page silent for 2.25 s
        r.step_out(0.05, Some(drive_out()));
    }
    assert!(
        r.ctrl.state() == CtrlState::Idle
            && r.ctrl.reason().contains("phone page")
            && *r.calls().last().unwrap() == Call::Stop
    );
}

#[test]
fn test_stop_parks_and_stop_while_idle() {
    let r = Rig::new();
    r.drive();
    r.ctrl.stop("STOP (page)");
    assert!(
        r.ctrl.state() == CtrlState::Stopping
            && *r.calls().last().unwrap() == Call::Stop
            && r.ctrl.sent() == (0.0, 0.0)
    );
    r.ctrl.stop("again"); // already stopping: ignored
    r.step_out(0.05, Some(drive_out()));
    let c = r.calls();
    assert!(
        r.ctrl.state() == CtrlState::Idle
            && c[c.len() - 2..] == [Call::Stop, Call::Park]
            && r.ctrl.reason() == "STOP (page)"
    );
    r.ctrl.stop("exit"); // idle: a STOP still stops and parks the base
    r.step();
    let c = r.calls();
    assert!(c[c.len() - 2..] == [Call::Stop, Call::Park] && r.ctrl.state() == CtrlState::Idle);
}

#[test]
fn test_park_is_polled_until_done() {
    let r = Rig::new();
    r.drive();
    let answers = Arc::new(Mutex::new(vec![false, false, true]));
    let a2 = answers.clone();
    *r.base().park.lock().unwrap() = Some(Box::new(move || Ok(a2.lock().unwrap().remove(0))));
    r.ctrl.stop("STOP"); // Python's default reason
    r.step();
    r.step();
    assert_eq!(r.ctrl.state(), CtrlState::Stopping);
    r.step();
    assert!(r.ctrl.state() == CtrlState::Idle && answers.lock().unwrap().is_empty());
}

#[test]
fn test_finished_is_a_stop() {
    let r = Rig::new();
    r.drive();
    r.step_out(0.05, Some(out(0.0, 0.0, true, "DONE")));
    assert!(r.ctrl.state() == CtrlState::Stopping && r.ctrl.reason() == "exploration finished");
    r.step();
    assert!(r.ctrl.state() == CtrlState::Idle && *r.calls().last().unwrap() == Call::Park);
}

#[test]
fn test_restart_is_a_new_run_and_old_outputs_are_dropped() {
    let r = Rig::new();
    r.drive();
    let old = r.ctrl.run();
    r.step_out(0.4, None); // stale
    assert_eq!(r.ctrl.state(), CtrlState::Idle);
    r.ctrl.start();
    assert_eq!(r.ctrl.run(), old + 1);
    r.ctrl.set_nav(&out(0.0, 0.0, true, "DONE"), r.clock.now(), old); // a step under way at START
    for _ in 0..5 {
        r.step();
    }
    assert!(r.ctrl.state() == CtrlState::Driving && r.ctrl.reason().is_empty());
    r.step_out(0.05, Some(drive_out()));
    assert_eq!(*r.calls().last().unwrap(), Call::Command(0.1, 0.0));
}

#[test]
fn test_non_finite_output_is_dropped() {
    let r = Rig::new();
    r.drive();
    for _ in 0..8 {
        r.step_out(0.05, Some(out(0.1, f64::NAN, false, "DRIVE")));
    }
    assert!(r.ctrl.state() == CtrlState::Idle && r.ctrl.reason().contains("navigator output"));
    // no NaN went to the base
    assert!(r
        .commands()
        .iter()
        .all(|c| matches!(c, Call::Command(v, w) if !v.is_nan() && !w.is_nan())));
    assert!(r.logs().iter().any(|m| m.contains("non-finite")));
}

#[test]
fn test_command_error_halts_instead_of_raising() {
    let r = Rig::new();
    r.drive();
    // Python raises RuntimeError("boom"), not a BaseError: here a panic in the driver
    *r.base().command.lock().unwrap() = Some(Box::new(|_, _| panic!("boom")));
    r.step_out(0.05, Some(drive_out())); // must not raise
    assert!(
        r.ctrl.state() == CtrlState::Idle
            && r.ctrl.reason().contains("boom")
            && *r.calls().last().unwrap() == Call::Stop
    );
    assert!(r.logs().iter().any(|m| m.contains("Traceback")));
}

#[test]
fn test_base_error_halts_even_if_stop_fails_too() {
    let r = Rig::new();
    r.drive();
    *r.base().command.lock().unwrap() = Some(Box::new(|_, _| Err(BaseError::failed("link down"))));
    *r.base().stop.lock().unwrap() = Some(Box::new(|| Err(BaseError::failed("link down"))));
    r.step_out(0.05, Some(drive_out()));
    assert!(
        r.ctrl.state() == CtrlState::Idle && r.ctrl.reason() == "base error: link down",
        "{}",
        r.ctrl.reason()
    );
}

#[test]
fn test_no_base_logs_commands() {
    let r = Rig::with(RigArgs {
        base: false,
        ..Default::default()
    });
    r.ctrl.start();
    r.step();
    r.step_out(0.05, Some(out(0.2, 0.0, false, "DRIVE")));
    let c = r.cmds().last().unwrap().clone();
    assert!(r.ctrl.state() == CtrlState::Driving && (c.cmd, c.v, c.w, c.seq) == ("command", 0.15, 0.0, None));
    r.ctrl.stop("STOP");
    r.step();
    assert!(r.ctrl.state() == CtrlState::Idle && r.ctrl.snapshot().base.is_none());
}

#[test]
fn test_command_log_and_snapshot() {
    let r = Rig::with(RigArgs {
        dry_run: true,
        ..Default::default()
    });
    // before the first tick
    let b = r.ctrl.snapshot().base.unwrap();
    assert!(b.state.is_none() && b.fault.is_empty() && !b.low_battery && b.notice.is_empty());
    r.base().inner.set_low_battery(true);
    r.drive();
    r.ctrl.stop("STOP");
    r.step();
    let cmds = r.cmds();
    let kinds: Vec<&str> = cmds.iter().map(|c| c.cmd).collect();
    assert!(kinds[..2] == ["start", "command"] && kinds[kinds.len() - 2..] == ["stop", "park"]);
    let last = cmds.last().unwrap();
    assert!(last.state == CtrlState::Stopping && last.reason == "STOP"); // (t, state, cmd, v, w, seq, reason)
    let seqs: Vec<Option<i64>> = cmds
        .iter()
        .filter(|c| c.cmd == "command")
        .map(|c| c.seq)
        .collect();
    assert!(seqs.last().unwrap().is_some()); // the id Base.command returned
    let snap = r.ctrl.snapshot();
    assert!(snap.state == CtrlState::Idle && snap.dry_run && snap.v_max == 0.15);
    let b = snap.base.unwrap();
    assert!(
        b.state.as_deref() == Some("STOPPED") && b.fault.is_empty() && b.low_battery && b.notice.is_empty()
    );
}

#[test]
fn test_status_is_read_once_per_tick_and_never_by_the_page() {
    // Base.status() may be a driver's periodic tick: the page must read the controller's copy.
    let r = Rig::new();
    for _ in 0..3 {
        r.step();
        r.ctrl.snapshot();
        r.ctrl.snapshot();
    }
    assert_eq!(r.base().n_status.load(Ordering::SeqCst), 3);
}

#[test]
fn test_command_loop_survives_anything() {
    struct Flaky(AtomicUsize);
    impl Tick for Flaky {
        fn tick(&self) {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("first tick");
            }
        }
    }
    let ctrl = Arc::new(Flaky(AtomicUsize::new(0)));
    let stop = Arc::new(AtomicBool::new(false));
    let logs = Arc::new(Mutex::new(Vec::<String>::new()));
    let (c2, s2, l2) = (ctrl.clone(), stop.clone(), logs.clone());
    let th = thread::spawn(move || {
        let log: Log = Arc::new(move |m: &str| l2.lock().unwrap().push(m.to_owned()));
        command_loop(c2.as_ref(), &s2, &log, 20.0)
    });
    thread::sleep(Duration::from_millis(200));
    let alive = !th.is_finished();
    stop.store(true, Ordering::SeqCst);
    th.join().unwrap();
    assert!(alive && ctrl.0.load(Ordering::SeqCst) >= 3 && logs.lock().unwrap()[0].contains("first tick"));
}
