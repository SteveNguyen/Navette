//! START / STOP sequencing and the watchdogs, between the perception loop, the control handle / stop button
//! and the base. Port of `python/navette/runtime/controller.py`. It only knows the Base contract
//! ([`crate::interfaces`]).
//!
//! Safety: nothing is sent unless START; Base::stop() is latched in the driver, and every watchdog trip calls
//! it and goes back to IDLE, so nothing moves again until the next START.
//!
//! States:  IDLE --start--> STARTING (Base::start(); wait for the base to say DRIVING) --> DRIVING
//!          any --stop--> STOPPING (Base::stop(); Base::park() every tick until done) --> IDLE
//!          STARTING / DRIVING --watchdog--> IDLE (Base::stop(), reason kept; no park)
//! Watchdog (STARTING and DRIVING): the base reports a FAULT; the page went silent (page_timeout_s);
//! STARTING: the base is not DRIVING after start_timeout_s; DRIVING: the base is not DRIVING any more, no
//! navigator output for stale_s (age from the frame's capture). A finished output is a STOP. A BaseError,
//! any other error or a panic in tick() also halts (IDLE, reason logged): the command thread never dies.
//!
//! Thread-safe as Python's (one re-entrant lock there; one mutex here, the public methods take it once):
//! start() / stop() from any thread, tick() from the command thread, set_nav() from perception.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use serde::Serialize;

use crate::clock::{self, Clock};
use crate::interfaces::{Base, BaseError, BaseState, BaseStatus};
use crate::nav_loop::NavOut;

/// Controller states. Python: the strings "IDLE", "STARTING", "DRIVING", "STOPPING".
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum CtrlState {
    #[serde(rename = "IDLE")]
    Idle,
    #[serde(rename = "STARTING")]
    Starting,
    #[serde(rename = "DRIVING")]
    Driving,
    #[serde(rename = "STOPPING")]
    Stopping,
}

impl CtrlState {
    pub fn as_str(self) -> &'static str {
        match self {
            CtrlState::Idle => "IDLE",
            CtrlState::Starting => "STARTING",
            CtrlState::Driving => "DRIVING",
            CtrlState::Stopping => "STOPPING",
        }
    }
}

impl std::fmt::Display for CtrlState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A transient START refusal of the base is retried this long (Controller::start).
pub const START_RETRY_S: f64 = 2.0;

/// Scale (v, w) together so that |v| <= v_max and |w| <= w_max. Scaling both keeps the curvature w / v, so
/// the base follows the arc the collision monitor checked, only slower.
pub fn cap_speed(v: f64, w: f64, v_max: f64, w_max: f64) -> (f64, f64) {
    // Python: min(1.0, v_max / abs(v) if v else 1.0, w_max / abs(w) if w else 1.0). Python's min returns the
    // first smallest; a NaN never compares smaller, so it is skipped unless it comes first. Same here.
    let a = if v != 0.0 { v_max / v.abs() } else { 1.0 };
    let b = if w != 0.0 { w_max / w.abs() } else { 1.0 };
    let mut k = 1.0;
    if a < k {
        k = a;
    }
    if b < k {
        k = b;
    }
    (v * k, w * k)
}

/// One call to the base for the run log: (t, controller state, cmd, v, w, seq, reason). cmd is "start",
/// "command", "stop" or "park".
#[derive(Clone, Debug, PartialEq)]
pub struct CommandRecord {
    pub t: f64,
    pub state: CtrlState,
    pub cmd: &'static str,
    pub v: f64,
    pub w: f64,
    pub seq: Option<i64>,
    pub reason: String,
}

pub type OnCommand = Box<dyn FnMut(&CommandRecord) + Send>;
pub type Log = Arc<dyn Fn(&str) + Send + Sync>;

/// The base's part of [`Snapshot`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BaseSnapshot {
    /// None before the first tick.
    pub state: Option<String>,
    pub fault: String,
    pub low_battery: bool,
    pub notice: String,
}

/// Controller::snapshot(): the status of the controller (Python's dict).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Snapshot {
    pub state: CtrlState,
    pub reason: String,
    pub v: f64,
    pub w: f64,
    pub v_max: f64,
    pub w_max: f64,
    pub dry_run: bool,
    /// None: no base.
    pub base: Option<BaseSnapshot>,
    pub notice: String,
}

struct Inner {
    state: CtrlState,
    reason: String,
    start_retry_until: Option<f64>,
    notice: String,
    sent: (f64, f64),
    run: u64,
    out: Option<NavOut>,
    out_t: Option<f64>,
    t_state: f64,
    t_page: f64,
    /// set_page_timeout_s: replaces page_timeout_s (Python sets the attribute on a running controller)
    page_timeout_s: Option<f64>,
    status: Option<BaseStatus>,
    on_command: OnCommand,
}

/// Construction parameters (Python's keyword arguments and their defaults).
pub struct ControllerParams {
    pub dry_run: bool,
    pub stale_s: f64,
    pub start_timeout_s: f64,
    pub clock: Clock,
    pub on_command: Option<OnCommand>,
    pub log: Log,
    /// \> 0: page dead-man. While STARTING / DRIVING, halt if no page_alive() for this long. START itself
    /// counts as a heartbeat.
    pub page_timeout_s: f64,
}

impl Default for ControllerParams {
    fn default() -> Self {
        Self {
            dry_run: false,
            stale_s: 0.3,
            start_timeout_s: 10.0,
            clock: clock::system(),
            on_command: None,
            log: Arc::new(|m: &str| println!("{m}")),
            page_timeout_s: 0.0,
        }
    }
}

pub struct Controller {
    base: Option<Arc<dyn Base>>,
    pub v_max: f64,
    pub w_max: f64,
    pub dry_run: bool,
    pub stale_s: f64,
    pub start_timeout_s: f64,
    pub page_timeout_s: f64,
    clock: Clock,
    log: Log,
    inner: Mutex<Inner>,
}

/// What the tick body may fail with: a base error (`except BaseError`) or anything else (`except Exception`).
enum TickError {
    Base(BaseError),
}

impl From<BaseError> for TickError {
    fn from(e: BaseError) -> Self {
        TickError::Base(e)
    }
}

impl Controller {
    /// base: None (no base: commands are only logged). dry_run is only reported (snapshot): in a dry run the
    /// adapter hands over a base that sends nothing.
    pub fn new(base: Option<Arc<dyn Base>>, v_max: f64, w_max: f64, p: ControllerParams) -> Self {
        let now = (p.clock)();
        Self {
            base,
            v_max,
            w_max,
            dry_run: p.dry_run,
            stale_s: p.stale_s,
            start_timeout_s: p.start_timeout_s,
            page_timeout_s: p.page_timeout_s,
            log: p.log,
            inner: Mutex::new(Inner {
                state: CtrlState::Idle,
                reason: String::new(),
                start_retry_until: None,
                notice: String::new(),
                sent: (0.0, 0.0),
                run: 0,
                out: None,
                out_t: None,
                t_state: now,
                t_page: f64::NEG_INFINITY,
                page_timeout_s: None,
                status: None,
                on_command: p.on_command.unwrap_or_else(|| Box::new(|_| {})),
            }),
            clock: p.clock,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // a panic while locked (caught in tick) must not make the controller unusable: take the data back
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn now(&self) -> f64 {
        (self.clock)()
    }

    // --- state readers (Python's plain attributes)

    pub fn state(&self) -> CtrlState {
        self.lock().state
    }

    pub fn reason(&self) -> String {
        self.lock().reason.clone()
    }

    /// The last START refusal (or a stuck warning), shown until the next START.
    pub fn notice(&self) -> String {
        self.lock().notice.clone()
    }

    /// Python: `ctrl.notice = why` (the loop's stuck warning).
    pub fn set_notice(&self, notice: &str) {
        self.lock().notice = notice.to_owned();
    }

    /// Last (v, w) sent; 0 when not driving (the behaviour's v_prev).
    pub fn sent(&self) -> (f64, f64) {
        self.lock().sent
    }

    /// +1 per START: the perception loop starts a fresh navigator.
    pub fn run(&self) -> u64 {
        self.lock().run
    }

    pub fn base(&self) -> Option<&Arc<dyn Base>> {
        self.base.as_ref()
    }

    // --- inputs

    /// Navigator output of the frame captured at t, computed by the navigator of START number `run`.
    /// Outputs of another run and non-finite commands are dropped.
    pub fn set_nav(&self, out: &NavOut, t: f64, run: u64) {
        if !(out.v.is_finite() && out.w.is_finite()) {
            (self.log)(&format!(
                "non-finite navigator output dropped: v {} w {}",
                py_float(out.v),
                py_float(out.w)
            ));
            return;
        }
        let mut g = self.lock();
        if run == g.run {
            g.out = Some(out.clone());
            g.out_t = Some(t);
        }
    }

    /// Heartbeat from the page / control handle (any thread).
    /// The page dead-man's timeout in force: page_timeout_s, or what set_page_timeout_s set.
    pub fn page_timeout(&self) -> f64 {
        self.lock().page_timeout_s.unwrap_or(self.page_timeout_s)
    }

    /// Change the page dead-man's timeout of a running controller (0: none). Python sets the attribute.
    pub fn set_page_timeout_s(&self, s: f64) {
        self.lock().page_timeout_s = Some(s);
    }

    pub fn page_alive(&self) {
        let now = self.now();
        self.lock().t_page = now;
    }

    /// START. Returns (ok, message). A transient refusal of the base is retried at every tick for
    /// START_RETRY_S before it is reported.
    pub fn start(&self) -> (bool, String) {
        let mut g = self.lock();
        g.t_page = self.now(); // START came from the page (or the API): a heartbeat
        if g.state != CtrlState::Idle {
            return (false, format!("not idle ({})", g.state));
        }
        if g.start_retry_until.is_some() {
            return (true, "waiting for the base to settle".into());
        }
        let until = self.now() + START_RETRY_S;
        self.try_start(&mut g, until)
    }

    /// base.start(); on a transient refusal, retry (tick) until retry_until, then report it.
    fn try_start(&self, g: &mut Inner, retry_until: f64) -> (bool, String) {
        let r = match &self.base {
            Some(base) => guarded(|| base.start()),
            None => Ok(()),
        };
        match r {
            Err(BaseError::Refused { message, transient }) => {
                // nothing was sent: stay as we are
                if transient && self.now() < retry_until {
                    g.start_retry_until = Some(retry_until);
                    g.notice = format!("waiting for the base to settle ({message})");
                    return (true, "waiting for the base to settle".into());
                }
                g.start_retry_until = None;
                (self.log)(&format!("START refused: {message}"));
                g.notice = format!("START refused: {message}");
                (false, message)
            }
            Err(BaseError::Failed(e)) => {
                g.start_retry_until = None;
                g.run += 1; // whatever was under way is over
                self.fail(g, &format!("base error: {e}"));
                (false, g.reason.clone())
            }
            Err(BaseError::Other(e)) => {
                // Python: another exception propagates out of start() (the page answers 500); the base may
                // have started: stop it as a failure does
                g.start_retry_until = None;
                g.run += 1;
                self.fail(g, &format!("error: {e}"));
                (false, g.reason.clone())
            }
            Ok(()) => {
                g.start_retry_until = None;
                g.reason.clear();
                g.run += 1;
                g.notice.clear();
                g.out = None; // wait for the new navigator's first output
                g.out_t = None;
                self.command(g, "start", 0.0, 0.0, None);
                self.set(g, CtrlState::Starting);
                (true, "starting".into())
            }
        }
    }

    /// STOP (page, stop button, exploration finished, exit): Base::stop() now, park once it has stopped
    /// (tick).
    pub fn stop(&self, reason: &str) {
        let mut g = self.lock();
        self.stop_locked(&mut g, reason);
    }

    fn stop_locked(&self, g: &mut Inner, reason: &str) {
        g.start_retry_until = None; // a START still waiting for the base is cancelled too
        if g.state == CtrlState::Stopping {
            return;
        }
        g.reason = reason.to_owned();
        g.sent = (0.0, 0.0);
        if let Some(base) = &self.base {
            match guarded(|| base.stop()) {
                Ok(()) => {}
                Err(BaseError::Failed(e)) | Err(BaseError::Refused { message: e, .. }) => {
                    self.fail(g, &format!("{reason}; base error: {e}"));
                    return;
                }
                Err(BaseError::Other(e)) => {
                    // Python: another exception propagates to the caller of stop(); the base is latched (the
                    // driver latches before it writes): idle
                    self.fail(g, &format!("{reason}; error: {e}"));
                    return;
                }
            }
        }
        self.command(g, "stop", 0.0, 0.0, None);
        self.set(g, CtrlState::Stopping);
    }

    // --- command thread

    /// One command period: watchdog, sequencing, command. Never fails, never panics out.
    pub fn tick(&self) {
        let mut g = self.lock();
        let now = self.now();
        match catch_unwind(AssertUnwindSafe(|| self.tick_inner(&mut g, now))) {
            Ok(Ok(())) => {}
            Ok(Err(TickError::Base(BaseError::Other(e)))) => {
                // a bug or a bad value must halt the base, not kill the command thread
                (self.log)(&format!("Traceback (error in tick): {e}"));
                self.fail(&mut g, &format!("error: {e}"));
            }
            Ok(Err(TickError::Base(e))) => self.fail(&mut g, &format!("base error: {e}")),
            Err(panic) => {
                let e = panic_message(&panic);
                (self.log)(&format!("Traceback (panic in tick): {e}"));
                self.fail(&mut g, &format!("error: {e}"));
            }
        }
    }

    fn tick_inner(&self, g: &mut Inner, now: f64) -> Result<(), TickError> {
        let st = match &self.base {
            Some(base) => Some(base.status()?),
            None => None,
        };
        g.status = st.clone();
        if g.state == CtrlState::Idle {
            if let Some(until) = g.start_retry_until {
                self.try_start(g, until);
            }
            return Ok(());
        }
        let active = matches!(g.state, CtrlState::Starting | CtrlState::Driving);
        let page_timeout_s = g.page_timeout_s.unwrap_or(self.page_timeout_s);
        if active && page_timeout_s > 0.0 && now - g.t_page > page_timeout_s {
            return self.halt(
                g,
                &format!("phone page silent for {page_timeout_s:.0} s (WiFi?)"),
            );
        }
        if active {
            if let Some(st) = &st {
                if st.state == BaseState::Fault {
                    let why = if st.fault.is_empty() {
                        "base fault".to_owned()
                    } else {
                        st.fault.clone()
                    };
                    return self.halt(g, &why);
                }
            }
        }
        if g.state == CtrlState::Starting {
            match &st {
                None => self.set(g, CtrlState::Driving),
                Some(s) if s.state == BaseState::Driving => self.set(g, CtrlState::Driving),
                Some(s) if now - g.t_state > self.start_timeout_s => {
                    let why = format!(
                        "base not ready {:.0} s after START ({})",
                        self.start_timeout_s, s.state
                    );
                    self.halt(g, &why)?;
                }
                // hold still while it gets ready: zeros keep the base's dead-man fed
                Some(_) => self.send(g, 0.0, 0.0)?,
            }
            return Ok(());
        }
        if g.state == CtrlState::Driving {
            if let Some(s) = &st {
                if s.state != BaseState::Driving {
                    return self.halt(g, &format!("base {} while driving", s.state));
                }
            }
            // stale perception: the age of the latest output's frame, or of DRIVING itself before the first
            let since = if g.out.is_some() {
                g.out_t.expect("set with out")
            } else {
                g.t_state
            };
            if now - since > self.stale_s {
                return self.halt(
                    g,
                    &format!("no navigator output for {} s", py_float(self.stale_s)),
                );
            }
            let Some(out) = g.out.clone() else {
                // no output of this run yet: hold still
                return self.send(g, 0.0, 0.0);
            };
            if out.finished {
                self.stop_locked(g, "exploration finished");
                return Ok(());
            }
            let (v, w) = cap_speed(out.v, out.w, self.v_max, self.w_max);
            g.sent = (v, w);
            return self.send(g, v, w);
        }
        if g.state == CtrlState::Stopping {
            let parked = match &self.base {
                None => true,
                Some(base) => base.park()?,
            };
            if parked {
                self.command(g, "park", 0.0, 0.0, None);
                self.set(g, CtrlState::Idle);
            }
        }
        Ok(())
    }

    // --- helpers (under the lock)

    fn send(&self, g: &mut Inner, v: f64, w: f64) -> Result<(), TickError> {
        let seq = match &self.base {
            Some(base) => base.command(v, w)?,
            None => None,
        };
        self.command(g, "command", v, w, seq);
        Ok(())
    }

    fn set(&self, g: &mut Inner, state: CtrlState) {
        if state != g.state {
            let reason = if g.reason.is_empty() {
                String::new()
            } else {
                format!(" ({})", g.reason)
            };
            (self.log)(&format!("controller {} -> {}{}", g.state, state, reason));
        }
        g.state = state;
        g.t_state = self.now();
    }

    fn command(&self, g: &mut Inner, cmd: &'static str, v: f64, w: f64, seq: Option<i64>) {
        let rec = CommandRecord {
            t: self.now(),
            state: g.state,
            cmd,
            v,
            w,
            seq,
            reason: g.reason.clone(),
        };
        (g.on_command)(&rec);
    }

    /// Watchdog: Base::stop() (latched in the driver), IDLE; nothing moves until the next START.
    fn halt(&self, g: &mut Inner, reason: &str) -> Result<(), TickError> {
        g.reason = format!("watchdog: {reason}");
        g.sent = (0.0, 0.0);
        if let Some(base) = &self.base {
            base.stop()?; // an error: tick() -> fail (the driver latches before it writes)
        }
        self.command(g, "stop", 0.0, 0.0, None);
        self.set(g, CtrlState::Idle);
        Ok(())
    }

    /// The base call failed or tick() failed: try Base::stop() (it latches even if the write fails), IDLE.
    fn fail(&self, g: &mut Inner, reason: &str) {
        g.reason = reason.to_owned();
        g.sent = (0.0, 0.0);
        if let Some(base) = &self.base {
            if let Ok(Ok(())) = catch_unwind(AssertUnwindSafe(|| base.stop())) {
                self.command(g, "stop", 0.0, 0.0, None);
            }
        }
        self.set(g, CtrlState::Idle);
    }

    /// Status for the page / control handle (the base's status as read at the last tick, never the base).
    pub fn snapshot(&self) -> Snapshot {
        let g = self.lock();
        let base = self.base.as_ref().map(|_| {
            let st = g.status.as_ref();
            BaseSnapshot {
                state: st.map(|s| s.state.as_str().to_owned()),
                fault: st.map_or(String::new(), |s| s.fault.clone()),
                low_battery: st.is_some_and(|s| s.low_battery),
                notice: st.map_or(String::new(), |s| s.notice.clone()),
            }
        });
        Snapshot {
            state: g.state,
            reason: g.reason.clone(),
            v: g.sent.0,
            w: g.sent.1,
            v_max: self.v_max,
            w_max: self.w_max,
            dry_run: self.dry_run,
            base,
            notice: g.notice.clone(),
        }
    }
}

/// A base call whose panic is an error like another (Python: any exception from the driver).
fn guarded<T>(f: impl FnOnce() -> Result<T, BaseError>) -> Result<T, BaseError> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(p) => Err(BaseError::Other(panic_message(&p))),
    }
}

pub(crate) fn panic_message(p: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic".to_owned()
    }
}

/// Python's `str(x)` / f"{x}" of a float (repr: shortest round trip, "nan", "inf").
pub(crate) fn py_float(x: f64) -> String {
    if x.is_nan() {
        "nan".into()
    } else if x.is_infinite() {
        if x > 0.0 { "inf" } else { "-inf" }.into()
    } else {
        format!("{x:?}")
    }
}

/// Something ticked by the command thread (the Controller; tests pass a flaky one).
pub trait Tick: Send + Sync {
    fn tick(&self);
}

impl Tick for Controller {
    fn tick(&self) {
        Controller::tick(self)
    }
}

/// Command thread: ctrl.tick() at hz on a fixed schedule (resynced if late, never bursting). Survives
/// anything (tick() itself halts on errors; a panic out of another Tick is logged).
pub fn command_loop(ctrl: &dyn Tick, stop: &AtomicBool, log: &Log, hz: f64) {
    let period = 1.0 / hz;
    let mut next_t = clock::monotonic();
    while !stop.load(Ordering::SeqCst) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| ctrl.tick())) {
            log(&format!("command loop: {}", panic_message(&p)));
        }
        next_t += period;
        let sleep = next_t - clock::monotonic();
        if sleep > 0.0 {
            wait(stop, sleep);
        } else {
            next_t = clock::monotonic();
        }
    }
}

/// Python's `Event.wait(timeout)`: sleep up to `s`, returning early once `stop` is set.
pub(crate) fn wait(stop: &AtomicBool, s: f64) {
    let end = clock::monotonic() + s;
    while !stop.load(Ordering::SeqCst) {
        let left = end - clock::monotonic();
        if left <= 0.0 {
            break;
        }
        thread::sleep(Duration::from_secs_f64(left.min(0.005)));
    }
}
