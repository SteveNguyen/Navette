//! Conformance checks of a robot adapter against the interfaces (`crate::interfaces`). Port of
//! `python/navette/testing/conformance.py`, same checks, same order, same messages. Each check returns
//! `Err(message)` saying what is wrong (Python raises AssertionError). The fake robot passes them
//! (tests/conformance_fake.rs); run them on a new adapter before giving it to the runtime.
//!
//! ```text
//! check_camera(&mut camera, &CameraCheck::default(), &tb)
//! check_imu(&mut imu, Some(up_c), 0.5, &tb)                  // robot standing still
//! check_base(&base, &BaseCheck::default(), None, &tb)        // ROBOT MOTION: drives ~0.1 m forward, turns
//!                                                            // ~0.3 rad, then stops and parks
//! ```
//!
//! **`check_base` (and `check_robot` with `drive = true`) MOVES THE ROBOT.** Run it only with free floor around
//! the robot and someone at its stop control.
//!
//! `tb`: the adapter's time base ([`Timebase`]). A real robot uses [`Timebase::system`]; the fake robot on a
//! ManualClock passes the clock and its sleep, and the checks run instantly.

use std::sync::Arc;

use crate::clock::{self, Clock};
use crate::interfaces::{
    camera_mount, Base, BaseError, BaseState, Camera, Frame, Imu, ImuSample, Odometry, Robot,
    MAX_CAMERA_YAW_DEG,
};
use crate::numpy::{median, norm3, remainder};
use crate::testing::fakes::ManualClock;

pub const STATES: [BaseState; 4] = [
    BaseState::Stopped,
    BaseState::Starting,
    BaseState::Driving,
    BaseState::Fault,
];
/// command period used here (20 Hz, as the controller)
pub const PERIOD_S: f64 = 0.05;
/// "Stopped" = the pose stays within STILL_M (forward) and STILL_RAD over STILL_WINDOW_S. A balancing base
/// never reads still at an instant: its allowance is wider; a statically stable base gets 5 mm.
pub const STILL_WINDOW_S: f64 = 1.0;
pub const STILL_RAD: f64 = 0.05;
/// STILL_M by Base::balancing
pub fn still_m(balancing: bool) -> f64 {
    if balancing {
        0.03
    } else {
        0.005
    }
}

/// The adapter's time base: clock (Python's `clock`, time.monotonic by default) and sleep.
#[derive(Clone)]
pub struct Timebase {
    pub clock: Clock,
    pub sleep: Arc<dyn Fn(f64) + Send + Sync>,
}

impl Timebase {
    /// time.monotonic, time.sleep
    pub fn system() -> Self {
        Self {
            clock: clock::system(),
            sleep: Arc::new(|s: f64| std::thread::sleep(std::time::Duration::from_secs_f64(s.max(0.0)))),
        }
    }
    /// A ManualClock and its sleep.
    pub fn manual(c: &ManualClock) -> Self {
        let c2 = c.clone();
        Self {
            clock: c.clock(),
            sleep: Arc::new(move |s| c2.sleep(s)),
        }
    }
    fn now(&self) -> f64 {
        (self.clock)()
    }
    fn sleep(&self, s: f64) {
        (self.sleep)(s)
    }
}

type Check = Result<(), String>;

macro_rules! ensure {
    ($cond:expr, $($msg:tt)+) => {{
        // Python's `assert cond`: a comparison with NaN fails the check (hence `!(a < b)`, not `a >= b`)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let failed = !$cond;
        if failed {
            return Err(format!($($msg)+));
        }
    }};
}

/// Python's repr of a float.
fn repr(x: f64) -> String {
    if x.is_nan() {
        "nan".into()
    } else if x.is_infinite() {
        if x > 0.0 { "inf" } else { "-inf" }.into()
    } else {
        format!("{x:?}")
    }
}

/// A float shown as Python's f-strings show it (`str(x)`: 10.0, not Rust's 10), for the messages.
struct Py(f64);

impl std::fmt::Display for Py {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&repr(self.0))
    }
}

/// t is a time.monotonic()-like stamp of something that already happened, not long ago.
fn on_clock(t: f64, now: f64, what: &str) -> Check {
    ensure!(t.is_finite(), "{what}: time {} is not a finite float", repr(t));
    ensure!(
        now - 2.0 < t && t <= now + 1e-6,
        "{what}: time {} is not on the loop's clock (now {}): {:+.3} s",
        Py(t),
        Py(now),
        now - t
    );
    Ok(())
}

/// np.allclose(a, b) of scalars (rtol 1e-5, atol 1e-8 unless given).
fn close(a: f64, b: f64, atol: f64) -> bool {
    (a - b).abs() <= atol + 1e-5 * b.abs()
}

/// check_camera's parameters (Python's keyword arguments).
#[derive(Clone, Copy, Debug)]
pub struct CameraCheck {
    pub n_frames: usize,
    pub timeout_s: f64,
    pub max_yaw_deg: f64,
    /// horizontal distance of the camera from the base centre; pass half your footprint radius (the default
    /// is for a 0.1 m one)
    pub max_offset_m: f64,
}

impl Default for CameraCheck {
    fn default() -> Self {
        Self {
            n_frames: 5,
            timeout_s: 10.0,
            max_yaw_deg: MAX_CAMERA_YAW_DEG,
            max_offset_m: 0.05,
        }
    }
}

/// Rays and mask shape; n_frames frames: capture times on the clock and strictly increasing, indices
/// increasing, a proper camera pose within the mounting limits of the Camera contract, a bool mask of the
/// right size.
pub fn check_camera(camera: &mut dyn Camera, p: &CameraCheck, tb: &Timebase) -> Check {
    let (h, w) = camera.mask_shape();
    for (name, r) in [("rays", camera.rays()), ("rays_low", camera.rays_low())] {
        ensure!(
            r.len() == h * w,
            "{name}: shape ({}, 3), expected ({}, 3)",
            r.len(),
            h * w
        );
        ensure!(
            r.iter().all(|v| v.iter().all(|x| x.is_finite()) && v[2] > 0.0),
            "{name}: not finite, or not in front of the camera"
        );
    }
    let (rays, low) = (camera.rays(), camera.rays_low());
    let at = |r: &[[f64; 3]], i: usize, j: usize, c: usize| r[i * w + j][c] / r[i * w + j][2];
    ensure!(
        (1..h).all(|i| (0..w).all(|j| at(rays, i, j, 1) > at(rays, i - 1, j, 1))),
        "rays: y must grow with the row (camera frame: y down, row-major rays)"
    );
    ensure!(
        (0..h).all(|i| (1..w).all(|j| at(rays, i, j, 0) > at(rays, i, j - 1, 0))),
        "rays: x must grow with the column (camera frame: x right)"
    );
    ensure!(
        (0..h).all(|i| (0..w).all(|j| at(low, i, j, 1) > at(rays, i, j, 1))),
        "rays_low: must look lower than rays (the pixel's lower edge)"
    );
    let mut frames: Vec<Frame> = Vec::new();
    let t_end = tb.now() + p.timeout_s;
    while frames.len() < p.n_frames {
        ensure!(
            tb.now() < t_end,
            "only {} frames in {} s",
            frames.len(),
            Py(p.timeout_s)
        );
        let Some(mut frame) = camera.read().map_err(|e| format!("read(): {e}"))? else {
            tb.sleep(0.005);
            continue;
        };
        on_clock(frame.t, tb.now(), "Frame.t")?;
        let t = frame.t_base_cam;
        ensure!(
            [0.0, 0.0, 0.0, 1.0]
                .iter()
                .zip(t[3])
                .all(|(b, a)| close(a, *b, 1e-8)),
            "Frame.T_base_cam: not a 4x4 pose"
        );
        let r = [
            [t[0][0], t[0][1], t[0][2]],
            [t[1][0], t[1][1], t[1][2]],
            [t[2][0], t[2][1], t[2][2]],
        ];
        let orthonormal = (0..3).all(|i| {
            (0..3).all(|j| {
                let rrt = r[i][0] * r[j][0] + r[i][1] * r[j][1] + r[i][2] * r[j][2];
                close(rrt, if i == j { 1.0 } else { 0.0 }, 1e-6)
            })
        });
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        ensure!(
            orthonormal && det > 0.0,
            "Frame.T_base_cam: rotation not orthonormal / right-handed"
        );
        let (yaw, offset) = camera_mount(&t);
        ensure!(
            yaw.abs() <= p.max_yaw_deg,
            "Frame.T_base_cam: the camera looks {yaw:+.0} deg off the base's forward (+x); more than {:.0} deg \
             is not supported (the robot drives where the scan says straight ahead)",
            p.max_yaw_deg
        );
        ensure!(
            offset <= p.max_offset_m,
            "Frame.T_base_cam: the camera is {offset:.2} m from the base centre horizontally (limit {:.2} m): \
             the offset is ignored, every range would be off by that much",
            p.max_offset_m
        );
        let mask = camera
            .segment(&mut frame)
            .map_err(|e| format!("segment(): {e}"))?;
        ensure!(
            mask.len() == h * w,
            "segment(): {} values, expected a bool array ({h}, {w})",
            mask.len()
        );
        frames.push(frame);
    }
    let ts: Vec<f64> = frames.iter().map(|f| f.t).collect();
    let idx: Vec<i64> = frames.iter().map(|f| f.index).collect();
    ensure!(
        ts.windows(2).all(|p| p[1] > p[0]),
        "Frame.t not strictly increasing: {ts:?}"
    );
    ensure!(
        idx.windows(2).all(|p| p[1] > p[0]),
        "Frame.index not increasing: {idx:?}"
    );
    Ok(())
}

/// Robot standing still for duration_s: samples arrive, each once, times on the clock and strictly
/// increasing, acc ~9.81 m/s^2 (m/s^2, not g) pointing up, gyro ~0 (rad/s, not deg/s). Every sample is a
/// measurement, from the very first one read() returns: finite, |acc| within 50 % of g.
/// up_c: the expected 'up' in the camera frame (within 15 deg), if known; else only checked to point to the
/// upper half of the image (camera y down: acc[1] < 0).
pub fn check_imu(imu: &mut dyn Imu, up_c: Option<[f64; 3]>, duration_s: f64, tb: &Timebase) -> Check {
    let first = imu.read(); // whatever accumulated before: old, but it must be measurements all the same
    measurements(&first, "the first read()")?;
    let mut samples: Vec<ImuSample> = Vec::new();
    let t_end = tb.now() + duration_s;
    while tb.now() < t_end {
        tb.sleep(0.02);
        let new = imu.read();
        if let Some(last) = new.last() {
            on_clock(last.t, tb.now(), "IMU sample")?;
        }
        samples.extend(new);
    }
    ensure!(
        samples.len() >= 5,
        "{} IMU samples in {} s",
        samples.len(),
        Py(duration_s)
    );
    ensure!(
        samples.windows(2).all(|p| p[1].t - p[0].t > 0.0),
        "IMU sample times not strictly increasing (a sample returned twice?)"
    );
    measurements(&samples, "read()")?;
    let g = median(&samples.iter().map(|s| norm3(&s.acc)).collect::<Vec<_>>());
    ensure!(
        9.0 < g && g < 10.6,
        "|acc| at rest is {g:.2}: expected ~9.81 m/s^2 (the specific force, in m/s^2)"
    );
    let rate = median(&samples.iter().map(|s| norm3(&s.gyro)).collect::<Vec<_>>());
    ensure!(rate < 0.1, "|gyro| at rest is {rate:.3}: expected ~0 rad/s");
    let up: Vec<f64> = (0..3)
        .map(|k| median(&samples.iter().map(|s| s.acc[k]).collect::<Vec<_>>()) / g)
        .collect();
    match up_c {
        Some(u) => {
            let c = (up[0] * u[0] + up[1] * u[1] + up[2] * u[2]).clamp(-1.0, 1.0);
            let angle = c.acos().to_degrees();
            ensure!(
                angle < 15.0,
                "acc at rest is {angle:.0} deg from the expected 'up' (camera frame, pointing up)"
            );
        }
        None => ensure!(
            up[1] < 0.0,
            "acc at rest must point up: negative y in the camera frame (y down)"
        ),
    }
    Ok(())
}

/// Every IMU sample is finite, with |acc| within 50 % of g.
fn measurements(samples: &[ImuSample], what: &str) -> Check {
    let arr = |v: &[f64; 3]| format!("[{} {} {}]", v[0], v[1], v[2]);
    for (k, s) in samples.iter().enumerate() {
        ensure!(
            s.t.is_finite() && s.gyro.iter().all(|x| x.is_finite()) && s.acc.iter().all(|x| x.is_finite()),
            "IMU sample {k} of {what} is not finite: t {}, gyro {}, acc {}",
            s.t,
            arr(&s.gyro),
            arr(&s.acc)
        );
        let norm = norm3(&s.acc);
        ensure!(
            0.5 * 9.81 < norm && norm < 1.5 * 9.81,
            "IMU sample {k} of {what}: |acc| = {norm:.2}, not a measurement at rest: expected ~9.81 m/s^2 (the \
             specific force, in m/s^2; a zero-filled first read?)"
        );
    }
    Ok(())
}

fn base_err(what: &str, e: BaseError) -> String {
    format!("{what}: {e}")
}

fn odometry(base: &dyn Base, tb: &Timebase, last: Option<&Odometry>) -> Result<Odometry, String> {
    let o = base.odometry().ok_or("odometry() is None during a session")?;
    ensure!(o.values().iter().all(|x| x.is_finite()), "odometry(): {o:?}");
    on_clock(o.t, tb.now(), "Odometry.t")?;
    if let Some(l) = last {
        ensure!(o.t >= l.t, "Odometry.t went back: {} -> {}", Py(l.t), Py(o.t));
    }
    Ok(o)
}

/// command(v, w) every PERIOD_S for duration_s (keeps the dead-man fed). Returns the last odometry read while
/// still commanding.
fn drive(
    base: &dyn Base,
    v: f64,
    w: f64,
    duration_s: f64,
    tb: &Timebase,
) -> Result<Option<Odometry>, String> {
    let (t_end, mut o) = (tb.now() + duration_s, None);
    while tb.now() < t_end {
        base.command(v, w).map_err(|e| base_err("command()", e))?;
        tb.sleep(PERIOD_S);
        o = base.odometry();
    }
    Ok(o)
}

/// (forward, left, turn) displacement from odometry a to b, in a's frame.
fn moved(a: &Odometry, b: &Odometry) -> (f64, f64, f64) {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let (c, s) = (a.theta.cos(), a.theta.sin());
    (
        c * dx + s * dy,
        -s * dx + c * dy,
        remainder(b.theta - a.theta, 2.0 * std::f64::consts::PI),
    )
}

/// Odometry sampled every PERIOD_S / 5 for duration_s, no command sent: [(time since the call, odometry)].
fn watch(base: &dyn Base, duration_s: f64, tb: &Timebase) -> Result<Vec<(f64, Odometry)>, String> {
    let (t0, mut out, mut last): (f64, Vec<(f64, Odometry)>, Option<Odometry>) = (tb.now(), Vec::new(), None);
    while tb.now() - t0 < duration_s {
        tb.sleep(PERIOD_S / 5.0);
        let o = odometry(base, tb, last.as_ref())?;
        last = Some(o);
        out.push((tb.now() - t0, o));
    }
    Ok(out)
}

/// (forward spread m, turn spread rad) of the samples' poses, measured in ref's frame.
fn spread(r: &Odometry, samples: &[Odometry]) -> (f64, f64) {
    let f: Vec<f64> = samples.iter().map(|o| moved(r, o).0).collect();
    let th: Vec<f64> = samples.iter().map(|o| moved(r, o).2).collect();
    let mx = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mn = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    (mx(&f) - mn(&f), mx(&th) - mn(&th))
}

/// check_base's parameters (Python's keyword arguments).
#[derive(Clone, Copy, Debug)]
pub struct BaseCheck {
    pub v: f64,
    pub w: f64,
    pub drive_s: f64,
    pub deadman_s: f64,
    /// the time the base needs to stop from v. It must be shorter than the base's dead-man time plus its
    /// braking, or a stop() that does not brake passes (the reference robot, 0.63 s of lag: 1.0).
    pub stop_s: f64,
    pub start_timeout_s: f64,
}

impl Default for BaseCheck {
    fn default() -> Self {
        Self {
            v: 0.1,
            w: 0.3,
            drive_s: 1.0,
            deadman_s: 1.0,
            stop_s: 0.3,
            start_timeout_s: 10.0,
        }
    }
}

/// **ROBOT MOTION** on a real base (v m/s forward for drive_s, then w rad/s for drive_s, then two short
/// forward drives; needs free floor).
///
/// Checks, in order: no DRIVING and no motion before start(); start() reaches DRIVING through STARTING only;
/// odometry on the clock; forward command -> x grows by about v * drive_s, measured v > 0; turn command ->
/// theta grows (counter-clockwise), measured w > 0; the dead-man: the base stops by itself within deadman_s
/// of the last command, and afterwards either the session goes on or the base reports FAULT with a reason;
/// stop() while driving brakes (still from stop_s after it on, having rolled at most about v * stop_s); stop()
/// is latched (commands ignored), park() returns true; then, if inject_fault is given (a function that makes
/// the base fail), a new session reports FAULT with a reason.
pub fn check_base(base: &dyn Base, p: &BaseCheck, inject_fault: Option<&dyn Fn()>, tb: &Timebase) -> Check {
    let (v, w, drive_s, deadman_s, stop_s) = (p.v, p.w, p.drive_s, p.deadman_s, p.stop_s);
    // the same values as Python shows them in the messages
    let (vs, ws, ds, dms, ss) = (Py(v), Py(w), Py(drive_s), Py(deadman_s), Py(stop_s));
    let (window, still_rad) = (Py(STILL_WINDOW_S), Py(STILL_RAD));
    let status = || base.status().map_err(|e| base_err("status()", e));
    let st = status()?;
    ensure!(
        STATES.contains(&st.state),
        "status().state {:?} is not one of {STATES:?}",
        st.state
    );
    ensure!(
        st.state == BaseState::Stopped,
        "before start(): state {} ({}), expected STOPPED",
        st.state.as_str(),
        st.fault
    );
    let a = base.odometry();
    drive(base, v, 0.0, 0.3, tb)?;
    let b = base.odometry();
    if let (Some(a), Some(b)) = (a, b) {
        ensure!(
            moved(&a, &b).0.abs() < 0.01,
            "command() before start() moved the base"
        );
    }

    start(base, p.start_timeout_s, tb)?;
    let o0 = odometry(base, tb, None)?;

    let last = drive(base, v, 0.0, drive_s, tb)?;
    let o1 = odometry(base, tb, last.as_ref())?;
    let (fwd, left, turn) = moved(&o0, &o1);
    ensure!(
        fwd > 0.0,
        "command(v > 0) moved the odometry by {fwd:+.3} m along x: forward must be +x"
    );
    ensure!(
        0.2 * v * drive_s < fwd && fwd < 1.5 * v * drive_s,
        "command(v={vs}) for {ds} s moved {fwd:.3} m (expected about {:.2} m: units are m, m/s)",
        v * drive_s
    );
    ensure!(
        left.abs() < 0.5 * fwd && turn.abs() < 0.5,
        "a straight command drifted: left {left:+.3} m, turn {turn:+.2} rad"
    );
    ensure!(
        o1.v > 0.0,
        "Odometry.v is {:+.3} while driving forward: must be the measured speed, > 0 forward",
        o1.v
    );

    drive(base, 0.0, 0.0, 0.5, tb)?; // hold still (the base may be braking)
    let o2 = odometry(base, tb, Some(&o1))?;
    let last = drive(base, 0.0, w, drive_s, tb)?;
    let o3 = odometry(base, tb, last.as_ref())?;
    let turn = moved(&o2, &o3).2;
    ensure!(
        turn > 0.0,
        "command(w > 0) turned the odometry by {turn:+.3} rad: counter-clockwise must be +theta"
    );
    ensure!(
        0.2 * w * drive_s < turn && turn < 1.5 * w * drive_s,
        "command(w={ws}) for {ds} s turned {turn:.3} rad (expected about {:.2}: units are rad, rad/s)",
        w * drive_s
    );
    ensure!(
        o3.w > 0.0,
        "Odometry.w is {:+.3} while turning counter-clockwise: must be measured, > 0",
        o3.w
    );

    // dead-man: one last command, then silence
    drive(base, 0.0, 0.0, 0.5, tb)?;
    drive(base, v, 0.0, 0.3, tb)?;
    tb.sleep(deadman_s);
    let o4 = odometry(base, tb, None)?;
    let sm = still_m(base.balancing());
    let watched: Vec<Odometry> = watch(base, STILL_WINDOW_S, tb)?
        .into_iter()
        .map(|(_, o)| o)
        .collect();
    let (df, dth) = spread(&o4, &watched);
    ensure!(
        df < sm && dth < STILL_RAD,
        "dead-man: the base still moves {dms} s after the last command ({:.1} cm, {dth:.3} rad over the \
         next {window} s; allowed {:.1} cm, {still_rad} rad)",
        df * 100.0,
        sm * 100.0
    );
    // after the dead-man: the session goes on, or the base says FAULT (then a new session is started). Watched
    // for 1 s more: a base may end the session a little later
    let t_end = tb.now() + 1.0;
    let mut st = status()?;
    while st.state != BaseState::Fault && tb.now() < t_end {
        tb.sleep(PERIOD_S);
        st = status()?;
    }
    ensure!(
        matches!(st.state, BaseState::Driving | BaseState::Fault),
        "after the dead-man: state {}, expected DRIVING (the next command resumes) or FAULT",
        st.state.as_str()
    );
    if st.state == BaseState::Fault {
        ensure!(
            !st.fault.is_empty(),
            "FAULT after the dead-man without a reason (BaseStatus.fault)"
        );
        base.stop().map_err(|e| base_err("stop()", e))?;
        start(base, p.start_timeout_s, tb)?;
    }

    // stop() while driving must brake
    let last = drive(base, v, 0.0, 0.3, tb)?;
    let o6 = odometry(base, tb, last.as_ref())?;
    ensure!(
        o6.v > 0.2 * v,
        "command(v={vs}) after the dead-man did not move the base (v {:+.3} m/s)",
        o6.v
    );
    base.stop().map_err(|e| base_err("stop()", e))?;
    let samples = watch(base, stop_s + STILL_WINDOW_S, tb)?;
    let after: Vec<Odometry> = samples
        .iter()
        .filter(|(t, _)| *t >= stop_s)
        .map(|(_, o)| *o)
        .collect();
    let (df, dth) = spread(&o6, &after);
    ensure!(
        df < sm && dth < STILL_RAD,
        "stop() did not brake: the base still moves {ss} s after it ({:.1} cm, {dth:.3} rad over the next \
         {window} s); closing the session is not enough, the base must be told to stop",
        df * 100.0
    );
    let rolled = samples
        .iter()
        .map(|(_, o)| moved(&o6, o).0)
        .fold(f64::NEG_INFINITY, f64::max);
    ensure!(
        rolled <= v * stop_s + sm + 0.01,
        "stop() at {vs} m/s: the base rolled {rolled:.3} m (more than v * stop_s)"
    );
    let o7 = samples.last().ok_or("no odometry watched after stop()")?.1;

    drive(base, v, 0.0, 0.3, tb)?;
    let o8 = odometry(base, tb, Some(&o7))?;
    ensure!(
        moved(&o7, &o8).0.abs() < sm + 0.005,
        "stop() is not latched: a later command() moved the base"
    );
    ensure!(
        status()?.state != BaseState::Driving,
        "status() says DRIVING after stop()"
    );
    let t_end = tb.now() + 10.0;
    while !base.park().map_err(|e| base_err("park()", e))? {
        ensure!(tb.now() < t_end, "park() did not return True within 10 s");
        tb.sleep(PERIOD_S);
    }
    base.stop().map_err(|e| base_err("stop()", e))?; // allowed in any state, any number of times

    if let Some(inject) = inject_fault {
        start(base, p.start_timeout_s, tb)?;
        inject();
        let t_end = tb.now() + 2.0;
        loop {
            let st = status()?;
            if st.state == BaseState::Fault {
                ensure!(!st.fault.is_empty(), "FAULT without a reason (BaseStatus.fault)");
                break;
            }
            ensure!(
                tb.now() < t_end,
                "no FAULT 2 s after the fault (state {})",
                st.state.as_str()
            );
            base.command(0.0, 0.0).map_err(|e| base_err("command()", e))?;
            tb.sleep(PERIOD_S);
        }
        base.stop().map_err(|e| base_err("stop()", e))?;
    }
    Ok(())
}

/// start() (retried while it is refused: a base may need a moment), then zeros every period until DRIVING;
/// only STARTING on the way.
fn start(base: &dyn Base, timeout_s: f64, tb: &Timebase) -> Check {
    let t_end = tb.now() + timeout_s;
    loop {
        match base.start() {
            Ok(()) => break,
            Err(e @ BaseError::Refused { .. }) => {
                ensure!(
                    tb.now() < t_end,
                    "start() still refused {} s on: {e}",
                    Py(timeout_s)
                );
                tb.sleep(PERIOD_S);
            }
            Err(e) => return Err(base_err("start()", e)),
        }
    }
    loop {
        let st = base.status().map_err(|e| base_err("status()", e))?;
        if st.state == BaseState::Driving {
            return Ok(());
        }
        ensure!(
            st.state == BaseState::Starting,
            "after start(): state {} ({}), expected STARTING then DRIVING",
            st.state.as_str(),
            st.fault
        );
        ensure!(tb.now() < t_end, "not DRIVING {} s after start()", Py(timeout_s));
        base.command(0.0, 0.0).map_err(|e| base_err("command()", e))?;
        tb.sleep(PERIOD_S);
    }
}

/// Camera and IMU checks; with drive = true (**ROBOT MOTION**) the base's as well. `base`, `inject_fault`:
/// check_base's (Python passes them as **base_kw).
pub fn check_robot(
    robot: &mut Robot,
    up_c: Option<[f64; 3]>,
    drive: bool,
    base: &BaseCheck,
    inject_fault: Option<&dyn Fn()>,
    tb: &Timebase,
) -> Check {
    check_camera(robot.camera.as_mut(), &CameraCheck::default(), tb)?;
    check_imu(robot.imu.as_mut(), up_c, 0.5, tb)?;
    if drive {
        if let Some(b) = &robot.base {
            check_base(b.as_ref(), base, inject_fault, tb)?;
        }
    }
    Ok(())
}
