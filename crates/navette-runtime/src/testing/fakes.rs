//! A fake robot for tests without hardware: a point robot on a flat floor, with a wall across its way or in
//! a room of wall segments (walls, boxes). Port of `python/navette/testing/fakes.py`; read side by side.
//!
//! ```text
//! let clock = ManualClock::new(100.0);                       // or the system clock: FakeWorld::realtime
//! let world = FakeWorld::new(clock.clock(), None, Some(walls), (0.0, 0.0, 0.0));
//! let fake = FakeRobot::new(&world, CameraOptions::default());
//! let robot = fake.robot();                                  // the interfaces::Robot the runtime takes
//! ```
//!
//! FakeWorld is the truth (pose of the base, walls); the fake devices read it:
//!   FakeBase    unicycle model, velocity applied at once; dead-man; start delay; scripted faults
//!   FakeCamera  ideal pinhole pitched down, floor mask of the flat floor up to the walls
//!   FakeImu     still head: specific force g along 'up', gyro = the base's yaw rate about 'up'
//!
//! Also the test doubles for what the runtime gets injected from the core: FakeNavigator and FakeUpFilter.
//! They are NOT implementations of the core's classes, only the smallest thing a test can drive the loop with.
//!
//! Rust: the fakes are handles on shared state (clone them, or keep the Arc), so that a test still reaches
//! them once the Robot was given to the loop (Python keeps the objects). What Python tests do by replacing a
//! method (`camera.read = ...`, `imu.read = ...`, `base.odometry = ...`) is a hook on the handle here.

use std::any::Any;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use navette_core::geometry::Point2;
use navette_core::occupancy_grid::OccupancyGrid;
use navette_core::scan::Scan;

use crate::clock::{self, Clock};
use crate::interfaces::{
    Base, BaseError, BaseState, BaseStatus, Camera, CameraError, Frame, Imu, ImuSample, Mat4, Odometry,
    Robot, RobotHooks, StopFn,
};
use crate::nav_loop::{Nav, NavOut};
use crate::numpy::{clip, remainder};
use crate::up::UpFilter;

pub const G: f64 = 9.81;

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A clock tests move by hand: `clock.set(t)`, `clock.advance(dt)` or `clock.sleep(dt)`.
#[derive(Clone)]
pub struct ManualClock(Arc<Mutex<f64>>);

impl ManualClock {
    pub fn new(t: f64) -> Self {
        Self(Arc::new(Mutex::new(t)))
    }
    pub fn now(&self) -> f64 {
        *locked(&self.0)
    }
    pub fn set(&self, t: f64) {
        *locked(&self.0) = t;
    }
    /// clock.t += dt
    pub fn advance(&self, dt: f64) {
        *locked(&self.0) += dt;
    }
    pub fn sleep(&self, dt: f64) {
        self.advance(dt);
    }
    /// As a [`Clock`].
    pub fn clock(&self) -> Clock {
        let c = self.clone();
        Arc::new(move || c.now())
    }
}

impl Default for ManualClock {
    fn default() -> Self {
        Self::new(100.0)
    }
}

/// A wall segment [xa, ya, xb, yb].
pub type Segment = [f64; 4];

/// Wall segments of an axis-aligned rectangle: a room's walls, or a box on the floor.
pub fn box_(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Segment> {
    let c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
    (0..4)
        .map(|k| [c[k].0, c[k].1, c[(k + 1) % 4].0, c[(k + 1) % 4].1])
        .collect()
}

/// numpy's `np.sinc(x)`: sin(pi x) / (pi x), with x = 0 replaced by 1e-20 (numpy's code).
pub fn np_sinc(x: f64) -> f64 {
    let y = PI * if x == 0.0 { 1.0e-20 } else { x };
    y.sin() / y
}

/// The world's state (FakeWorld's attributes).
#[derive(Clone, Debug)]
pub struct WorldState {
    pub x: f64,
    pub y: f64,
    pub theta: f64,
    pub v: f64,
    pub w: f64,
    pub t: f64,
    /// time at which the base's dead-man zeroes the velocity
    pub t_zero: f64,
    pub min_clearance: f64,
    pub wall_x: Option<f64>,
    pub walls: Option<Vec<Segment>>,
}

/// Truth. Base pose (x, y, theta) in the world frame (x forward at the start, y left, theta
/// counter-clockwise), moved by the velocity (v, w) the FakeBase applies; integrated when read.
/// wall_x: a wall along the world's y axis at this x (None: none). walls: wall segments, taller than the
/// camera; None: none. Nothing stops the base at a wall: min_clearance is the closest its centre ever came to
/// one (a test asserts it stayed above the robot's radius).
#[derive(Clone)]
pub struct FakeWorld {
    pub clock: Clock,
    /// the clock is the system's (Python: `clock is time.monotonic`): the camera sleeps until a frame is due
    pub realtime: bool,
    state: Arc<Mutex<WorldState>>,
}

impl FakeWorld {
    pub fn new(
        clock: Clock,
        wall_x: Option<f64>,
        walls: Option<Vec<Segment>>,
        pose: (f64, f64, f64),
    ) -> Self {
        Self::make(clock, false, wall_x, walls, pose)
    }

    /// On the system clock (Python's default `clock=time.monotonic`).
    pub fn realtime(wall_x: Option<f64>, walls: Option<Vec<Segment>>, pose: (f64, f64, f64)) -> Self {
        Self::make(clock::system(), true, wall_x, walls, pose)
    }

    fn make(
        clock: Clock,
        realtime: bool,
        wall_x: Option<f64>,
        walls: Option<Vec<Segment>>,
        pose: (f64, f64, f64),
    ) -> Self {
        let t = clock();
        let mut s = WorldState {
            x: pose.0,
            y: pose.1,
            theta: pose.2,
            v: 0.0,
            w: 0.0,
            t,
            t_zero: f64::INFINITY,
            min_clearance: 0.0,
            wall_x,
            walls,
        };
        s.min_clearance = clearance(&s);
        Self {
            clock,
            realtime,
            state: Arc::new(Mutex::new(s)),
        }
    }

    /// The state (a copy).
    pub fn get(&self) -> WorldState {
        locked(&self.state).clone()
    }
    /// Change the state (a test moving the robot, setting a velocity).
    pub fn with<R>(&self, f: impl FnOnce(&mut WorldState) -> R) -> R {
        f(&mut locked(&self.state))
    }
    pub fn x(&self) -> f64 {
        self.get().x
    }
    pub fn y(&self) -> f64 {
        self.get().y
    }
    pub fn theta(&self) -> f64 {
        self.get().theta
    }
    pub fn v(&self) -> f64 {
        self.get().v
    }
    pub fn w(&self) -> f64 {
        self.get().w
    }
    pub fn min_clearance(&self) -> f64 {
        self.get().min_clearance
    }

    /// Integrate the pose up to now (exact arcs), the velocity dropping to 0 at t_zero. Returns now.
    pub fn advance(&self) -> f64 {
        let now = (self.clock)();
        let mut s = locked(&self.state);
        advance(&mut s, now);
        now
    }

    /// Distance from the base's centre to the nearest wall segment (m); inf without walls.
    pub fn clearance(&self) -> f64 {
        clearance(&locked(&self.state))
    }

    /// Distance from (x, y) to the nearest wall segment along each world-frame direction (rad); inf if none.
    pub fn wall_ranges(&self, x: f64, y: f64, angles: &[f64]) -> Vec<f64> {
        let s = locked(&self.state);
        wall_ranges(s.walls.as_deref().unwrap_or(&[]), x, y, angles)
    }
}

fn advance(s: &mut WorldState, now: f64) {
    // sorted({min(t_zero, now), now})
    let a = if s.t_zero < now { s.t_zero } else { now };
    let ends: &[f64] = if a < now { &[a, now] } else { &[now] };
    for &t_end in ends {
        let dt = t_end - s.t;
        if dt > 0.0 {
            let dth = s.w * dt;
            // chord of a constant-curvature step along the mid heading
            let chord = s.v * dt * np_sinc(dth / (2.0 * PI));
            s.x += chord * (s.theta + dth / 2.0).cos();
            s.y += chord * (s.theta + dth / 2.0).sin();
            s.theta = remainder(s.theta + dth, 2.0 * PI);
            s.t = t_end;
            let c = clearance(s);
            if c < s.min_clearance {
                s.min_clearance = c;
            }
        }
        if s.t >= s.t_zero {
            s.v = 0.0;
            s.w = 0.0;
        }
    }
}

fn clearance(s: &WorldState) -> f64 {
    let Some(walls) = &s.walls else {
        return f64::INFINITY;
    };
    let p = [s.x, s.y];
    let mut best = f64::INFINITY;
    for wl in walls {
        let (a, e) = ([wl[0], wl[1]], [wl[2] - wl[0], wl[3] - wl[1]]);
        // nearest point of each segment
        let u = clip(
            ((p[0] - a[0]) * e[0] + (p[1] - a[1]) * e[1]) / (e[0] * e[0] + e[1] * e[1]),
            0.0,
            1.0,
        );
        let d = ((a[0] + u * e[0]) - p[0]).hypot((a[1] + u * e[1]) - p[1]);
        if d.is_nan() {
            return d; // np.min: NaN propagates
        }
        if d < best {
            best = d;
        }
    }
    best
}

fn wall_ranges(walls: &[Segment], x: f64, y: f64, angles: &[f64]) -> Vec<f64> {
    angles
        .iter()
        .map(|&ang| {
            let d = [ang.cos(), ang.sin()];
            let mut best = f64::INFINITY;
            for wl in walls {
                let a = [wl[0] - x, wl[1] - y]; // origin -> segment start
                let e = [wl[2] - wl[0], wl[3] - wl[1]]; // segment start -> end
                                                        // origin + t d = start + u e
                let den = d[0] * e[1] - d[1] * e[0];
                let t = (a[0] * e[1] - a[1] * e[0]) / den;
                let u = (a[0] * d[1] - a[1] * d[0]) / den;
                let r = if den != 0.0 && t > 0.0 && (0.0..=1.0).contains(&u) {
                    t
                } else {
                    f64::INFINITY
                };
                if r < best {
                    best = r;
                }
            }
            best
        })
        .collect()
}

/// A call the fake base received.
#[derive(Clone, Debug, PartialEq)]
pub enum Call {
    Start,
    Command(f64, f64),
    Stop,
    Park,
}

struct BaseInner {
    refuse: Option<String>,
    low_battery: bool,
    session: bool,
    t_start: f64,
    fault: Option<String>,
    calls: Vec<Call>,
}

/// A replacement of `odometry()` (Python tests replace the method).
pub type OdometryHook = Box<dyn Fn(Option<Odometry>) -> Option<Odometry> + Send + Sync>;

/// Base contract on the FakeWorld. deadman_s: the velocity drops to 0 this long after the last command().
/// start_s: time from start() to DRIVING. Scripts: refuse (start() refuses with this text), fault(text)
/// (status() says FAULT from now on, until the next start()). v_sign, w_sign, deadman: knobs to build a wrong
/// base that the conformance checks must catch.
pub struct FakeBase {
    pub world: FakeWorld,
    pub deadman_s: f64,
    pub start_s: f64,
    pub balancing: bool,
    pub v_sign: f64,
    pub w_sign: f64,
    pub deadman: bool,
    inner: Mutex<BaseInner>,
    odometry_hook: Mutex<Option<OdometryHook>>,
}

impl FakeBase {
    pub fn new(world: &FakeWorld) -> Self {
        Self::with(world, 0.5, 0.2, false, 1.0, 1.0, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with(
        world: &FakeWorld,
        deadman_s: f64,
        start_s: f64,
        balancing: bool,
        v_sign: f64,
        w_sign: f64,
        deadman: bool,
    ) -> Self {
        Self {
            world: world.clone(),
            deadman_s,
            start_s,
            balancing,
            v_sign,
            w_sign,
            deadman,
            inner: Mutex::new(BaseInner {
                refuse: None,
                low_battery: false,
                session: false,
                t_start: 0.0,
                fault: None,
                calls: Vec::new(),
            }),
            odometry_hook: Mutex::new(None),
        }
    }

    pub fn fault(&self, text: &str) {
        locked(&self.inner).fault = Some(text.to_owned());
    }
    /// start() refuses with this text (None: it does not).
    pub fn set_refuse(&self, text: Option<&str>) {
        locked(&self.inner).refuse = text.map(str::to_owned);
    }
    pub fn set_low_battery(&self, low: bool) {
        locked(&self.inner).low_battery = low;
    }
    /// The refusal text (None: start() does not refuse).
    pub fn refuse(&self) -> Option<String> {
        locked(&self.inner).refuse.clone()
    }
    pub fn low_battery(&self) -> bool {
        locked(&self.inner).low_battery
    }
    /// Python's `_session`: a drive session is open.
    pub fn session(&self) -> bool {
        locked(&self.inner).session
    }
    pub fn set_session(&self, on: bool) {
        locked(&self.inner).session = on;
    }
    /// Python's `_t_start`.
    pub fn t_start(&self) -> f64 {
        locked(&self.inner).t_start
    }
    pub fn set_t_start(&self, t: f64) {
        locked(&self.inner).t_start = t;
    }
    /// Python's `_fault`: the scripted fault's text, None: none.
    pub fn fault_text(&self) -> Option<String> {
        locked(&self.inner).fault.clone()
    }
    pub fn set_fault_text(&self, text: Option<&str>) {
        locked(&self.inner).fault = text.map(str::to_owned);
    }
    /// ("start",), ("command", v, w), ("stop",), ("park",)
    pub fn calls(&self) -> Vec<Call> {
        locked(&self.inner).calls.clone()
    }
    /// Replace odometry() (Python: `base.odometry = lambda: ...`): the hook gets the fake's own reading.
    pub fn set_odometry_hook(&self, hook: Option<OdometryHook>) {
        *locked(&self.odometry_hook) = hook;
    }

    pub fn status_now(&self) -> BaseState {
        let i = locked(&self.inner);
        self.state_of(&i)
    }

    fn state_of(&self, i: &BaseInner) -> BaseState {
        if i.fault.is_some() && i.session {
            return BaseState::Fault;
        }
        if !i.session {
            return BaseState::Stopped;
        }
        if (self.world.clock)() - i.t_start >= self.start_s {
            BaseState::Driving
        } else {
            BaseState::Starting
        }
    }
}

impl Base for FakeBase {
    fn balancing(&self) -> bool {
        self.balancing
    }

    fn odometry(&self) -> Option<Odometry> {
        let now = self.world.advance();
        let s = self.world.get();
        let o = Some(Odometry::new(now, s.x, s.y, s.theta, s.v, s.w));
        match &*locked(&self.odometry_hook) {
            Some(h) => h(o),
            None => o,
        }
    }

    fn start(&self) -> Result<(), BaseError> {
        let mut i = locked(&self.inner);
        if let Some(r) = &i.refuse {
            return Err(BaseError::refused(r.clone()));
        }
        i.calls.push(Call::Start);
        i.session = true;
        i.t_start = (self.world.clock)();
        i.fault = None;
        Ok(())
    }

    fn command(&self, v: f64, w: f64) -> Result<Option<i64>, BaseError> {
        let mut i = locked(&self.inner);
        i.calls.push(Call::Command(v, w));
        if self.state_of(&i) != BaseState::Driving {
            return Ok(None); // outside a session, or not ready: ignored
        }
        let now = self.world.advance();
        let (vs, ws, dm, dms) = (self.v_sign, self.w_sign, self.deadman, self.deadman_s);
        self.world.with(|s| {
            s.v = vs * v;
            s.w = ws * w;
            s.t_zero = if dm { now + dms } else { f64::INFINITY };
        });
        Ok(Some(i.calls.len() as i64))
    }

    fn stop(&self) -> Result<(), BaseError> {
        let mut i = locked(&self.inner);
        i.calls.push(Call::Stop);
        i.session = false;
        self.world.advance();
        self.world.with(|s| {
            s.v = 0.0; // stops at once (no braking distance in this model)
            s.w = 0.0;
        });
        Ok(())
    }

    fn park(&self) -> Result<bool, BaseError> {
        locked(&self.inner).calls.push(Call::Park);
        Ok(true)
    }

    fn status(&self) -> Result<BaseStatus, BaseError> {
        let i = locked(&self.inner);
        let state = self.state_of(&i);
        let mut st = BaseStatus::new(state);
        if state == BaseState::Fault {
            st.fault = i.fault.clone().unwrap_or_default();
        }
        st.low_battery = i.low_battery;
        Ok(st)
    }
}

/// (h*w) viewing rays (z = 1) of an ideal lens with focal length f_px (mask pixels) centred on the mask; dv
/// as `crate::rays::mask_rays`. Row-major (numpy's meshgrid + ravel).
pub fn pinhole_rays(mask_shape: (usize, usize), f_px: f64, dv: f64) -> Vec<[f64; 3]> {
    let (h, w) = mask_shape;
    let (wf, hf) = (w as f64, h as f64);
    let mut out = Vec::with_capacity(h * w);
    for v in 0..h {
        for u in 0..w {
            // (uu + 0.5 - w / 2) / f_px, evaluated left to right as numpy does
            let x = (u as f64 + 0.5 - wf / 2.0) / f_px;
            let y = (v as f64 + 0.5 + dv - hf / 2.0) / f_px;
            out.push([x, y, 1.0]);
        }
    }
    out
}

/// 3x3 matrix product, each entry summed left to right.
pub fn matmul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}

/// R_base_cam of a camera looking forward, pitched down: columns = camera axes (x right, y down, z optical) in
/// the base frame (x forward, y left, z up).
pub fn camera_rotation(pitch_down_deg: f64) -> [[f64; 3]; 3] {
    let p = pitch_down_deg.to_radians();
    let level = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]; // x_c = -y_b, y_c = -z_b, z_c = x_b
    let ry = [[p.cos(), 0.0, p.sin()], [0.0, 1.0, 0.0], [-p.sin(), 0.0, p.cos()]];
    matmul3(&ry, &level)
}

/// FakeCamera's construction parameters (Python's keyword arguments and defaults).
#[derive(Clone, Copy, Debug)]
pub struct CameraOptions {
    pub mask_shape: (usize, usize),
    pub f_px: f64,
    pub pitch_down_deg: f64,
    pub height: f64,
    pub period_s: f64,
    pub latency_s: f64,
}

impl Default for CameraOptions {
    fn default() -> Self {
        Self {
            mask_shape: (96, 160),
            f_px: 104.0,
            pitch_down_deg: 20.0,
            height: 0.35,
            period_s: 0.05,
            latency_s: 0.0,
        }
    }
}

struct CameraState {
    t_base_cam: Mat4,
    index: i64,
    t_next: f64,
    /// where each frame's picture was taken (Python: `frame.truth`, an attribute of the frame)
    truth: HashMap<i64, (f64, f64, f64)>,
    pause_saving: Option<bool>,
    frozen: bool,
    saved: Vec<i64>,
}

/// Camera contract: frames every period_s on the world's clock (read() sleeps until the next one is due with
/// the real clock, never with a ManualClock), captured latency_s before they are returned. The camera is at
/// the base frame's origin, `height` above the floor (the config's camera.body_z), pitched down. Floor mask: a
/// pixel is floor if its ray hits the floor before the wall. A handle: clones share the camera.
#[derive(Clone)]
pub struct FakeCamera {
    pub world: FakeWorld,
    pub mask_shape: (usize, usize),
    pub height: f64,
    pub period_s: f64,
    pub latency_s: f64,
    rays: Arc<Vec<[f64; 3]>>,
    rays_low: Arc<Vec<[f64; 3]>>,
    state: Arc<Mutex<CameraState>>,
}

impl FakeCamera {
    pub fn new(world: &FakeWorld, o: CameraOptions) -> Self {
        let mut t = crate::interfaces::IDENTITY4;
        let r = camera_rotation(o.pitch_down_deg);
        for i in 0..3 {
            t[i][..3].copy_from_slice(&r[i]);
        }
        Self {
            world: world.clone(),
            mask_shape: o.mask_shape,
            height: o.height,
            period_s: o.period_s,
            latency_s: o.latency_s,
            rays: Arc::new(pinhole_rays(o.mask_shape, o.f_px, 0.0)),
            rays_low: Arc::new(pinhole_rays(o.mask_shape, o.f_px, 0.5)),
            state: Arc::new(Mutex::new(CameraState {
                t_base_cam: t,
                index: 0,
                t_next: (world.clock)(),
                truth: HashMap::new(),
                pause_saving: None,
                frozen: false,
                saved: Vec::new(),
            })),
        }
    }

    /// Replace the viewing rays (Python: `camera.rays = ...`): segment() follows them.
    pub fn set_rays(&mut self, rays: Vec<[f64; 3]>, rays_low: Vec<[f64; 3]>) {
        self.rays = Arc::new(rays);
        self.rays_low = Arc::new(rays_low);
    }
    /// Python's `index` (the next frame's) and `t_next`.
    pub fn index(&self) -> i64 {
        locked(&self.state).index
    }
    pub fn set_index(&self, index: i64) {
        locked(&self.state).index = index;
    }
    pub fn t_next(&self) -> f64 {
        locked(&self.state).t_next
    }
    pub fn set_t_next(&self, t: f64) {
        locked(&self.state).t_next = t;
    }
    pub fn t_base_cam(&self) -> Mat4 {
        locked(&self.state).t_base_cam
    }
    /// Change the camera pose (Python: `camera.T_base_cam[...] = ...`).
    pub fn set_t_base_cam(&self, f: impl FnOnce(&mut Mat4)) {
        f(&mut locked(&self.state).t_base_cam)
    }
    /// Give the camera the optional `pause_saving` switch (Python: setting the attribute), and read it.
    pub fn set_pause_saving_attr(&self, value: Option<bool>) {
        locked(&self.state).pause_saving = value;
    }
    pub fn pause_saving_attr(&self) -> Option<bool> {
        locked(&self.state).pause_saving
    }
    /// read() gives no frame any more (sleeps 10 ms and returns None), as Python's
    /// `camera.read = lambda: time.sleep(0.01)`.
    pub fn freeze(&self, frozen: bool) {
        locked(&self.state).frozen = frozen;
    }
    /// Frames save()d (indices).
    pub fn saved(&self) -> Vec<i64> {
        locked(&self.state).saved.clone()
    }
    /// Where the frame was taken (x, y, theta).
    pub fn truth(&self, index: i64) -> Option<(f64, f64, f64)> {
        locked(&self.state).truth.get(&index).copied()
    }

    /// The floor mask seen from (x, y, th) (segment()'s computation).
    pub fn floor_at(&self, x: f64, y: f64, th: f64) -> Vec<bool> {
        let r = {
            let t = locked(&self.state).t_base_cam;
            [
                [t[0][0], t[0][1], t[0][2]],
                [t[1][0], t[1][1], t[1][2]],
                [t[2][0], t[2][1], t[2][2]],
            ]
        };
        let ws = self.world.get();
        let mut floor = Vec::with_capacity(self.rays.len());
        let mut on_ground: Vec<(usize, f64, f64)> = Vec::new();
        for (k, ray) in self.rays.iter().enumerate() {
            // ray directions in the base frame: rays @ R.T (Python's matmul; see tools/differential for the
            // BLAS question)
            let d = [
                ray[0] * r[0][0] + ray[1] * r[0][1] + ray[2] * r[0][2],
                ray[0] * r[1][0] + ray[1] * r[1][1] + ray[2] * r[1][2],
                ray[0] * r[2][0] + ray[1] * r[2][1] + ray[2] * r[2][2],
            ];
            let down = d[2] < -1e-9;
            let s = if down { self.height / -d[2] } else { 0.0 }; // ray length to the floor
            let (px, py) = (s * d[0], s * d[1]); // floor point in the base frame
            let mut f = down;
            if let Some(wall_x) = ws.wall_x {
                f = down && (x + th.cos() * px - th.sin() * py < wall_x);
            }
            floor.push(f);
            if ws.walls.is_some() {
                on_ground.push((k, px, py));
            }
        }
        if let Some(walls) = &ws.walls {
            // a wall hides the floor behind it: floor only if the floor point comes before the nearest wall
            // along the ray's direction on the ground
            let angles: Vec<f64> = on_ground.iter().map(|&(_, px, py)| th + py.atan2(px)).collect();
            let ranges = wall_ranges(walls, x, y, &angles);
            for (j, &(k, px, py)) in on_ground.iter().enumerate() {
                floor[k] = floor[k] && px.hypot(py) < ranges[j];
            }
        }
        floor
    }
}

impl Camera for FakeCamera {
    fn rays(&self) -> &[[f64; 3]] {
        &self.rays
    }
    fn rays_low(&self) -> &[[f64; 3]] {
        &self.rays_low
    }
    fn mask_shape(&self) -> (usize, usize) {
        self.mask_shape
    }

    fn read(&mut self) -> Result<Option<Frame>, CameraError> {
        if locked(&self.state).frozen {
            std::thread::sleep(std::time::Duration::from_millis(10));
            return Ok(None);
        }
        let now = (self.world.clock)();
        let t_next = locked(&self.state).t_next;
        if now < t_next {
            if self.world.realtime {
                std::thread::sleep(std::time::Duration::from_secs_f64((t_next - now).min(0.02)));
            }
            return Ok(None);
        }
        self.world.advance();
        let ws = self.world.get();
        let mut st = locked(&self.state);
        st.t_next = (st.t_next + self.period_s).max(now);
        let frame = Frame::new(now - self.latency_s, st.index, st.t_base_cam);
        let index = st.index;
        st.truth.insert(index, (ws.x, ws.y, ws.theta)); // where the picture was taken (this fake only)
        st.index += 1;
        Ok(Some(frame))
    }

    fn segment(&mut self, frame: &mut Frame) -> Result<Vec<bool>, CameraError> {
        let (x, y, th) = {
            let mut st = locked(&self.state);
            // the truth of frames long gone is not needed any more (Python keeps it on the frame object)
            st.truth.retain(|k, _| *k + 1000 > frame.index);
            *st.truth.get(&frame.index).ok_or_else(|| {
                CameraError::Failed(format!("frame {} was not read from this camera", frame.index))
            })?
        };
        Ok(self.floor_at(x, y, th))
    }

    fn pause_saving(&self) -> Option<bool> {
        locked(&self.state).pause_saving
    }
    fn set_pause_saving(&mut self, pause: bool) {
        locked(&self.state).pause_saving = Some(pause);
    }
    fn save(&mut self, frame: &Frame) -> Result<(), CameraError> {
        locked(&self.state).saved.push(frame.index);
        Ok(())
    }
}

/// A replacement of `read()` (Python tests replace the method): gets the fake's own samples.
pub type ImuHook = Box<dyn FnMut(Vec<ImuSample>) -> Vec<ImuSample> + Send>;

struct ImuState {
    t_next: f64,
    hook: Option<ImuHook>,
}

/// Imu contract: samples at rate_hz up to now, in the camera frame of a FakeCamera. A handle.
#[derive(Clone)]
pub struct FakeImu {
    pub world: FakeWorld,
    pub dt: f64,
    /// 'up' in the camera frame
    pub up_c: [f64; 3],
    state: Arc<Mutex<ImuState>>,
}

impl FakeImu {
    pub fn new(world: &FakeWorld, pitch_down_deg: f64, rate_hz: f64) -> Self {
        let r = camera_rotation(pitch_down_deg);
        // R.T @ [0, 0, 1]
        let up_c = [
            r[0][0] * 0.0 + r[1][0] * 0.0 + r[2][0],
            r[0][1] * 0.0 + r[1][1] * 0.0 + r[2][1],
            r[0][2] * 0.0 + r[1][2] * 0.0 + r[2][2],
        ];
        Self {
            world: world.clone(),
            dt: 1.0 / rate_hz,
            up_c,
            state: Arc::new(Mutex::new(ImuState {
                t_next: (world.clock)(),
                hook: None,
            })),
        }
    }

    /// Replace read() (Python: `imu.read = ...`): the hook gets the fake's own samples.
    pub fn set_hook(&self, hook: Option<ImuHook>) {
        locked(&self.state).hook = hook;
    }
}

impl Imu for FakeImu {
    fn name(&self) -> String {
        "fake".into()
    }

    fn read(&mut self) -> Vec<ImuSample> {
        let now = self.world.advance();
        let w = self.world.w();
        let mut st = locked(&self.state);
        let mut out = Vec::new();
        let u = self.up_c;
        while st.t_next <= now {
            out.push(ImuSample::new(
                st.t_next,
                [w * u[0], w * u[1], w * u[2]],
                [G * u[0], G * u[1], G * u[2]],
            ));
            st.t_next += self.dt;
        }
        match st.hook.as_mut() {
            Some(h) => h(out),
            None => out,
        }
    }
}

/// The robot's own stop control, once the loop gave it (a test's stop button), and its meta.
#[derive(Clone, Default)]
pub struct FakeHooks {
    pub stop: Arc<Mutex<Option<StopFn>>>,
}

impl RobotHooks for FakeHooks {
    fn on_stop(&mut self, stop: StopFn) {
        *locked(&self.stop) = Some(stop);
    }
    fn meta(&self) -> serde_json::Value {
        serde_json::json!({"fake": true})
    }
}

/// Robot contract: FakeCamera + FakeImu + FakeBase on one FakeWorld. `robot()` gives the Robot the runtime
/// takes (sharing the fakes with this handle).
pub struct FakeRobot {
    pub world: FakeWorld,
    pub camera: FakeCamera,
    pub imu: FakeImu,
    /// None: no base (Python: `robot.base = None`)
    pub base: Option<Arc<FakeBase>>,
    pub hooks: FakeHooks,
}

impl FakeRobot {
    pub fn new(world: &FakeWorld, camera: CameraOptions) -> Self {
        Self {
            world: world.clone(),
            imu: FakeImu::new(world, camera.pitch_down_deg, 200.0),
            camera: FakeCamera::new(world, camera),
            base: Some(Arc::new(FakeBase::new(world))),
            hooks: FakeHooks::default(),
        }
    }

    /// The fake base (panics without one).
    pub fn fake_base(&self) -> &FakeBase {
        self.base.as_deref().expect("a fake robot with a base")
    }

    /// The robot's own stop control (Python: `robot.stop(reason)`), once the loop gave it.
    pub fn stop(&self, reason: &str) {
        let f = locked(&self.hooks.stop).clone();
        f.expect("the loop gave the robot its stop")(reason)
    }

    /// The interfaces::Robot on these fakes (no head).
    pub fn robot(&self) -> Robot {
        Robot {
            camera: Box::new(self.camera.clone()),
            imu: Box::new(self.imu.clone()),
            base: self.base.clone().map(|b| b as Arc<dyn Base>),
            head: None,
            hooks: Box::new(self.hooks.clone()),
        }
    }
}

// ------------------------------------------------------------------ test doubles of the core's classes

/// One FakeNavigator::step call: (t, dt, pose, scan, cam_h, a, v, w, v_prev).
#[derive(Clone, Debug)]
pub struct StepCall {
    pub t: f64,
    pub dt: f64,
    pub pose: [f64; 3],
    pub scan: Scan,
    pub cam_h: f64,
    pub a: f64,
    pub v: f64,
    pub w: f64,
    pub v_prev: f64,
}

/// What a FakeNavigator recorded (shared with the test).
#[derive(Clone, Debug, Default)]
pub struct NavRecord {
    pub odometry: bool,
    pub steps: Vec<StepCall>,
    /// (t, pose, scan, cam_h)
    pub observed: Vec<(f64, [f64; 3], Scan, f64)>,
    /// set_request calls: (v, w, t)
    pub requests: Vec<(f64, f64, f64)>,
}

/// TEST DOUBLE of the core's Navigator (same step / observe signature). Drives straight at `v` and stops
/// when the scan's free distance within +-10 deg is under stop_m. Records every call (in `record`, shared).
pub struct FakeNavigator {
    pub odometry: bool,
    pub v: f64,
    pub stop_m: f64,
    pub record: Arc<Mutex<NavRecord>>,
}

impl FakeNavigator {
    pub fn new(odometry: bool, v: f64, stop_m: f64) -> Self {
        Self {
            odometry,
            v,
            stop_m,
            record: Arc::new(Mutex::new(NavRecord {
                odometry,
                ..Default::default()
            })),
        }
    }

    /// Smallest free distance within +-10 deg of straight ahead (0 if nothing is seen there).
    pub fn ahead(scan: &Scan) -> f64 {
        let free = scan.free();
        let d: Vec<f64> = free
            .iter()
            .zip(&scan.bearing_deg)
            .filter(|(_, b)| b.abs() <= 10.0)
            .map(|(f, _)| *f)
            .collect();
        if d.iter().any(|x| x.is_finite()) {
            // np.nanmin
            d.iter()
                .copied()
                .filter(|x| !x.is_nan())
                .fold(f64::INFINITY, f64::min)
        } else {
            0.0
        }
    }
}

/// What the preview draws of a FakeNavigator: no map, no plan (Python: grid None, frontier (), path None).
const NO_FRONTIER: &[Point2] = &[];

impl Nav for FakeNavigator {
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
        locked(&self.record).steps.push(StepCall {
            t,
            dt,
            pose,
            scan: scan.clone(),
            cam_h,
            a,
            v,
            w,
            v_prev,
        });
        let ahead = Self::ahead(scan);
        let v = if ahead > self.stop_m { self.v } else { 0.0 };
        NavOut::new(v, 0.0, v, 0.0, "FORWARD", false)
    }

    fn observe(&mut self, t: f64, pose: [f64; 3], scan: &Scan, cam_h: f64) {
        locked(&self.record).observed.push((t, pose, scan.clone(), cam_h));
    }

    fn set_request(&mut self, v: f64, w: f64, t: f64) {
        locked(&self.record).requests.push((v, w, t));
    }

    fn grid(&self) -> Option<&OccupancyGrid> {
        None
    }
    fn frontier(&self) -> Option<&[Point2]> {
        Some(NO_FRONTIER)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// TEST DOUBLE of the core's UpFilter (same update signature): 'up' is the direction of the accelerometer,
/// unfiltered. Right for a still IMU only.
pub struct FakeUpFilter {
    pub g: f64,
}

impl FakeUpFilter {
    /// As a LiveUp's make_filter.
    pub fn make(g: f64) -> Box<dyn UpFilter> {
        Box::new(FakeUpFilter { g })
    }
}

impl UpFilter for FakeUpFilter {
    fn update(&mut self, _t: f64, _gyro: [f64; 3], acc: [f64; 3]) -> Option<[f64; 3]> {
        let n = crate::numpy::norm3(&acc);
        Some([acc[0] / n, acc[1] / n, acc[2] / n])
    }
    fn g(&self) -> f64 {
        self.g
    }
}

/// A flag a test sets from another thread.
pub type Flag = Arc<AtomicBool>;

/// A new flag.
pub fn flag() -> Flag {
    Arc::new(AtomicBool::new(false))
}

/// Read a flag.
pub fn is_set(f: &Flag) -> bool {
    f.load(Ordering::SeqCst)
}
