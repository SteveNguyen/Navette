//! The robot contract: what the runtime needs from a robot, and nothing else. Port of
//! `python/navette/interfaces.py`, which stays the reference: read its docstrings for the full contract
//! (frames, units, clock, threads, the base's dead-man). This file repeats only what the Rust types add.
//!
//! A robot adapter is a [`Robot`]: a [`Camera`], an [`Imu`], a [`Base`] (or None) and optionally a [`Head`].
//! The runtime never talks to a robot SDK; everything robot-specific sits behind these traits.
//! `crate::testing::conformance` checks an adapter against this contract, and `crate::testing::fakes` is a fake
//! robot that passes it.
//!
//! Conventions (all of them, everywhere):
//!   clock        [`crate::clock::monotonic`] of the process running the loop, seconds (Python:
//!                `time.monotonic`). Every `t` below is on that clock.
//!   base frame   x forward, y left, z up, right-handed. Angles counter-clockwise seen from above, radians.
//!   camera frame x right, y down, z along the optical axis (OpenCV).
//!   odom frame   fixed frame of the base's odometry.
//!   units        m, s, rad, m/s, rad/s, m/s^2.
//!
//! Threads: the perception thread calls Camera::read / segment, Imu::read and Base::odometry. The command
//! thread (at the config's controller.cmd_hz) calls Base::status, command and park. Base::start and
//! Base::stop come from any thread (the control handle, a stop button), but the controller serialises
//! start / stop / status / command / park under one lock: a driver only has to make odometry() safe against
//! the others. Hence `Base: Send + Sync` with `&self` methods, shared as `Arc<dyn Base>`.
//!
//! Python exceptions map to `Result`s: `BaseError` / `StartRefused` are [`BaseError`]; a camera that raises
//! (the loop then ends and the base is stopped) returns [`CameraError`]; a replayed camera's `EOFError` is
//! [`CameraError::Eof`].

use std::fmt;
use std::sync::Arc;

/// Base states (BaseStatus.state). Python: the strings "STOPPED", "STARTING", "DRIVING", "FAULT".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaseState {
    /// No drive session: command() is ignored.
    Stopped,
    /// start() was called, the base is getting ready (a balancing base stands up).
    Starting,
    /// The base applies command().
    Driving,
    /// The base cannot drive, or should not: BaseStatus.fault says why.
    Fault,
}

impl BaseState {
    pub fn as_str(self) -> &'static str {
        match self {
            BaseState::Stopped => "STOPPED",
            BaseState::Starting => "STARTING",
            BaseState::Driving => "DRIVING",
            BaseState::Fault => "FAULT",
        }
    }
}

impl fmt::Display for BaseState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A base call failed. Python: `BaseError` (a RuntimeError) and its subclass `StartRefused`.
#[derive(Clone, Debug, PartialEq)]
pub enum BaseError {
    /// `StartRefused`: Base::start refused before doing anything (not ready, not calibrated...): nothing was
    /// sent, nothing is to be undone. The message is shown to the user. transient: a state that passes by
    /// itself in a moment (the base still settling on its rest, wheels still turning): the controller then
    /// retries for a short while before refusing.
    Refused { message: String, transient: bool },
    /// `BaseError`: a base call failed (link down, write error): the command did not reach the base. The
    /// controller answers with stop() and goes idle; the base's own dead-man stops it if stop() cannot reach
    /// it either.
    Failed(String),
    /// Any other exception a Python driver could raise (a bug, a bad value): the controller treats it as
    /// Python's `except Exception` in `tick` (halt, reason "error: ..."). `message` is Python's `repr(e)`
    /// equivalent.
    Other(String),
}

impl BaseError {
    /// `StartRefused(message)`.
    pub fn refused(message: impl Into<String>) -> Self {
        BaseError::Refused {
            message: message.into(),
            transient: false,
        }
    }

    /// `StartRefused(message, transient=True)`.
    pub fn refused_transient(message: impl Into<String>) -> Self {
        BaseError::Refused {
            message: message.into(),
            transient: true,
        }
    }

    pub fn failed(message: impl Into<String>) -> Self {
        BaseError::Failed(message.into())
    }
}

impl fmt::Display for BaseError {
    /// Python's `str(e)`: the message.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BaseError::Refused { message, .. } | BaseError::Failed(message) | BaseError::Other(message) => {
                f.write_str(message)
            }
        }
    }
}

impl std::error::Error for BaseError {}

/// A camera call failed. Python: whatever `Camera.read()` / `segment()` raise (the loop then ends and the
/// base is stopped); a recorded camera raises `EOFError` after its last frame.
#[derive(Clone, Debug, PartialEq)]
pub enum CameraError {
    /// A recorded camera has no frame left (Python's EOFError).
    Eof,
    Failed(String),
}

impl fmt::Display for CameraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CameraError::Eof => f.write_str("EOFError"),
            CameraError::Failed(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for CameraError {}

/// A 4x4 homogeneous transform, row-major (`T[row][col]`, numpy's `T[row, col]`).
pub type Mat4 = [[f64; 4]; 4];

/// The 4x4 identity.
pub const IDENTITY4: Mat4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// A picture: 8-bit, row-major, `channels` interleaved (3: BGR as OpenCV, 1: grey).
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<u8>,
}

/// One camera frame, as returned by Camera::read().
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    /// Capture time (not arrival: the adapter subtracts its camera's lag).
    pub t: f64,
    /// Frame number, increasing; the name of the frame in the adapter's own log.
    pub index: i64,
    /// 4x4 pose of the camera frame in the base frame at capture (fixed mount: constant).
    pub t_base_cam: Mat4,
    /// BGR picture, if the adapter has one (the stuck check's image change; the status picture).
    pub image: Option<Image>,
    /// Optional second mask (mask_shape, row-major) drawn on the preview; segment() may set it.
    pub under: Option<Vec<bool>>,
    /// Optional per-stage times of read() for the run log (ms), e.g. ("head", ...), ("save", ...). A list of
    /// pairs: Python's dict, in insertion order.
    pub ms: Vec<(String, f64)>,
}

impl Frame {
    pub fn new(t: f64, index: i64, t_base_cam: Mat4) -> Self {
        Self {
            t,
            index,
            t_base_cam,
            image: None,
            under: None,
            ms: Vec::new(),
        }
    }

    /// `frame.ms.get(key, 0.0)`.
    pub fn ms_get(&self, key: &str) -> f64 {
        self.ms.iter().find(|(k, _)| k == key).map_or(0.0, |(_, v)| *v)
    }
}

/// Camera mounting limit (Camera): yaw of the optical axis off the base's +x.
pub const MAX_CAMERA_YAW_DEG: f64 = 10.0;

/// (yaw of the optical axis off the base's +x, deg; horizontal distance of the camera from the base frame's
/// origin, m) of a Frame::t_base_cam: the two quantities the Camera contract limits.
pub fn camera_mount(t: &Mat4) -> (f64, f64) {
    (t[1][2].atan2(t[0][2]).to_degrees(), t[0][3].hypot(t[1][3]))
}

/// The camera and whatever turns its picture into a floor mask. See `Camera` in interfaces.py.
pub trait Camera: Send {
    /// (h*w) viewing rays of the mask pixel centres, camera frame, row-major, z = 1.
    fn rays(&self) -> &[[f64; 3]];
    /// The same through each pixel's lower edge (`crate::rays::mask_rays` with dv = 0.5).
    fn rays_low(&self) -> &[[f64; 3]];
    /// (h, w) of the masks segment() returns.
    fn mask_shape(&self) -> (usize, usize);
    /// The next frame, each frame once, in capture order. Blocks at most a few tens of ms; None if no new
    /// frame came. Must be cheap: the runtime reads the base's odometry right after it.
    fn read(&mut self) -> Result<Option<Frame>, CameraError>;
    /// Floor mask of a frame from read(): h*w booleans, row-major, true = floor the robot may drive on. May
    /// set `frame.under`.
    fn segment(&mut self, frame: &mut Frame) -> Result<Vec<bool>, CameraError>;
    /// A camera that saves every frame may pause its saving while the robot is idle (Python: the optional
    /// attribute `pause_saving`). None: the camera has no such switch (the loop leaves it alone).
    fn pause_saving(&self) -> Option<bool> {
        None
    }
    fn set_pause_saving(&mut self, _pause: bool) {}
    /// A camera opened for keyframes (`--record keyframes`) saves the frames the loop keeps.
    fn save(&mut self, _frame: &Frame) -> Result<(), CameraError> {
        Ok(())
    }
}

/// One IMU sample: (t, gyro rad/s, acc m/s^2), camera frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuSample {
    pub t: f64,
    pub gyro: [f64; 3],
    pub acc: [f64; 3],
}

impl ImuSample {
    pub fn new(t: f64, gyro: [f64; 3], acc: [f64; 3]) -> Self {
        Self { t, gyro, acc }
    }
}

/// Inertial unit rigidly fixed to the camera. See `Imu` in interfaces.py.
pub trait Imu: Send {
    /// Label of the source in use, for the status and the run log.
    fn name(&self) -> String;
    /// Every sample since the last call, oldest first, each once. Never blocks; empty if nothing new.
    fn read(&mut self) -> Vec<ImuSample>;
    /// A recorded IMU may know its |g| (the median |acc| of the whole recording): the replay passes it to
    /// the attitude filter. Python: the optional attribute `g`.
    fn g(&self) -> Option<f64> {
        None
    }
}

/// Base::odometry(): pose in the odom frame and measured velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Odometry {
    /// Time the measurement was received.
    pub t: f64,
    pub x: f64,
    pub y: f64,
    /// rad, counter-clockwise.
    pub theta: f64,
    /// m/s, measured (not the commanded value), > 0 forward.
    pub v: f64,
    /// rad/s, measured, > 0 counter-clockwise.
    pub w: f64,
}

impl Odometry {
    pub fn new(t: f64, x: f64, y: f64, theta: f64, v: f64, w: f64) -> Self {
        Self { t, x, y, theta, v, w }
    }

    /// The six values in order (Python's tuple).
    pub fn values(&self) -> [f64; 6] {
        [self.t, self.x, self.y, self.theta, self.v, self.w]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BaseStatus {
    pub state: BaseState,
    /// Why, when FAULT (shown to the user and kept as the halt reason).
    pub fault: String,
    /// Shown on the status.
    pub low_battery: bool,
    /// Shown on the status, any state: e.g. a base event seen outside a run.
    pub notice: String,
}

impl BaseStatus {
    pub fn new(state: BaseState) -> Self {
        Self {
            state,
            fault: String::new(),
            low_battery: false,
            notice: String::new(),
        }
    }
}

/// The mobile base. See `Base` in interfaces.py: the dead-man (required), the session (start() opens it,
/// stop() closes it and brakes, latched), park(), status() as the command thread's periodic tick.
pub trait Base: Send + Sync {
    /// True for a self-balancing base: it pitches when it accelerates, so the runtime passes its measured
    /// motion to the navigator's tilt trust. False: the navigator gets zeros.
    fn balancing(&self) -> bool;
    /// The latest odometry; None while the base has none. Any thread, never blocks.
    fn odometry(&self) -> Option<Odometry>;
    /// Open a drive session and get ready. Returns at once: status() says STARTING, then DRIVING.
    /// `BaseError::Refused` if the base cannot start now, `BaseError::Failed` on a failure.
    fn start(&self) -> Result<(), BaseError>;
    /// Velocity reference, applied until the next one (and zeroed by the dead-man). Ignored outside a
    /// session. Returns an optional id of the command for the run log.
    fn command(&self, v: f64, w: f64) -> Result<Option<i64>, BaseError>;
    /// Close the session and bring the base to rest now (it must brake). Latched before anything is sent.
    fn stop(&self) -> Result<(), BaseError>;
    /// After stop(): put the base in its resting state once it has stopped moving. Called every control
    /// period until it returns true; must return true within a few seconds.
    fn park(&self) -> Result<bool, BaseError>;
    /// Called once per control period by the command thread, also while idle.
    fn status(&self) -> Result<BaseStatus, BaseError>;
}

/// Optional: a camera that can look down at the ground just ahead of the robot. See `Head` in interfaces.py.
pub trait Head: Send {
    /// Duration of each move (s); the runtime waits this long, plus a settling time.
    fn move_s(&self) -> f64;
    /// Start moving to the glance pose. Must not block.
    fn look_down(&mut self);
    /// Start moving back to the navigation pose. Must not block.
    fn look_back(&mut self);
    /// Measured: the head is at the navigation pose.
    fn is_back(&mut self) -> bool;
    /// Whether the runtime may glance with this head (`[glance]`): false for a head that cannot look down at
    /// the blind zone but can turn (the microduck's), there for `[survey]` alone; look_down is then never
    /// called. Python: `getattr(head, "glances", True)`.
    fn glances(&self) -> bool {
        true
    }
    /// For `[survey]`: start turning the camera to `yaw` (rad, counter-clockwise seen from above, 0 = the
    /// navigation pose), at the navigation pitch. Must not block. The discrete survey calls it once per pose and
    /// waits move_s plus a settling time; the continuous sweep (`yaw_rate_dps` > 0) calls it every frame with a
    /// slowly moving target. look_back returns the head ahead, is_back measures it. False: this head cannot
    /// turn (the continuous survey then maps straight ahead only).
    fn look_yaw(&mut self, _yaw: f64) -> bool {
        false
    }
}

/// The robot's own stop control's callback (`Robot.on_stop(stop)`): call it with a reason, from any thread.
pub type StopFn = Arc<dyn Fn(&str) + Send + Sync>;

/// What an adapter adds to its devices (Python: the rest of the `Robot` protocol).
pub trait RobotHooks: Send {
    /// Give the robot's own stop control (a button, an antenna), if it has one, the function to call with a
    /// reason.
    fn on_stop(&mut self, _stop: StopFn) {}
    /// Adapter data for the run's meta.json (called at the start and at the end of a run).
    fn meta(&self) -> serde_json::Value {
        serde_json::Value::Object(Default::default())
    }
    /// Release everything (threads, links, files).
    fn close(&mut self) {}
}

/// Hooks of a robot that has none of them.
pub struct NoHooks;

impl RobotHooks for NoHooks {}

/// What an adapter gives the runtime (Python: what an adapter module's open(...) returns).
pub struct Robot {
    pub camera: Box<dyn Camera>,
    pub imu: Box<dyn Imu>,
    /// None: no base, the commands are only logged.
    pub base: Option<Arc<dyn Base>>,
    /// None: no glance.
    pub head: Option<Box<dyn Head>>,
    pub hooks: Box<dyn RobotHooks>,
}
