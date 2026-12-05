//! The navigation loop on a robot: camera -> floor mask -> scan -> navigator -> controller -> base. Port of
//! `python/navette/runtime/loop.py` (the module is `nav_loop`: `loop` is a Rust keyword). Read side by side
//! with it: the same functions, in the same order, with the same names where Rust allows.
//!
//! One process owns everything. Threads:
//!   perception (caller's thread)  frame -> odometry -> IMU 'up' -> floor mask -> scan -> navigator step ->
//!                                 Controller::set_nav
//!   command    (controller.cmd_hz) Controller::tick: watchdogs, START / STOP sequencing, Base::command
//!   + the embedding daemon's (the control handle, `crate::runtime`) and the adapter's own threads.
//!
//! Run folder (written here; the adapter adds its own recordings next to them):
//!   meta.json      clock, config, "args", "session", "robot", frames, "record", keyframes (as Python)
//!   steps.csv      one row per navigation step, STEP_COLS + LIVE_COLS + ATT_COLS + MODE_COLS + TARGET_COLS
//!   commands.csv   every call the controller made to the base (or would have: no base / dry run)
//!
//! Differences in form only (behaviour is Python's):
//!   - the navigator is a trait object ([`Nav`]): the core's Navigator, a test double, or a wrapper
//!     (RelocLook), as Python duck-types them;
//!   - the status page's preview picture (OpenCV, preview.py) is not drawn here: the status keeps the data it
//!     is drawn from ([`View`]), refreshed at the same moments (every page.preview_s); [`crate::preview`]
//!     draws it (on demand: `page::PageServer`);
//!   - time comes from a [`LoopTime`] (system by default): a deterministic harness steps it, as the Python
//!     harness (tools/differential) swaps `loop.time`.

use std::any::Any;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;

use navette_core::collision_monitor::SafetyParams;
use navette_core::controller::dwa::ExploreParams;
use navette_core::exploration::frontier::FrontierParams;
use navette_core::geometry::{Point2, Pose2};
use navette_core::navigator::{Behaviour, Navigator, NavigatorParams};
use navette_core::occupancy_grid::{OccupancyGrid, OccupancyGridParams};
use navette_core::scan::{FreeSpace, Scan, ScanParams};
use serde::Serialize;
use serde_json::{json, Value};

use crate::clock;
use crate::config::Config;
use crate::controller::{self as ctl, CommandRecord, Controller, ControllerParams, CtrlState, Log};
use crate::glance::{Glance, GlanceFrame};
use crate::interfaces::{self as itf, Camera, Mat4, Odometry, Robot};
use crate::keyframes::KeyframeSelector;
use crate::localization::OdometryLocalization;
use crate::numpy::{self, clip, dot3, matvec3, remainder};
use crate::pitch_check::{zone_ahead, PitchCheck, ZONE_RES};
use crate::slam::{compose, inverse, Pose3, RelocLook, SharedSlam, Slam, SlamLive};
use crate::stuck_check::{small_gray, StuckCheck};
use crate::survey::{Still, Survey, SurveyFrame};
use crate::up::{LiveUp, MakeFilter};

/// steps.csv columns shared by the robot run and the replay (step_row)
pub const STEP_COLS: [&str; 15] = [
    "t",
    "frame",
    "x",
    "y",
    "heading_deg",
    "cam_h",
    "pitch_down_deg",
    "v",
    "w",
    "v_req",
    "w_req",
    "state",
    "seg_ms",
    "scan_ms",
    "nav_ms",
];
/// robot-only columns (see loop.py)
pub const LIVE_COLS: [&str; 10] = [
    "ctrl",
    "run",
    "v_prev",
    "imu",
    "lat_ms",
    "wait_ms",
    "head_ms",
    "imu_ms",
    "save_ms",
    "preview_ms",
];
/// the camera's full attitude: roll and the 'up' the scan used, in the camera frame. Last, after the others.
pub const ATT_COLS: [&str; 4] = ["roll_deg", "up_x", "up_y", "up_z"];
/// robot runs: the mode of the step's START
pub const MODE_COLS: [&str; 1] = ["mode"];
/// the planner's choice at the step: its target and how many frontier cells it saw
pub const TARGET_COLS: [&str; 3] = ["target_x", "target_y", "n_frontier"];

/// The modes a START can run (the control handle's choice).
pub const MODES: [&str; 4] = ["explore", "relocalise", "goto", "teleop"];
pub const SLAM_MODES: [&str; 2] = ["relocalise", "goto"];
/// goto: the prior walls are moved again when the placement moves this much
pub const GOTO_PRIOR_M: f64 = 0.05;
pub const GOTO_PRIOR_DEG: f64 = 1.0;
/// at exit: time given to the command thread to finish the stop (park)
pub const STOP_WAIT_S: f64 = 4.0;
/// A camera that saves every frame stops saving after this long IDLE, and saves again from the next START.
pub const IDLE_SAVE_S: f64 = 30.0;

/// What the runtime reads of a navigator output (the core's NavOut, its state as a string); also built here
/// for the zero-velocity hold of a head glance.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NavOut {
    /// m/s, what to send
    pub v: f64,
    /// rad/s, > 0 counter-clockwise
    pub w: f64,
    /// what the behaviour asked for, before the collision monitor
    pub v_req: f64,
    pub w_req: f64,
    /// behaviour state (GLANCE: set by the loop)
    pub state: String,
    /// exploration done
    pub finished: bool,
    /// forward motion stopped only by the never-seen blind zone (a head glance helps)
    pub blind_stop: bool,
}

impl NavOut {
    pub fn new(v: f64, w: f64, v_req: f64, w_req: f64, state: &str, finished: bool) -> Self {
        Self {
            v,
            w,
            v_req,
            w_req,
            state: state.to_owned(),
            finished,
            blind_stop: false,
        }
    }
}

impl From<navette_core::navigator::NavOut> for NavOut {
    fn from(o: navette_core::navigator::NavOut) -> Self {
        Self {
            v: o.v,
            w: o.w,
            v_req: o.v_req,
            w_req: o.w_req,
            state: o.state.as_str().to_owned(),
            finished: o.finished,
            blind_stop: o.blind_stop,
        }
    }
}

/// What the loop uses of a navigator (Python duck-types `navette.Navigator`, its test double and RelocLook).
/// The defaults are what a test double without the attribute gives (`getattr(nav, ..., None)`).
pub trait Nav: Send {
    /// One step (see navette_core's Navigator::step).
    #[allow(clippy::too_many_arguments)]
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
    ) -> NavOut;
    /// A head-glance frame: into the map only.
    fn observe(&mut self, t: f64, pose: [f64; 3], scan: &Scan, cam_h: f64);
    /// `[survey]`: whether the next steps add their frame to the map (navette_core's
    /// `Navigator::set_mapping`). A navigator without the switch ignores it.
    fn set_mapping(&mut self, _on: bool) {}
    /// Teleop: the operator's request, set at t.
    fn set_request(&mut self, v: f64, w: f64, t: f64);
    /// Goto: the goal in the navigator's frame.
    fn set_goal(&mut self, _x: f64, _y: f64, _theta: f64) {}
    /// "none", "going", "arrived" or "unreachable".
    fn goal_state(&self) -> String {
        "none".into()
    }
    /// Python: `hasattr(nav, "request_look")`.
    fn has_request_look(&self) -> bool {
        false
    }
    fn request_look(&mut self) {}
    /// The map (None: a test double without one).
    fn grid(&self) -> Option<&OccupancyGrid> {
        None
    }
    fn grid_mut(&mut self) -> Option<&mut OccupancyGrid> {
        None
    }
    /// The planner's target (fixed frame), None: none.
    fn target(&self) -> Option<Point2> {
        None
    }
    /// The planner's frontier cell centres; None: no planner at all (Python: `frontier is None`).
    fn frontier(&self) -> Option<&[Point2]> {
        None
    }
    /// The planned path.
    fn path(&self) -> Option<&[Point2]> {
        None
    }
    /// The map lent to `f` (None: none). The loop reads the map through this, not [`Nav::grid`]: a
    /// navigator that cannot hand out a reference (one shared with another owner behind a lock, as the
    /// Python bindings' wrapper of a Python navigator) overrides this pair and the two `_vec` methods.
    fn with_grid(&self, f: &mut dyn FnMut(Option<&OccupancyGrid>)) {
        f(self.grid())
    }
    fn with_grid_mut(&mut self, f: &mut dyn FnMut(Option<&mut OccupancyGrid>)) {
        f(self.grid_mut())
    }
    /// [`Nav::frontier`], owned.
    fn frontier_vec(&self) -> Option<Vec<Point2>> {
        self.frontier().map(<[Point2]>::to_vec)
    }
    /// [`Nav::path`], owned.
    fn path_vec(&self) -> Option<Vec<Point2>> {
        self.path().map(<[Point2]>::to_vec)
    }
    /// Some(done) for a RelocLook (Python: the loop's `reloc_look` variable), None otherwise.
    fn reloc_done(&self) -> Option<bool> {
        None
    }
    /// For tests: downcast to the concrete navigator.
    fn as_any(&self) -> &dyn Any;
}

fn pose2(p: [f64; 3]) -> Pose2 {
    Pose2::new(p[0], p[1], p[2])
}

/// `f` on the navigator's map ([`Nav::with_grid`]), its result returned.
pub fn grid_map<R>(nav: &dyn Nav, f: impl FnOnce(Option<&OccupancyGrid>) -> R) -> R {
    let (mut f, mut r) = (Some(f), None);
    nav.with_grid(&mut |g| {
        if let Some(f) = f.take() {
            r = Some(f(g));
        }
    });
    match r {
        Some(r) => r,
        None => f.expect("with_grid called f, or not")(None), // a with_grid that did not call f: no map
    }
}

/// The navigator's map for the page's preview (None before the first update or without a map).
fn grid_view(nav: &dyn Nav) -> Option<GridView> {
    grid_map(nav, |g| {
        let g = g?;
        let [x0, y0] = g.origin()?;
        let (obstacle, free) = g.masks();
        Some(GridView {
            x0,
            y0,
            res: g.params().res,
            n: g.n(),
            obstacle,
            free,
            forbidden: g.forbidden().to_vec(),
        })
    })
}

/// `f` on the navigator's map, mutably ([`Nav::with_grid_mut`]), its result returned.
pub fn grid_map_mut<R>(nav: &mut dyn Nav, f: impl FnOnce(Option<&mut OccupancyGrid>) -> R) -> R {
    let (mut f, mut r) = (Some(f), None);
    nav.with_grid_mut(&mut |g| {
        if let Some(f) = f.take() {
            r = Some(f(g));
        }
    });
    match r {
        Some(r) => r,
        None => f.expect("with_grid_mut called f, or not")(None),
    }
}

/// The navigator has a map with an origin (Python: `nav.grid is not None and nav.grid.x0 is not None`).
fn has_map(nav: &dyn Nav) -> bool {
    grid_map(nav, |g| g.is_some_and(|g| g.origin().is_some()))
}

impl Nav for Navigator {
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
        Navigator::step(self, t, dt, pose2(pose), scan, cam_h, a, v, w, v_prev).into()
    }
    fn observe(&mut self, t: f64, pose: [f64; 3], scan: &Scan, cam_h: f64) {
        Navigator::observe(self, t, pose2(pose), scan, cam_h)
    }
    fn set_mapping(&mut self, on: bool) {
        Navigator::set_mapping(self, on)
    }
    fn set_request(&mut self, v: f64, w: f64, t: f64) {
        Navigator::set_request(self, v, w, t)
    }
    fn set_goal(&mut self, x: f64, y: f64, theta: f64) {
        // the bindings refuse a non-finite goal (ValueError); the loop only gives finite ones
        Navigator::set_goal(self, Some(([x, y], theta)))
    }
    fn goal_state(&self) -> String {
        Navigator::goal_state(self).into()
    }
    fn has_request_look(&self) -> bool {
        true
    }
    fn request_look(&mut self) {
        Navigator::request_look(self)
    }
    fn grid(&self) -> Option<&OccupancyGrid> {
        Some(Navigator::grid(self))
    }
    fn grid_mut(&mut self) -> Option<&mut OccupancyGrid> {
        Some(Navigator::grid_mut(self))
    }
    fn target(&self) -> Option<Point2> {
        Navigator::target(self)
    }
    fn frontier(&self) -> Option<&[Point2]> {
        Some(Navigator::frontier(self))
    }
    fn path(&self) -> Option<&[Point2]> {
        Navigator::path(self)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Python's f"{x:.{prec}f}" ("nan", "inf" as Python writes them).
pub fn ff(x: f64, prec: usize) -> String {
    if x.is_nan() {
        "nan".into()
    } else if x.is_infinite() {
        if x > 0.0 { "inf" } else { "-inf" }.into()
    } else {
        format!("{x:.prec$}")
    }
}

/// The TARGET_COLS of a steps.csv row from the navigator (a test double may have no planner).
pub fn target_row(nav: &dyn Nav) -> Vec<String> {
    let (tx, ty) = match nav.target() {
        None => (String::new(), String::new()),
        Some(t) => (ff(t[0], 3), ff(t[1], 3)),
    };
    let n = nav.frontier_vec().map_or(String::new(), |f| f.len().to_string());
    vec![tx, ty, n]
}

/// (camera height m, camera heading rad in the base frame) from the camera pose in the base frame. The
/// height is taken along the measured 'up', not the base z axis. Heading: the optical axis projected on the
/// base's horizontal plane.
pub fn camera_pose(t: &Mat4, up_c: &[f64; 3], body_z: f64) -> (f64, f64) {
    let r = [
        [t[0][0], t[0][1], t[0][2]],
        [t[1][0], t[1][1], t[1][2]],
        [t[2][0], t[2][1], t[2][2]],
    ];
    let up_body = matvec3(&r, up_c);
    let fwd = [t[0][2], t[1][2], t[2][2]];
    (
        body_z + dot3(&up_body, &[t[0][3], t[1][3], t[2][3]]),
        fwd[1].atan2(fwd[0]),
    )
}

/// odom, or None if one of its values is not finite: that is no odometry.
pub fn finite_odometry(odom: Option<Odometry>) -> Option<Odometry> {
    odom.filter(|o| o.values().iter().all(|x| x.is_finite()))
}

/// The camera is above the floor at a finite height and heading. Otherwise the loop takes no step.
pub fn usable_camera_pose(cam_h: f64, cam_heading: f64) -> bool {
    cam_h.is_finite() && cam_h > 0.0 && cam_heading.is_finite()
}

/// A warning if the camera's mounting is outside what the navigator supports, else None.
pub fn camera_mount_warning(t: &Mat4, radius: f64) -> Option<String> {
    let (yaw, offset) = itf::camera_mount(t);
    if yaw.abs() > itf::MAX_CAMERA_YAW_DEG {
        return Some(format!(
            "WARNING: the camera looks {yaw:+.0} deg off the base's forward axis (limit {:.0}): the navigator \
             takes straight ahead in the image for the driving direction, the robot may drive toward what it \
             does not look at",
            itf::MAX_CAMERA_YAW_DEG
        ));
    }
    if offset > 0.5 * radius {
        return Some(format!(
            "WARNING: the camera is {offset:.2} m from the base centre horizontally (limit {:.2}, half the \
             footprint radius): the offset is ignored, ranges are off by up to that much",
            0.5 * radius
        ));
    }
    None
}

/// Optical axis angle below the horizon (deg) from 'up' in the camera frame.
pub fn pitch_down_deg(up_c: &[f64; 3]) -> f64 {
    clip(-up_c[2], -1.0, 1.0).asin().to_degrees()
}

/// Camera roll about its optical axis (deg) from 'up' in the camera frame: r = atan2(-up_x, -up_y).
pub fn roll_deg(up_c: &[f64; 3]) -> f64 {
    (-up_c[0]).atan2(-up_c[1]).to_degrees()
}

/// The ATT_COLS of a steps.csv row: roll (deg) and 'up' in the camera frame.
pub fn attitude_row(up_c: &[f64; 3]) -> Vec<String> {
    let mut row = vec![ff(roll_deg(up_c), 2)];
    row.extend(up_c.iter().map(|u| ff(*u, 6)));
    row
}

/// (a, v, w) for the navigator's tilt trust, from the base's measured velocity: a = dv/dt between steps,
/// low-passed with tau_s.
#[derive(Clone, Debug)]
pub struct BaseMotion {
    pub tau_s: f64,
    v_prev: Option<f64>,
    pub a: f64,
}

impl Default for BaseMotion {
    fn default() -> Self {
        Self::new(0.2)
    }
}

impl BaseMotion {
    pub fn new(tau_s: f64) -> Self {
        Self {
            tau_s,
            v_prev: None,
            a: 0.0,
        }
    }

    /// odom: None (no base): still.
    pub fn update(&mut self, odom: Option<&Odometry>, dt: f64) -> (f64, f64, f64) {
        let Some(odom) = odom else {
            return (0.0, 0.0, 0.0);
        };
        if let Some(v_prev) = self.v_prev {
            if dt > 0.0 {
                self.a += ((odom.v - v_prev) / dt - self.a) * (dt / self.tau_s).min(1.0);
            }
        }
        self.v_prev = Some(odom.v);
        (self.a, odom.v, odom.w)
    }
}

/// One steps.csv row (STEP_COLS); pose (x, y, heading) as passed to the navigator, ms (seg, scan, nav).
pub fn step_row(
    t_rel: f64,
    idx: i64,
    pose: [f64; 3],
    cam_h: f64,
    pitch: f64,
    out: &NavOut,
    ms: (f64, f64, f64),
) -> Vec<String> {
    vec![
        ff(t_rel, 3),
        idx.to_string(),
        ff(pose[0], 3),
        ff(pose[1], 3),
        ff(pose[2].to_degrees(), 1),
        ff(cam_h, 3),
        ff(pitch, 1),
        ff(out.v, 3),
        ff(out.w, 3),
        ff(out.v_req, 3),
        ff(out.w_req, 3),
        out.state.clone(),
        ff(ms.0, 1),
        ff(ms.1, 1),
        ff(ms.2, 1),
    ]
}

/// The data the Python status page's preview picture is drawn from (camera | map), refreshed every
/// page.preview_s like the picture.
#[derive(Clone, Debug, Serialize)]
pub struct View {
    pub t: f64,
    /// the floor mask (row-major) and its shape
    pub mask_shape: (usize, usize),
    pub floor: Vec<bool>,
    pub under: Option<Vec<bool>>,
    /// the map: origin (x0, y0) of cell [0, 0]'s corner, cell size, cells per side; obstacle and free cells,
    /// row-major (row = x index); None before the first update or without a map
    pub grid: Option<GridView>,
    pub pose: [f64; 3],
    pub out: NavOut,
    pub cam_h: f64,
    pub pitch: f64,
    /// the preview's caption: "<state> sent v .. w .. <hz> Hz"
    pub text: String,
    // Rust: the rest of what preview.py draws (crate::preview), added to the data Python's loop handed over
    /// the step's scan (the map's scan ends)
    pub scan: Option<ScanView>,
    /// the planner's frontier cells and path at the step (map frame)
    pub frontier: Vec<Point2>,
    pub path: Option<Vec<Point2>>,
    /// the frame's picture (Frame::image), None for an adapter without one (the preview: the mask on grey)
    #[serde(skip)]
    pub image: Option<itf::Image>,
}

#[derive(Clone, Debug, Serialize)]
pub struct GridView {
    pub x0: f64,
    pub y0: f64,
    pub res: f64,
    pub n: usize,
    pub obstacle: Vec<bool>,
    pub free: Vec<bool>,
    pub forbidden: Vec<bool>,
}

/// Per-step timings (ms), as in steps.csv.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct StepTimes {
    pub seg_ms: f64,
    pub scan_ms: f64,
    pub nav_ms: f64,
    pub lat_ms: f64,
    pub wait_ms: f64,
    pub imu_ms: f64,
    pub preview_ms: f64,
}

/// What the perception loop shows (Python: written by one thread, read by the page: plain attributes; here
/// behind a mutex). v_req, w_req: what the behaviour asked for at the last step; v_ok, w_ok: what the
/// collision monitor and the resume gate allowed of it (before the controller's caps).
#[derive(Clone, Debug, Default)]
pub struct Status {
    pub hz: f64,
    pub frames: i64,
    pub imu: String,
    pub cam_h: Option<f64>,
    pub pitch: Option<f64>,
    pub nav_state: String,
    pub message: String,
    pub behaviour: String,
    pub v_req: f64,
    pub w_req: f64,
    pub v_ok: f64,
    pub w_ok: f64,
    /// what a START may choose
    pub modes: Vec<String>,
    /// the SLAM shadow's picture (JPEG), or None
    pub slam_map: Option<Arc<Vec<u8>>>,
    pub slam_frame: Option<Value>,
    /// the goto mode's goal (x, y, heading; the saved map's frame)
    pub goal: Option<[f64; 3]>,
    pub goal_state: String,
    pub goal_path: Option<Vec<[f64; 2]>>,
    // Rust: what Python draws in its preview, kept as data for the embedding daemon
    /// the last step's pose (x, y, heading: the camera's) as given to the navigator
    pub pose: Option<[f64; 3]>,
    /// the last step's scan
    pub scan: Option<Scan>,
    /// the planner's target, frontier cells and path at the last step
    pub target: Option<Point2>,
    pub frontier: Vec<Point2>,
    pub path: Option<Vec<Point2>>,
    pub ms: StepTimes,
    /// the preview's data, every page.preview_s
    pub view: Option<Arc<View>>,
}

/// Status::snapshot(), Python's dict (rounded as Python rounds it), plus the Rust additions.
#[derive(Clone, Debug, Serialize)]
pub struct StatusSnapshot {
    pub hz: f64,
    pub frames: i64,
    pub imu: String,
    pub nav_state: String,
    pub cam_h: Option<f64>,
    pub pitch: Option<f64>,
    pub message: String,
    pub behaviour: String,
    pub modes: Vec<String>,
    pub slam_frame: Option<Value>,
    pub goal: Option<[f64; 3]>,
    pub goal_state: String,
    pub goal_path: Option<Vec<[f64; 2]>>,
    pub v_req: f64,
    pub w_req: f64,
    pub v_ok: f64,
    pub w_ok: f64,
    pub slam_map: bool,
    pub pose: Option<[f64; 3]>,
    pub scan: Option<ScanView>,
    pub target: Option<Point2>,
    pub frontier: Vec<Point2>,
    pub path: Option<Vec<Point2>>,
    pub ms: StepTimes,
}

/// A scan as plain arrays (navette_core's Scan is not Serialize).
#[derive(Clone, Debug, Serialize)]
pub struct ScanView {
    pub bearing_deg: Vec<f64>,
    pub seen: Vec<bool>,
    pub obstacle: Vec<f64>,
    pub near: Vec<bool>,
    pub floor: Vec<f64>,
    pub closest: Vec<f64>,
}

impl From<&Scan> for ScanView {
    fn from(s: &Scan) -> Self {
        Self {
            bearing_deg: s.bearing_deg.clone(),
            seen: s.seen.clone(),
            obstacle: s.obstacle.clone(),
            near: s.near.clone(),
            floor: s.floor.clone(),
            closest: s.closest.clone(),
        }
    }
}

/// Python's `round(x, n)` (correctly rounded, ties to even on the exact value): through its shortest decimal
/// string, as CPython does.
pub fn py_round(x: f64, n: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.n$}").parse().unwrap_or(x)
}

impl Status {
    pub fn new(behaviour: &str, modes: Vec<String>) -> Self {
        let modes = if !modes.is_empty() {
            modes
        } else if !behaviour.is_empty() {
            vec![behaviour.to_owned()]
        } else {
            Vec::new()
        };
        Self {
            message: "starting".into(),
            behaviour: behaviour.to_owned(),
            modes,
            ..Default::default()
        }
    }

    pub fn snapshot(&self) -> StatusSnapshot {
        StatusSnapshot {
            hz: py_round(self.hz, 1),
            frames: self.frames,
            imu: self.imu.clone(),
            nav_state: self.nav_state.clone(),
            cam_h: self.cam_h,
            pitch: self.pitch,
            message: self.message.clone(),
            behaviour: self.behaviour.clone(),
            modes: self.modes.clone(),
            slam_frame: self.slam_frame.clone(),
            goal: self.goal,
            goal_state: self.goal_state.clone(),
            goal_path: self.goal_path.clone(),
            v_req: py_round(self.v_req, 3),
            w_req: py_round(self.w_req, 3),
            v_ok: py_round(self.v_ok, 3),
            w_ok: py_round(self.w_ok, 3),
            slam_map: self.slam_map.is_some(),
            pose: self.pose,
            scan: self.scan.as_ref().map(ScanView::from),
            target: self.target,
            frontier: self.frontier.clone(),
            path: self.path.clone(),
            ms: self.ms,
        }
    }
}

pub type SharedStatus = Arc<Mutex<Status>>;

pub(crate) fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The operator's request of the teleop behaviour: set by the control handle (any thread), read by the
/// perception loop, which hands it to its navigator before each step. The navigator applies the operator's
/// dead-man on the time of the last set, on the clock of the frames.
pub struct Joystick {
    clock: clock::Clock,
    req: Mutex<Option<(f64, f64, f64)>>,
}

impl Joystick {
    pub fn new(clock: clock::Clock) -> Self {
        Self {
            clock,
            req: Mutex::new(None),
        }
    }

    pub fn set(&self, v: f64, w: f64) {
        let t = (self.clock)();
        *locked(&self.req) = Some((v, w, t));
    }

    /// (v, w, t of the set), or None before the first one.
    pub fn get(&self) -> Option<(f64, f64, f64)> {
        *locked(&self.req)
    }
}

/// m/s: applied speed from which the arc controller counts the robot as moving (its default)
pub const MOVING_V: f64 = 0.05;
/// [slam] live: keyframes the navigator's map keeps
pub const LIVE_MAX_KEYFRAMES: usize = 12000;
/// Frontier choice (FrontierParams.gain_k)
pub const FRONTIER_GAIN_K: f64 = 2.0;
/// A target still a frontier NEAR_TIMEOUT_S after the robot came within NEAR_M and faced it is given up. OFF.
pub const NEAR_M: f64 = 0.0;
pub const NEAR_TIMEOUT_S: f64 = 5.0;
/// A place banned GIVE_UP_BANS times is given up for good.
pub const GIVE_UP_BANS: u32 = 2;

/// The core's parameter objects for a robot config (Python: a dict).
#[derive(Clone, Debug, PartialEq)]
pub struct NavigatorParts {
    pub safety: SafetyParams,
    pub grid: OccupancyGridParams,
    pub frontier: FrontierParams,
    pub explore: ExploreParams,
}

/// The core's parameter objects for a robot config. Everything that depends on the robot's geometry and
/// speeds is derived here, in one place, from the config; the rest keeps the core's defaults (the defaults of
/// navette_core's Default impls, which are those of the Python bindings' keyword arguments). See loop.py for
/// each derivation.
pub fn navigator_params(cfg: &Config) -> NavigatorParts {
    let (radius, margin) = (cfg.footprint.radius, cfg.footprint.margin);
    let mut v_set: Vec<f64> = cfg
        .explore
        .v_set
        .iter()
        .copied()
        .filter(|&v| v <= cfg.safety.v_max)
        .collect();
    if v_set.is_empty() {
        v_set = vec![cfg.safety.v_max];
    }
    // Python: min(MOVING_V, 0.5 * min(min(v_set), controller.v_max))
    let slowest = v_set.iter().copied().fold(f64::INFINITY, py_min);
    let moving_v = py_min(MOVING_V, 0.5 * py_min(slowest, cfg.controller.v_max));
    let e = &cfg.explore;
    let mut grid = OccupancyGridParams {
        robot_radius: radius,
        size_m: cfg.perception.map_size_m,
        ..Default::default()
    };
    if cfg.slam.enabled && cfg.slam.live {
        grid.max_keyframes = LIVE_MAX_KEYFRAMES;
    }
    NavigatorParts {
        safety: cfg.safety_params(),
        grid,
        frontier: FrontierParams {
            clear: radius + margin,
            blind: cfg.camera.blind_m,
            gain_k: FRONTIER_GAIN_K,
            near_m: NEAR_M,
            near_timeout_s: NEAR_TIMEOUT_S,
            give_up_bans: GIVE_UP_BANS,
            ..Default::default()
        },
        explore: ExploreParams {
            v_set,
            moving_v,
            rotate_in_place: true,
            near_known: e.near_known,
            spin_flip_deg: e.spin_flip_deg,
            spin_lead_s: e.spin_lead_s,
            spin_accel: e.spin_accel,
            spin_w_min: e.spin_w_min,
            blocked_s: e.blocked_s,
            blocked_progress: e.blocked_progress,
            progress_m: e.progress_m,
            progress_deg: e.progress_deg,
            recover_replan: e.recover_replan,
            recover_hold_s: e.recover_hold_s,
            look360_m: e.look360_m,
            look_again_m: e.look_again_m,
            ..Default::default()
        },
    }
}

/// Python's min(a, b): the first unless the second is smaller.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// The behaviour of a navigator by name.
pub fn behaviour_of(name: &str) -> Result<Behaviour, String> {
    match name {
        "explore" => Ok(Behaviour::Explore),
        "forward" => Ok(Behaviour::Forward),
        "teleop" => Ok(Behaviour::Teleop),
        other => Err(format!(
            "behaviour must be 'explore', 'forward' or 'teleop', got {other:?}"
        )),
    }
}

/// A navette_core Navigator for a robot config (navigator_params) with its resume gate, its near persistence
/// and the teleop operator's dead-man. The single place where the runtime builds one.
pub fn new_navigator(
    cfg: &Config,
    behaviour: &str,
    forward_v: f64,
    odometry: bool,
) -> Result<Navigator, String> {
    let p = navigator_params(cfg);
    let defaults = NavigatorParams::default();
    Navigator::new(NavigatorParams {
        safety: p.safety,
        behaviour: behaviour_of(behaviour)?,
        odometry,
        resume_n: cfg.behaviour.resume_n as u32,
        resume_margin: cfg.behaviour.resume_margin,
        forward_v,
        near_k: cfg.perception.near_k as u32,
        near_n: cfg.perception.near_n as u32,
        teleop_timeout_s: cfg.teleop.timeout_s,
        grid: p.grid,
        frontier: p.frontier,
        explore: p.explore,
        tilt_trust: defaults.tilt_trust,
    })
    .map_err(|e| e.0)
}

/// run()'s make_navigator: (odometry, behaviour) -> a navigator.
pub type MakeNavigator = Box<dyn FnMut(bool, &str) -> Box<dyn Nav> + Send>;

/// run()'s make_navigator from a config: a bad parameter fails here, before the robot is opened.
pub fn default_navigator(cfg: &Config, behaviour: &str, forward_v: f64) -> Result<MakeNavigator, String> {
    new_navigator(cfg, behaviour, forward_v, true)?;
    let cfg = cfg.clone();
    Ok(Box::new(move |odometry, b| {
        Box::new(new_navigator(&cfg, b, forward_v, odometry).expect("checked when made")) as Box<dyn Nav>
    }))
}

/// The modes a START may choose in a run launched with behaviour: MODES (relocalise only with a SLAM shadow),
/// the launch behaviour first. Goto is always offered: with a SLAM shadow its goal is in the saved map's frame,
/// without one in the navigator's odometry frame ([`Goto::update_odometry`]; Rust runtime only, Python offers
/// goto with a SLAM shadow only).
pub fn run_modes(behaviour: &str, slam: bool) -> Vec<String> {
    run_modes_with(behaviour, slam, true)
}

/// [`run_modes`]; goto_without_slam false: goto only with a SLAM shadow too (Python's `run_modes`).
pub fn run_modes_with(behaviour: &str, slam: bool, goto_without_slam: bool) -> Vec<String> {
    let modes: Vec<&str> = MODES
        .iter()
        .copied()
        .filter(|m| (*m != "relocalise" && (*m != "goto" || goto_without_slam)) || slam)
        .collect();
    let mut out = vec![behaviour.to_owned()];
    out.extend(modes.into_iter().filter(|m| *m != behaviour).map(str::to_owned));
    out
}

/// The navigator behaviour of a mode (relocalise, goto: an explorer's).
pub fn nav_behaviour(mode: &str) -> &str {
    if SLAM_MODES.contains(&mode) {
        "explore"
    } else {
        mode
    }
}

/// The goto mode of one START (loop.py `Goto`): the goal (map frame) given to the navigator in its odometry
/// frame through the current chunk's placement, and the saved map's walls as the grid's prior.
/// `held`: with [slam] live, the loop correction the navigator's poses hold (Python calls `held()`; the loop
/// passes its value at the call, the same within a step).
pub struct Goto {
    pub goal: Pose3,
    log: Log,
    pub out_dir: Option<PathBuf>,
    pub prior_t: Option<Pose3>,
    pub state: String,
    pub n_unreachable: u32,
}

impl Goto {
    pub fn new(goal: Pose3, log: Log, out_dir: Option<PathBuf>) -> Self {
        Self {
            goal,
            log,
            out_dir,
            prior_t: None,
            state: String::new(),
            n_unreachable: 0,
        }
    }

    /// map <- the navigator's frame, or None before the chunk is placed.
    pub fn map_from_nav(&self, slam: &dyn Slam, held: Option<Pose3>) -> Option<Pose3> {
        let mut t = slam.chunk_placement()?;
        if let Some(c) = slam.chunk_correction() {
            t = compose(t, c); // this chunk's: corrected <- odom
        }
        match held {
            None => Some(t),
            Some(h) => Some(compose(t, inverse(h))),
        }
    }

    /// Before a navigator step (pose: the one given to it, for unreachable()). Returns None, or the reason
    /// to stop.
    pub fn update(
        &mut self,
        nav: &mut dyn Nav,
        slam: &dyn Slam,
        relocalising: bool,
        pose: Option<[f64; 3]>,
        held: Option<Pose3>,
    ) -> Option<String> {
        let Some(t) = self.map_from_nav(slam, held) else {
            return if relocalising {
                None
            } else {
                Some("goto: the robot's place in the saved map is unknown".into())
            };
        };
        let tinv = inverse(t);
        let g = compose(tinv, self.goal);
        nav.set_goal(g[0], g[1], g[2]);
        let moved = match self.prior_t {
            None => true,
            Some(p) => {
                (t[0] - p[0]).hypot(t[1] - p[1]) > GOTO_PRIOR_M
                    || remainder(t[2] - p[2], 2.0 * std::f64::consts::PI)
                        .to_degrees()
                        .abs()
                        > GOTO_PRIOR_DEG
            }
        };
        if moved && has_map(nav) {
            // map-frame points -> this navigator's odometry frame
            let odom = |p: &[Point2]| -> Vec<Point2> {
                p.iter()
                    .map(|q| {
                        let c = compose(tinv, [q[0], q[1], 0.0]);
                        [c[0], c[1]]
                    })
                    .collect()
            };
            let (walls, seen) = slam.prior_points();
            let (walls, seen) = (odom(&walls), odom(&seen));
            let n = grid_map_mut(nav, |g| g.map_or(0, |g| g.set_prior(&walls, &seen)));
            self.prior_t = Some(t);
            (self.log)(&format!(
                "goto: goal x {:.2} y {:.2} (odometry), {n} prior wall cells",
                g[0], g[1]
            ));
        }
        self.track(nav, pose, g);
        None
    }

    /// Before a navigator step, without a SLAM shadow (Rust runtime only): the goal is in the navigator's own
    /// odometry frame, given as is. No prior walls: there is no saved map.
    pub fn update_odometry(&mut self, nav: &mut dyn Nav, pose: Option<[f64; 3]>) {
        let g = self.goal;
        nav.set_goal(g[0], g[1], g[2]);
        self.track(nav, pose, g);
    }

    /// The goal's state, logged when it changes; why, when it becomes unreachable.
    fn track(&mut self, nav: &mut dyn Nav, pose: Option<[f64; 3]>, g: Pose3) {
        let state = nav.goal_state();
        if state != self.state {
            self.state = state.clone();
            (self.log)(&format!("goto: {state}"));
            if state == "unreachable" {
                if let Some(pose) = pose {
                    if has_map(nav) {
                        self.unreachable(nav, pose, g);
                    }
                }
            }
        }
    }

    /// [`Self::path_map`] without a SLAM shadow: the path in the navigator's (odometry) frame, the goal's.
    pub fn path_odometry(nav: &dyn Nav, max_points: usize) -> Option<Vec<[f64; 2]>> {
        let path = nav.path_vec()?;
        if path.is_empty() {
            return None;
        }
        let len = path.len();
        let step = 1usize.max(len.div_ceil(max_points));
        let mut idx: Vec<usize> = (0..len).step_by(step).collect();
        idx.push(len - 1);
        idx.sort_unstable();
        idx.dedup();
        Some(
            idx.into_iter()
                .map(|k| [np_round(path[k][0], 3), np_round(path[k][1], 3)])
                .collect(),
        )
    }

    /// Why no path: the obstacle cells near the robot and the goal, logged; with an output folder, the grid
    /// saved to goto_unreachable_<n>.npz in it (obst, free, forbidden, log_odds, x0, y0, res, pose, goal).
    pub fn unreachable(&mut self, nav: &dyn Nav, pose: [f64; 3], g: Pose3) {
        grid_map(nav, |grid| {
            if let Some(grid) = grid {
                self.unreachable_grid(grid, pose, g);
            }
        })
    }

    fn unreachable_grid(&mut self, grid: &OccupancyGrid, pose: [f64; 3], g: Pose3) {
        let (obst, free) = grid.masks();
        let (n, res) = (grid.n(), grid.params().res);
        let [x0, y0] = grid.origin().expect("checked by the caller");
        let centres: Vec<Point2> = obst
            .iter()
            .enumerate()
            .filter(|(_, o)| **o)
            .map(|(k, _)| {
                [
                    ((k / n) as f64 + 0.5) * res + x0,
                    ((k % n) as f64 + 0.5) * res + y0,
                ]
            })
            .collect();
        // (nearest obstacle cell centre's distance, obstacle cells within 0.3 m)
        let near = |p: [f64; 2]| -> (f64, usize) {
            if centres.is_empty() {
                return (f64::INFINITY, 0);
            }
            let d: Vec<f64> = centres.iter().map(|c| (c[0] - p[0]).hypot(c[1] - p[1])).collect();
            (
                d.iter().copied().fold(f64::INFINITY, f64::min),
                d.iter().filter(|x| **x < 0.3).count(),
            )
        };
        let ((dr, nr), (dg, ng)) = (near([pose[0], pose[1]]), near([g[0], g[1]]));
        let blocked = grid.forbidden().iter().filter(|b| **b).count();
        (self.log)(&format!(
            "goto: unreachable from x {:.2} y {:.2}: nearest obstacle {} m ({nr} cells within 0.3 m, {blocked} \
             blocked in all); goal: nearest obstacle {} m ({ng} within 0.3 m)",
            pose[0],
            pose[1],
            ff(dr, 2),
            ff(dg, 2)
        ));
        if let Some(dir) = &self.out_dir {
            let path = dir.join(format!("goto_unreachable_{}.npz", self.n_unreachable));
            let shape = [n, n];
            let arrays = [
                ("obst", NpyArray::Bool(&obst, &shape)),
                ("free", NpyArray::Bool(&free, &shape)),
                ("forbidden", NpyArray::Bool(grid.forbidden(), &shape)),
                ("log_odds", NpyArray::F32(grid.log_odds(), &shape)),
                ("x0", NpyArray::F64(&[x0], &[])),
                ("y0", NpyArray::F64(&[y0], &[])),
                ("res", NpyArray::F64(&[res], &[])),
                ("pose", NpyArray::F64(&pose, &[3])),
                ("goal", NpyArray::F64(&g, &[3])),
            ];
            if let Err(e) = write_npz(&path, &arrays) {
                (self.log)(&format!("goto: grid not saved: {e}"));
            }
            self.n_unreachable += 1;
        }
    }

    /// The navigator's current path in the map frame (at most max_points, for the page), or None.
    pub fn path_map(
        &self,
        nav: &dyn Nav,
        slam: &dyn Slam,
        held: Option<Pose3>,
        max_points: usize,
    ) -> Option<Vec<[f64; 2]>> {
        let path = nav.path_vec()?;
        let t = self.map_from_nav(slam, held)?;
        if path.is_empty() {
            return None;
        }
        let len = path.len();
        let step = 1usize.max(len.div_ceil(max_points));
        let mut idx: Vec<usize> = (0..len).step_by(step).collect();
        idx.push(len - 1);
        idx.sort_unstable();
        idx.dedup();
        Some(
            idx.into_iter()
                .map(|k| {
                    let m = compose(t, [path[k][0], path[k][1], 0.0]);
                    [np_round(m[0], 3), np_round(m[1], 3)]
                })
                .collect(),
        )
    }
}

/// numpy's `np.round(x, decimals)`: rint(x * 10^d) / 10^d.
pub fn np_round(x: f64, decimals: i32) -> f64 {
    let f = 10f64.powi(decimals);
    (x * f).round_ties_even() / f
}

/// Goto or explore START: the new navigator's grid takes the previous one's map (log-odds and costly cells,
/// and the driven cells) instead of starting empty. Only valid in the same odometry frame.
pub fn keep_map(prev: &dyn Nav, nav: &mut dyn Nav, log: &Log) {
    grid_map(prev, |old| grid_map_mut(nav, |new| keep_grid(old, new, log)))
}

fn keep_grid(old: Option<&OccupancyGrid>, new: Option<&mut OccupancyGrid>, log: &Log) {
    let (Some(old), Some(new)) = (old, new) else {
        return;
    };
    let Some([x0, y0]) = old.origin() else {
        return;
    };
    new.set_map([x0, y0], old.log_odds());
    let (n, res) = (old.n(), old.params().res);
    let centres = |cells: &[bool]| -> Vec<Point2> {
        cells
            .iter()
            .enumerate()
            .filter(|(_, c)| **c)
            .map(|(k, _)| {
                [
                    ((k / n) as f64 + 0.5) * res + x0,
                    ((k % n) as f64 + 0.5) * res + y0,
                ]
            })
            .collect()
    };
    let blocked = centres(old.forbidden());
    if !blocked.is_empty() {
        new.forbid(&blocked);
    }
    let driven = centres(old.driven()); // the path driven so far: the planner keeps it passable
    if !driven.is_empty() {
        new.drive(&driven);
    }
    let thr = old.params().thr;
    let known = old.log_odds().iter().filter(|l| (l.abs() as f64) > thr).count();
    log(&format!(
        "START: keeps this session's map ({known} cells known, {} costly)",
        blocked.len()
    ));
}

/// keep_map with [slam] live: the new navigator's grid takes the previous one's whole content (map,
/// keyframes, costly and driven cells).
pub fn keep_live_map(prev: &mut dyn Nav, nav: &mut dyn Nav, log: &Log) {
    if !has_map(prev) || grid_map(nav, |g| g.is_none()) {
        return;
    }
    let msg = grid_map_mut(prev, |old| {
        grid_map_mut(nav, |new| {
            let (Some(old), Some(new)) = (old, new) else {
                return None;
            };
            std::mem::swap(old, new);
            let thr = new.params().thr;
            let known = new.log_odds().iter().filter(|l| (l.abs() as f64) > thr).count();
            Some(format!(
                "START: keeps this session's map ({known} cells known, {} keyframes, {} costly)",
                new.keyframes().len(),
                new.forbidden().iter().filter(|b| **b).count()
            ))
        })
    });
    if let Some(m) = msg {
        log(&m);
    }
}

/// The core's FreeSpace on the camera's rays, the core's scan parameters.
pub fn free_space(camera: &dyn Camera) -> Result<FreeSpace, String> {
    FreeSpace::new(
        camera.rays().to_vec(),
        camera.rays_low().to_vec(),
        camera.mask_shape(),
        ScanParams::default(),
    )
    .map_err(|e| e.0)
}

pub fn write_meta(out_dir: &Path, meta: &Value) -> std::io::Result<()> {
    // Python's json.dump(meta, f, indent=2): the same layout, no final newline. (Python escapes non-ASCII
    // characters and writes floats with repr(); serde_json writes UTF-8 and its own shortest form: the same
    // values, a reader sees no difference.)
    let text = serde_json::to_string_pretty(meta).expect("meta serialises");
    std::fs::write(out_dir.join("meta.json"), text)
}

/// One CSV row as Python's csv.writer writes it (minimal quoting, "\r\n").
pub fn csv_row<S: AsRef<str>>(fields: &[S]) -> String {
    let mut out = String::new();
    for (k, f) in fields.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        let f = f.as_ref();
        if f.contains([',', '"', '\r', '\n']) {
            out.push('"');
            out.push_str(&f.replace('"', "\"\""));
            out.push('"');
        } else {
            out.push_str(f);
        }
    }
    out.push_str("\r\n");
    out
}

/// A CSV file written row by row, flushed at every row (Python: line buffering).
struct CsvFile(BufWriter<File>);

impl CsvFile {
    fn create(path: &Path) -> std::io::Result<Self> {
        Ok(Self(BufWriter::new(File::create(path)?)))
    }

    fn row<S: AsRef<str>>(&mut self, fields: &[S]) {
        // Python would raise on a write error; a full disk must not stop the robot loop from stopping the
        // base: the error is ignored here and the run goes on (the base's safety does not depend on logs)
        let _ = self.0.write_all(csv_row(fields).as_bytes());
        let _ = self.0.flush();
    }
}

/// The loop's time: Python's `time` module as loop.py uses it (monotonic, perf_counter, sleep). A
/// deterministic harness steps a manual clock instead (tools/differential).
pub trait LoopTime: Send + Sync {
    fn monotonic(&self) -> f64;
    fn perf_counter(&self) -> f64;
    fn sleep(&self, s: f64);
}

/// The system's time.
pub struct SystemTime;

impl LoopTime for SystemTime {
    fn monotonic(&self) -> f64 {
        clock::monotonic()
    }
    fn perf_counter(&self) -> f64 {
        clock::perf_counter()
    }
    fn sleep(&self, s: f64) {
        thread::sleep(std::time::Duration::from_secs_f64(s.max(0.0)));
    }
}

/// RunArgs::on_page: what the page's routes use.
pub type OnPage = Box<dyn FnOnce(Arc<Controller>, SharedStatus, Arc<Joystick>) + Send>;

/// run()'s keyword arguments (Python's defaults).
pub struct RunArgs {
    /// recorded in meta.json; each step's mode in steps.csv. None: the config's default.
    pub behaviour: Option<String>,
    pub forward_v: Option<f64>,
    pub dry_run: bool,
    /// called once the Controller exists (other START / STOP sources)
    pub on_controller: Option<Box<dyn FnOnce(Arc<Controller>) + Send>>,
    /// Python's `web_app`: called with what the page's routes use (the controller, the status and the
    /// joystick) once they exist. The control handle (crate::runtime) is built on it.
    pub on_page: Option<OnPage>,
    pub log: Log,
    /// a recording session's name, stored in meta.json
    pub session: Option<String>,
    /// called with the teleop Joystick (other request sources, tests)
    pub on_joystick: Option<Box<dyn FnOnce(Arc<Joystick>) + Send>>,
    /// Some: only the frames it keeps are saved (Camera::save)
    pub keyframes: Option<KeyframeSelector>,
    /// the SLAM shadow (slam::shadow::SlamShadow; Runtime::spawn builds it with --slam), None: off
    pub slam: Option<SharedSlam>,
    /// the loop's time (system by default)
    pub time: Arc<dyn LoopTime>,
    /// start the command thread (true). False: the caller ticks the controller (a deterministic harness).
    pub command_thread: bool,
    /// IDLE_SAVE_S (a test shortens it, as Python's monkeypatch)
    pub idle_save_s: f64,
    /// Called with each preview view (every `page.preview_s`), the navigator and the step's scan, before
    /// the view is published: the Python bindings render Python's preview picture from it.
    pub on_view: Option<OnView>,
    /// A keyframe selector the caller keeps (it reads `n` during or after the run); used when `keyframes`
    /// is None.
    pub keyframes_shared: Option<Arc<Mutex<KeyframeSelector>>>,
    /// The page offers goto without a SLAM shadow (the goal in the odometry frame; Rust only). False: as
    /// Python, goto only with a shadow.
    pub goto_without_slam: bool,
}

/// [`RunArgs::on_view`].
pub type OnView = Box<dyn FnMut(&View, &dyn Nav, &Scan) + Send>;

impl Default for RunArgs {
    fn default() -> Self {
        Self {
            behaviour: None,
            forward_v: None,
            dry_run: false,
            on_controller: None,
            on_page: None,
            log: Arc::new(|m: &str| println!("{m}")),
            session: None,
            on_joystick: None,
            keyframes: None,
            slam: None,
            time: Arc::new(SystemTime),
            command_thread: true,
            idle_save_s: IDLE_SAVE_S,
            on_view: None,
            keyframes_shared: None,
            goto_without_slam: true,
        }
    }
}

/// Why run() ended other than by the stop flag (Python: the exception that went through its `finally`).
#[derive(Debug)]
pub enum RunError {
    Camera(itf::CameraError),
    Io(std::io::Error),
    Setup(String),
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunError::Camera(e) => write!(f, "camera: {e}"),
            RunError::Io(e) => write!(f, "{e}"),
            RunError::Setup(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for RunError {}

impl From<std::io::Error> for RunError {
    fn from(e: std::io::Error) -> Self {
        RunError::Io(e)
    }
}

impl From<itf::CameraError> for RunError {
    fn from(e: itf::CameraError) -> Self {
        RunError::Camera(e)
    }
}

/// Python's `datetime.now().isoformat()` (local time, microseconds).
pub fn now_isoformat() -> String {
    let (y, mo, d, h, mi, s, us) = crate::wall::local_now();
    if us == 0 {
        format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}")
    } else {
        format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{us:06}")
    }
}

/// The robot loop until `stop` (Python: `loop.run`). robot: already open. out_dir: the run folder (exists).
/// make_navigator(odometry, behaviour): a new navigator at every START, for that START's mode.
pub fn run(
    robot: &mut Robot,
    cfg: &Config,
    out_dir: &Path,
    stop: &AtomicBool,
    mut make_navigator: MakeNavigator,
    make_up_filter: MakeFilter,
    args: RunArgs,
) -> Result<(), RunError> {
    let RunArgs {
        behaviour,
        forward_v,
        dry_run,
        on_controller,
        on_page,
        log,
        session,
        on_joystick,
        mut keyframes,
        slam,
        time,
        command_thread,
        idle_save_s,
        mut on_view,
        keyframes_shared,
        goto_without_slam,
    } = args;
    let base = robot.base.clone();
    let mut fs = free_space(robot.camera.as_ref()).map_err(RunError::Setup)?;
    let behaviour = behaviour.unwrap_or_else(|| cfg.behaviour.default.clone());
    let mut meta = json!({
        "clock": "time.monotonic",
        "started_wall": now_isoformat(),
        "config": cfg.as_dict(),
        "args": {
            "behaviour": behaviour,
            "forward_v": forward_v.unwrap_or(cfg.behaviour.forward_v),
            "dry_run": dry_run,
            "base": base.is_some(),
        },
        "session": session,
        "robot": robot.hooks.meta(),
        "record": if keyframes.is_none() && keyframes_shared.is_none() { "all" } else { "keyframes" },
    });
    write_meta(out_dir, &meta)?;
    let status: SharedStatus = Arc::new(Mutex::new(Status::new(
        &behaviour,
        run_modes_with(&behaviour, slam.is_some(), goto_without_slam),
    )));
    let mono_time = time.clone();
    let joystick = Arc::new(Joystick::new(Arc::new(move || mono_time.monotonic())));
    if let Some(f) = on_joystick {
        f(joystick.clone()); // used by the teleop mode's STARTs only
    }
    let threads_stop = Arc::new(AtomicBool::new(false));
    let mut ctrl: Option<Arc<Controller>> = None;
    let mut n_steps: u64 = 0;
    let mut command_handle = None;
    let result = (|| -> Result<(), RunError> {
        let mut cmd_f = CsvFile::create(&out_dir.join("commands.csv"))?;
        cmd_f.row(&["t", "ctrl", "cmd", "v", "w", "seq", "dry", "reason"]);
        let cmd_f = Arc::new(Mutex::new(cmd_f));
        let dry = (dry_run || base.is_none()) as i32;
        let on_command = {
            let cmd_f = cmd_f.clone();
            Box::new(move |c: &CommandRecord| {
                locked(&cmd_f).row(&[
                    ff(c.t, 4),
                    c.state.as_str().to_owned(),
                    c.cmd.to_owned(),
                    ff(c.v, 4),
                    ff(c.w, 4),
                    c.seq.map_or(String::new(), |s| s.to_string()),
                    dry.to_string(),
                    c.reason.clone(),
                ])
            })
        };
        let ctrl_clock_time = time.clone();
        let c = Arc::new(Controller::new(
            base.clone(),
            cfg.controller.v_max,
            cfg.controller.w_max,
            ControllerParams {
                dry_run,
                stale_s: cfg.perception.stale_s,
                start_timeout_s: cfg.controller.start_timeout_s,
                clock: Arc::new(move || ctrl_clock_time.monotonic()),
                on_command: Some(on_command),
                log: log.clone(),
                page_timeout_s: cfg.page.timeout_s,
            },
        ));
        ctrl = Some(c.clone());
        if command_thread {
            let (c2, stop2, log2, hz) = (
                c.clone(),
                threads_stop.clone(),
                log.clone(),
                cfg.controller.cmd_hz,
            );
            command_handle = Some(thread::spawn(move || {
                ctl::command_loop(c2.as_ref(), &stop2, &log2, hz)
            }));
        }
        let c_stop = c.clone();
        robot
            .hooks
            .on_stop(Arc::new(move |reason: &str| c_stop.stop(reason)));
        if let Some(f) = on_controller {
            f(c.clone());
        }
        if let Some(f) = on_page {
            f(c.clone(), status.clone(), joystick.clone());
        }
        let ctrl = c;

        let mut steps_f = CsvFile::create(&out_dir.join("steps.csv"))?;
        let header: Vec<&str> = STEP_COLS
            .iter()
            .chain(LIVE_COLS.iter())
            .chain(ATT_COLS.iter())
            .chain(MODE_COLS.iter())
            .chain(TARGET_COLS.iter())
            .copied()
            .collect();
        steps_f.row(&header);
        let mut up = LiveUp::new(
            make_up_filter,
            cfg.perception.up_g_s,
            cfg.perception.imu_max_age_s,
            None,
        );
        let mut loc = OdometryLocalization::new(cfg.perception.pose_at_capture);
        // odometry moves the pose only with a base that drives: not without a base, nor in a dry run
        let odometry = base.is_some() && !dry_run;
        let mut mode = locked(&status).behaviour.clone();
        let mut nav = make_navigator(odometry, nav_behaviour(&mode));
        let mut nav_run = ctrl.run();
        let mut motion = BaseMotion::default();
        // the SLAM chunk when nav was made (keep_map)
        let mut nav_chunk = slam.as_ref().map(|s| locked(s).chunk_id());
        let mut goto: Option<Goto> = None;
        let mut live: Option<Box<dyn SlamLive>> = None;
        if let Some(s) = &slam {
            if cfg.slam.live && odometry {
                // the navigator follows the loop closures
                live = Some(locked(s).make_live());
            }
        }
        let mut glance: Option<Glance> = None;
        let mut glance_pending = false;
        if let Some(head) = robot.head.as_ref().filter(|h| h.glances()) {
            let g = &cfg.glance;
            glance = Some(Glance::new(
                head.as_ref(),
                g.n_frames,
                g.settle_s,
                g.cooldown_s,
                g.moved_m,
                g.turned_deg,
                g.retries,
            ));
        }
        // zero velocity while the head glances
        let hold = NavOut::new(0.0, 0.0, 0.0, 0.0, "GLANCE", false);
        // [survey]: map standing still, and stop to look around now and then
        let mut survey: Option<Survey> = cfg
            .survey
            .enabled
            .then(|| Survey::new(&cfg.survey, robot.head.as_deref_mut()));
        let mut survey_pending = false;
        let mut still = Still::default();
        // seconds spent surveying: the navigator's clock leaves them out (survey.rs)
        let (mut paused, mut pause_from): (f64, Option<f64>) = (0.0, None);
        let survey_hold = NavOut::new(0.0, 0.0, 0.0, 0.0, "SURVEY", false);
        let (mut t0, mut t_prev): (Option<f64>, Option<f64>) = (None, None);
        let (mut t_preview, mut preview_ms) = (0.0, 0.0);
        let mut w0: Option<f64> = None;
        let mut mount_checked = false;
        let mut idle_since: Option<f64> = None; // frame time the controller became IDLE (IDLE_SAVE_S)
        let mut pitch_check = PitchCheck::new();
        let mut stuck_check = StuckCheck::new();
        {
            let mut st = locked(&status);
            st.message = format!("ready{}", if dry_run { " (DRY RUN)" } else { "" });
            log(&st.message);
        }
        while !stop.load(Ordering::SeqCst) {
            let w0v = *w0.get_or_insert_with(|| time.perf_counter()); // from the end of the last frame's work
                                                                      // blocks a few tens of ms at most; None: no new frame
            let Some(mut frame) = robot.camera.read()? else {
                continue;
            };
            let w1 = time.perf_counter();
            if !mount_checked {
                // once: a warning, not a refusal (a head on a neck sits a few degrees off)
                mount_checked = true;
                if let Some(warning) = camera_mount_warning(&frame.t_base_cam, cfg.footprint.radius) {
                    log(&warning);
                }
            }
            // the base right now: the pose of this frame, at its capture time with perception.pose_at_capture
            let odom = match &base {
                Some(b) => finite_odometry(b.odometry()),
                None => Some(Odometry::new(frame.t, 0.0, 0.0, 0.0, 0.0, 0.0)),
            };
            loc.update(odom.as_ref(), Some(frame.t));
            let in_read: f64 = frame.ms.iter().map(|(_, v)| *v).sum(); // the adapter's own stages inside read()
            let wait_ms = (w1 - w0v) * 1e3 - in_read;
            w0 = None;
            let t = frame.t;
            let ctrl_state = ctrl.state();
            if ctrl_state == CtrlState::Idle {
                if idle_since.is_none() {
                    if let Some(s) = &slam {
                        locked(s).request_checkpoint(); // just stopped: save the map now, not only at exit
                    }
                }
                idle_since.get_or_insert(t);
            } else {
                idle_since = None;
            }
            let pause = idle_since.is_some_and(|since| t - since > idle_save_s);
            // a camera without it: nothing to do
            if let Some(current) = robot.camera.pause_saving() {
                if pause != current {
                    robot.camera.set_pause_saving(pause);
                    log(&format!(
                        "frames: {} > {} s)",
                        if pause {
                            "not saved (idle for"
                        } else {
                            "saved again (was idle"
                        },
                        py_g(idle_save_s)
                    ));
                }
            }
            let w2 = time.perf_counter();
            let samples = robot.imu.read();
            let slam_samples = slam.as_ref().map(|_| samples.clone());
            up.add(samples);
            if let (Some(s), Some(samples)) = (&slam, slam_samples) {
                let mut s = locked(s);
                s.add_imu(&samples);
                s.set_moving(ctrl.state() != CtrlState::Idle, frame.t);
            }
            let imu_name = robot.imu.name();
            locked(&status).imu = imu_name.clone();
            let w3 = time.perf_counter();
            locked(&status).frames = frame.index + 1;
            let up_c = up.up_at(t);
            // no step (no output: the stale-perception watchdog halts a drive) while the IMU is not started,
            // stale or gives no finite 'up', without a finite odometry, or with a camera pose that is not usable
            let (Some(up_c), Some(loc_pose)) = (up_c, loc.pose()) else {
                locked(&status).message = if up_c.is_none() {
                    "IMU not ready or stale".into()
                } else {
                    "no finite odometry from the base".into()
                };
                continue;
            };
            let (cam_h, cam_heading) = camera_pose(&frame.t_base_cam, &up_c, cfg.camera.body_z);
            if !usable_camera_pose(cam_h, cam_heading) {
                locked(&status).message = format!("camera pose not usable (height {} m)", ff(cam_h, 3));
                continue;
            }
            // Python reads ctrl.run at each use; another thread's START can land between two reads there (a
            // race with no defined outcome). One read per frame here: the same value whenever no START lands
            // within the frame's few lines, which is always the case in a deterministic run.
            let ctrl_run = ctrl.run();
            // START (below): the new navigator keeps the map in the same SLAM chunk (goto, explore), else empty
            let keep = {
                let b = locked(&status).behaviour.clone();
                ctrl_run != nav_run
                    && (b == "goto" || b == "explore")
                    && slam
                        .as_ref()
                        .is_some_and(|s| Some(locked(s).chunk_id()) == nav_chunk)
            };
            if let Some(l) = live.as_mut() {
                if ctrl_run != nav_run {
                    l.start(keep);
                }
            }
            // [slam] live: the SLAM-corrected pose
            let (x, y, th) = match live.as_mut() {
                None => loc_pose,
                Some(l) => l.pose(t, loc_pose),
            };
            let pose = [x, y, th + cam_heading]; // heading: the base's + the camera's in the base frame
            if ctrl_run != nav_run {
                // START: a new navigator from here (the mode chosen with it), empty map
                mode = locked(&status).behaviour.clone();
                let mut prev = std::mem::replace(&mut nav, make_navigator(odometry, nav_behaviour(&mode)));
                nav_run = ctrl_run;
                t_prev = None;
                // same odometry frame (the same SLAM chunk): what was seen still holds
                if keep {
                    if live.is_none() {
                        keep_map(prev.as_ref(), nav.as_mut(), &log);
                    } else {
                        keep_live_map(prev.as_mut(), nav.as_mut(), &log);
                    }
                }
                nav_chunk = slam.as_ref().map(|s| locked(s).chunk_id());
                // the map is empty: look at the blind zone before moving, and look around before the first move
                // (not in teleop: the operator drives, as Python's)
                glance_pending = glance.is_some();
                survey_pending = survey.is_some() && mode != "teleop";
                // turn in place and relocalise first: always in the relocalise mode (then stop), when the pose
                // is unsure when exploring; never in teleop
                if let Some(s) = &slam {
                    let needs = mode == "relocalise" || (mode != "teleop" && locked(s).needs_reloc());
                    if needs {
                        let c = ctrl.clone();
                        let inner = std::mem::replace(&mut nav, Box::new(Placeholder));
                        nav = Box::new(RelocLook::new(
                            inner,
                            s.clone(),
                            &cfg.slam,
                            Box::new(move || c.state() == CtrlState::Driving),
                            mode == "relocalise",
                        ));
                    }
                }
                goto = if mode == "goto" {
                    let goal = locked(&status).goal;
                    // Python builds Goto(status.goal, ...) with the page's goal; a goto START needs one (the
                    // page refuses a goto START without it)
                    goal.map(|g| Goto::new(g, log.clone(), Some(out_dir.to_path_buf())))
                } else {
                    None
                };
                locked(&status).goal_path = None;
                drop(prev);
            }
            if glance_pending {
                // hold until the base is ready (STARTING -> DRIVING: a stand-up moves the camera a lot), then
                // glance
                let state = ctrl.state();
                let g = glance.as_mut().expect("pending only with a glance");
                let head = robot.head.as_mut().expect("a glance has a head");
                if state == CtrlState::Driving && g.begin(head.as_mut(), t, pose, true) {
                    glance_pending = false;
                } else if !matches!(state, CtrlState::Starting | CtrlState::Driving) {
                    glance_pending = false; // stopped meanwhile
                }
            }
            let mut g = match (glance.as_mut(), robot.head.as_mut()) {
                (Some(gl), Some(head)) => gl.frame(head.as_mut(), t, Some(pose)),
                _ => None,
            };
            if let Some(gl) = glance.as_mut() {
                if gl.failed {
                    log(&format!(
                        "glance: head not back at the navigation pose after {} retries",
                        gl.retries
                    ));
                    gl.failed = false;
                }
            }
            if g.is_none() && glance_pending {
                g = Some(GlanceFrame::Move); // hold, frame not used
            }
            let ms_tail = vec![
                ff(wait_ms, 1),
                ff(frame.ms_get("head"), 1),
                ff((w3 - w2) * 1e3, 1),
                ff(frame.ms_get("save"), 1),
            ];
            if let Some(g) = g {
                // glancing: hold still; settled head-down frames go into the map only
                t0.get_or_insert(t);
                if g == GlanceFrame::Look {
                    let c0 = time.perf_counter();
                    let floor = robot.camera.segment(&mut frame)?;
                    let c1 = time.perf_counter();
                    let scan = fs.scan(&floor, &up_c, cam_h).map_err(|e| RunError::Setup(e.0))?;
                    let c2 = time.perf_counter();
                    nav.observe(t - paused, pose, &scan, cam_h);
                    let mut row = step_row(
                        t - t0.expect("set"),
                        frame.index,
                        pose,
                        cam_h,
                        pitch_down_deg(&up_c),
                        &hold,
                        ((c1 - c0) * 1e3, (c2 - c1) * 1e3, (time.perf_counter() - c2) * 1e3),
                    );
                    row.extend([
                        ctrl.state().as_str().to_owned(),
                        nav_run.to_string(),
                        "0.0000".to_owned(),
                        imu_name.clone(),
                        String::new(),
                    ]);
                    row.extend(ms_tail.iter().cloned());
                    row.push(String::new());
                    row.extend(attitude_row(&up_c));
                    row.push(mode.clone());
                    row.extend(target_row(nav.as_ref()));
                    steps_f.row(&row);
                }
                ctrl.set_nav(&hold, t, nav_run);
                locked(&status).nav_state = "GLANCE".into();
                continue;
            }
            // [survey]: is the base still (for the map), is a survey due, and this frame's part in one
            let is_still = match &survey {
                Some(_) => {
                    let (ov, ow) = odom.map_or((f64::NAN, f64::NAN), |o| (o.v, o.w));
                    still.update(
                        t,
                        Still::now(&cfg.survey, ctrl.sent(), ov, ow),
                        cfg.survey.still_s,
                    )
                }
                None => false,
            };
            if let Some(sv) = survey.as_mut() {
                let state = ctrl.state();
                if !matches!(state, CtrlState::Starting | CtrlState::Driving) {
                    // stopped: no survey (the head back ahead; the next START surveys)
                    survey_pending = false;
                    if sv.active() {
                        sv.cancel(robot.head.as_deref_mut());
                        paused += t - pause_from.take().unwrap_or(t);
                        t_prev = None;
                    }
                } else if !sv.active()
                    && state == CtrlState::Driving
                    && (survey_pending || (mode != "teleop" && sv.due([x, y, th])))
                {
                    sv.begin(t);
                    survey_pending = false;
                    pause_from = Some(t);
                }
                let f = if sv.active() {
                    let f = sv.frame(robot.head.as_deref_mut(), t, is_still, [x, y, th]);
                    if f.is_none() {
                        // ended on this frame: the navigator's clock skips it, its dt starts afresh
                        paused += t - pause_from.take().unwrap_or(t);
                        t_prev = None;
                    }
                    if sv.failed {
                        log("survey: head not back at the navigation pose");
                        sv.failed = false;
                    }
                    for note in sv.notes.drain(..) {
                        log(&note);
                    }
                    f
                } else if survey_pending {
                    Some(SurveyFrame::Hold) // waiting for the base to be ready
                } else {
                    None
                };
                if let Some(f) = f {
                    t0.get_or_insert(t);
                    // a turn in place goes through the controller as a navigator's output would
                    let sv_out = if f == SurveyFrame::Turn {
                        NavOut::new(0.0, sv.w, 0.0, sv.w, "SURVEY", false)
                    } else {
                        survey_hold.clone()
                    };
                    if f != SurveyFrame::Hold {
                        // a look's frames into the map; a turn's on the page only (into the map with map_moving)
                        let c0 = time.perf_counter();
                        let floor = robot.camera.segment(&mut frame)?;
                        let c1 = time.perf_counter();
                        let scan = fs.scan(&floor, &up_c, cam_h).map_err(|e| RunError::Setup(e.0))?;
                        let c2 = time.perf_counter();
                        if f == SurveyFrame::Look || cfg.survey.map_moving {
                            nav.observe(t - paused, pose, &scan, cam_h);
                        }
                        let pitch = pitch_down_deg(&up_c);
                        let mut row = step_row(
                            t - t0.expect("set"),
                            frame.index,
                            pose,
                            cam_h,
                            pitch,
                            &sv_out,
                            ((c1 - c0) * 1e3, (c2 - c1) * 1e3, (time.perf_counter() - c2) * 1e3),
                        );
                        row.extend([
                            ctrl.state().as_str().to_owned(),
                            nav_run.to_string(),
                            ff(ctrl.sent().0, 4),
                            imu_name.clone(),
                            String::new(),
                        ]);
                        row.extend(ms_tail.iter().cloned());
                        row.push(String::new());
                        row.extend(attitude_row(&up_c));
                        row.push(mode.clone());
                        row.extend(target_row(nav.as_ref()));
                        steps_f.row(&row);
                        {
                            let mut st = locked(&status);
                            st.pose = Some(pose);
                            st.scan = Some(scan.clone());
                        }
                        // the survey on the page too, every page.preview_s
                        if t - t_preview > cfg.page.preview_s {
                            t_preview = t;
                            let snap = ctrl.snapshot();
                            let view = View {
                                t,
                                mask_shape: robot.camera.mask_shape(),
                                floor,
                                under: frame.under.clone(),
                                grid: grid_view(nav.as_ref()),
                                pose,
                                out: sv_out.clone(),
                                cam_h,
                                pitch,
                                text: format!(
                                    "SURVEY{} sent v {:.2} w {:+.2}{}",
                                    if f == SurveyFrame::Turn { " turn" } else { "" },
                                    snap.v,
                                    snap.w,
                                    if dry_run { " DRY" } else { "" }
                                ),
                                scan: Some(ScanView::from(&scan)),
                                frontier: nav.frontier_vec().unwrap_or_default(),
                                path: nav.path_vec(),
                                image: frame.image.clone(),
                            };
                            if let Some(h) = on_view.as_mut() {
                                h(&view, nav.as_ref(), &scan);
                            }
                            locked(&status).view = Some(Arc::new(view));
                        }
                    }
                    ctrl.set_nav(&sv_out, t, nav_run);
                    locked(&status).nav_state = "SURVEY".into();
                    continue;
                }
                // driving: plan on the map, add to it only standing still (or always, with map_moving)
                nav.set_mapping(is_still || cfg.survey.map_moving);
            }
            let c0 = time.perf_counter();
            let floor = robot.camera.segment(&mut frame)?;
            let c1 = time.perf_counter();
            let scan = fs.scan(&floor, &up_c, cam_h).map_err(|e| RunError::Setup(e.0))?;
            let c2 = time.perf_counter();
            let dt = match t_prev {
                None => 0.1,
                Some(tp) => t - tp,
            };
            // the measured motion matters to a balancing base only (it pitches when it accelerates)
            let (a, v, w) = match &base {
                Some(b) if b.balancing() => motion.update(odom.as_ref(), dt),
                _ => (0.0, 0.0, 0.0),
            };
            let v_prev = ctrl.sent().0;
            let req = if mode == "teleop" { joystick.get() } else { None };
            if let Some((rv, rw, rt)) = req {
                nav.set_request(rv, rw, rt - paused); // teleop: the operator's last request, aged by the navigator
            }
            // the goal in this navigator's frame, from its first step: while STARTING too
            let state = ctrl.state();
            if let (Some(gt), Some(s)) = (goto.as_mut(), slam.as_ref()) {
                if matches!(state, CtrlState::Starting | CtrlState::Driving) {
                    let held = live.as_ref().map(|l| l.held());
                    let why = {
                        let s = locked(s);
                        let relocalising = nav.reloc_done().is_some_and(|done| !done || s.relocalising());
                        gt.update(nav.as_mut(), s.as_ref(), relocalising, Some(pose), held)
                    };
                    let path = gt.path_map(nav.as_ref(), locked(s).as_ref(), held, 100);
                    {
                        let mut st = locked(&status);
                        st.goal_state = gt.state.clone();
                        st.goal_path = path;
                    }
                    if let Some(why) = why {
                        log(&why);
                        ctrl.stop(&why);
                    }
                }
            } else if let (Some(gt), None) = (goto.as_mut(), slam.as_ref()) {
                // no SLAM shadow: the goal is in the navigator's odometry frame (Rust runtime only)
                if matches!(state, CtrlState::Starting | CtrlState::Driving) {
                    gt.update_odometry(nav.as_mut(), Some(pose));
                    let mut st = locked(&status);
                    st.goal_state = gt.state.clone();
                    st.goal_path = Goto::path_odometry(nav.as_ref(), 100);
                }
            }
            // a step the base cannot climb (runtime.pitch_check): the strip ahead costly before this step
            if pitch_check.update(t, pitch_down_deg(&up_c), ctrl.state() == CtrlState::Driving) {
                // (a test double may have none)
                let zone = zone_ahead(x, y, th, cfg.footprint.radius, ZONE_RES);
                let n = grid_map_mut(nav.as_mut(), |g| g.map_or(0, |g| g.forbid(&zone)));
                log(&format!(
                    "pitch {:+.1} deg above normal while driving (a step the base cannot climb?): {n} cells \
                     ahead costly",
                    pitch_check.excess
                ));
                // a full look once off the step (exploring only)
                if nav.has_request_look() {
                    nav.request_look();
                }
            }
            // wheels turning, view still (runtime.stuck_check): stop, warn, and end the SLAM chunk here
            let driving = odometry && ctrl.state() == CtrlState::Driving;
            let spin = stuck_check.update(
                t,
                odom.map_or(0.0, |o| o.v),
                small_gray(frame.image.as_ref()),
                driving,
            );
            let turn = !spin && stuck_check.update_turn(t, ctrl.sent().1, odom.map_or(0.0, |o| o.w), driving);
            if spin || turn {
                let why = if spin {
                    "STUCK: the wheels turn but the robot does not move (an obstacle the camera missed?)"
                } else {
                    "STUCK: the robot cannot turn (pressed against an obstacle or a step?)"
                };
                let extra = if spin {
                    format!(": image change {}", ff(stuck_check.change.unwrap_or(f64::NAN), 1))
                } else {
                    String::new()
                };
                log(&format!("{why}{extra}"));
                ctrl.stop(why);
                ctrl.set_notice(why);
                if let Some(s) = &slam {
                    locked(s).mark_stuck(t);
                }
            }
            let out = nav.step(t - paused, dt, pose, &scan, cam_h, a, v, w, v_prev);
            if let Some(l) = live.as_mut() {
                l.poll(nav.as_mut()); // between navigator calls: a corrected map swapped in, or its rebuild
            }
            let c3 = time.perf_counter();
            // age measured from the frame's capture; outputs of a navigator from before a START that happened
            // during this step are dropped by the controller (run id)
            ctrl.set_nav(&out, t, nav_run);
            let lat_ms = (time.monotonic() - t) * 1e3;
            if out.blind_stop && matches!(ctrl.state(), CtrlState::Starting | CtrlState::Driving) {
                if let (Some(gl), Some(head)) = (glance.as_mut(), robot.head.as_mut()) {
                    gl.begin(head.as_mut(), t, pose, false); // stopped by a never-seen blind zone: look at it
                }
            }
            t0.get_or_insert(t);
            let pitch = pitch_down_deg(&up_c);
            let mut row = step_row(
                t - t0.expect("set"),
                frame.index,
                pose,
                cam_h,
                pitch,
                &out,
                ((c1 - c0) * 1e3, (c2 - c1) * 1e3, (c3 - c2) * 1e3),
            );
            row.extend([
                ctrl.state().as_str().to_owned(),
                nav_run.to_string(),
                ff(v_prev, 4),
                imu_name.clone(),
                ff(lat_ms, 1),
            ]);
            row.extend(ms_tail);
            row.push(ff(preview_ms, 1));
            row.extend(attitude_row(&up_c));
            row.push(mode.clone());
            row.extend(target_row(nav.as_ref()));
            steps_f.row(&row);
            if let Some(s) = &slam {
                // with the camera's attitude: up, and its offset from the base (forward, left)
                let gray = frame
                    .image
                    .as_ref()
                    .map(|im| (im.width, im.height, crate::stuck_check::bgr_to_gray(im)));
                locked(s).step(
                    t,
                    loc_pose,
                    &scan,
                    cam_h,
                    cam_heading,
                    gray,
                    ctrl.state() == CtrlState::Driving && out.state != "RELOC",
                    up_c,
                    (frame.t_base_cam[0][3], frame.t_base_cam[1][3]),
                    out.state == "LOOK", // the explorer's full look: a placement fix
                );
            }
            // keyframes only while the base drives
            if let Some(k) = keyframes.as_mut() {
                if ctrl.state() == CtrlState::Driving && k.want(t, pose) {
                    robot.camera.save(&frame)?;
                }
            } else if let Some(k) = &keyframes_shared {
                if ctrl.state() == CtrlState::Driving && locked(k).want(t, pose) {
                    robot.camera.save(&frame)?;
                }
            }
            n_steps += 1;
            {
                let mut st = locked(&status);
                if let Some(tp) = t_prev {
                    if t > tp {
                        st.hz = 0.9 * st.hz + 0.1 / (t - tp);
                    }
                }
                st.nav_state = out.state.clone();
                (st.v_req, st.w_req, st.v_ok, st.w_ok) = (out.v_req, out.w_req, out.v, out.w);
                st.cam_h = Some(py_round(cam_h, 3));
                st.pitch = Some(py_round(pitch, 1));
                let slam_status = slam.as_ref().map_or(String::new(), |s| locked(s).status());
                let live_status = live
                    .as_ref()
                    .map_or(String::new(), |l| format!(" | {}", l.status()));
                st.message = format!(
                    "{}{slam_status}{live_status}",
                    if dry_run { "DRY RUN " } else { "" }
                );
                if let Some(s) = &slam {
                    let mut s = locked(s);
                    st.slam_map = s.view_jpg(); // drawn by the shadow's worker (a reference: no copy)
                    st.slam_frame = s.view_frame();
                    if s.goal() != st.goal {
                        s.set_goal(st.goal); // the page's goal: drawn on the picture
                    }
                }
                // Rust: the data of Python's preview picture, per step (small) ...
                st.pose = Some(pose);
                st.scan = Some(scan.clone());
                st.target = nav.target();
                st.frontier = nav.frontier_vec().unwrap_or_default();
                st.path = nav.path_vec();
                st.ms = StepTimes {
                    seg_ms: (c1 - c0) * 1e3,
                    scan_ms: (c2 - c1) * 1e3,
                    nav_ms: (c3 - c2) * 1e3,
                    lat_ms,
                    wait_ms,
                    imu_ms: (w3 - w2) * 1e3,
                    preview_ms,
                };
            }
            t_prev = Some(t);
            preview_ms = 0.0;
            // ... and the map with it every page.preview_s, where Python renders its preview
            if t - t_preview > cfg.page.preview_s {
                t_preview = t;
                let p0 = time.perf_counter();
                let snap = ctrl.snapshot();
                let hz = locked(&status).hz;
                let grid = grid_view(nav.as_ref());
                let view = View {
                    t,
                    mask_shape: robot.camera.mask_shape(),
                    floor,
                    under: frame.under.clone(),
                    grid,
                    pose,
                    out: out.clone(),
                    cam_h,
                    pitch,
                    text: format!(
                        "{} sent v {:.2} w {:+.2} {:.1} Hz{}",
                        snap.state,
                        snap.v,
                        snap.w,
                        hz,
                        if dry_run { " DRY" } else { "" }
                    ),
                    scan: Some(ScanView::from(&scan)),
                    frontier: nav.frontier_vec().unwrap_or_default(),
                    path: nav.path_vec(),
                    image: frame.image.clone(),
                };
                if let Some(h) = on_view.as_mut() {
                    h(&view, nav.as_ref(), &scan);
                }
                locked(&status).view = Some(Arc::new(view));
                preview_ms = (time.perf_counter() - p0) * 1e3; // logged with the next step
            }
        }
        Ok(())
    })();
    // finally
    log("exit: stopping");
    if let Some(c) = &ctrl {
        c.stop("exit");
        let t_end = time.monotonic() + STOP_WAIT_S; // the command thread parks the base once it has stopped
        while c.state() != CtrlState::Idle && time.monotonic() < t_end {
            time.sleep(0.05);
        }
    }
    threads_stop.store(true, Ordering::SeqCst);
    if let Some(h) = command_handle {
        let _ = h.join();
    }
    if let Some(s) = &slam {
        if let Err(e) = locked(s).save() {
            log(&format!("slam: map not saved: {e}")); // never lose the run's other files over the map
        }
    }
    let frames = locked(&status).frames;
    if let Value::Object(m) = &mut meta {
        m.insert("frames".into(), json!(frames));
        m.insert("steps".into(), json!(n_steps));
        m.insert("robot".into(), robot.hooks.meta());
        if let Some(k) = &keyframes {
            m.insert("keyframes".into(), json!(k.n));
        } else if let Some(k) = &keyframes_shared {
            m.insert("keyframes".into(), json!(locked(k).n));
        }
    }
    let meta_written = write_meta(out_dir, &meta);
    log(&format!(
        "run folder {}: {frames} frames, {n_steps} steps, IMU {}",
        out_dir.display(),
        robot.imu.name()
    ));
    result?;
    meta_written?;
    Ok(())
}

/// Python's f"{x:g}".
pub fn py_g(x: f64) -> String {
    let s = format!("{x}");
    s
}

/// A stand-in navigator while the real one is moved into its RelocLook wrapper (never stepped).
struct Placeholder;

impl Nav for Placeholder {
    fn step(
        &mut self,
        _: f64,
        _: f64,
        _: [f64; 3],
        _: &Scan,
        _: f64,
        _: f64,
        _: f64,
        _: f64,
        _: f64,
    ) -> NavOut {
        unreachable!("placeholder navigator")
    }
    fn observe(&mut self, _: f64, _: [f64; 3], _: &Scan, _: f64) {}
    fn set_request(&mut self, _: f64, _: f64, _: f64) {}
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// numpy::median re-exported for the replay's summary.
pub fn median(v: &[f64]) -> f64 {
    numpy::median(v)
}

/// One array of [`write_npz`]: its data and shape (C order).
enum NpyArray<'a> {
    Bool(&'a [bool], &'a [usize]),
    F32(&'a [f32], &'a [usize]),
    F64(&'a [f64], &'a [usize]),
}

/// numpy's `np.savez_compressed` for the few arrays the loop saves (goto_unreachable_<n>.npz): a zip of
/// `<name>.npy` files (format 1.0, little-endian, C order), deflated.
fn write_npz(path: &Path, arrays: &[(&str, NpyArray<'_>)]) -> std::io::Result<()> {
    use std::io::Write as _;
    let f = std::fs::File::create(path)?;
    let mut z = zip::ZipWriter::new(f);
    let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    for (name, a) in arrays {
        let (descr, shape, data): (&str, &[usize], Vec<u8>) = match a {
            NpyArray::Bool(d, s) => ("|b1", s, d.iter().map(|b| *b as u8).collect()),
            NpyArray::F32(d, s) => ("<f4", s, d.iter().flat_map(|x| x.to_le_bytes()).collect()),
            NpyArray::F64(d, s) => ("<f8", s, d.iter().flat_map(|x| x.to_le_bytes()).collect()),
        };
        let shape = match shape.len() {
            0 => "()".to_owned(),
            1 => format!("({},)", shape[0]),
            _ => format!(
                "({})",
                shape.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")
            ),
        };
        let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
        // magic (6) + version (2) + length (2) + header + '\n': a multiple of 64
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        z.start_file(format!("{name}.npy"), opts)
            .map_err(std::io::Error::other)?;
        z.write_all(b"\x93NUMPY\x01\x00")?;
        z.write_all(&(header.len() as u16).to_le_bytes())?;
        z.write_all(header.as_bytes())?;
        z.write_all(&data)?;
    }
    z.finish().map_err(std::io::Error::other)?;
    Ok(())
}
