//! Where the SLAM plugs into the loop: the calls `loop.run` makes on Python's `SlamShadow` (slam_shadow.py)
//! and `SlamLive` (slam_live.py), as traits. The SLAM itself (python/navette/slam/*, slam_shadow.py,
//! slam_live.py, slam_view.py, reloc_worker.py) is NOT ported yet: nothing implements these traits outside
//! the tests, and a run without SLAM (`slam: None`) is the only one exercised. The loop makes these calls at
//! the same points, in the same order, as the Python, so that a later port plugs in without changing it.
//!
//! Ported here because they are small and generic: `RelocLook` (slam_shadow.py, the START's relocalisation
//! turn, a navigator wrapper) and the pose helpers `compose` / `inverse` / `wrap` (slam/metrics.py) that
//! `loop.Goto` uses.

pub mod data;
pub mod extract;
pub mod frontend;
pub mod georeloc;
pub mod live;
pub mod mapstore;
pub mod maptools;
pub mod metrics;
pub mod npz;
pub mod places;
pub mod reloc;
pub mod reloc_worker;
pub mod shadow;
pub mod view;
pub mod xfeat;

use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

use navette_core::geometry::Point2;
use navette_core::occupancy_grid::OccupancyGrid;
use navette_core::scan::Scan;

use crate::config::Slam as SlamCfg;
use crate::interfaces::ImuSample;
use crate::nav_loop::{Nav, NavOut};
use crate::numpy::{cos_sin, py_mod};

/// A pose (x, y, theta) as slam/metrics.py's arrays (..., 3).
pub type Pose3 = [f64; 3];

/// Angle to [-pi, pi) (slam/metrics.py `wrap`: numpy's floor modulo).
pub fn wrap(a: f64) -> f64 {
    py_mod(a + PI, 2.0 * PI) - PI
}

/// a o b: b expressed in a's frame, put in a's parent frame (slam/metrics.py `compose`).
pub fn compose(a: Pose3, b: Pose3) -> Pose3 {
    let (c, s) = cos_sin(a[2]);
    [
        a[0] + c * b[0] - s * b[1],
        a[1] + s * b[0] + c * b[1],
        wrap(a[2] + b[2]),
    ]
}

/// slam/metrics.py `inverse`.
pub fn inverse(a: Pose3) -> Pose3 {
    let (c, s) = cos_sin(a[2]);
    [-c * a[0] - s * a[1], s * a[0] - c * a[1], wrap(-a[2])]
}

/// The calls the loop makes on the SLAM shadow (Python's `SlamShadow`). See slam_shadow.py for what each
/// does there.
pub trait Slam: Send {
    /// An identity of the current chunk (Python compares the chunk objects: `slam.chunk is nav_chunk`).
    fn chunk_id(&self) -> u64;
    /// The robot stopped: save the map now (in the shadow's worker), not only at exit.
    fn request_checkpoint(&mut self);
    fn add_imu(&mut self, samples: &[ImuSample]);
    fn set_moving(&mut self, moving: bool, t: f64);
    /// A START with this pose should relocalise first (first START with a saved map, after a handling).
    fn needs_reloc(&self) -> bool;
    /// The relocalisation is running in the shadow's worker.
    fn relocalising(&self) -> bool;
    fn mark_stuck(&mut self, t: f64);
    /// One navigation step: odometry pose, scan, camera height and heading, grey picture (w, h, pixels),
    /// whether the robot drives (and is not relocalising), 'up' in the camera frame, the camera's offset from
    /// the base (forward, left), whether this is the explorer's full look.
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        t: f64,
        pose: (f64, f64, f64),
        scan: &Scan,
        cam_h: f64,
        cam_heading: f64,
        gray: Option<(usize, usize, Vec<u8>)>,
        driving: bool,
        up_c: [f64; 3],
        cam_offset: (f64, f64),
        full_look: bool,
    );
    /// The status line shown with the run's.
    fn status(&self) -> String;
    /// The shadow's picture (JPEG), if any.
    fn view_jpg(&self) -> Option<Arc<Vec<u8>>>;
    /// Its pixels -> map frame (SlamView.frame), for a goal picked on it.
    fn view_frame(&self) -> Option<serde_json::Value>;
    fn goal(&self) -> Option<Pose3>;
    fn set_goal(&mut self, goal: Option<Pose3>);
    /// Save the map (at exit).
    fn save(&mut self) -> Result<(), String>;
    /// The current chunk's placement T (map <- the chunk's corrected frame), None before it is placed.
    fn chunk_placement(&self) -> Option<Pose3>;
    /// The latest published loop correction (corrected <- odom) if it is the current chunk's (Python:
    /// `slam.correction` when `chunks[c.chunk] is slam.chunk`: its `T[-1]`), else None.
    fn chunk_correction(&self) -> Option<Pose3>;
    /// The saved map's walls and seen cells (map frame), for a goto's prior.
    fn prior_points(&self) -> (Vec<Point2>, Vec<Point2>);
    /// RelocLook: the look starts at this camera pose.
    fn begin_look(&mut self, pose: Pose3);
    /// RelocLook: the turn is over, relocalise (in the worker).
    fn request_end_look(&mut self);
    /// `[slam] live`: the navigator's pose and map follow the loop closures (Python: `SlamLive(slam, log)`).
    fn make_live(&mut self) -> Box<dyn SlamLive>;
}

/// The SLAM shared between the loop and a RelocLook (Python shares the object).
pub type SharedSlam = Arc<Mutex<Box<dyn Slam>>>;

/// The calls the loop makes on Python's `SlamLive` (slam_live.py; the port: live::Live).
pub trait SlamLive: Send {
    /// A START (keep: the new navigator keeps the map).
    fn start(&mut self, keep: bool);
    /// The SLAM-corrected pose of the odometry pose at t.
    fn pose(&mut self, t: f64, pose: (f64, f64, f64)) -> (f64, f64, f64);
    /// Between navigator calls: a corrected map swapped in, or its rebuild started.
    fn poll(&mut self, nav: &mut dyn Nav);
    fn status(&self) -> String;
    /// The loop correction the navigator's poses hold (`held.T[-1]`).
    fn held(&self) -> Pose3;
}

/// A navigator wrapper for a START that relocalises first (slam_shadow.py `RelocLook`): once the controller
/// drives, turn in place look_deg at look_w, feeding the navigator's map (observe) and the shadow's views;
/// then shadow.request_end_look() while the robot holds still (shadow.relocalising); then the navigator
/// takes over, or with then_stop the output says finished.
pub struct RelocLook {
    pub nav: Box<dyn Nav>,
    shadow: SharedSlam,
    cfg: SlamCfg,
    is_driving: Box<dyn Fn() -> bool + Send>,
    turned: f64,
    last_h: Option<f64>,
    pub done: bool,
    then_stop: bool,
}

impl RelocLook {
    pub fn new(
        nav: Box<dyn Nav>,
        shadow: SharedSlam,
        cfg: &SlamCfg,
        is_driving: Box<dyn Fn() -> bool + Send>,
        then_stop: bool,
    ) -> Self {
        Self {
            nav,
            shadow,
            cfg: cfg.clone(),
            is_driving,
            turned: 0.0,
            last_h: None,
            done: false,
            then_stop,
        }
    }

    fn reloc(finished: bool) -> NavOut {
        NavOut::new(0.0, 0.0, 0.0, 0.0, "RELOC", finished)
    }
}

impl Nav for RelocLook {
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
        let relocalising = self
            .shadow
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .relocalising();
        if self.done && relocalising {
            // relocalising: hold still
            self.nav.observe(t, pose, scan, cam_h);
            return Self::reloc(false);
        }
        if self.done && self.then_stop {
            // relocalised (or not): the relocalise mode is over
            self.nav.observe(t, pose, scan, cam_h);
            return Self::reloc(true);
        }
        if self.done {
            return self.nav.step(t, dt, pose, scan, cam_h, a, v, w, v_prev);
        }
        if !(self.is_driving)() {
            return Self::reloc(false);
        }
        let last_h = match self.last_h {
            Some(h) => h,
            None => {
                // the look starts now (after the stand-up's sway): its anchor = this camera pose
                self.shadow
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .begin_look(pose);
                pose[2]
            }
        };
        self.turned += wrap(pose[2] - last_h).abs();
        self.last_h = Some(pose[2]);
        self.nav.observe(t, pose, scan, cam_h);
        if self.turned >= self.cfg.look_deg.to_radians() {
            self.done = true;
            self.shadow
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .request_end_look();
            return Self::reloc(false);
        }
        NavOut::new(0.0, self.cfg.look_w, 0.0, self.cfg.look_w, "RELOC", false)
    }

    // __getattr__: everything else is the navigator's
    fn observe(&mut self, t: f64, pose: [f64; 3], scan: &Scan, cam_h: f64) {
        self.nav.observe(t, pose, scan, cam_h)
    }
    fn set_request(&mut self, v: f64, w: f64, t: f64) {
        self.nav.set_request(v, w, t)
    }
    fn set_goal(&mut self, x: f64, y: f64, theta: f64) {
        self.nav.set_goal(x, y, theta)
    }
    fn goal_state(&self) -> String {
        self.nav.goal_state()
    }
    fn has_request_look(&self) -> bool {
        self.nav.has_request_look()
    }
    fn request_look(&mut self) {
        self.nav.request_look()
    }
    fn grid(&self) -> Option<&OccupancyGrid> {
        self.nav.grid()
    }
    fn grid_mut(&mut self) -> Option<&mut OccupancyGrid> {
        self.nav.grid_mut()
    }
    fn with_grid(&self, f: &mut dyn FnMut(Option<&OccupancyGrid>)) {
        self.nav.with_grid(f)
    }
    fn with_grid_mut(&mut self, f: &mut dyn FnMut(Option<&mut OccupancyGrid>)) {
        self.nav.with_grid_mut(f)
    }
    fn frontier_vec(&self) -> Option<Vec<Point2>> {
        self.nav.frontier_vec()
    }
    fn path_vec(&self) -> Option<Vec<Point2>> {
        self.nav.path_vec()
    }
    fn target(&self) -> Option<Point2> {
        self.nav.target()
    }
    fn frontier(&self) -> Option<&[Point2]> {
        self.nav.frontier()
    }
    fn path(&self) -> Option<&[Point2]> {
        self.nav.path()
    }
    fn reloc_done(&self) -> Option<bool> {
        Some(self.done)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
