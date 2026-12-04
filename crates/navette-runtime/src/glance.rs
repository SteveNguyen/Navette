//! Head glance at the ground the camera cannot see at its navigation pose ([`crate::interfaces::Head`]).
//! Port of `python/navette/runtime/glance.py`.
//!
//! The Python Glance holds the head; here the head stays the robot's and each call that moves it takes it
//! (`&mut dyn Head`): same calls, same order.

use crate::interfaces::Head;
use crate::numpy::py_mod;

/// What the loop does with a frame while a glance is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlanceFrame {
    /// Head moving or settling: hold, frame not used.
    Move,
    /// Head down and settled: into the map, hold.
    Look,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Down,
    Look,
    Up,
}

/// Head glance down at the camera's blind zone, robot holding still: head down, settle, n_frames frames
/// into the map (Navigator observe), head back, settle. See glance.py.
#[derive(Clone, Debug)]
pub struct Glance {
    pub retries: i64,
    tries: i64,
    /// Set if the head is still not back after the retries: the glance ended anyway.
    pub failed: bool,
    pub n_frames: i64,
    wait_s: f64,
    pub cooldown_s: f64,
    pub moved_m: f64,
    turned: f64,
    phase: Option<Phase>,
    t_phase: f64,
    n: i64,
    t_end: f64,
    pose_end: Option<[f64; 3]>,
    pub count: u64,
}

impl Glance {
    pub fn new(
        head: &dyn Head,
        n_frames: i64,
        settle_s: f64,
        cooldown_s: f64,
        moved_m: f64,
        turned_deg: f64,
        retries: i64,
    ) -> Self {
        Self {
            retries,
            tries: 0,
            failed: false,
            n_frames,
            wait_s: head.move_s() + settle_s,
            cooldown_s,
            moved_m,
            turned: turned_deg.to_radians(),
            phase: None,
            t_phase: 0.0,
            n: 0,
            t_end: f64::NEG_INFINITY,
            pose_end: None,
            count: 0,
        }
    }

    pub fn active(&self) -> bool {
        self.phase.is_some()
    }

    /// Start a glance unless one is under way, or (without force) one ended less than cooldown_s ago and the
    /// robot has not moved since. Returns true if started.
    pub fn begin(&mut self, head: &mut dyn Head, t: f64, pose: [f64; 3], force: bool) -> bool {
        if self.active() {
            return false;
        }
        if !force && t - self.t_end < self.cooldown_s {
            if let Some(end) = self.pose_end {
                let pi = std::f64::consts::PI;
                let dth = (py_mod(pose[2] - end[2] + pi, 2.0 * pi) - pi).abs();
                if (pose[0] - end[0]).hypot(pose[1] - end[1]) < self.moved_m && dth < self.turned {
                    return false;
                }
            }
        }
        self.phase = Some(Phase::Down);
        self.t_phase = t;
        self.count += 1;
        head.look_down();
        true
    }

    /// What to do with this frame (None: not active). pose: where it ends (Python's optional argument).
    pub fn frame(&mut self, head: &mut dyn Head, t: f64, pose: Option<[f64; 3]>) -> Option<GlanceFrame> {
        if self.phase == Some(Phase::Down) {
            if t - self.t_phase < self.wait_s {
                return Some(GlanceFrame::Move);
            }
            self.phase = Some(Phase::Look);
            self.n = 0;
        }
        if self.phase == Some(Phase::Look) {
            self.n += 1;
            if self.n >= self.n_frames {
                self.phase = Some(Phase::Up);
                self.t_phase = t;
                self.tries = 0;
                self.failed = false;
                head.look_back();
            }
            return Some(GlanceFrame::Look);
        }
        if self.phase == Some(Phase::Up) {
            if t - self.t_phase < self.wait_s {
                return Some(GlanceFrame::Move);
            }
            if !head.is_back() {
                if self.tries < self.retries {
                    self.tries += 1;
                    self.t_phase = t;
                    head.look_back();
                    return Some(GlanceFrame::Move);
                }
                self.failed = true;
            }
            self.phase = None;
            self.t_end = t;
            self.pose_end = pose;
        }
        None
    }
}
