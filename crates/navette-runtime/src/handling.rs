//! Handling detection: was the robot lifted (and maybe carried) while it sat? Port of
//! `python/navette/runtime/handling.py` (read it for the measurements behind the thresholds). Used by the
//! SLAM shadow (slam::shadow) to decide that the next START relocalises.
//!
//! Use: add_accel(t, norm) per head IMU sample, add_tilt(t, deg) per base tilt reading, set_balancing(bool);
//! handled says whether a handling was seen since the last clear(); events lists (start, end) times.

use std::collections::VecDeque;

pub const WINDOW_S: f64 = 0.25;
pub const ACC_DEV: f64 = 0.8;
pub const TILT_DEV: f64 = 4.0;
pub const QUIET_S: f64 = 2.0;
pub const SETTLE_S: f64 = 3.0;
pub const LEARN_TC_S: f64 = 5.0;
pub const G0: f64 = 9.80665;

#[derive(Clone, Debug)]
pub struct HandlingDetector {
    pub window_s: f64,
    pub acc_dev: f64,
    pub tilt_dev: f64,
    pub quiet_s: f64,
    pub settle_s: f64,
    pub learn_tc_s: f64,
    pub handled: bool,
    /// (start, end or None)
    pub events: Vec<(f64, Option<f64>)>,
    pub g: f64,
    pub rest_tilt: Option<f64>,
    pub balancing: bool,
    acc: VecDeque<(f64, f64)>,
    tilt: VecDeque<(f64, f64)>,
    last_active: Option<f64>,
    last_t: Option<f64>,
    sat_at: Option<f64>,
}

impl Default for HandlingDetector {
    fn default() -> Self {
        Self {
            window_s: WINDOW_S,
            acc_dev: ACC_DEV,
            tilt_dev: TILT_DEV,
            quiet_s: QUIET_S,
            settle_s: SETTLE_S,
            learn_tc_s: LEARN_TC_S,
            handled: false,
            events: Vec::new(),
            g: G0,
            rest_tilt: None,
            balancing: false,
            acc: VecDeque::new(),
            tilt: VecDeque::new(),
            last_active: None,
            last_t: None,
            sat_at: None,
        }
    }
}

impl HandlingDetector {
    /// on: the base is not sitting still. The detector pauses while on, and for settle_s after it turns off
    /// at time t (and forgets its windows).
    pub fn set_balancing(&mut self, on: bool, t: Option<f64>) {
        if on != self.balancing {
            self.acc.clear();
            self.tilt.clear();
            if !on {
                self.sat_at = t;
            }
        }
        self.balancing = on;
    }

    pub fn add_accel(&mut self, t: f64, norm: f64) {
        Self::push(&mut self.acc, self.window_s, t, norm);
        self.step(t);
    }

    pub fn add_tilt(&mut self, t: f64, deg: f64) {
        Self::push(&mut self.tilt, self.window_s, t, deg);
        self.step(t);
    }

    /// The handling has been dealt with (relocalised): forget it.
    pub fn clear(&mut self) {
        self.handled = false;
    }

    /// An event is under way.
    pub fn active(&self) -> bool {
        self.events.last().is_some_and(|e| e.1.is_none())
    }

    fn push(q: &mut VecDeque<(f64, f64)>, window_s: f64, t: f64, v: f64) {
        q.push_back((t, v));
        while q.front().is_some_and(|x| x.0 < t - window_s) {
            q.pop_front();
        }
    }

    fn mean(q: &VecDeque<(f64, f64)>) -> f64 {
        // Python: sum(...) / len(...), summed left to right from 0
        q.iter().fold(0.0, |s, x| s + x.1) / q.len() as f64
    }

    fn deviations(&self) -> (f64, f64) {
        let acc = if self.acc.is_empty() {
            0.0
        } else {
            (Self::mean(&self.acc) - self.g).abs()
        };
        let tilt = match self.rest_tilt {
            // Python: max((abs(v - rest) ...), default=0.0)
            Some(rest) => self
                .tilt
                .iter()
                .map(|x| (x.1 - rest).abs())
                .fold(None, |m: Option<f64>, d| {
                    Some(match m {
                        // Python's max keeps the first of equal (or NaN-incomparable) values
                        Some(m) if d.partial_cmp(&m) != Some(std::cmp::Ordering::Greater) => m,
                        _ => d,
                    })
                }),
            None => None,
        }
        .unwrap_or(0.0);
        (acc, tilt)
    }

    fn step(&mut self, t: f64) {
        if self.balancing || self.sat_at.is_some_and(|s| t - s < self.settle_s) {
            return;
        }
        let dt = self.last_t.map_or(0.0, |l| (t - l).max(0.0));
        self.last_t = Some(t);
        let (acc, tilt) = self.deviations();
        if acc > self.acc_dev || tilt > self.tilt_dev {
            if !self.active() {
                self.events.push((t, None));
            }
            self.handled = true;
            self.last_active = Some(t);
            return;
        }
        if self.active() && self.last_active.is_some_and(|l| t - l >= self.quiet_s) {
            let start = self.events.last().expect("active").0;
            *self.events.last_mut().expect("active") = (start, self.last_active);
        }
        if self.active() {
            return;
        }
        // quiet: learn g and the rest tilt (running averages; the first readings set them)
        let k = (dt / self.learn_tc_s).min(1.0);
        if !self.acc.is_empty() {
            let m = Self::mean(&self.acc);
            self.g += k * (m - self.g);
        }
        if !self.tilt.is_empty() {
            let m = Self::mean(&self.tilt);
            self.rest_tilt = Some(match self.rest_tilt {
                None => m,
                Some(r) => r + k * (m - r),
            });
        }
    }
}
