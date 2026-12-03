//! The one source of the robot's pose. Nothing else in the runtime turns odometry into a pose. Port of
//! `python/navette/runtime/localization.py`.
//!
//! Frames as REP 105: `odom` (continuous, drifts) and `map` (corrected, may jump). Today there is no
//! correction: map = odom, and the pose is the base's odometry.

use crate::interfaces::Odometry;
use crate::numpy::remainder;

/// at_capture: the pose of a frame is the odometry interpolated at the frame's capture time, instead of the
/// latest odometry when the frame arrived (the default, the Python prototype's). The pose at the capture
/// time is a linear interpolation between the last two reads (heading unwrapped); never extrapolated.
#[derive(Clone, Debug, Default)]
pub struct OdometryLocalization {
    pub at_capture: bool,
    pose: Option<(f64, f64, f64)>,
    /// the last two distinct odometry samples (t, x, y, theta), oldest first
    samples: Vec<(f64, f64, f64, f64)>,
}

impl OdometryLocalization {
    pub fn new(at_capture: bool) -> Self {
        Self {
            at_capture,
            pose: None,
            samples: Vec::new(),
        }
    }

    /// odom: read when a frame arrived, or None (the base has none yet: the history is dropped as well).
    /// t_capture: the frame's capture time; used with at_capture.
    pub fn update(&mut self, odom: Option<&Odometry>, t_capture: Option<f64>) {
        let Some(odom) = odom else {
            self.pose = None;
            self.samples.clear();
            return;
        };
        // a new sample (the same one can be read twice)
        if self.samples.last().is_none_or(|s| odom.t > s.0) {
            self.samples.push((odom.t, odom.x, odom.y, odom.theta));
            if self.samples.len() > 2 {
                self.samples.remove(0);
            }
        }
        self.pose = Some(match (self.at_capture, t_capture) {
            (true, Some(t)) => self.at(t),
            _ => (odom.x, odom.y, odom.theta),
        });
    }

    fn at(&self, t: f64) -> (f64, f64, f64) {
        let (t1, x1, y1, th1) = *self.samples.last().expect("a sample");
        if self.samples.len() < 2 || t >= t1 {
            return (x1, y1, th1);
        }
        let (t0, x0, y0, th0) = self.samples[0];
        let a = ((t - t0) / (t1 - t0)).max(0.0); // before the older sample: the older one
                                                 // Python: max(0.0, a) returns 0.0 when a is NaN too (0.0 comes first and NaN never compares greater)
        let a = if a.is_nan() { 0.0 } else { a };
        (
            x0 + a * (x1 - x0),
            y0 + a * (y1 - y0),
            th0 + a * remainder(th1 - th0, std::f64::consts::TAU),
        )
    }

    /// (x, y, theta) of the base frame in the map frame, or None.
    pub fn pose(&self) -> Option<(f64, f64, f64)> {
        self.pose
    }
}
