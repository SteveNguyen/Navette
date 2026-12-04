//! 'up' in the camera frame at a frame's capture time, from the Imu's samples through an attitude filter
//! (navette_core's UpFilter, injected: `make_filter(g)` returns an [`UpFilter`]). Port of
//! `python/navette/runtime/up.py`.

use std::collections::VecDeque;

use navette_core::state_estimation::attitude::{UpFilter as CoreUpFilter, UpFilterParams};

use crate::interfaces::ImuSample;
use crate::numpy;

/// 'up' history kept for the query at a frame's capture time (frames arrive after their samples).
pub const HISTORY_S: f64 = 0.5;

/// What LiveUp needs of an attitude filter (Python: an object with update(t, gyro, acc) -> up or None).
pub trait UpFilter: Send {
    /// One sample; 'up' (any norm, the caller normalises after interpolation) or None before the filter has
    /// one.
    fn update(&mut self, t: f64, gyro: [f64; 3], acc: [f64; 3]) -> Option<[f64; 3]>;
    /// The |g| it was made with.
    fn g(&self) -> f64;
}

impl UpFilter for CoreUpFilter {
    fn update(&mut self, t: f64, gyro: [f64; 3], acc: [f64; 3]) -> Option<[f64; 3]> {
        CoreUpFilter::update(self, t, gyro, acc)
    }

    fn g(&self) -> f64 {
        self.params.g
    }
}

/// Makes the filter once |g| is known.
pub type MakeFilter = Box<dyn Fn(f64) -> Box<dyn UpFilter> + Send>;

/// `loop.default_up_filter`: the core's UpFilter with g, its other parameters the defaults
/// (Python: `navette.UpFilter(g=g)`).
pub fn default_up_filter(g: f64) -> Box<dyn UpFilter> {
    Box::new(CoreUpFilter::new(
        UpFilterParams {
            g,
            ..Default::default()
        },
        None,
    ))
}

/// Attitude filter fed sample by sample. Its g is the median |acc| of the first g_window_s of samples, or
/// `g` if given (a replay passes the median of the whole recording).
pub struct LiveUp {
    make_filter: MakeFilter,
    pub g_window_s: f64,
    pub max_age_s: f64,
    /// The filter, once made.
    pub upf: Option<Box<dyn UpFilter>>,
    pending: Vec<ImuSample>,
    t_last: f64,
    /// (t, up) of the last HISTORY_S
    hist: VecDeque<(f64, [f64; 3])>,
}

impl LiveUp {
    pub fn new(make_filter: MakeFilter, g_window_s: f64, max_age_s: f64, g: Option<f64>) -> Self {
        let upf = g.map(&make_filter);
        Self {
            make_filter,
            g_window_s,
            max_age_s,
            upf,
            pending: Vec::new(),
            t_last: f64::NEG_INFINITY,
            hist: VecDeque::new(),
        }
    }

    /// samples: from Imu::read().
    pub fn add(&mut self, samples: Vec<ImuSample>) {
        let mut samples = samples;
        if let Some(last) = samples.last() {
            self.t_last = self.t_last.max(last.t);
        }
        if self.upf.is_none() {
            self.pending.extend(samples);
            let short = match (self.pending.first(), self.pending.last()) {
                (Some(a), Some(b)) => b.t - a.t < self.g_window_s,
                _ => true,
            };
            if short {
                return;
            }
            // a zero or non-finite reading (a driver's first read, a glitch) is not a measurement of g
            let norms: Vec<f64> = self
                .pending
                .iter()
                .map(|s| numpy::norm3(&s.acc))
                .filter(|n| n.is_finite() && *n > 0.0)
                .collect();
            if norms.is_empty() {
                self.pending.clear(); // nothing usable in this window: measure on the next one
                return;
            }
            self.upf = Some((self.make_filter)(numpy::median(&norms)));
            samples = std::mem::take(&mut self.pending);
        }
        let upf = self.upf.as_mut().expect("made above");
        for s in samples {
            // A sample with a non-finite value is no sample: not fed, and not in the history, so that an IMU
            // delivering only those goes stale (up_at) instead of holding its last 'up' for ever.
            if !(s.gyro.iter().all(|x| x.is_finite()) && s.acc.iter().all(|x| x.is_finite())) {
                continue;
            }
            // None: the filter has no 'up' yet. Only a finite 'up' goes into the history.
            if let Some(u) = upf.update(s.t, s.gyro, s.acc) {
                if u.iter().all(|x| x.is_finite()) {
                    self.hist.push_back((s.t, u));
                }
            }
        }
        while self.hist.front().is_some_and(|h| h.0 < self.t_last - HISTORY_S) {
            self.hist.pop_front();
        }
    }

    /// 'up' at t, linearly interpolated in the history (clamped at its ends); None before the filter has an
    /// 'up', or if the newest valid sample is more than max_age_s older than t, or if the result is not a
    /// finite unit vector. The caller takes no navigation step on None.
    pub fn up_at(&self, t: f64) -> Option<[f64; 3]> {
        let newest = self.hist.back()?;
        if t - newest.0 > self.max_age_s {
            return None;
        }
        let ts: Vec<f64> = self.hist.iter().map(|h| h.0).collect();
        let mut u = [0.0; 3];
        for (j, uj) in u.iter_mut().enumerate() {
            let us: Vec<f64> = self.hist.iter().map(|h| h.1[j]).collect();
            *uj = numpy::interp(t, &ts, &us);
        }
        let n = numpy::norm3(&u);
        let u = [u[0] / n, u[1] / n, u[2] / n];
        u.iter().all(|x| x.is_finite()).then_some(u)
    }
}
