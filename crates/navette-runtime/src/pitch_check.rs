//! A step the base cannot climb: its pitch rises and stays up while it drives. Port of
//! `python/navette/runtime/pitch_check.py` (read it for the measurements behind the thresholds).
//!
//! PitchCheck: the camera pitch above its running baseline (the median of the last BASE_S of driving) by
//! more than THR_DEG for HOLD_S. When it fires, the runtime marks a strip just ahead of the robot costly in
//! the navigator's map (zone_ahead, OccupancyGrid::forbid).

use std::collections::VecDeque;

pub const THR_DEG: f64 = 6.0;
pub const HOLD_S: f64 = 0.3;
pub const BASE_S: f64 = 10.0;
pub const BASE_MIN_S: f64 = 2.0;
pub const COOLDOWN_S: f64 = 3.0;
pub const ZONE_DEPTH_M: f64 = 0.2;
pub const ZONE_MARGIN_M: f64 = 0.05;

#[derive(Clone, Debug)]
pub struct PitchCheck {
    /// (t, pitch deg) while driving, the last BASE_S
    samples: VecDeque<(f64, f64)>,
    above_since: Option<f64>,
    last_fire: f64,
    /// the last step's pitch above the baseline (deg)
    pub excess: f64,
}

impl Default for PitchCheck {
    fn default() -> Self {
        Self::new()
    }
}

impl PitchCheck {
    pub fn new() -> Self {
        Self {
            samples: VecDeque::new(),
            above_since: None,
            last_fire: f64::NEG_INFINITY,
            excess: 0.0,
        }
    }

    /// One step: t (s), the camera pitch down (deg), whether the base drives. True when it fires.
    pub fn update(&mut self, t: f64, pitch_deg: f64, driving: bool) -> bool {
        if !driving {
            // stopped, standing up, carried: a new baseline from the next drive
            self.samples.clear();
            self.above_since = None;
            return false;
        }
        self.samples.push_back((t, pitch_deg));
        while self.samples.front().is_some_and(|s| s.0 < t - BASE_S) {
            self.samples.pop_front();
        }
        if t - self.samples[0].0 < BASE_MIN_S {
            return false;
        }
        // Python: sorted(...)[len // 2] (the upper middle for an even count; sorted() puts NaN where the
        // comparisons leave it: the pitch is finite here, 'up' is checked finite before a step)
        let mut p: Vec<f64> = self.samples.iter().map(|s| s.1).collect();
        p.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let base = p[p.len() / 2];
        self.excess = pitch_deg - base;
        if self.excess <= THR_DEG {
            self.above_since = None;
            return false;
        }
        let since = *self.above_since.get_or_insert(t);
        if t - since >= HOLD_S && t - self.last_fire >= COOLDOWN_S {
            self.last_fire = t;
            return true;
        }
        false
    }
}

/// numpy's `np.arange(start, stop, step)` for floats: ceil((stop - start) / step) values; numpy writes the
/// first two (start, start + step) and fills the rest with start + i * delta, delta = the second minus the
/// first (which can differ from step by a rounding).
pub(crate) fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let n = ((stop - start) / step).ceil().max(0.0) as usize;
    let second = start + step;
    let delta = second - start;
    (0..n)
        .map(|i| match i {
            0 => start,
            1 => second,
            _ => start + i as f64 * delta,
        })
        .collect()
}

/// Fixed-frame points covering the strip ahead of a robot at (x, y, heading) of footprint radius: from the
/// footprint's front edge to ZONE_DEPTH_M beyond, the footprint's width plus ZONE_MARGIN_M each side; every
/// res. Points in numpy's meshgrid order (s rows, d columns, raveled).
pub fn zone_ahead(x: f64, y: f64, heading: f64, radius: f64, res: f64) -> Vec<[f64; 2]> {
    let d = arange(radius, radius + ZONE_DEPTH_M + 1e-9, res);
    let s = arange(-(radius + ZONE_MARGIN_M), radius + ZONE_MARGIN_M + 1e-9, res);
    let (c, sn) = (heading.cos(), heading.sin());
    let mut out = Vec::with_capacity(d.len() * s.len());
    for &ss in &s {
        for &dd in &d {
            out.push([x + c * dd - sn * ss, y + sn * dd + c * ss]);
        }
    }
    out
}

/// zone_ahead's default cell: 0.025 m.
pub const ZONE_RES: f64 = 0.025;
