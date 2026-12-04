//! Keyframes: the few frames of a run worth keeping for a floor dataset (record = keyframes). Port of
//! `python/navette/runtime/keyframes.py`.
//!
//! A frame is kept when the camera has moved MIN_MOVE_M or turned MIN_TURN_DEG since the last kept one, at
//! least MIN_GAP_S after it, and never while turning faster than MAX_TURN_DPS.

use crate::numpy::py_mod;

pub const MIN_MOVE_M: f64 = 0.5;
pub const MIN_TURN_DEG: f64 = 20.0;
pub const MIN_GAP_S: f64 = 1.5;
pub const MAX_TURN_DPS: f64 = 10.0;

/// a - b wrapped to [-180, 180) (degrees).
pub fn heading_diff_deg(a: f64, b: f64) -> f64 {
    py_mod(a - b + 180.0, 360.0) - 180.0
}

/// want(t, pose) once per navigation step, in time order: whether to keep this step's frame.
#[derive(Clone, Debug)]
pub struct KeyframeSelector {
    pub min_move_m: f64,
    pub min_turn_deg: f64,
    pub min_gap_s: f64,
    pub max_turn_dps: f64,
    /// (t, x, y, heading_deg) of the previous call: the turn rate
    prev: Option<[f64; 4]>,
    /// the same for the last kept frame
    kept: Option<[f64; 4]>,
    /// frames kept
    pub n: u64,
}

impl Default for KeyframeSelector {
    fn default() -> Self {
        Self::new(MIN_MOVE_M, MIN_TURN_DEG, MIN_GAP_S, MAX_TURN_DPS)
    }
}

impl KeyframeSelector {
    pub fn new(min_move_m: f64, min_turn_deg: f64, min_gap_s: f64, max_turn_dps: f64) -> Self {
        Self {
            min_move_m,
            min_turn_deg,
            min_gap_s,
            max_turn_dps,
            prev: None,
            kept: None,
            n: 0,
        }
    }

    /// t: the frame's capture time (s); pose: (x m, y m, heading rad) of the camera.
    pub fn want(&mut self, t: f64, pose: [f64; 3]) -> bool {
        let cur = [t, pose[0], pose[1], pose[2].to_degrees()];
        let prev = self.prev.replace(cur);
        if let Some(prev) = prev {
            if t > prev[0] {
                if heading_diff_deg(cur[3], prev[3]).abs() / (t - prev[0]) > self.max_turn_dps {
                    return false;
                }
            } else {
                return false; // no time step: no turn rate, wait for the next frame
            }
        }
        if let Some(kept) = self.kept {
            let moved = (cur[1] - kept[1]).hypot(cur[2] - kept[2]);
            let turned = heading_diff_deg(cur[3], kept[3]).abs();
            if t - kept[0] < self.min_gap_s || (moved < self.min_move_m && turned < self.min_turn_deg) {
                return false;
            }
        }
        self.kept = Some(cur);
        self.n += 1;
        true
    }
}
