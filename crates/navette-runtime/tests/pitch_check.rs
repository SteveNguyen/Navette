//! Port of tests/test_pitch_check.py: a step the base cannot climb (pitch_check): the pitch check and the
//! blocked strip. Noise: tests/common's Rng (numpy's default_rng streams are not reproduced).
//!
//! Not here: test_a_step_the_base_cannot_climb_is_marked_costly_within_a_moment, a closed loop on
//! tests/sim2d.py (the doorway room with a step); it goes with the sim2d port (tests/closed_loop.rs).

mod helpers;

use helpers::{approx, approx_abs, Rng};
use navette_runtime::pitch_check::{self as pc, zone_ahead, PitchCheck};

const DT: f64 = 1.0 / 8.7; // sim2d.DT, the robot's camera rate

/// Pitches one per DT from t0 -> the times it fired.
fn feed(check: &mut PitchCheck, pitches: &[f64], t0: f64, driving: bool) -> Vec<f64> {
    pitches
        .iter()
        .enumerate()
        .filter_map(|(k, &p)| {
            let t = t0 + k as f64 * DT;
            check.update(t, p, driving).then_some(t)
        })
        .collect()
}

fn n(s: f64) -> usize {
    (s / DT) as usize // Python's int()
}

#[test]
fn test_fires_on_a_sustained_rise_only() {
    let mut rng = Rng::new(0);
    // 12 s of normal driving (+-0.7 deg: the robot's p99 ~2.5)
    let base: Vec<f64> = (0..n(12.0)).map(|_| 19.0 + rng.normal(0.0, 0.7)).collect();
    let n_hold = (pc::HOLD_S / DT).ceil() as usize;
    let mut check = PitchCheck::new();
    assert!(feed(&mut check, &base, 0.0, true).is_empty());
    assert!(feed(&mut check, &vec![19.0 + 5.0; n(2.0)], 12.0, true).is_empty()); // +5 deg for 2 s: under the threshold
    let mut short = vec![19.0 + 8.0; n_hold - 1];
    short.extend([19.0; 20]);
    assert!(feed(&mut check, &short, 14.0, true).is_empty()); // +8 deg, too short
    feed(&mut check, &vec![19.0; n(10.0)], 16.0, true); // back to normal: the baseline is 19 again
    let fired = feed(&mut check, &vec![19.0 + 10.0; n(2.5)], 26.0, true); // +10 deg for 2.5 s: rocking on a step
    assert!(
        fired.len() == 1 && approx_abs(fired[0] - 26.0, n_hold as f64 * DT, DT + 1e-9),
        "{fired:?}"
    );
}

#[test]
fn test_fires_again_only_after_the_cooldown() {
    let mut check = PitchCheck::new();
    feed(&mut check, &vec![19.0; n(10.0)], 0.0, true);
    // 1.2 s: twice within the cooldown, then after it
    let mut burst = vec![29.0; n(0.6)];
    burst.extend(vec![19.0; n(0.6)]);
    let fired = feed(&mut check, &burst.repeat(4), 10.0, true);
    assert!(
        fired.len() == 2 && fired[1] - fired[0] >= pc::COOLDOWN_S,
        "{fired:?}"
    );
}

#[test]
fn test_no_check_without_a_baseline() {
    let mut check = PitchCheck::new();
    // a START: a high pitch from the first frame (standing up) is no rise above a baseline
    assert!(feed(&mut check, &vec![30.0; n(pc::BASE_MIN_S - 0.2)], 0.0, true).is_empty());
    let mut check = PitchCheck::new();
    feed(&mut check, &vec![19.0; n(5.0)], 0.0, true);
    assert!(feed(&mut check, &[30.0; 20], 5.0, false).is_empty()); // stopped: no check, the baseline forgotten
    assert!(feed(&mut check, &vec![30.0; n(1.5)], 7.0, true).is_empty()); // driving again: a new baseline first
}

#[test]
fn test_the_blocked_strip_is_just_ahead_of_the_footprint() {
    let r = 0.13;
    let pts = zone_ahead(2.0, 1.0, std::f64::consts::FRAC_PI_2, r, pc::ZONE_RES); // facing +y
    let along: Vec<f64> = pts.iter().map(|p| p[1] - 1.0).collect();
    let side: Vec<f64> = pts.iter().map(|p| p[0] - 2.0).collect();
    let min = along.iter().copied().fold(f64::INFINITY, f64::min);
    let max = along.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        approx(min, r) && approx_abs(max, r + pc::ZONE_DEPTH_M, 0.025),
        "{min} {max}"
    );
    let side_max = side.iter().map(|s| s.abs()).fold(f64::NEG_INFINITY, f64::max);
    assert!(approx_abs(side_max, r + pc::ZONE_MARGIN_M, 0.025), "{side_max}");
}
