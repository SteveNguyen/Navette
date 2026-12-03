//! Port of tests/test_stuck_check.py: wheels turning, robot still (stuck_check). The textured floor and the
//! sensor noise come from tests/common's Rng (numpy's default_rng streams are not reproduced).

mod helpers;

use helpers::{arange, Rng};
use navette_runtime::interfaces::Image;
use navette_runtime::stuck_check::{self as sc, small_gray, SmallGray, StuckCheck};

const DT: f64 = 0.133; // ~7.5 Hz, the robot's step rate
const FLOOR_W: usize = 640 + 400;

/// A textured floor bigger than the view (grey, 0-255): rng.uniform(0, 255).astype(uint8).
fn scene(rng: &mut Rng) -> Vec<u8> {
    (0..240 * FLOOR_W)
        .map(|_| rng.uniform(0.0, 255.0) as u8)
        .collect()
}

/// The camera's view of the floor moved by `shift` px, plus sensor noise -> the small grey image.
fn view(floor: &[u8], shift: usize, rng: &mut Rng) -> Option<SmallGray> {
    let noise = 2.0;
    let mut data = Vec::with_capacity(240 * 640);
    for r in 0..240 {
        for c in 0..640 {
            let v = floor[r * FLOOR_W + shift + c] as f32 as f64 + rng.normal(0.0, noise);
            data.push(v.clamp(0.0, 255.0) as u8); // np.clip, then astype(uint8): truncation
        }
    }
    small_gray(Some(&Image {
        width: 640,
        height: 240,
        channels: 1,
        data,
    }))
}

/// n steps at wheel speed v; the view moves (moving) or not -> the step times it fired.
#[allow(clippy::too_many_arguments)]
fn run(
    check: &mut StuckCheck,
    n: usize,
    v: f64,
    moving: bool,
    rng: &mut Rng,
    floor: &[u8],
    t0: f64,
    driving: bool,
) -> Vec<f64> {
    let (mut fired, mut shift) = (Vec::new(), 0usize);
    for k in 0..n {
        if moving {
            shift += 6; // ~0.3 m/s on the floor
        }
        let t = t0 + k as f64 * DT;
        if check.update(t, v, view(floor, shift % 400, rng), driving) {
            fired.push(t);
        }
    }
    fired
}

#[test]
fn test_fires_when_the_wheels_turn_and_the_view_stays() {
    let mut rng = Rng::new(0);
    let floor = scene(&mut rng);
    let mut check = StuckCheck::new();
    assert!(run(&mut check, 60, 0.3, true, &mut rng, &floor, 0.0, true).is_empty()); // 8 s of driving: never
    let fired = run(&mut check, 40, 0.3, false, &mut rng, &floor, 8.0, true); // wheels at 0.3 m/s, the view still
    assert!(!fired.is_empty() && fired[0] - 8.0 < sc::WIN_S + 1.0, "{fired:?}"); // within ~1.5 s
    assert!(
        fired.windows(2).all(|p| p[1] - p[0] >= sc::COOLDOWN_S),
        "{fired:?}"
    );
}

#[test]
fn test_no_check_while_the_wheels_hardly_turn_or_the_base_does_not_drive() {
    let mut rng = Rng::new(1);
    let floor = scene(&mut rng);
    // turning in place / waiting: the wheels' distance stays under MIN_M per WIN_S, the view may stay
    assert!(run(
        &mut StuckCheck::new(),
        60,
        0.05,
        false,
        &mut rng,
        &floor,
        0.0,
        true
    )
    .is_empty());
    // not driving (stopped, standing up, carried): never
    assert!(run(
        &mut StuckCheck::new(),
        60,
        0.3,
        false,
        &mut rng,
        &floor,
        0.0,
        false
    )
    .is_empty());
}

#[test]
fn test_a_commanded_turn_that_does_not_happen_fires_after_turn_s() {
    // Robot 1, 2026-11-29: leaning against a step, -0.5 rad/s commanded for 110 s, the gyro at 0.
    let mut check = StuckCheck::new();
    let ts = arange(0.0, 10.0, 0.02);
    // a normal turn: the gyro follows within ~0.3 s
    assert!(!ts
        .iter()
        .any(|&t| check.update_turn(t, -0.5, -0.5 * (t / 0.3).min(1.0), true)));
    let fired: Vec<f64> = ts
        .iter()
        .map(|t| 20.0 + t)
        .filter(|&t| check.update_turn(t, -0.5, 0.01, true))
        .collect();
    assert!(
        !fired.is_empty() && (fired[0] - (20.0 + sc::TURN_S)).abs() <= 0.03,
        "{fired:?}"
    );
    assert!(fired.windows(2).all(|p| p[1] - p[0] >= sc::COOLDOWN_S));
    // a slow turn, or not driving: never
    let mut c = StuckCheck::new();
    assert!(!ts.iter().any(|&t| c.update_turn(t, 0.2, 0.0, true)));
    let mut c = StuckCheck::new();
    assert!(!ts.iter().any(|&t| c.update_turn(t, -0.5, 0.0, false)));
}

#[test]
fn test_small_gray_takes_a_bgr_frame() {
    let img = Image {
        width: 640,
        height: 480,
        channels: 3,
        data: vec![0; 480 * 640 * 3],
    };
    let g = small_gray(Some(&img)).unwrap();
    assert_eq!(g.len(), sc::SIZE.0 * sc::SIZE.1); // (SIZE[1], SIZE[0]) float32
    assert!(small_gray(None).is_none());
}
