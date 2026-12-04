//! Port of tests/test_handling.py: handling detection on synthetic head accelerometer / base tilt streams
//! shaped like the recorded ones (lift test run 2026-11-22). Noise: tests/common's Rng (numpy's
//! default_rng streams are not reproduced; same distributions, same seeds by name).

mod helpers;

use std::f64::consts::PI;

use helpers::{arange, Rng};
use navette_runtime::handling::HandlingDetector;

const G: f64 = 9.742; // the head IMU's reading at rest (not 9.807: the detector learns it)

fn feed(
    det: &mut HandlingDetector,
    t0: f64,
    t1: f64,
    acc: &dyn Fn(f64) -> f64,
    tilt: &dyn Fn(f64) -> f64,
) -> f64 {
    let (hz, noise) = (100.0, 0.02);
    let mut rng = Rng::new(0);
    for t in arange(t0, t1, 1.0 / hz) {
        det.add_accel(t, acc(t) + rng.normal(0.0, noise));
        if ((t * hz).round_ties_even() as i64) % 2 == 0 {
            // base [nav] at 50 Hz
            det.add_tilt(t, tilt(t) + rng.normal(0.0, 0.1));
        }
    }
    t1
}

fn rest_acc(_: f64) -> f64 {
    G
}

fn rest_tilt(_: f64) -> f64 {
    14.5
}

type Signal = Box<dyn Fn(f64) -> f64>;

/// Up, carry, down: the accel norm swings by +-a, the base tilts by `tilt` while held.
fn lift(t_start: f64, tilt: f64) -> (Signal, Signal) {
    let (dur, a) = (4.0, 2.0);
    let acc = move |t: f64| {
        let u = t - t_start;
        G + if (0.0..=dur).contains(&u) {
            a * (2.0 * PI * u / dur * 2.0).sin()
        } else {
            0.0
        }
    };
    let tl = move |t: f64| {
        let u = t - t_start;
        14.5 - if (0.0..=dur).contains(&u) {
            tilt * (PI * u / dur).sin()
        } else {
            0.0
        }
    };
    (Box::new(acc), Box::new(tl))
}

#[test]
fn test_rest_learns_g_and_tilt_and_stays_quiet() {
    let mut det = HandlingDetector::default();
    feed(&mut det, 0.0, 60.0, &rest_acc, &rest_tilt);
    assert!(!det.handled && det.events.is_empty());
    assert!((det.g - G).abs() < 0.01 && (det.rest_tilt.unwrap() - 14.5).abs() < 0.1);
}

#[test]
fn test_lifts_are_events_nudges_are_not() {
    let mut det = HandlingDetector::default();
    let mut t = feed(&mut det, 0.0, 20.0, &rest_acc, &rest_tilt);
    // a nudge: a short jolt of the accel (0.15 m/s2 mean over a window) and 1.5 deg of tilt
    t = feed(&mut det, t, t + 1.0, &|_| G + 0.15, &|_| 13.0);
    t = feed(&mut det, t, t + 10.0, &rest_acc, &rest_tilt);
    assert!(!det.handled);
    for _ in 0..3 {
        let (acc, tl) = lift(t + 1.0, 20.0);
        t = feed(&mut det, t, t + 12.0, &acc, &tl);
    }
    assert!(det.handled && det.events.len() == 3);
    assert!(
        det.events
            .iter()
            .all(|(s, e)| e.is_some_and(|e| 2.0 < e - s && e - s < 6.0)),
        "{:?}",
        det.events
    );
    det.clear();
    assert!(!det.handled && det.events.len() == 3);
}

#[test]
fn test_tilt_alone_or_accel_alone_is_enough() {
    let mut det = HandlingDetector::default();
    let t = feed(&mut det, 0.0, 20.0, &rest_acc, &rest_tilt);
    feed(&mut det, t, t + 2.0, &rest_acc, &|_| 9.0); // tilt 5.5 deg off, accel unchanged
    assert!(det.handled);
    let mut det = HandlingDetector::default();
    let t = feed(&mut det, 0.0, 20.0, &rest_acc, &rest_tilt);
    feed(&mut det, t, t + 1.0, &|_| G + 1.2, &rest_tilt); // accel only
    assert!(det.handled);
}

#[test]
fn test_paused_while_the_base_is_up_and_while_it_settles() {
    let mut det = HandlingDetector::default();
    let mut t = feed(&mut det, 0.0, 20.0, &rest_acc, &rest_tilt);
    det.set_balancing(true, Some(t));
    let (acc, _tl) = lift(t + 1.0, 40.0); // the stand-up / driving: big motions
    t = feed(&mut det, t, t + 20.0, &acc, &|_| 0.0);
    det.set_balancing(false, Some(t));
    t = feed(&mut det, t, t + 2.0, &rest_acc, &|_| 10.0); // landing on its rest, rocking (< settle_s)
    t = feed(&mut det, t, t + 10.0, &rest_acc, &rest_tilt);
    assert!(!det.handled && det.events.is_empty());
    let (acc, tl) = lift(t + 1.0, 20.0); // then a real lift
    feed(&mut det, t, t + 10.0, &acc, &tl);
    assert!(det.handled && det.events.len() == 1);
}
