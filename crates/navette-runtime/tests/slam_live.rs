//! Port of tests/test_slam_live.py: SLAM live (slam::live, [slam] live): the navigator's pose and map follow the
//! SLAM's loop closures. Correction lookup, keyframe re-posing, the rebuild on a copy and its swap, START and
//! chunks, the drift scenario (the live map ends as the batch-corrected one, nearer the truth than odometry's).
//! The loop test (test_the_loop_with_slam_live_moves_the_pose_with_a_correction) is in slam_shadow.rs.

mod common;
mod helpers;

use std::sync::{Arc, Mutex};

use common::sim_slam::{scenario, world, START};
use helpers::tmp_dir;
use navette_core::geometry::Pose2;
use navette_core::occupancy_grid::{OccupancyGrid, OccupancyGridParams};
use navette_core::scan::Scan;
use navette_runtime::controller::Log;
use navette_runtime::nav_loop::{Nav, NavOut};
use navette_runtime::slam::live::{moved, Correction, Live, LiveShared, SharedLive};
use navette_runtime::slam::shadow::{ShadowOptions, SlamShadow, StepArgs};
use navette_runtime::slam::{compose, wrap, Pose3, SlamLive};

fn quiet() -> Log {
    Arc::new(|_: &str| {})
}

fn close3(a: Pose3, b: Pose3, tol: f64) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() <= tol)
}

fn tup(p: Pose3) -> (f64, f64, f64) {
    (p[0], p[1], p[2])
}

fn arr(p: (f64, f64, f64)) -> Pose3 {
    [p.0, p.1, p.2]
}

#[test]
fn test_correction_at_the_nearest_frame() {
    let c = Correction::new(
        Some(0),
        1,
        vec![0.0, 1.0, 2.0],
        vec![[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
    );
    let xs: Vec<f64> = [-5.0, 0.4, 0.6, 1.5001, 9.0]
        .iter()
        .map(|&t| c.at(t)[0])
        .collect();
    assert_eq!(xs, [0.0, 0.0, 1.0, 2.0, 2.0]);
    let one = Correction::new(Some(0), 1, vec![3.0], vec![[1.0, 2.0, 0.5]]);
    assert!(one.at(0.0) == [1.0, 2.0, 0.5] && one.at(5.0) == [1.0, 2.0, 0.5]);
}

#[test]
fn test_moved_replaces_the_held_correction_by_the_new_one() {
    // A keyframe at t holds H(t) o q; moved gives C(t) o q (both by the frame nearest t).
    let q = [[1.0, 0.5, 0.3], [2.0, -1.0, -0.2]];
    let (t1, t2) = ([0.2, -0.1, 0.05], [-0.3, 0.4, -0.1]);
    let held = Correction::new(Some(0), 1, vec![0.0, 6.0], vec![[0.0; 3], t1]); // t = 2 -> frame 0, t = 7 -> frame 6
    let times = [2.0, 7.0];
    let poses = [q[0], compose(t1, q[1])];
    let t2b = [t2[0] + 0.1, t2[1], t2[2]];
    let c = Correction::new(Some(0), 2, vec![0.0, 10.0], vec![t2, t2b]); // t = 2 -> frame 0, t = 7 -> frame 10
    let out = moved(&c, &held, &times, &poses);
    assert!(close3(out[0], compose(t2, q[0]), 1e-9) && close3(out[1], compose(t2b, q[1]), 1e-9));
    assert!(moved(&c, &held, &[], &[]).is_empty());
}

/// The SlamShadow side SlamLive reads (Python's `Shadow`): its correction and number of chunks.
fn shadow() -> SharedLive {
    Arc::new(Mutex::new(LiveShared {
        correction: None,
        n_chunks: 1,
    }))
}

/// A navigator with (or without) a map: what SlamLive.poll touches (Python's SimpleNamespace(grid=...)).
struct GridNav(Option<OccupancyGrid>);

impl Nav for GridNav {
    fn step(
        &mut self,
        _: f64,
        _: f64,
        _: [f64; 3],
        _: &Scan,
        _: f64,
        _: f64,
        _: f64,
        _: f64,
        _: f64,
    ) -> NavOut {
        unreachable!()
    }
    fn observe(&mut self, _: f64, _: [f64; 3], _: &Scan, _: f64) {}
    fn set_request(&mut self, _: f64, _: f64, _: f64) {}
    fn grid(&self) -> Option<&OccupancyGrid> {
        self.0.as_ref()
    }
    fn grid_mut(&mut self) -> Option<&mut OccupancyGrid> {
        self.0.as_mut()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn grid(size_m: f64) -> OccupancyGrid {
    OccupancyGrid::new(OccupancyGridParams {
        size_m,
        ..Default::default()
    })
    .unwrap()
}

/// tests/test_occupancy_grid.py `scan(WALL)`: a wall 1.02 m ahead within +-4 deg, floor seen to 2.5 m in +-38 deg.
fn wall_scan() -> Scan {
    let bear: Vec<f64> = (0..180).map(|k| (k as f64 + 0.5) * 2.0 - 180.0).collect();
    Scan {
        seen: bear.iter().map(|b| b.abs() < 38.0).collect(),
        obstacle: bear
            .iter()
            .map(|b| if b.abs() < 4.0 { 1.02 } else { f64::INFINITY })
            .collect(),
        near: vec![false; 180],
        floor: vec![2.5; 180],
        closest: vec![0.4; 180],
        bearing_deg: bear,
    }
}

fn update(g: &mut OccupancyGrid, t: f64, p: (f64, f64, f64), s: &Scan, h: f64, force: bool) {
    g.update(t, Pose2::new(p.0, p.1, p.2), s, None, h, None, force);
}

const H: f64 = 0.35; // OccupancyGrid.update's default camera height (h=0.35)

#[test]
fn test_rebuild_on_a_copy_then_swap_with_the_keyframes_taken_meanwhile() {
    let sh = shadow();
    let logs: Arc<Mutex<Vec<String>>> = Arc::default();
    let l = logs.clone();
    let mut live = Live::new(
        sh.clone(),
        Arc::new(move |m: &str| l.lock().unwrap().push(m.into())),
    );
    let mut nav = GridNav(Some(grid(10.0)));
    let odoms: Vec<Pose3> = (0..12).map(|k| [0.1 * k as f64, 0.0, 0.02 * k as f64]).collect();
    let s = wall_scan();
    for (k, o) in odoms.iter().enumerate().take(6) {
        let p = live.pose(k as f64, tup(*o));
        assert!(close3(arr(p), *o, 1e-12)); // no correction yet: the odometry
        update(nav.0.as_mut().unwrap(), k as f64, p, &s, H, true);
        live.poll(&mut nav);
    }
    let t = [0.3, -0.2, 10f64.to_radians()];
    sh.lock().unwrap().correction = Some(Arc::new(Correction::new(
        Some(0),
        1,
        (0..12).map(f64::from).collect(),
        vec![t; 12],
    )));
    live.poll(&mut nav); // the rebuild starts
    assert!(live.rebuilding());
    live.wait_rebuild();
    for (k, o) in odoms.iter().enumerate().take(9).skip(6) {
        // the navigator goes on meanwhile, on the old correction
        let p = live.pose(k as f64, tup(*o));
        assert!(close3(arr(p), *o, 1e-12));
        update(nav.0.as_mut().unwrap(), k as f64, p, &s, H, true);
    }
    live.poll(&mut nav); // the swap
    assert!(
        !live.rebuilding() && live.applied() == Some((Some(0), 1)) && live.status().contains("corrected")
    );
    let g = nav.0.as_ref().unwrap();
    for (kf, o) in g.keyframes().iter().zip(&odoms[..9]) {
        assert!(close3(
            [kf.pose.x, kf.pose.y, kf.pose.theta],
            compose(t, *o),
            1e-9
        ));
    }
    assert_eq!(g.keyframes().len(), 9);
    let mut full = g.clone();
    full.replay();
    assert_eq!(full.log_odds(), g.log_odds());
    assert!(close3(
        arr(live.pose(9.0, tup(odoms[9]))),
        compose(t, odoms[9]),
        1e-9
    ));
    assert!(logs
        .lock()
        .unwrap()
        .iter()
        .any(|m| m.contains("loop 1 of chunk 0")));
    live.poll(&mut nav); // the same correction again: nothing to do
    assert!(!live.rebuilding());
}

#[test]
fn test_start_takes_the_latest_correction_and_ignores_older_chunks() {
    let sh = shadow();
    let t = [0.5, 0.0, 0.0];
    sh.lock().unwrap().correction = Some(Arc::new(Correction::new(Some(0), 3, vec![0.0, 1.0], vec![t, t])));
    let mut live = Live::new(sh.clone(), quiet());
    live.pose(1.0, (0.0, 0.0, 0.0));
    sh.lock().unwrap().n_chunks = 2; // a handling: chunk 1, current at the next START
    live.start(false);
    assert_eq!(live.pose(2.0, (1.0, 0.0, 0.0)), (1.0, 0.0, 0.0)); // chunk 0's correction is not this chunk's
    let mut nav = GridNav(None);
    live.poll(&mut nav);
    assert_eq!(live.applied(), None); // chunk 0's (older than START): ignored
    sh.lock().unwrap().correction = Some(Arc::new(Correction::new(
        Some(1),
        1,
        vec![2.5, 3.0],
        vec![[0.0, 1.0, 0.0]; 2],
    )));
    live.poll(&mut nav); // chunk 1's, begun after START: taken
    assert!(
        live.applied() == Some((Some(1), 1))
            && close3(arr(live.pose(3.0, (1.0, 0.0, 0.0))), [1.0, 1.0, 0.0], 1e-12)
    );
    live.start(false); // STOP / START in the same chunk: no jump
    assert!(close3(
        arr(live.pose(4.0, (1.0, 0.0, 0.0))),
        [1.0, 1.0, 0.0],
        1e-12
    ));
}

#[test]
fn test_a_start_that_keeps_the_map_keeps_the_correction_its_keyframes_hold() {
    let sh = shadow();
    let mut live = Live::new(sh.clone(), quiet());
    let c1 = Arc::new(Correction::new(
        Some(0),
        1,
        vec![0.0, 1.0],
        vec![[0.0; 3], [0.5, 0.0, 0.1]],
    ));
    sh.lock().unwrap().correction = Some(c1.clone());
    live.poll(&mut GridNav(None)); // applied: the held correction is C1, per frame
    assert!(Arc::ptr_eq(&live.held_correction(), &c1));
    live.start(true);
    assert!(Arc::ptr_eq(&live.held_correction(), &c1) && live.applied() == Some((Some(0), 1)));
    sh.lock().unwrap().correction = Some(Arc::new(Correction::new(
        Some(0),
        2,
        vec![0.0, 1.0],
        vec![[0.0; 3], [0.6, 0.0, 0.1]],
    )));
    live.poll(&mut GridNav(None));
    assert_eq!(live.applied(), Some((Some(0), 2)));
}

/// Distance of each point to the nearest wall segment.
fn wall_distance(p: [f64; 2], walls: &[[f64; 4]]) -> f64 {
    walls
        .iter()
        .map(|w| {
            let (a, e) = ([w[0], w[1]], [w[2] - w[0], w[3] - w[1]]);
            let u =
                (((p[0] - a[0]) * e[0] + (p[1] - a[1]) * e[1]) / (e[0] * e[0] + e[1] * e[1])).clamp(0.0, 1.0);
            (a[0] + u * e[0] - p[0]).hypot(a[1] + u * e[1] - p[1])
        })
        .fold(f64::INFINITY, f64::min)
}

/// Median distance (m) of the grid's obstacle cells to the true walls (odom -> world: the start pose).
fn obstacle_error(g: &OccupancyGrid) -> f64 {
    let (obst, _) = g.masks();
    let n = g.n();
    let walls = world();
    let mut d: Vec<f64> = (0..obst.len())
        .filter(|&k| obst[k])
        .map(|k| {
            let c = g.centre([(k / n) as i64, (k % n) as i64]);
            let w = compose(START, [c[0], c[1], 0.0]);
            wall_distance([w[0], w[1]], &walls)
        })
        .collect();
    d.sort_by(f64::total_cmp);
    let m = d.len();
    if m % 2 == 1 {
        d[m / 2]
    } else {
        (d[m / 2 - 1] + d[m / 2]) / 2.0
    }
}

#[test]
fn test_drift_scenario_the_live_map_is_the_corrected_one() {
    // Twice around the scenario's loop with drifting odometry: the shadow closes loops; the navigator's grid fed
    // through SlamLive ends with every keyframe at the shadow's corrected pose (as an offline batch correction),
    // and its walls nearer the true ones than a grid fed the raw odometry.
    let tmp = tmp_dir("drift-live");
    let seq = scenario(0, 2, None, 0.01, 20000);
    let mut cfg = navette_runtime::config::load(helpers::robot_toml()).unwrap();
    cfg.slam.enabled = true;
    cfg.slam.live = true;
    cfg.slam.maps_dir = tmp.join("maps").display().to_string();
    let o = ShadowOptions {
        run: "run".into(),
        ..Default::default()
    };
    let sh = SlamShadow::new(&cfg, "flat", quiet(), o).unwrap();
    let mut live = Live::new(sh.live_shared(), quiet());
    let mut nav = GridNav(Some(grid(12.0)));
    let mut raw = grid(12.0);
    let (mut job_at, mut swaps) = (0usize, 0usize);
    for i in 0..seq.len() {
        let (t, odom, s) = (seq.t[i], seq.odom[i], seq.scan(i));
        let p = live.pose(t, tup(odom));
        update(nav.0.as_mut().unwrap(), t, p, &s, seq.cam_h[i], false);
        update(&mut raw, t, tup(odom), &s, seq.cam_h[i], false);
        sh.step(StepArgs {
            t,
            odom,
            scan: s,
            cam_h: seq.cam_h[i],
            cam_heading: 0.0,
            gray: None,
            driving: true,
            up_c: None,
            cam_offset: (0.0, 0.0),
            full_look: false,
        })
        .unwrap();
        if live.rebuilding() && i >= job_at + 3 {
            live.wait_rebuild(); // 3 frames taken during each rebuild (the tail)
        }
        let (before, was) = (live.applied(), live.rebuilding());
        live.poll(&mut nav);
        swaps += (live.applied() != before) as usize;
        if live.rebuilding() && (!was || live.applied() != before) {
            job_at = i;
        }
    }
    let last = || {
        let c = sh.live_shared().lock().unwrap().correction.clone().unwrap();
        (c.chunk, c.version)
    };
    while live.rebuilding() || live.applied() != Some(last()) {
        live.wait_rebuild(); // the last one
        live.poll(&mut nav);
    }
    let (accepted, times, poses) = sh.with_core(|c| {
        let fe = &mut c.chunk_mut().fe;
        (fe.stats().accepted, fe.times(), fe.scan_poses())
    });
    assert!(accepted >= 2 && swaps >= 2, "{accepted} {swaps}");
    // every keyframe at the shadow's final corrected pose (keyframes are frames of the chunk here)
    let mut dmax: f64 = 0.0;
    for kf in nav.0.as_ref().unwrap().keyframes() {
        let i = times.partition_point(|&v| v < kf.t); // np.searchsorted, side left
        let p = poses[i];
        dmax = dmax
            .max((kf.pose.x - p[0]).abs())
            .max((kf.pose.y - p[1]).abs())
            .max(wrap(kf.pose.theta - p[2]).abs());
    }
    assert!(dmax < 1e-6, "{dmax}");
    let (e_live, e_raw) = (obstacle_error(nav.0.as_ref().unwrap()), obstacle_error(&raw));
    println!("walls: median error {e_raw:.3} m (odometry) -> {e_live:.3} m (live)");
    assert!(e_live < 0.7 * e_raw);
}
