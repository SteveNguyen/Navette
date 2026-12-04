//! Replay of a recorded run through the navigator, on a laptop. Nothing is sent anywhere. Port of
//! `python/navette/runtime/replay.py`; see it for the contract of a recorded robot (its camera returns
//! `CameraError::Eof` after the last frame, its Imu and Base give what the robot had when the last frame read
//! arrived, its Imu may give `g()`: the median |acc| of the whole recording).
//!
//! A robot run's steps.csv is followed (the frames it stepped, a fresh navigator at each START, its v_prev,
//! its head-glance frames into the map only, a teleop run's request). Output folder: steps.csv (STEP_COLS +
//! ATT_COLS). Not ported: live.mp4 (OpenCV drawing, preview.py).

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use crate::config::Config;
use crate::controller::Log;
use crate::interfaces::{CameraError, Frame, Odometry, Robot};
use crate::localization::OdometryLocalization;
use crate::nav_loop::{
    attitude_row, camera_pose, csv_row, ff, finite_odometry, free_space, nav_behaviour, pitch_down_deg,
    step_row, usable_camera_pose, BaseMotion, Nav, NavOut, RunError, ATT_COLS, STEP_COLS,
};
use crate::numpy::median;
use crate::up::{LiveUp, MakeFilter};
use navette_core::scan::Scan;

/// One step of a robot run's steps.csv: (navigator run id, v_prev the robot passed, state, (v_req, w_req),
/// mode or None).
pub type FollowStep = (i64, f64, String, (f64, f64), Option<String>);

/// Rows of a CSV file as Python's csv.DictReader reads them (header -> value; quoted fields, "\r\n" or
/// "\n"). Short rows lack their last keys, as DictReader gives None there.
pub fn read_csv_dicts(text: &str) -> Vec<HashMap<String, String>> {
    let rows = parse_csv(text);
    let Some((header, rest)) = rows.split_first() else {
        return Vec::new();
    };
    rest.iter()
        .filter(|r| !r.is_empty())
        .map(|r| header.iter().cloned().zip(r.iter().cloned()).collect())
        .collect()
}

/// CSV records (Python's csv module, excel dialect).
pub fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let (mut row, mut field) = (Vec::new(), String::new());
    let (mut quoted, mut any) = (false, false);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if quoted {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    quoted = false;
                }
            } else {
                field.push(c);
            }
            continue;
        }
        match c {
            '"' => {
                quoted = true;
                any = true;
            }
            ',' => {
                row.push(std::mem::take(&mut field));
                any = true;
            }
            '\r' => {}
            '\n' => {
                if any || !field.is_empty() {
                    row.push(std::mem::take(&mut field));
                }
                rows.push(std::mem::take(&mut row));
                any = false;
            }
            c => {
                field.push(c);
                any = true;
            }
        }
    }
    if any || !field.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows
}

fn py_float(s: &str) -> Option<f64> {
    match s.trim() {
        "nan" | "NaN" => Some(f64::NAN),
        "inf" => Some(f64::INFINITY),
        "-inf" => Some(f64::NEG_INFINITY),
        t => t.parse().ok(),
    }
}

/// A robot run's steps.csv -> {frame: FollowStep}, or None (not a robot run).
pub fn robot_steps(run_dir: &Path) -> Result<Option<HashMap<i64, FollowStep>>, RunError> {
    let path = run_dir.join("steps.csv");
    if !path.exists() {
        return Ok(None);
    }
    let rows = read_csv_dicts(&std::fs::read_to_string(path)?);
    if rows.is_empty() || !rows[0].contains_key("run") {
        return Ok(None);
    }
    let bad = |what: &str, v: &str| RunError::Setup(format!("steps.csv: bad {what} {v:?}"));
    let mut out = HashMap::new();
    for r in rows {
        let get = |k: &str| r.get(k).map(String::as_str).unwrap_or("");
        let frame: i64 = get("frame").parse().map_err(|_| bad("frame", get("frame")))?;
        let run: i64 = get("run").parse().map_err(|_| bad("run", get("run")))?;
        let v_prev = py_float(get("v_prev")).ok_or_else(|| bad("v_prev", get("v_prev")))?;
        // float(r.get(k) or 0.0): empty or absent -> 0
        let or0 = |k: &str| -> Result<f64, RunError> {
            let v = get(k);
            if v.is_empty() {
                Ok(0.0)
            } else {
                py_float(v).ok_or_else(|| bad(k, v))
            }
        };
        let mode = Some(get("mode").to_owned()).filter(|m| !m.is_empty());
        out.insert(
            frame,
            (
                run,
                v_prev,
                get("state").to_owned(),
                (or0("v_req")?, or0("w_req")?),
                mode,
            ),
        );
    }
    Ok(Some(out))
}

/// The "args" of a run's meta.json (empty if none). A run of the Python prototype says behaviour "v3" for
/// "explore".
pub fn run_args(run_dir: &Path) -> Result<serde_json::Map<String, Value>, RunError> {
    let path = run_dir.join("meta.json");
    if !path.exists() {
        return Ok(Default::default());
    }
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(path)?)
        .map_err(|e| RunError::Setup(format!("meta.json: {e}")))?;
    let mut args = match meta.get("args") {
        Some(Value::Object(m)) => m.clone(),
        _ => Default::default(),
    };
    if args.get("behaviour").and_then(Value::as_str) == Some("v3") {
        args.insert("behaviour".into(), Value::from("explore"));
    }
    Ok(args)
}

/// make_navigator(behaviour, forward_v, odometry) -> a navigator.
pub type ReplayNavigator = Box<dyn FnMut(&str, f64, bool) -> Box<dyn Nav>>;

/// numpy's percentile (linear interpolation) of a non-empty slice.
pub fn percentile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let pos = q / 100.0 * (v.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    let f = pos - lo as f64;
    // numpy's _lerp: a + (b - a) * t, and b - (b - a) * (1 - t) for t >= 0.5
    let (a, b) = (v[lo], v[hi]);
    if f >= 0.5 {
        b - (b - a) * (1.0 - f)
    } else {
        a + (b - a) * f
    }
}

/// Called after each replayed step with (frame, floor, out, cam_h, pitch, nav, pose, scan): Python's
/// live.mp4 frame (the Python bindings render it).
pub type ReplayStep<'a> = dyn FnMut(&Frame, &[bool], &NavOut, f64, f64, &dyn Nav, [f64; 3], &Scan) + 'a;

/// The replay (Python `replay`). Returns the steps.csv rows written.
pub fn replay(
    robot: &mut Robot,
    cfg: &Config,
    run_dir: &Path,
    out_dir: &Path,
    make_navigator: ReplayNavigator,
    make_up_filter: MakeFilter,
    log: &Log,
) -> Result<Vec<Vec<String>>, RunError> {
    replay_with(
        robot,
        cfg,
        run_dir,
        out_dir,
        make_navigator,
        make_up_filter,
        log,
        None,
    )
}

/// [`replay`], `on_step` called after each step (see [`ReplayStep`]).
#[allow(clippy::too_many_arguments)]
pub fn replay_with(
    robot: &mut Robot,
    cfg: &Config,
    run_dir: &Path,
    out_dir: &Path,
    mut make_navigator: ReplayNavigator,
    make_up_filter: MakeFilter,
    log: &Log,
    mut on_step: Option<&mut ReplayStep<'_>>,
) -> Result<Vec<Vec<String>>, RunError> {
    let (args, follow) = (run_args(run_dir)?, robot_steps(run_dir)?);
    std::fs::create_dir_all(out_dir)?;
    let mut fs = free_space(robot.camera.as_ref()).map_err(RunError::Setup)?;
    let behaviour = args
        .get("behaviour")
        .and_then(Value::as_str)
        .map_or_else(|| cfg.behaviour.default.clone(), str::to_owned);
    let forward_v = args
        .get("forward_v")
        .and_then(Value::as_f64)
        .unwrap_or(cfg.behaviour.forward_v);
    // as loop.run (Python: truthiness of args["dry_run"])
    let dry_run = args.get("dry_run").is_some_and(|v| v.as_bool().unwrap_or(false));
    let base = robot.base.clone();
    let odometry = base.is_some() && !dry_run;
    let mut new_nav = |mode: &str| make_navigator(nav_behaviour(mode), forward_v, odometry);
    let mut up = LiveUp::new(
        make_up_filter,
        cfg.perception.up_g_s,
        cfg.perception.imu_max_age_s,
        robot.imu.g(),
    );
    let mut loc = OdometryLocalization::new(cfg.perception.pose_at_capture);
    let mut mode = behaviour.clone();
    let (mut nav, mut run, mut motion) = (new_nav(&mode), 0i64, BaseMotion::default());
    let mut rows: Vec<Vec<String>> = Vec::new();
    let (mut t_first, mut t_prev, mut v_prev): (Option<f64>, Option<f64>, f64) = (None, None, 0.0);
    loop {
        let mut frame = match robot.camera.read() {
            Err(CameraError::Eof) => break,
            Err(e) => return Err(e.into()),
            // (a recorded camera never answers "no frame yet"; skipped if it does)
            Ok(None) => continue,
            Ok(Some(f)) => f,
        };
        let (t, idx) = (frame.t, frame.index);
        t_first.get_or_insert(t);
        up.add(robot.imu.read());
        // no base in the recording: the pose stays at the origin
        let odom = match &base {
            Some(b) => finite_odometry(b.odometry()),
            None => Some(Odometry::new(t, 0.0, 0.0, 0.0, 0.0, 0.0)),
        };
        loc.update(odom.as_ref(), Some(t));
        let mut step: Option<&FollowStep> = None;
        if let Some(f) = &follow {
            // a robot run: the frames it stepped, its navigator per START, its v_prev
            let Some(s) = f.get(&idx) else {
                continue;
            };
            if s.0 != run {
                mode = s.4.clone().unwrap_or_else(|| behaviour.clone());
                (nav, run, t_prev) = (new_nav(&mode), s.0, None);
            }
            v_prev = s.1;
            step = Some(s);
        }
        let (Some(up_c), Some((x, y, th))) = (up.up_at(t), loc.pose()) else {
            continue; // as the robot: no step
        };
        let (cam_h, cam_heading) = camera_pose(&frame.t_base_cam, &up_c, cfg.camera.body_z);
        if !usable_camera_pose(cam_h, cam_heading) {
            continue; // as the robot: no step
        }
        let pose = [x, y, th + cam_heading];
        let c0 = crate::clock::perf_counter();
        let floor = robot.camera.segment(&mut frame)?;
        let c1 = crate::clock::perf_counter();
        let scan = fs.scan(&floor, &up_c, cam_h).map_err(|e| RunError::Setup(e.0))?;
        let c2 = crate::clock::perf_counter();
        if step.is_some_and(|s| s.2 == "GLANCE") {
            // a head-glance frame: map only
            nav.observe(t, pose, &scan, cam_h);
            continue;
        }
        let dt = t_prev.map_or(0.1, |tp| t - tp);
        let (a, v, w) = match &base {
            Some(b) if b.balancing() => motion.update(odom.as_ref(), dt),
            _ => (0.0, 0.0, 0.0),
        };
        if let (true, Some(s)) = (mode == "teleop", step) {
            // the operator's request as the robot's navigator took it
            nav.set_request(s.3 .0, s.3 .1, t);
        }
        let out = nav.step(t, dt, pose, &scan, cam_h, a, v, w, v_prev);
        let c3 = crate::clock::perf_counter();
        (t_prev, v_prev) = (Some(t), out.v); // (a robot run overrides v_prev from its steps.csv)
        let pitch = pitch_down_deg(&up_c);
        let mut row = step_row(
            t - t_first.expect("set"),
            idx,
            pose,
            cam_h,
            pitch,
            &out,
            ((c1 - c0) * 1e3, (c2 - c1) * 1e3, (c3 - c2) * 1e3),
        );
        row.extend(attitude_row(&up_c));
        rows.push(row);
        if let Some(f) = on_step.as_mut() {
            f(&frame, &floor, &out, cam_h, pitch, nav.as_ref(), pose, &scan);
        }
    }
    let mut text = csv_row(&STEP_COLS.iter().chain(ATT_COLS.iter()).collect::<Vec<_>>());
    for r in &rows {
        text.push_str(&csv_row(r));
    }
    std::fs::write(out_dir.join("steps.csv"), text)?;
    let col = |k: &str| {
        STEP_COLS
            .iter()
            .position(|c| *c == k)
            .expect("a STEP_COLS column")
    };
    let values = |k: &str| -> Vec<f64> {
        if rows.is_empty() {
            vec![0.0]
        } else {
            rows.iter()
                .map(|r| py_float(&r[col(k)]).unwrap_or(f64::NAN))
                .collect()
        }
    };
    let h = values("cam_h");
    let (seg, scan_ms, nav_ms) = (values("seg_ms"), values("scan_ms"), values("nav_ms"));
    let name = run_dir
        .file_name()
        .map_or_else(|| run_dir.display().to_string(), |n| n.to_string_lossy().into());
    log(&format!(
        "{name}: {} steps (IMU {}, pose {}), camera height {} m ({}-{}), ms median / p95: seg {} / {}, scan {} / \
         {}, nav {} / {}",
        rows.len(),
        robot.imu.name(),
        if base.is_some() { "odometry" } else { "fixed" },
        ff(median(&h), 3),
        ff(h.iter().copied().fold(f64::INFINITY, f64::min), 3),
        ff(h.iter().copied().fold(f64::NEG_INFINITY, f64::max), 3),
        ff(median(&seg), 1),
        ff(percentile(&seg, 95.0), 1),
        ff(median(&scan_ms), 1),
        ff(percentile(&scan_ms, 95.0), 1),
        ff(median(&nav_ms), 1),
        ff(percentile(&nav_ms, 95.0), 1),
    ));
    Ok(rows)
}
