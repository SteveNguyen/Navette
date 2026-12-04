//! Port of slam/extract.py: a SLAM [`Sequence`] from a recorded robot run, by replaying it through the same
//! perception as the replay (crate::replay: the adapter's recorded camera / IMU / base, LiveUp, camera_pose,
//! FreeSpace, OdometryLocalization) but without any navigator: what is kept per frame does not depend on a
//! navigator's decisions.
//!
//! Frames kept: as the replay, a robot run's steps.csv decides (only the frames the robot stepped, plus its head
//! glance frames, flagged `glance`); without one, every frame with a pose and an 'up'. No ground truth. Runs are
//! private (CLAUDE.md): write the sequence outside the repository.

use std::path::Path;

use serde_json::json;

use super::data::{Keyframe, Sequence};
use crate::config::Config;
use crate::controller::Log;
use crate::interfaces::{CameraError, Odometry, Robot};
use crate::localization::OdometryLocalization;
use crate::nav_loop::{camera_pose, finite_odometry, free_space, usable_camera_pose, RunError};
use crate::replay::robot_steps;
use crate::up::{LiveUp, MakeFilter};

/// The Sequence of a replayed run (extract.py `extract`). robot: the adapter's recorded robot (its camera
/// returns `CameraError::Eof` after the last frame).
pub fn extract(
    robot: &mut Robot,
    cfg: &Config,
    run_dir: &Path,
    make_up_filter: MakeFilter,
    log: &Log,
) -> Result<Sequence, RunError> {
    let follow = robot_steps(run_dir)?;
    let mut fs = free_space(robot.camera.as_ref()).map_err(RunError::Setup)?;
    let mut up = LiveUp::new(
        make_up_filter,
        cfg.perception.up_g_s,
        cfg.perception.imu_max_age_s,
        robot.imu.g(),
    );
    // extract.py: OdometryLocalization() (the pose of the latest odometry, not interpolated at capture)
    let mut loc = OdometryLocalization::new(false);
    let base = robot.base.clone();
    let (mut frames, mut skipped) = (Vec::<Keyframe>::new(), 0usize);
    loop {
        let mut frame = match robot.camera.read() {
            Err(CameraError::Eof) => break,
            Err(e) => return Err(e.into()),
            Ok(None) => continue,
            Ok(Some(f)) => f,
        };
        let (t, idx) = (frame.t, frame.index);
        up.add(robot.imu.read()); // every frame, stepped or not: the attitude filter needs all samples
        let odom = match &base {
            Some(b) => finite_odometry(b.odometry()),
            None => Some(Odometry::new(t, 0.0, 0.0, 0.0, 0.0, 0.0)),
        };
        loc.update(odom.as_ref(), None);
        let step = match &follow {
            Some(f) => match f.get(&idx) {
                Some(s) => Some(s),
                None => continue,
            },
            None => None,
        };
        let (Some(up_c), Some((x, y, th))) = (up.up_at(t), loc.pose()) else {
            skipped += 1; // the robot took no step either
            continue;
        };
        let (cam_h, cam_heading) = camera_pose(&frame.t_base_cam, &up_c, cfg.camera.body_z);
        if !usable_camera_pose(cam_h, cam_heading) {
            skipped += 1;
            continue;
        }
        let floor = robot.camera.segment(&mut frame)?;
        let scan = fs.scan(&floor, &up_c, cam_h).map_err(|e| RunError::Setup(e.0))?;
        frames.push(Keyframe {
            t,
            odom: [x, y, th],
            scan,
            cam_h,
            cam_heading,
            gt: None,
            glance: step.is_some_and(|s| s.2 == "GLANCE"),
        });
    }
    let name = run_name(run_dir);
    log(&format!(
        "{name}: {} frames ({} glance), {skipped} skipped (no 'up' / pose / camera pose), pose {}",
        frames.len(),
        frames.iter().filter(|f| f.glance).count(),
        if base.is_some() {
            "odometry"
        } else {
            "fixed (no base in the recording)"
        }
    ));
    let meta = json!({
        "source": "navette.slam.extract",
        "run": name,
        "robot_steps": follow.is_some(),
        "base": base.is_some(),
        "imu": robot.imu.name(),
    });
    Sequence::from_keyframes(&frames, Some(meta)).map_err(RunError::Setup)
}

/// os.path.basename(os.path.normpath(run_dir)).
fn run_name(run_dir: &Path) -> String {
    run_dir
        .components()
        .next_back()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .unwrap_or_default()
}
