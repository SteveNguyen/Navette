"""Replay of a recorded run through the navigator, on a laptop. Nothing is sent anywhere.

The adapter gives the recording back as a Robot (its open_replay): the same Camera / Imu / Base contract,
read from the run folder instead of the devices. A recorded robot differs from a live one in three ways:
  - Camera.read() returns the frames one after the other without waiting and raises EOFError after the last;
  - Imu.read() and Base.odometry() give what the robot had when the last frame read arrived;
  - its Imu may have an attribute `g`: the median |acc| of the whole recording (else it is measured on the
    first perception.up_g_s of samples, as on the robot).

A robot run's steps.csv is followed: only the frames it stepped, a fresh navigator at each START (its `run`
column), its v_prev (the command actually sent), its head-glance frames into the map only, and in a teleop run
its request (v_req, w_req: the operator's, as the robot's navigator took it). Without one, every frame is
stepped and v_prev is the previous step's output (a teleop run then gets no request: (0, 0)). Behaviour, forward speed and dry run come from the
run's meta.json ("args"), else from the arguments.

Output folder: steps.csv (STEP_COLS + ATT_COLS; timings are this machine's) and, with OpenCV and frames that
carry a picture, live.mp4 (camera with the drivable floor | map). The robot's steps.csv is read by column name:
runs recorded before a column existed (ATT_COLS, older LIVE_COLS) replay as well.
"""
# The replay is the Rust runtime's (crates/navette-runtime src/replay.rs, bound in navette._core._rt); the
# live.mp4 is drawn here (OpenCV) from its per-step callback.
import os

from navette._core import _rt
from navette._core._rt import robot_steps, run_args  # noqa: F401
from navette.runtime.loop import (ATT_COLS, STEP_COLS, BaseMotion, attitude_row, camera_pose,  # noqa: F401
                                  finite_odometry, free_space, nav_behaviour, pitch_down_deg, step_row,
                                  usable_camera_pose)


def replay(robot, cfg, run_dir, out_dir, make_navigator, make_up_filter, log=print, video=True):
    """make_navigator(behaviour, forward_v, odometry) -> navigator. video=False: no live.mp4 (much faster).
    Returns the steps.csv rows written."""
    vid = _Video(out_dir, video)
    try:
        return _rt.replay(robot, cfg, run_dir, out_dir, make_navigator, make_up_filter, log,
                          vid.write if vid.preview is not None else None)
    finally:
        vid.close()


class _Video:
    """live.mp4 of the replay, if wanted, OpenCV is installed and the frames carry a picture."""

    def __init__(self, out_dir, wanted=True):
        self.path, self.vw, self.preview = os.path.join(out_dir, "live.mp4"), None, None
        if wanted:
            try:
                from navette.runtime import preview
            except ImportError:
                preview = None
            self.preview = preview

    def write(self, frame, floor, out, cam_h, pitch, nav, pose, scan):
        if self.preview is None or frame.image is None:
            return
        import cv2

        img = self.preview.view(frame.image, floor, frame.under, out, cam_h, pitch, nav, pose, scan)
        if self.vw is None:
            self.vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (img.shape[1], img.shape[0]))
        self.vw.write(img)

    def close(self):
        if self.vw is not None:
            self.vw.release()
