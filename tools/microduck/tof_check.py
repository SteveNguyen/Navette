"""Cross-check the camera's floor geometry against the head ToF (navette.robots.microduck.tof). Moves nothing but
the head, which it holds straight ahead ([adapter] head_nav). Run it with the duck standing still, facing a wall
or a box 0.5-1.5 m away, with some floor in front.

    ssh -N -o StreamLocalBindUnlink=yes -L /tmp/duck-robotd.sock:/run/robotd.sock \\
        -L /tmp/duck-mediad.sock:/run/mediad/media.sock -L /tmp/duck-tof.sock:/run/tofd/tof.sock microduck@<duck>
    uv run python tools/microduck/tof_check.py robots/microduck.toml [--seconds 20] [--csv OUT.csv]

Every 2 s, and at the end:
  floor    the ToF zones on the floor: their height above it from the kinematics, the IMU's up and body_z
           (0 if the vertical chain is right; a constant offset: body_z or the mount; a slope with distance: pitch);
  obstacle the ToF zones on the wall or box: the camera's obstacle distance minus the ToF's, along the floor at the
           same bearing (0 if the reprojection is right; growing with distance: a pitch or height error).
"""
import argparse
import collections
import csv
import sys
import time

import numpy as np

from navette import config
from navette.robots.microduck import tof
from navette.robots.microduck.duck import Feed, call, request
from navette.robots.microduck.robot import open_robot, qmat
from navette.runtime.loop import camera_pose, default_up_filter, free_space
from navette.runtime.up import LiveUp

TOF_MAX_DT_S = 0.15  # a ToF frame paired with a camera frame this close in time
OFF_AXIS_BINS = (0.0, 12.0, 20.0, 40.0)  # deg off the ToF's axis: centre, middle ring, outer ring and corners


def summary(heights, pairs):
    out = []
    if len(heights):
        q1, q2, q3 = np.percentile(heights, [25, 50, 75]) * 100
        out.append(f"floor: {len(heights)} zones at {q2:+.1f} cm (quartiles {q1:+.1f} {q3:+.1f})")
    else:
        out.append("floor: no ToF zone on the floor")
    if len(pairs):
        d = (pairs[:, 2] - pairs[:, 1]) * 100
        q1, q2, q3 = np.percentile(d, [25, 50, 75])
        out.append(f"obstacle: {len(pairs)} zones, ToF {np.median(pairs[:, 1]):.2f} m, camera - ToF {q2:+.1f} cm "
                   f"(quartiles {q1:+.1f} {q3:+.1f})")
    else:
        out.append("obstacle: no ToF zone on an obstacle the camera sees")
    return "; ".join(out)


def by_off_axis(heights, floor_zones, pairs, off):
    """The same, per ring of zones off the ToF's axis. A camera error is the same in every ring at a given range;
    a ToF that reports distance along its axis rather than along each beam is short off the axis (0 at the centre,
    ~8 % at the corners), so the numbers would grow outward."""
    lines = []
    for lo, hi in zip(OFF_AXIS_BINS[:-1], OFF_AXIS_BINS[1:]):
        f = heights[(off[floor_zones] >= lo) & (off[floor_zones] < hi)] if len(heights) else heights
        p = pairs[(off[pairs[:, 3].astype(int)] >= lo) & (off[pairs[:, 3].astype(int)] < hi)] if len(pairs) else pairs
        fl = f"floor {np.median(f) * 100:+.1f} cm ({len(f)})" if len(f) else "floor -"
        ob = (f"camera - ToF {np.median(p[:, 2] - p[:, 1]) * 100:+.1f} cm at ToF {np.median(p[:, 1]):.2f} m ({len(p)})"
              if len(p) else "obstacle -")
        lines.append(f"  {lo:2.0f}-{hi:2.0f} deg off axis: {fl}; {ob}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("robot", help="robots/microduck.toml")
    ap.add_argument("--tof-socket", default="/tmp/duck-tof.sock")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--range", choices=["slant", "axial"], default="slant",
                    help="a zone's distance: along its beam (the duck's code) or along the sensor's axis")
    ap.add_argument("--csv", help="every zone of every paired frame (keep it out of git: it is your room)")
    a = ap.parse_args()
    cfg = config.load(a.robot)
    log = lambda m: print(f"[{time.monotonic():.2f}] {m}", flush=True)
    model = call(cfg.adapter["robot_socket"], "robot.model")
    beams = np.asarray(model["tof_beams"], float)
    if len(beams) == 0:
        sys.exit("robot.model has no tof_beams")
    robot = open_robot(cfg, None, use_base=False, log=log)
    camera, imu, state = robot.camera, robot.imu, robot.camera.state
    tof_frames = collections.deque(maxlen=8)
    feed = Feed(a.tof_socket, request("tof.stream"), "tof.frame", tof_frames.append, log, name="tof")
    feed.start()
    fs = free_space(camera)
    up = LiveUp(default_up_filter, cfg.perception.up_g_s, cfg.perception.imu_max_age_s)
    writer, f = None, None
    if a.csv:
        f = open(a.csv, "w", newline="")
        writer = csv.writer(f)
        writer.writerow(["t", "zone", "tof_m", "height_m", "along_floor_m", "bearing_deg", "valid", "cam_obstacle_m",
                         "cam_floor_m", "cam_h"])
    all_h, all_p, all_z, h_2s, p_2s, z_2s = [], [], [], [], [], []
    off = tof.off_axis_deg(beams)
    t_end, t_say = time.monotonic() + a.seconds, time.monotonic() + 2.0
    try:
        while time.monotonic() < t_end:
            frame = camera.read()
            up.add(imu.read())
            if frame is None:
                continue
            up_c = up.up_at(frame.t)
            near = [p for p in list(tof_frames) if p.get("t_ns")
                    and abs(robot.camera.clock.local(p["t_ns"]) - frame.t) < TOF_MAX_DT_S]
            if up_c is None or not near:
                if not near and time.monotonic() > t_say:
                    log(f"no ToF frame ({feed.why or 'none near the camera frames'})")
                    t_say = time.monotonic() + 2.0
                continue
            tf = min(near, key=lambda p: abs(robot.camera.clock.local(p["t_ns"]) - frame.t))
            s = state.at(tf["t_ns"])
            T_tof = tof.pose_matrix(s["frames"]["tof"], qmat)
            T_cam = tof.pose_matrix(s["frames"]["camera"], qmat)
            cam_h, _ = camera_pose(frame.T_base_cam, up_c, cfg.camera.body_z)
            scan = fs.scan(camera.segment(frame), up_c, cam_h)
            pts, ok = tof.zone_points(tf, beams, T_tof, axial=a.range == "axial")
            height, r, bearing = tof.level_from_camera(pts, T_cam, up_c, cam_h)
            hf, pairs, fz = tof.compare(scan, height, r, bearing, ok)
            h_2s.append(hf)
            p_2s.append(pairs)
            z_2s.append(fz)
            if writer is not None:
                d = np.asarray(tf["distance_mm"], float) * 1e-3
                for i in range(len(d)):
                    k = tof.sector(bearing[i], scan.bearing_deg)
                    writer.writerow([f"{frame.t:.3f}", i, f"{d[i]:.3f}", f"{height[i]:.4f}", f"{r[i]:.4f}",
                                     f"{bearing[i]:.2f}", int(ok[i]), f"{scan.obstacle[k]:.4f}",
                                     f"{scan.floor[k]:.4f}", f"{cam_h:.4f}"])
            if time.monotonic() > t_say:
                hs, ps = np.concatenate(h_2s), np.concatenate(p_2s)
                log(f"cam_h {cam_h:.3f} m | " + summary(hs, ps))
                all_h.append(hs)
                all_p.append(ps)
                all_z.append(np.concatenate(z_2s))
                h_2s, p_2s, z_2s, t_say = [], [], [], time.monotonic() + 2.0
    finally:
        feed.stop()
        robot.close()
        if f is not None:
            f.close()
    if all_h:
        hs, ps, zs = np.concatenate(all_h), np.concatenate(all_p), np.concatenate(all_z)
        log("ALL: " + summary(hs, ps))
        print(by_off_axis(hs, zs, ps, off), flush=True)


if __name__ == "__main__":
    main()
