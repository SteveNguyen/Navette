"""The head ToF (VL53L5CX/L8CX, 8x8 zones, `tofd`'s tof.stream) as an independent check of the camera's floor
geometry (tools/microduck/tof_check.py).

The camera's distances come from reprojection: a mask pixel's ray, the camera pose from the head kinematics, 'up'
from the head IMU and the trunk's height (camera.body_z). The ToF measures range directly. Both sensors sit on
the head, placed by the same kinematics (robot.state.frames), so in one frame:

  - a zone that lands on the floor should be at height 0: checks the vertical chain (kinematics, body_z, up);
  - a zone that hits an obstacle (a wall, a box) should be, along the floor, as far as the camera's scan puts
    that obstacle at the same bearing (Scan.obstacle: where the obstacle meets the floor, from the camera's
    foot): checks the reprojection end to end (lens rays, camera pose, height).

Zone directions are robot.model's tof_beams (sensor frame: x along the optical axis, y left, z up; row-major,
row 0 the top, column 0 the sensor's left); the sensor pose is robot.state.frames.tof.
"""
import math

import numpy as np

VALID_STATUS = (5, 9)  # VL53L5CX target status: 5 valid, 9 valid with a large pulse
FLOOR_TOL_M = 0.08     # a floor zone is within this of the floor plane (room for the errors being looked for) ...
FLOOR_SHORT_M = 0.15   # ... and this short of the obstacle the camera sees in its bearing (not a wall's foot)
OBSTACLE_M = 0.05      # an obstacle zone is at least this high, and not a floor zone


def pose_matrix(pose, qmat):
    """4x4 from robot.state's {pos, quat} (quat scalar first)."""
    T = np.eye(4)
    T[:3, :3] = qmat(pose["quat"])
    T[:3, 3] = pose["pos"]
    return T


def zone_points(frame, beams, T_trunk_tof, axial=False):
    """(n, 3) trunk-frame points of a tof.frame's zones, and (n,) which are valid measurements. axial: the range
    is the distance along the sensor's axis (x), not along each zone's beam (the duck's code and microduck_vslam
    take it along the beam; the DVT's wall tests, 2026-12-04, look axial)."""
    d = np.asarray(frame["distance_mm"], float) * 1e-3
    status = np.asarray(frame["status"])
    beams = np.asarray(beams, float)
    ok = np.isin(status, VALID_STATUS) & (d > 0)
    p = beams * (d / beams[:, 0] if axial else d)[:, None]
    return p @ T_trunk_tof[:3, :3].T + T_trunk_tof[:3, 3], ok


def level_from_camera(p_trunk, T_trunk_cam, up_c, cam_h):
    """Each point's height above the floor (m), its distance along the floor from the camera's foot (m) and its
    bearing (deg, 0 = the camera's forward, positive = left): the frame of navette's Scan."""
    p = (p_trunk - T_trunk_cam[:3, 3]) @ T_trunk_cam[:3, :3]  # camera frame
    up = np.asarray(up_c, float) / np.linalg.norm(up_c)
    fwd = np.array([0.0, 0.0, 1.0]) - up[2] * up
    fwd /= np.linalg.norm(fwd)
    left = np.cross(up, fwd)
    x, y = p @ fwd, p @ left
    return cam_h + p @ up, np.hypot(x, y), np.degrees(np.arctan2(y, x))


def sector(bearing_deg, scan_bearings):
    """Scan sector of a bearing (as navette's FreeSpace bins it: sector 0 starts at -180 deg)."""
    n = len(scan_bearings)
    sd = 360.0 / n
    return int(math.floor((bearing_deg + 180.0) / sd)) % n


def off_axis_deg(beams):
    """Each zone's angle off the sensor's axis (deg)."""
    return np.degrees(np.arccos(np.clip(np.asarray(beams, float)[:, 0], -1, 1)))


def compare(scan, height, r, bearing, ok):
    """Floor zones' heights (m) and their zone indices, and for obstacle zones the camera's obstacle distance in
    their bearing: (m, 4) rows of (bearing deg, ToF distance along the floor m, camera's obstacle distance m,
    zone index). Zones whose
    bearing the camera does not see, or sees no obstacle in, are left out of the obstacle rows.

    A floor zone: near the floor plane and well short of the camera's obstacle in its bearing; a zone at a wall's
    foot (a few cm up the wall, within FLOOR_TOL_M) is neither. The camera only sorts the zones, with margins
    wider than the errors this looks for."""
    cam = np.array([scan.obstacle[sector(b, scan.bearing_deg)] if np.isfinite(b) else np.nan for b in bearing])
    floor = ok & (np.abs(height) < FLOOR_TOL_M) & ~(r > cam - FLOOR_SHORT_M)
    pairs = []
    for i in np.nonzero(ok & ~floor & (height >= OBSTACLE_M))[0]:
        k = sector(bearing[i], scan.bearing_deg)
        if scan.seen[k] and np.isfinite(scan.obstacle[k]):
            pairs.append((bearing[i], r[i], scan.obstacle[k], i))
    return height[floor], np.array(pairs).reshape(-1, 4), np.nonzero(floor)[0]
