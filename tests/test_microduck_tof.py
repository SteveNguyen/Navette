"""The ToF cross-check (navette.robots.microduck.tof) on a synthetic room: the DVT's camera and an 8x8 ToF on the
head, a floor and a wall, both sensors' data ray-cast from the same geometry. Right geometry: the floor zones sit
at height 0 and the camera's obstacle distance matches the ToF's. A wrong trunk height or a wrong 'up' shows."""
import math

import numpy as np
import pytest

from navette import FreeSpace
from navette.robots.microduck import lens, tof
from test_microduck import CAM_POS, CV_IN_HEAD, DVT, H, PITCH_DOWN, W, rot_y

BODY_Z = 0.119
WALL_X = 1.0  # the wall's plane, trunk frame
TOF_POS = np.array([0.07, 0.0, 0.11])
FOV = math.radians(45)


def beams():
    """8x8 unit directions, sensor frame (x optical axis, y left, z up), row 0 the top, column 0 the left."""
    c = (np.arange(8) + 0.5) / 8 - 0.5
    out = []
    for el in -c * FOV:  # row 0: top
        for az in -c * FOV:  # column 0: left
            v = np.array([1.0, math.tan(az), math.tan(el)])
            out.append(v / np.linalg.norm(v))
    return np.array(out)


def hit(origin, dirs):
    """Distance along each direction to the floor or the wall, whichever first; and whether it is the floor."""
    dz, dx = dirs[:, 2], dirs[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = np.where(dz < 0, (-BODY_Z - origin[2]) / dz, np.inf)
        t_wall = np.where(dx > 0, (WALL_X - origin[0]) / dx, np.inf)
    return np.minimum(t_floor, t_wall), t_floor < t_wall


def world(pitch_down=PITCH_DOWN):
    R_cam = rot_y(pitch_down) @ CV_IN_HEAD
    T_cam = np.eye(4)
    T_cam[:3, :3], T_cam[:3, 3] = R_cam, CAM_POS
    T_tof = np.eye(4)
    T_tof[:3, :3], T_tof[:3, 3] = rot_y(pitch_down), TOF_POS
    rays = lens.mask_rays(DVT, W, H)
    t, floor = hit(np.array(CAM_POS), rays @ R_cam.T)
    mask = (floor & np.isfinite(t)).reshape(H, W)
    b = beams()
    d, _ = hit(TOF_POS, b @ T_tof[:3, :3].T)
    frame = {"distance_mm": np.round(d * 1000).astype(int).tolist(), "status": [5] * 64}
    return T_cam, T_tof, rays, mask, b, frame


def check(T_cam, T_tof, rays, mask, b, frame, up_c, cam_h):
    fs = FreeSpace(rays, lens.mask_rays(DVT, W, H, 0.5), (H, W))
    scan = fs.scan(mask, up_c, cam_h)
    pts, ok = tof.zone_points(frame, b, T_tof)
    height, r, bearing = tof.level_from_camera(pts, T_cam, up_c, cam_h)
    heights, pairs, _ = tof.compare(scan, height, r, bearing, ok)
    return heights, pairs


def true_up(T_cam):
    return T_cam[:3, :3].T @ np.array([0.0, 0.0, 1.0])


def test_with_the_right_geometry_the_tof_and_the_camera_agree():
    T_cam, T_tof, rays, mask, b, frame = world()
    assert mask.any() and not mask.all()
    heights, pairs = check(T_cam, T_tof, rays, mask, b, frame, true_up(T_cam), BODY_Z + CAM_POS[2])
    assert len(heights) >= 10 and len(pairs) >= 8, (len(heights), len(pairs))
    assert np.abs(heights).max() < 0.003, "floor zones on the floor (mm rounding)"
    assert np.median(pairs[:, 1]) == pytest.approx(WALL_X - CAM_POS[0], abs=0.05), "the ToF sees the wall"
    diff = pairs[:, 2] - pairs[:, 1]
    assert abs(np.median(diff)) < 0.03, diff  # a mask pixel is ~2 cm of floor at 1 m


def test_a_wrong_trunk_height_shows_on_the_floor_zones():
    T_cam, T_tof, rays, mask, b, frame = world()
    heights, pairs = check(T_cam, T_tof, rays, mask, b, frame, true_up(T_cam), BODY_Z + 0.03 + CAM_POS[2])
    assert np.median(heights) == pytest.approx(0.03, abs=0.005)
    assert np.median(pairs[:, 2] - pairs[:, 1]) > 0.06, "and the camera puts the wall farther"


def test_a_wrong_up_shows_on_the_obstacle_distance():
    T_cam, T_tof, rays, mask, b, frame = world()
    up_wrong = rot_y(math.radians(2)).T @ np.array([0, 0, 1.0])  # the IMU's up 2 deg off in pitch
    up_c = T_cam[:3, :3].T @ up_wrong
    heights, pairs = check(T_cam, T_tof, rays, mask, b, frame, up_c, BODY_Z + CAM_POS[2])
    assert abs(np.median(pairs[:, 2] - pairs[:, 1])) > 0.08, "~15 cm at 1 m for 2 deg"
    assert np.ptp(heights) > 0.005, "floor zones slope with distance"


def test_invalid_zones_are_left_out():
    T_cam, T_tof, rays, mask, b, frame = world()
    frame["status"] = [255] * 32 + [5] * 32
    pts, ok = tof.zone_points(frame, b, T_tof)
    assert ok.sum() == 32 and not ok[:32].any()


def test_sectors_follow_free_space():
    fs = FreeSpace(lens.mask_rays(DVT, W, H), lens.mask_rays(DVT, W, H, 0.5), (H, W))
    scan = fs.scan(np.ones((H, W), bool), np.array([0, -1.0, 0]), 0.24)
    for k in range(0, len(scan.bearing_deg), 7):
        assert tof.sector(scan.bearing_deg[k], scan.bearing_deg) == k


def test_an_axial_range_read_as_slant_is_short_off_axis_and_the_switch_reads_it_right():
    T_cam, T_tof, rays, mask, b, frame = world()
    axial = dict(frame, distance_mm=np.round(np.array(frame["distance_mm"]) * b[:, 0]).astype(int).tolist())
    p_true, _ = tof.zone_points(frame, b, T_tof)
    p_slant, _ = tof.zone_points(axial, b, T_tof)
    p_axial, _ = tof.zone_points(axial, b, T_tof, axial=True)
    off = tof.off_axis_deg(b)
    err = np.linalg.norm(p_slant - p_true, axis=1)
    assert err[off > 20].mean() > 3 * err[off < 12].mean(), "short off the axis"
    assert np.abs(p_axial - p_true).max() < 0.003


def test_a_camera_pitched_further_down_shows_and_camera_pitch_deg_corrects_it():
    from navette.robots.microduck.robot import camera_tilt

    T_cam, T_tof, rays, mask, b, frame = world()
    T_true = T_cam.copy()
    T_true[:3, :3] = T_cam[:3, :3] @ camera_tilt(0.8)  # the module looks 0.8 deg further down than modelled
    t, floor = hit(T_true[:3, 3], rays @ T_true[:3, :3].T)
    mask = (floor & np.isfinite(t)).reshape(H, W)
    cam_h = BODY_Z + CAM_POS[2]
    _, pairs = check(T_cam, T_tof, rays, mask, b, frame, true_up(T_cam), cam_h)
    assert np.median(pairs[:, 2] - pairs[:, 1]) > 0.04, "the camera puts the wall farther (~6 cm at 1 m)"
    _, pairs = check(T_true, T_tof, rays, mask, b, frame, true_up(T_true), cam_h)
    assert abs(np.median(pairs[:, 2] - pairs[:, 1])) < 0.03
