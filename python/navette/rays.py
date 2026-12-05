"""Viewing rays of an OpenCV-calibrated camera: the lens model, kept outside the core (adapter utility).

Needs OpenCV (optional dependency: `navette[opencv]`). Computed once per camera and mask size:

    from navette import FreeSpace
    from navette.rays import mask_rays
    fs = FreeSpace(mask_rays("calib.json"), mask_rays("calib.json", dv=0.5))
"""

from navette._core._rt import MASK_H, MASK_W, mask_rays, pixel_rays  # noqa: F401

# mask_rays(calib_path, w=MASK_W, h=MASK_H, dv=0.0): undistorted viewing rays (h*w, 3), z = 1, of every pixel
#   of a w x h mask resized from the calibrated image. calib_path: json with "image_resolution" [W, H], "K"
#   (3x3) and "D" (OpenCV distortion coefficients). dv: offset in mask pixels from the pixel centre.
# pixel_rays(uv, K, D): undistorted viewing rays (N,3) in the camera frame, z = 1, of pixels uv (N,2).
# Both are the Rust runtime's (crates/navette-runtime src/rays.rs); OpenCV is no longer needed.
