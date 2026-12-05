"""The SLAM shadow's picture for the status page: is the relocalisation right? The saved home map (light grey) with
the current chunk's walls (orange) placed by its T (map <- odom) and the robot: when the place is right, the
orange walls lie on the grey ones. Only these two layers (no grid, no frontier, no path: the navigator's own
view is the preview next to it). Map frame as the preview's map (runtime.preview.draw_map): x up, y left.

The implementation is navette-runtime's (crates/navette-runtime/src/slam/view.rs, drawn with navette-vision's
cv2-exact primitives), bound in crates/navette-py/src/slamrt/view.rs: OpenCV is not needed.
"""
from navette._core._slam import (  # noqa: F401
    FONT, GOAL, GREY, MARGIN_M, ORANGE, ROBOT, SIZE, TOP, SlamView, fit)
