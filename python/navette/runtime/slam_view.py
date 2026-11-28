"""The SLAM shadow's picture for the status page: is the relocalisation right? The saved home map (light grey) with
the current chunk's walls (orange) placed by its T (map <- odom) and the robot: when the place is right, the
orange walls lie on the grey ones. Only these two layers (no grid, no frontier, no path: the navigator's own
view is the preview next to it). Map frame as the preview's map (runtime.preview.draw_map): x up, y left.
Needs OpenCV."""
import math

import cv2
import numpy as np

SIZE = 480          # px, the longer side
MARGIN_M = 1.0      # around the saved map
GREY = (175, 175, 175)
ORANGE = (0, 130, 255)
ROBOT = (150, 0, 150)
GOAL = (0, 160, 0)
TOP = 40  # px of text above the map


class SlamView:
    """map_points: (N, 2) obstacle points of the saved map (map frame), or empty (a new home: the view follows
    the chunk). The background (white + the map) is drawn once."""

    def __init__(self, map_points):
        self.map_points = np.asarray(map_points, float).reshape(-1, 2)
        self._frame, self._bg = None, None
        if len(self.map_points):
            self._set_frame(self.map_points)

    def _set_frame(self, pts):
        """Extent (x up, y left) of pts + MARGIN_M, the scale, and the background with the saved map."""
        lo, hi = pts.min(0) - MARGIN_M, pts.max(0) + MARGIN_M
        k = SIZE / max(hi[0] - lo[0], hi[1] - lo[1])
        h, w = int(math.ceil((hi[0] - lo[0]) * k)), int(math.ceil((hi[1] - lo[1]) * k))
        self._frame = (lo, hi, k, h, w)
        self._bg = np.full((h + TOP, w, 3), 255, np.uint8)  # TOP px: two text lines on top
        self._dots(self._bg, self.map_points, GREY)

    def frame(self):
        """How a pixel of the picture maps to the map frame (for the page's goal): x = x_max - (row - top) / k,
        y = y_max - col / k; a heading h points along (col, row) = (-sin h, -cos h). None before the first
        picture."""
        if self._frame is None:
            return None
        lo, hi, k, h, w = self._frame
        return {"x_max": float(hi[0]), "y_max": float(hi[1]), "k": float(k), "top": TOP}

    def _px(self, pts):
        """Map points -> (col, row) pixels (row 0 at x max, col 0 at y max), and the mask of those inside."""
        lo, hi, k, h, w = self._frame
        col = ((hi[1] - pts[:, 1]) * k).astype(int)
        row = ((hi[0] - pts[:, 0]) * k).astype(int) + TOP
        ok = (col >= 0) & (col < w - 1) & (row >= TOP) & (row < h + TOP - 1)
        return col, row, ok

    def _arrow(self, img, pose, color, radius):
        """A circle at pose (x, y, heading; map frame) with a line along its heading."""
        col, row, ok = self._px(np.array([pose[:2]], float))
        if ok[0]:
            k = self._frame[2]
            c = (int(col[0]), int(row[0]))
            cv2.circle(img, c, max(4, int(radius * k)), color, 2)
            tip = (int(c[0] - 0.35 * k * math.sin(pose[2])), int(c[1] - 0.35 * k * math.cos(pose[2])))
            cv2.line(img, c, tip, color, 2)

    def _dots(self, img, pts, color):
        """2x2 px dots (vectorised: thousands of points, cheap on the CM4)."""
        if not len(pts):
            return
        col, row, ok = self._px(pts)
        col, row = col[ok], row[ok]
        for dr in (0, 1):
            for dc in (0, 1):
                img[row + dr, col + dc] = color

    def draw(self, chunk_points=None, robot=None, line1="", line2="", goal=None):
        """The picture (BGR): chunk_points ((N, 2), map frame) in orange, robot (x, y, heading) or None, goal
        (x, y, heading) in green or None. The
        frame holds everything: a new home's frames on the chunk (it is the map) every picture; with a saved map,
        the frame grows when the chunk or the robot leaves it (robot test 2026-11-24: a misplaced chunk and the
        robot were drawn off the picture)."""
        pts = [] if chunk_points is None else list(np.asarray(chunk_points, float).reshape(-1, 2))
        pts += [robot[:2]] if robot is not None else []
        pts += [goal[:2]] if goal is not None else []
        if not len(self.map_points):
            self._set_frame(np.asarray(pts or [[0.0, 0.0]], float))
        elif pts:
            pts = np.asarray(pts, float)
            lo, hi = self._frame[:2]
            if (pts.min(0) < lo).any() or (pts.max(0) > hi).any():
                self._set_frame(np.vstack([self.map_points, pts]))
        img = self._bg.copy()
        if chunk_points is not None:
            self._dots(img, np.asarray(chunk_points, float).reshape(-1, 2), ORANGE)
        if goal is not None:
            self._arrow(img, goal, GOAL, 0.1)
        if robot is not None:
            self._arrow(img, robot, ROBOT, 0.13)
        for y, text in ((16, line1), (34, line2)):
            if text:
                cv2.putText(img, fit(text, img.shape[1] - 12), (6, y), cv2.FONT_HERSHEY_SIMPLEX, FONT, (0, 0, 0), 1,
                            cv2.LINE_AA)
        return img


FONT = 0.45


def fit(text, width):
    """text cut (with '...') to fit width px at FONT."""
    if cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, FONT, 1)[0][0] <= width:
        return text
    while len(text) > 1 and cv2.getTextSize(text + "...", cv2.FONT_HERSHEY_SIMPLEX, FONT, 1)[0][0] > width:
        text = text[:-1]
    return text + "..."
