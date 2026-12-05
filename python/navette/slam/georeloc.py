"""Relocalisation by XFeat matches (navette.slam.xfeat) of a look's views against the map's keyframe images
(docs/SLAM.md). Two solvers (GeoParams.solver):

- "pnp" (default; relocalise_pnp): the map images' XFeat points triangulated into 3D landmarks at map save
  (build_landmarks, from the images' metric poses); each view's pose by planar PnP against the landmarks of its
  best matched map images; the look's anchor where >= pnp_min_views views agree. Needs a map with landmarks and
  views with their camera attitude. Offline (52 afternoon looks, a morning map, 2026-11-27): 28 right / 0 wrong /
  0 false, median 0.30 m.
- "snap" (the fallback for a map without landmarks or views without attitude): per view, the relative pose to
  its best matched map image (planar_pose: the planar essential matrix in LEVEL camera coordinates, by RANSAC,
  refined; rejected on one plane (h_max) or a free rotation not a yaw (tilt_max)) gives the anchor's heading; the
  anchor is put AT that map image (solve_snap), where >= min_views views agree. Offline: 26 right / 2 wrong,
  median 0.54 m (the views' distance to the map images).

Why not the ORB votes (places.relocalise_views): they put the robot at the matched image's pose too, and their
check (a fundamental matrix) accepts almost anything when the matches lie in one thin band of the image, as here
(the camera looks down): offline 8 placed. A "rays" solver (the anchor where the relative poses' directions
meet) was dropped: those directions are noise on real images (8 right / 4 wrong).

Candidates of a view, both solvers: the map images most similar by ORB words (top orb_top: PlaceDB.retrieve),
ranked by their XFeat mutual nearest-neighbour count (>= min_matches).

The implementation is navette-runtime's (crates/navette-runtime/src/slam/georeloc.rs), bound in
crates/navette-py/src/slamrt/georeloc.rs.
"""
from navette._core._slam import (  # noqa: F401
    GeoParams, build_landmarks, camera_centre, homography_share, landmark_pairs, level_points,
    level_points_att, level_rotation, planar_e, planar_fit, planar_pnp, planar_pose, planar_ransac,
    refine_planar, relocalise_geo, relocalise_pnp, sampson, solve_snap, tilt_deg, view_pnp, view_rays, wrap,
)
from navette._core._slam import PlaceResult, mutual_matches  # noqa: F401, E402  (names the Python module imported)
