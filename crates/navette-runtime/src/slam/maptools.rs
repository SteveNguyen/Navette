//! Port of the saved-map helpers of runtime/slam_shadow.py: `prior_layers` (a map as a goal's plan prior),
//! `merge` (two maps in one frame), `MapCheck` (a new submap against the saved map), `trim` (old submaps the
//! new ones confirm) and `_lm_moved` (an image's landmarks moved by a pose). The place databases they touch go
//! through the seam of slam/mapstore.rs ([`PlaceEdit`]).
//!
//! numpy's arithmetic is kept where it decides: cells are `np.floor(x / res)` (prior_layers) or
//! `((x - lo) / res).astype(int)` (truncation toward zero), `np.unique(axis=0)` sorts cells lexicographically,
//! `cv2.distanceTransform(img, DIST_L2, 5)` is navette-vision's [`distance_transform_l2_5`] (float32) and its
//! product with a Python float and the comparisons that follow are float32 (NEP 50: the Python float is cast to
//! the array's float32).

use std::collections::{BTreeMap, BTreeSet};

use navette_core::geometry::Point2;
use navette_vision::distance::distance_transform_l2_5;
use serde_json::Value;

use super::frontend::Submap;
use super::mapstore::{PlaceEdit, SavedMap};
use super::reloc::map_layers;
use super::Pose3;
use crate::numpy::cos_sin;

/// A fit's points: one per cell of this size (the submaps' grid resolution); prior_layers' default cell.
pub const CELL_M: f64 = 0.05;
/// prior_layers: a wall cell is an obstacle in more than this fraction of the submaps seeing it.
pub const PRIOR_WALL_FRAC: f64 = 0.5;
/// MapCheck: a new submap disagrees when more than this fraction of its wall points ...
pub const CONSIST_FREE_MAX: f64 = 0.35;
/// ... lie on the saved map's observed floor, farther than this from its walls.
pub const CONSIST_TOL_M: f64 = 0.15;
pub const CONSIST_RES: f64 = 0.05;
/// MapCheck's walls: a cell hit by more than this fraction of the saved submaps seeing it (see slam_shadow.py).
pub const CONSIST_WALL_FRAC: f64 = 0.2;
/// Trimming at save: off (see slam_shadow.py: it wrecked the home map twice in a day).
pub const TRIM: bool = false;
/// trim(): a wall point of an old submap is confirmed within this of the new walls ...
pub const TRIM_WALL_M: f64 = 0.4;
/// ... and the old submap goes when this fraction of its wall points are.
pub const TRIM_FRAC: f64 = 0.7;
/// distance grid resolution (m)
pub const TRIM_DRES: f64 = 0.025;

type Cell = [i64; 2];

/// `np.unique(cells, axis=0, return_counts=True)`: sorted rows (lexicographic, signed) and their counts.
fn unique_counts(cells: impl IntoIterator<Item = Cell>) -> BTreeMap<Cell, usize> {
    let mut m = BTreeMap::new();
    for c in cells {
        *m.entry(c).or_insert(0) += 1;
    }
    m
}

fn floor_cell(p: &Point2, res: f64) -> Cell {
    [(p[0] / res).floor() as i64, (p[1] / res).floor() as i64]
}

/// A saved map as a goal's plan prior: (wall cell centres, observed cell centres), map frame, on a grid of
/// `res`. Per cell, the submaps that observed it and those with an obstacle point in it (each submap counts
/// once); a wall: an obstacle in more than wall_frac of them. Both sorted by cell (np.unique's order).
pub fn prior_layers<'a>(
    submaps: impl IntoIterator<Item = &'a Submap>,
    poses: impl IntoIterator<Item = Pose3>,
    res: f64,
    wall_frac: f64,
) -> (Vec<Point2>, Vec<Point2>) {
    let (mut obs, mut hits) = (Vec::new(), Vec::new());
    for (sm, p) in submaps.into_iter().zip(poses) {
        let (h, o) = map_layers([sm], [p]); // (obstacle points, observed cell centres)
                                            // known: seen or hit
        let known: BTreeSet<Cell> = o.iter().chain(&h).map(|q| floor_cell(q, res)).collect();
        obs.extend(known);
        let hit: BTreeSet<Cell> = h.iter().map(|q| floor_cell(q, res)).collect();
        hits.extend(hit);
    }
    if obs.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let cells = unique_counts(obs);
    let hit_cells = unique_counts(hits);
    let centre = |c: &Cell| [(c[0] as f64 + 0.5) * res, (c[1] as f64 + 0.5) * res];
    // the hit cells are among the observed ones: their observed counts by lookup
    let walls = hit_cells
        .iter()
        .filter(|(c, &n_hit)| n_hit as f64 / cells[*c] as f64 > wall_frac)
        .map(|(c, _)| centre(c))
        .collect();
    (walls, cells.keys().map(centre).collect())
}

/// An image's landmarks (n, 3) (NaN rows: none), or None, moved by the pose T (x, y, heading; z unchanged): from
/// T's frame to the map's; back: from the map's to T's. In float32 as numpy computes it (T's floats and the
/// cos / sin are cast to float32).
pub fn lm_moved(lm: Option<&[[f32; 3]]>, t: Pose3, back: bool) -> Option<Vec<[f32; 3]>> {
    let lm = lm?;
    let (x, y) = (t[0] as f32, t[1] as f32);
    let (c, s) = cos_sin(t[2]);
    let (c, s) = (c as f32, s as f32);
    Some(
        lm.iter()
            .map(|p| {
                if back {
                    let (dx, dy) = (p[0] - x, p[1] - y);
                    [c * dx + s * dy, -s * dx + c * dy, p[2]]
                } else {
                    [x + c * p[0] - s * p[1], y + s * p[0] + c * p[1], p[2]]
                }
            })
            .collect(),
    )
}

/// Two SavedMaps in the same frame -> one (submaps copied and re-indexed, keyframe images appended, meta
/// "runs" concatenated). Places: a new database with a's vocabulary (b's if a has none), a's then b's
/// entries; None if neither has one (Python fails there).
pub fn merge<P: PlaceEdit>(a: &SavedMap<P>, b: &SavedMap<P>) -> SavedMap<P> {
    let mut subs: Vec<Submap> = a.submaps.iter().chain(&b.submaps).cloned().collect();
    for (k, s) in subs.iter_mut().enumerate() {
        s.index = k;
    }
    let db = a.places.as_ref().or(b.places.as_ref()).map(|v| {
        let mut db = v.empty_like();
        for m in [a, b] {
            if let Some(p) = &m.places {
                db.extend_from(p);
            }
        }
        db
    });
    let poses = a.poses.iter().chain(&b.poses).copied().collect();
    let mut meta = match &a.meta {
        Value::Object(o) => o.clone(),
        _ => Default::default(),
    };
    let runs = |m: &Value| match m.get("runs") {
        Some(Value::Array(r)) => r.clone(),
        _ => Vec::new(),
    };
    let mut r = runs(&a.meta);
    r.extend(runs(&b.meta));
    meta.insert("runs".into(), Value::Array(r));
    let mut sub_runs = a.runs_of_submaps();
    sub_runs.extend(b.runs_of_submaps());
    SavedMap {
        submaps: subs,
        poses,
        places: db,
        meta: Value::Object(meta),
        sub_runs: Some(sub_runs),
    }
}

/// A new submap against the saved map (slam_shadow.py `MapCheck`): free_fraction is the fraction of a submap's
/// wall points (map frame) on the saved map's observed floor farther than CONSIST_TOL_M from its walls.
#[derive(Clone, Debug)]
pub struct MapCheck {
    pub empty: bool,
    /// corner of cell [0, 0] (on prior_layers' cell boundaries)
    pub lo: [f64; 2],
    /// cells (rows along x, columns along y)
    pub n: [i64; 2],
    /// m to the nearest saved wall, float32, row-major (n[0] x n[1])
    pub dist: Vec<f32>,
    /// observed cells, row-major
    pub seen: Vec<bool>,
}

/// `((p - lo) / res).astype(int)`: truncation toward zero.
fn trunc_cell(p: &Point2, lo: [f64; 2], res: f64) -> Cell {
    [((p[0] - lo[0]) / res) as i64, ((p[1] - lo[1]) / res) as i64]
}

impl MapCheck {
    pub fn new<P>(saved: &SavedMap<P>) -> Self {
        let (walls, seen) = prior_layers(
            &saved.submaps,
            saved.poses.iter().copied(),
            CONSIST_RES,
            CONSIST_WALL_FRAC,
        );
        if seen.is_empty() {
            return Self {
                empty: true,
                lo: [0.0; 2],
                n: [0; 2],
                dist: Vec::new(),
                seen: Vec::new(),
            };
        }
        let both: Vec<Point2> = walls.iter().chain(&seen).copied().collect();
        let mn = |k: usize| both.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min);
        let mx = |k: usize| both.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max);
        let lo = [0, 1].map(|k| ((mn(k) - 1.0) / CONSIST_RES).floor() * CONSIST_RES);
        let hi = [0, 1].map(|k| mx(k) + 1.0);
        let n = [0, 1].map(|k| ((hi[k] - lo[k]) / CONSIST_RES).ceil() as i64 + 1);
        let (rows, cols) = (n[0] as usize, n[1] as usize);
        let mut img = vec![255u8; rows * cols];
        for w in &walls {
            let ij = trunc_cell(w, lo, CONSIST_RES);
            img[ij[0] as usize * cols + ij[1] as usize] = 0;
        }
        // m to the nearest saved wall (float32 x float32(res))
        let res32 = CONSIST_RES as f32;
        let dist = distance_transform_l2_5(&img, rows, cols)
            .into_iter()
            .map(|d| d * res32)
            .collect();
        let mut seen_g = vec![false; rows * cols];
        for s in &seen {
            let ij = trunc_cell(s, lo, CONSIST_RES);
            seen_g[ij[0] as usize * cols + ij[1] as usize] = true;
        }
        Self {
            empty: false,
            lo,
            n,
            dist,
            seen: seen_g,
        }
    }

    /// The fraction of sm's wall points (at its anchor's map pose) on the saved observed floor, farther than
    /// CONSIST_TOL_M from its walls; 0 in a new area or without points.
    pub fn free_fraction(&self, sm: &Submap, pose: Pose3) -> f64 {
        let (h, _) = map_layers([sm], [pose]);
        if self.empty || h.is_empty() {
            return 0.0;
        }
        let tol = CONSIST_TOL_M as f32;
        let cols = self.n[1] as usize;
        let on_free = h
            .iter()
            .filter(|p| {
                let q = trunc_cell(p, self.lo, CONSIST_RES);
                if q[0] < 0 || q[1] < 0 || q[0] >= self.n[0] || q[1] >= self.n[1] {
                    return false;
                }
                let idx = q[0] as usize * cols + q[1] as usize;
                self.seen[idx] && self.dist[idx] > tol
            })
            .count();
        on_free as f64 / h.len() as f64
    }

    /// m (a chunk as a map at its T: front-end submaps with first / last frames, its images in order) without
    /// the submaps that disagree and the images taken during them (kf_frames: each image's front-end frame).
    /// (m, the kept image indices, the number of submaps dropped); m itself when none disagrees.
    pub fn consistent_part<P: PlaceEdit>(
        &self,
        m: SavedMap<P>,
        kf_frames: &[i64],
    ) -> (SavedMap<P>, Vec<usize>, usize) {
        let bad: Vec<bool> = m
            .submaps
            .iter()
            .zip(&m.poses)
            .map(|(s, &p)| self.free_fraction(s, p) > CONSIST_FREE_MAX)
            .collect();
        let n_img = m.places.as_ref().map_or(0, |p| p.len());
        if !bad.iter().any(|&b| b) {
            return (m, (0..n_img).collect(), 0);
        }
        let spans: Vec<(f64, f64)> = m
            .submaps
            .iter()
            .zip(&bad)
            .filter(|(_, &b)| b)
            .map(|(s, _)| (s.first as f64, s.last.map_or(f64::INFINITY, |l| l as f64)))
            .collect();
        let keep_img: Vec<usize> = (0..n_img)
            .filter(|&j| {
                let f = kf_frames[j] as f64;
                !spans.iter().any(|&(a, b)| a <= f && f <= b)
            })
            .collect();
        let db = m.places.as_ref().map(|src| {
            let mut db = src.empty_like();
            for &j in &keep_img {
                db.push_entry(src, j);
            }
            db
        });
        let keep: Vec<usize> = (0..bad.len()).filter(|&k| !bad[k]).collect();
        let runs = m.runs_of_submaps();
        let n_bad = bad.iter().filter(|&&b| b).count();
        let out = SavedMap {
            submaps: keep.iter().map(|&k| m.submaps[k].clone()).collect(),
            poses: keep.iter().map(|&k| m.poses[k]).collect(),
            places: db,
            meta: m.meta.clone(),
            sub_runs: Some(keep.iter().map(|&k| runs[k].clone()).collect()),
        };
        (out, keep_img, n_bad)
    }
}

/// The indices of old's submaps to keep when new submaps (map frame poses) are merged in: an old submap goes
/// when at least TRIM_FRAC of its wall points lie within TRIM_WALL_M of the new submaps' walls; submaps of the
/// runs in `protect` stay whatever (slam_shadow.py `trim`).
pub fn trim<P>(old: &SavedMap<P>, new_subs: &[Submap], new_poses: &[Pose3], protect: &[&str]) -> Vec<usize> {
    let (walls, _) = map_layers(new_subs, new_poses.iter().copied());
    let runs = old.runs_of_submaps();
    if walls.is_empty() {
        return (0..old.submaps.len()).collect();
    }
    let mn = |k: usize| walls.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min);
    let mx = |k: usize| walls.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max);
    let lo = [0, 1].map(|k| mn(k) - (TRIM_WALL_M + TRIM_DRES));
    let n = [0, 1].map(|k| ((mx(k) + TRIM_WALL_M + TRIM_DRES - lo[k]) / TRIM_DRES).ceil() as i64 + 1);
    let (rows, cols) = (n[0] as usize, n[1] as usize);
    let mut occ = vec![255u8; rows * cols];
    for w in &walls {
        let ij = trunc_cell(w, lo, TRIM_DRES);
        occ[ij[0] as usize * cols + ij[1] as usize] = 0;
    }
    let r32 = TRIM_DRES as f32;
    // m to the nearest new wall cell (float32)
    let dist: Vec<f32> = distance_transform_l2_5(&occ, rows, cols)
        .into_iter()
        .map(|d| d * r32)
        .collect();
    let near_m = TRIM_WALL_M as f32;
    let mut keep = Vec::new();
    for (k, (sm, &p)) in old.submaps.iter().zip(&old.poses).enumerate() {
        let (h, _) = map_layers([sm], [p]);
        if protect.contains(&runs[k].as_str()) || h.is_empty() {
            keep.push(k);
            continue;
        }
        // outside the grid: far from the new walls
        let near = h
            .iter()
            .filter(|q| {
                let q = trunc_cell(q, lo, TRIM_DRES);
                q[0] >= 0
                    && q[1] >= 0
                    && q[0] < n[0]
                    && q[1] < n[1]
                    && dist[q[0] as usize * cols + q[1] as usize] <= near_m
            })
            .count();
        if (near as f64 / h.len() as f64) < TRIM_FRAC {
            keep.push(k);
        }
    }
    keep
}
