//! Frontier exploration planner (Yamauchi 1997) on the occupancy grid.
//!
//! Every plan:
//! 1. FRONTIERS  free cells with an unknown 4-neighbour, grouped 8-connected; groups shorter than
//!    `min_frontier_m` are dropped (no gap the robot could use or see through). Frontier cells within `blind`
//!    of the robot are ignored: the camera cannot see them from here (closest visible floor ~0.47 m). Unknown
//!    holes smaller than `min_unknown_m2` inside the mapped floor (weak evidence) make no frontier.
//! 2. COSTS      one Dijkstra from the robot over traversable cells gives the path cost to every frontier at
//!    once (A* would need one search per candidate). Traversable: known free and at least `clear` from any
//!    obstacle cell, plus the disk of radius `blind` around the robot (the floor right around it is never in
//!    view) minus the sectors where the current scan has an obstacle filling the image bottom. Cost per metre
//!    1 + soft_k near obstacles (fading over soft_m): paths keep off walls.
//! 3. TARGET     the cheapest reachable frontier cell: path cost + turn_k x the turn toward it (nearest
//!    first, preferring what is ahead). The robot commits to its target while it is still a frontier
//!    (keep_ratio 0; else a new one must cost < keep_ratio of it): each new view shifts the frontier a little,
//!    and re-choosing the nearest every second made the robot swing back and forth. A target still a frontier
//!    after target_timeout_s, or one the robot gets blocked on, is banned for ban_s (ban_r around it); if only
//!    banned frontiers are left, the oldest ban is lifted.
//! 4. FOLLOW     the goal heading for the arc controller is the path point `lookahead` ahead.
//! 5. LOOK AGAIN (only with `look_again_m` > 0) no reachable frontier: the target is a viewpoint near an
//!    unreachable one instead of "done", where the behaviour turns a full circle; each viewpoint once
//!    ([`FrontierPlanner::choose_viewpoint`]).
//!
//! Frames: poses, path, target and frontier points are in the fixed frame. The planner works on the window
//! of the grid holding the known cells and the robot, row-major (h, w): index i along fixed x, j along y.
//!
//! Numerics follow the Python prototype (numpy, scipy.ndimage, scipy.sparse.csgraph), so that its plans are
//! reproduced cell for cell: same distance transform, same edge weights and sums, and the same order of
//! equal-cost choices (see [`dijkstra`] and the selection in [`FrontierPlanner::plan`]).

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f64::consts::SQRT_2;

use crate::geometry::{wrap_angle, Point2, Pose2};
use crate::occupancy_grid::{OccupancyGrid, PRIOR_NONE, PRIOR_WALL};
use crate::params::{self, ParamError};

/// Predecessor of a cell [`dijkstra`] did not reach, and of the start.
pub const NO_PRED: u32 = u32::MAX;

/// A frontier cell within this distance (m) of the current target is the same frontier: the target is kept
/// while one remains.
const SAME_TARGET_M: f64 = 0.3;

/// near_timeout_s counts only while the target is within this of the robot's heading (deg): about the camera's
/// half field of view, so the camera looks at it.
const NEAR_FACING_DEG: f64 = 35.0;
/// Planner parameters. The defaults are the ones tuned on Reachy Mini.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrontierParams {
    /// Distance (m) paths keep from obstacle cells: robot radius + margin.
    pub clear: f64,
    /// Width (m) beyond `clear` where cells cost more.
    pub soft_m: f64,
    /// Extra cost per metre right at `clear` (fades to 0 over `soft_m`).
    pub soft_k: f64,
    /// Radius (m) of the disk around the robot the camera cannot see.
    pub blind: f64,
    /// Frontier groups shorter than this (m) are dropped.
    pub min_frontier_m: f64,
    /// Unknown holes smaller than this (m^2) are no frontier.
    pub min_unknown_m2: f64,
    /// Metres of path cost per radian the robot must turn toward the frontier.
    pub turn_k: f64,
    /// Time between plans (s).
    pub replan_s: f64,
    /// The goal heading points at the path point this far ahead (m).
    pub lookahead: f64,
    /// Switch target only if the new one costs < keep_ratio x the current: 0 = commit until it is seen (no
    /// longer a frontier), unreachable or timed out.
    pub keep_ratio: f64,
    /// A target not reached after this long (s) is banned.
    pub target_timeout_s: f64,
    /// Duration of a ban (s).
    pub ban_s: f64,
    /// Radius of a ban (m); also how far the target may move and still be the same target.
    pub ban_r: f64,
    /// A frontier cell's cost is divided by 1 + gain_k x the length (m) of its frontier group: a wide opening
    /// beats a sliver at the same distance (0: nearest first). Robot 1, 2026-11-29: the open living-room door
    /// (a 1.8 m group, path 1.7-4.2 m) lost every time to the kitchen's corner slivers just ahead.
    pub gain_k: f64,
    /// Once the robot has come within near_m of its target, the target is banned after near_timeout_s more if
    /// still a frontier (0: off): a frontier the camera cannot see from there (in the blind disk, behind a corner)
    /// no longer holds the robot for target_timeout_s. Robot 1, 2026-11-29: one held it 30 s, turning back and
    /// forth.
    pub near_m: f64,
    pub near_timeout_s: f64,
    /// A frontier banned this many times (within ban_r) is given up for good (0: never; bans only expire). Robot
    /// 1, 2026-11-29: with only banned frontiers left the planner retried the oldest at once, and two unreachable
    /// doorway targets alternated every target_timeout_s, the robot turning between them.
    pub give_up_bans: u32,
}

impl Default for FrontierParams {
    fn default() -> Self {
        Self {
            clear: 0.18,
            soft_m: 0.3,
            soft_k: 3.0,
            blind: 0.5,
            min_frontier_m: 0.25,
            min_unknown_m2: 0.1,
            turn_k: 0.5,
            replan_s: 1.0,
            lookahead: 0.6,
            keep_ratio: 0.0,
            target_timeout_s: 30.0,
            ban_s: 60.0,
            ban_r: 0.5,
            gain_k: 0.0,
            near_m: 0.0,
            near_timeout_s: 0.0,
            give_up_bans: 0,
        }
    }
}

impl FrontierParams {
    /// Every value finite (a NaN compared with a timer or a distance silently disables the check);
    /// soft_m and target_timeout_s > 0; the others >= 0.
    pub fn validate(&self) -> Result<(), ParamError> {
        params::positive("FrontierParams.soft_m", self.soft_m)?;
        params::positive("FrontierParams.target_timeout_s", self.target_timeout_s)?;
        for (name, value) in [
            ("clear", self.clear),
            ("soft_k", self.soft_k),
            ("blind", self.blind),
            ("min_frontier_m", self.min_frontier_m),
            ("min_unknown_m2", self.min_unknown_m2),
            ("turn_k", self.turn_k),
            ("replan_s", self.replan_s),
            ("lookahead", self.lookahead),
            ("keep_ratio", self.keep_ratio),
            ("ban_s", self.ban_s),
            ("ban_r", self.ban_r),
            ("gain_k", self.gain_k),
            ("near_m", self.near_m),
            ("near_timeout_s", self.near_timeout_s),
        ] {
            params::non_negative(&format!("FrontierParams.{name}"), value)?;
        }
        Ok(())
    }
}

/// The 8 neighbours (di, dj, diagonal) of a cell.
const NEIGHBOURS: [(isize, isize, bool); 8] = [
    (-1, -1, true),
    (-1, 0, false),
    (-1, 1, true),
    (0, -1, false),
    (0, 1, false),
    (1, -1, true),
    (1, 0, false),
    (1, 1, true),
];

/// Row-major index of the neighbour (di, dj) of cell `c` in an (h, w) grid; None outside.
#[inline]
fn neighbour(c: usize, h: usize, w: usize, di: isize, dj: isize) -> Option<usize> {
    let i = (c / w).checked_add_signed(di).filter(|&i| i < h)?;
    let j = (c % w).checked_add_signed(dj).filter(|&j| j < w)?;
    Some(i * w + j)
}

/// Clear the connected groups of `mask` (h, w) with fewer than `min_size` cells. Groups are 8-connected if
/// `diagonal`, else 4-connected.
fn remove_small_groups(mask: &mut [bool], h: usize, w: usize, diagonal: bool, min_size: usize) {
    let mut visited = vec![false; mask.len()];
    let mut group = Vec::new(); // cells of the current group, in the order the flood fill found them
    for seed in 0..mask.len() {
        if !mask[seed] || visited[seed] {
            continue;
        }
        group.clear();
        group.push(seed);
        visited[seed] = true;
        let mut next = 0; // first cell of the group whose neighbours are still to visit
        while next < group.len() {
            let c = group[next];
            next += 1;
            for &(di, dj, diag) in &NEIGHBOURS {
                if diag && !diagonal {
                    continue;
                }
                if let Some(nb) = neighbour(c, h, w, di, dj) {
                    if mask[nb] && !visited[nb] {
                        visited[nb] = true;
                        group.push(nb);
                    }
                }
            }
        }
        if group.len() < min_size {
            for &c in &group {
                mask[c] = false;
            }
        }
    }
}

/// For each cell of `mask` (h, w), the number of cells of its 8-connected group (0 outside the mask).
fn group_sizes(mask: &[bool], h: usize, w: usize) -> Vec<usize> {
    let mut size = vec![0; mask.len()];
    let mut visited = vec![false; mask.len()];
    let mut group = Vec::new();
    for seed in 0..mask.len() {
        if !mask[seed] || visited[seed] {
            continue;
        }
        group.clear();
        group.push(seed);
        visited[seed] = true;
        let mut next = 0;
        while next < group.len() {
            let c = group[next];
            next += 1;
            for &(di, dj, _) in &NEIGHBOURS {
                if let Some(nb) = neighbour(c, h, w, di, dj) {
                    if mask[nb] && !visited[nb] {
                        visited[nb] = true;
                        group.push(nb);
                    }
                }
            }
        }
        for &c in &group {
            size[c] = group.len();
        }
    }
    size
}

/// Frontier cells of an (h, w) grid: free cells with an unknown (neither obstacle nor free) 4-neighbour,
/// without the 8-connected groups smaller than `min_cells`. Unknown blobs (4-connected) smaller than
/// `min_unknown_cells`, holes left inside the mapped floor by weak evidence, make no frontier.
pub fn frontier_cells(
    obst: &[bool],
    free: &[bool],
    h: usize,
    w: usize,
    min_cells: usize,
    min_unknown_cells: usize,
) -> Vec<bool> {
    let mut unknown: Vec<bool> = obst.iter().zip(free).map(|(&o, &f)| !o && !f).collect();
    if min_unknown_cells > 0 {
        remove_small_groups(&mut unknown, h, w, false, min_unknown_cells);
    }
    let touches_unknown = |c: usize| {
        NEIGHBOURS
            .iter()
            .filter(|n| !n.2)
            .any(|&(di, dj, _)| neighbour(c, h, w, di, dj).is_some_and(|nb| unknown[nb]))
    };
    let mut frontier: Vec<bool> = (0..h * w).map(|c| free[c] && touches_unknown(c)).collect();
    remove_small_groups(&mut frontier, h, w, true, min_cells);
    frontier
}

/// Exact Euclidean distance (in cells) from every cell of an (h, w) grid to the nearest `obst` cell; 0 on
/// obstacle cells. The values of scipy.ndimage.distance_transform_edt(~obst): the square root of an integer.
/// Without any obstacle cell, the distance to cell (-1, 0), as scipy gives: an arbitrary but fixed choice
/// (the planner then sees the first rows as close to an obstacle; it only lasts until the map holds one).
///
/// Two passes (Meijster et al. 2000), integers only: the distance to the nearest obstacle along i in each
/// column, then for each row the lower envelope of the parabolas (j - u)^2 + g(u)^2 of its columns u.
pub fn distance_transform(obst: &[bool], h: usize, w: usize) -> Vec<f64> {
    const NONE: i64 = i64::MAX; // no obstacle in the column
    if !obst.iter().any(|&o| o) {
        return (0..h * w)
            .map(|c| (((c / w + 1).pow(2) + (c % w).pow(2)) as f64).sqrt())
            .collect();
    }
    // g[i * w + j]: distance along i from (i, j) to the nearest obstacle of column j
    let mut g = vec![NONE; h * w];
    for j in 0..w {
        let mut last = None; // nearest obstacle row at or before i
        for i in 0..h {
            if obst[i * w + j] {
                last = Some(i);
            }
            if let Some(l) = last {
                g[i * w + j] = (i - l) as i64;
            }
        }
        let mut last = None; // nearest obstacle row at or after i
        for i in (0..h).rev() {
            if obst[i * w + j] {
                last = Some(i);
            }
            if let Some(l) = last {
                g[i * w + j] = g[i * w + j].min((l - i) as i64);
            }
        }
    }
    let mut d = vec![0.0; h * w];
    // s[q]: column of the q-th parabola of the envelope, the lowest one from column t[q] on
    let (mut s, mut t) = (vec![0i64; w], vec![0i64; w]);
    for i in 0..h {
        let g = &g[i * w..(i + 1) * w];
        // squared distance from column x through the parabola of column u
        let f = |x: i64, u: i64| (x - u) * (x - u) + g[u as usize] * g[u as usize];
        let mut q: isize = -1;
        for u in (0..w as i64).filter(|&u| g[u as usize] != NONE) {
            while q >= 0 && f(t[q as usize], s[q as usize]) > f(t[q as usize], u) {
                q -= 1;
            }
            if q < 0 {
                q = 0;
                s[0] = u;
                t[0] = 0;
            } else {
                // last column where the parabola of s[q] is not above u's
                let v = s[q as usize];
                let (gu, gv) = (g[u as usize], g[v as usize]);
                let sep = (u * u - v * v + gu * gu - gv * gv).div_euclid(2 * (u - v));
                if sep + 1 < w as i64 {
                    q += 1;
                    s[q as usize] = u;
                    t[q as usize] = sep + 1;
                }
            }
        }
        // some column holds an obstacle, so the envelope is not empty and ends at q = 0, t[0] = 0
        for x in (0..w as i64).rev() {
            d[i * w + x as usize] = (f(x, s[q as usize]) as f64).sqrt();
            if x == t[q as usize] {
                q -= 1;
            }
        }
    }
    d
}

/// A cell waiting in [`dijkstra`]'s queue. Ordered so that the heap gives the smallest cost first and, among
/// equal costs, the largest cell index: the order of scipy's queue of (-cost, index) pairs.
struct Queued {
    cost: f64,
    cell: u32,
}

impl Ord for Queued {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.total_cmp(&self.cost).then(self.cell.cmp(&other.cell))
    }
}

impl PartialOrd for Queued {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Queued {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Queued {}

/// Cheapest path cost from `start` to every cell of an (h, w) grid, moving between 8-neighbours that are
/// both traversable, and each cell's predecessor on that path ([`NO_PRED`] for the start and for cells not
/// reached, whose cost is inf). An edge costs its length (res, or res sqrt(2)) x the mean `cost` of its two
/// cells.
///
/// Dijkstra with a binary heap. The cost of a cell is the minimum over its neighbours v of
/// cost(v) + edge(v, cell), a value that does not depend on the order of the queue; the predecessor is the
/// first neighbour to give that minimum, i.e. the one leaving the queue first. Costs tie exactly on a grid
/// (two neighbours at the same cost offering the same total), so the queue order is scipy's: equal costs
/// leave by decreasing cell index, and a cell is only updated by a strictly smaller cost.
pub fn dijkstra(
    trav: &[bool],
    cost: &[f64],
    h: usize,
    w: usize,
    res: f64,
    start: usize,
) -> (Vec<f64>, Vec<u32>) {
    dijkstra_to(trav, cost, h, w, res, start, &[])
}

/// [`dijkstra`], stopped as soon as every traversable cell of `targets` (distinct cells) is settled; with
/// no traversable target, the whole search.
///
/// What the early stop leaves exact: a cell is settled when it leaves the queue with its current cost, and
/// neither its cost nor its predecessor changes afterwards (later entries cost at least as much, and a cell
/// is only updated by a strictly smaller cost). Edges cost more than 0, so the cells on the path to a
/// settled cell were settled before it. Hence the cost of every target and the predecessors along the path
/// to it are those of the full search: a target not yet settled when the search stops is not traversable
/// and keeps inf, as in the full search, which never enters such a cell. The cells that are not targets may
/// hold a provisional cost or inf: only the targets and their paths may be read.
fn dijkstra_to(
    trav: &[bool],
    cost: &[f64],
    h: usize,
    w: usize,
    res: f64,
    start: usize,
    targets: &[usize],
) -> (Vec<f64>, Vec<u32>) {
    let mut is_target = vec![false; if targets.is_empty() { 0 } else { h * w }];
    let mut remaining = 0; // traversable targets not settled yet
    for &c in targets {
        is_target[c] = trav[c];
        remaining += trav[c] as usize;
    }
    let mut d = vec![f64::INFINITY; h * w];
    let mut pred = vec![NO_PRED; h * w];
    let mut queue = BinaryHeap::new();
    d[start] = 0.0;
    queue.push(Queued {
        cost: 0.0,
        cell: start as u32,
    });
    let length = [res, res * SQRT_2];
    while let Some(Queued { cost: dv, cell }) = queue.pop() {
        let v = cell as usize;
        // d[v] < dv: a cheaper way to v was found after this entry was queued, and v expanded with it
        if d[v] < dv || !trav[v] {
            continue;
        }
        // v is settled (it gets here once: its queue entries have distinct costs)
        if remaining > 0 && is_target[v] {
            remaining -= 1;
            if remaining == 0 {
                break;
            }
        }
        for &(di, dj, diag) in &NEIGHBOURS {
            let Some(nb) = neighbour(v, h, w, di, dj).filter(|&nb| trav[nb]) else {
                continue;
            };
            let next = dv + length[diag as usize] * (cost[v] + cost[nb]) / 2.0;
            if d[nb] > next {
                d[nb] = next;
                pred[nb] = cell;
                queue.push(Queued {
                    cost: next,
                    cell: nb as u32,
                });
            }
        }
    }
    (d, pred)
}

/// Index of the smallest value, the first one among equals (numpy's argmin, without NaN).
fn argmin(values: impl Iterator<Item = f64>) -> usize {
    let (mut best, mut at) = (f64::INFINITY, 0);
    for (k, v) in values.enumerate() {
        if v < best {
            (best, at) = (v, k);
        }
    }
    at
}

#[inline]
fn distance(a: Point2, b: Point2) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// The path from the start to window cell `c`: its predecessors back-tracked, as fixed-frame cell centres.
fn back_track(win: &Window, grid: &OccupancyGrid, pred: &[u32], c: usize) -> Vec<Point2> {
    let mut path = Vec::new();
    let mut c = c as u32;
    while c != NO_PRED {
        path.push(win.centre(grid, c as usize));
        c = pred[c as usize];
    }
    path.reverse();
    path
}

/// Frontier planner: [`Self::plan`], every `replan_s`, chooses the target and the path to it;
/// [`Self::heading`] gives the direction to follow at each step.
#[derive(Clone, Debug)]
pub struct FrontierPlanner {
    pub params: FrontierParams,
    /// Fixed-frame points from the robot's cell to the target.
    path: Option<Vec<Point2>>,
    /// Fixed-frame centre of the target frontier cell.
    target: Option<Point2>,
    /// Time the current target was first chosen (s).
    target_since: f64,
    /// Time the robot first came within near_m of the current target (s), if it has.
    near_since: Option<f64>,
    /// Targets given up after near_timeout_s (the camera could not see them from near) or banned give_up_bans
    /// times: their frontier cells (within ban_r) count as explored for good, so the exploration can end.
    given_up: Vec<Point2>,
    /// How many times each place was banned (give_up_bans).
    ban_counts: Vec<(Point2, u32)>,
    /// The last plan found no reachable frontier.
    done: bool,
    /// Banned targets: (time of the ban, point), oldest first.
    banned: Vec<(f64, Point2)>,
    /// Frontier cell centres of the last plan (for display).
    frontier: Vec<Point2>,
    /// Look again (ExploreParams::look_again_m, set before each plan by the exploration behaviour; 0: off):
    /// with no reachable frontier, the target is a viewpoint from which to look at an unreachable one.
    pub look_again_m: f64,
    /// The frontier point the current target (a viewpoint) looks at; None: the target is a frontier.
    look: Option<Point2>,
    /// Viewpoints already used (looked from, or given up): frontier cells within look_again_m + blind of one
    /// get no new viewpoint (its full look saw them), so the looks end.
    looked: Vec<Point2>,
    /// Goal mode ([`Self::set_goal`]): a fixed-frame position and heading (rad) to go to instead of the
    /// frontiers.
    goal: Option<(Point2, f64)>,
    /// Goal mode: the last plan found the robot at the goal (within GOAL_AT_M),
    arrived: bool,
    /// or no path to it.
    unreachable: bool,
}

/// Goal mode: the robot is at the goal within this distance (m).
pub const GOAL_AT_M: f64 = 0.15;
/// Goal mode: once arrived, the robot stays arrived until farther than this from the goal (m). Robot 1,
/// 2026-11-28: turning to the goal's heading, the balancing base rolled a few cm past GOAL_AT_M and the goto
/// went back and forth between arrived and going for 20 s.
const GOAL_LEAVE_M: f64 = 0.3;
/// Goal mode: a goal cell that is not traversable (too near a wall) moves to the nearest traversable cell within
/// this distance (m), else it is unreachable.
const GOAL_SNAP_M: f64 = 0.3;
/// Goal mode: extra cost per metre of path within `clear` of a prior wall cell (a saved map's wall not seen free
/// by the scans): crossing a saved wall (~0.4 m of path with the clearance) costs ~24 m of detour. Robot 1,
/// 2026-11-29: at 20 (~8 m) a goal in a room this START had not explored planned through the saved wall (the
/// way round was longer) and the floor model took the obstacle there for floor.
const PRIOR_K: f64 = 60.0;
/// Extra cost per metre of path within `clear` of a costly cell ([`OccupancyGrid::forbid`]: a step the base tipped
/// on, ~0.2 m deep): crossing it (~0.5 m of path with the clearance) costs ~30 m of detour; still possible when
/// there is no other way (a doorway; the user's choice, 2026-11-29: a cost, never a wall). Robot 1,
/// 2026-11-29: as obstacles, one bump on the living-room doorstep closed the room and the exploration
/// "finished".
const COSTLY_K: f64 = 60.0;
/// Goal mode: the saved walls' cost reaches this far beyond `clear` (m): the voted walls of a multi-run map are
/// dotted, and the plan slipped through their gaps (robot 1, 2026-11-29).
const PRIOR_WALL_EXTRA_M: f64 = 0.1;
/// Goal mode: a cell farther than this (m) from any cell the saved map observed (and not seen free, not driven)
/// is not traversable; nearer, it is a hole of the moved prior's sampling.
const PRIOR_SEEN_GAP_M: f64 = 0.1;

impl FrontierPlanner {
    /// An error if a parameter is invalid ([`FrontierParams::validate`]).
    pub fn new(params: FrontierParams) -> Result<Self, ParamError> {
        params.validate()?;
        Ok(Self {
            params,
            path: None,
            target: None,
            target_since: 0.0,
            near_since: None,
            given_up: Vec::new(),
            ban_counts: Vec::new(),
            done: false,
            banned: Vec::new(),
            frontier: Vec::new(),
            look_again_m: 0.0,
            look: None,
            looked: Vec::new(),
            goal: None,
            arrived: false,
            unreachable: false,
        })
    }

    /// Goal mode: go to `goal` ((x, y) fixed frame, heading rad) instead of exploring; None: explore. The
    /// next plan plans to it: on the whole grid, unknown cells traversable (the live map is empty at a START),
    /// the grid's prior (a saved map's walls, [`OccupancyGrid::set_prior`]) a cost where the scans have not
    /// seen the cell free (PRIOR_K). Moving the goal by less than GOAL_AT_M (a refined placement) keeps the
    /// current path until the next plan.
    pub fn set_goal(&mut self, goal: Option<(Point2, f64)>) {
        let moved = match (self.goal, goal) {
            (Some((a, _)), Some((b, _))) => distance(a, b) >= GOAL_AT_M,
            (None, None) => false,
            _ => true,
        };
        self.goal = goal;
        if moved {
            (self.path, self.target, self.done, self.arrived, self.unreachable) =
                (None, None, false, false, false);
        }
    }

    pub fn goal(&self) -> Option<(Point2, f64)> {
        self.goal
    }

    /// Goal mode: the robot is at the goal (position; the heading is the behaviour's).
    pub fn arrived(&self) -> bool {
        self.arrived
    }

    /// Goal mode: no path to the goal.
    pub fn unreachable(&self) -> bool {
        self.unreachable
    }

    /// Look again: the frontier point the current target (a viewpoint) looks at, or None.
    pub fn look_again(&self) -> Option<Point2> {
        self.look
    }

    /// Look again: the look from the current viewpoint is done (or given up): it is not chosen again, nor
    /// another one within look_again_m of the same frontier.
    pub fn looked_again(&mut self) {
        if let Some(v) = self.target.take() {
            self.looked.push(v);
        }
        (self.look, self.path) = (None, None);
    }

    pub fn path(&self) -> Option<&[Point2]> {
        self.path.as_deref()
    }

    pub fn target(&self) -> Option<Point2> {
        self.target
    }

    /// The last plan found no reachable frontier: nothing left to explore from here.
    pub fn done(&self) -> bool {
        self.done
    }

    pub fn banned(&self) -> &[(f64, Point2)] {
        &self.banned
    }

    pub fn frontier(&self) -> &[Point2] {
        &self.frontier
    }

    /// Targets given up from near (near_timeout_s): explored for good.
    pub fn given_up(&self) -> &[Point2] {
        &self.given_up
    }

    /// Give the current target up for `ban_s`: it was not reached, or the robot got blocked on the way.
    /// A viewpoint (look again) is not banned but given up for good ([`Self::looked_again`]).
    pub fn ban(&mut self, t: f64) {
        if self.look.is_some() {
            self.looked_again();
            return;
        }
        if let Some(target) = self.target.take() {
            self.banned.push((t, target));
            if self.params.give_up_bans > 0 {
                // the same place banned again: given up for good once banned give_up_bans times
                let r = self.params.ban_r;
                match self.ban_counts.iter_mut().find(|(q, _)| distance(*q, target) < r) {
                    Some((_, n)) => *n += 1,
                    None => self.ban_counts.push((target, 1)),
                }
                if self
                    .ban_counts
                    .iter()
                    .any(|&(q, n)| n >= self.params.give_up_bans && distance(q, target) < r)
                {
                    self.given_up.push(target);
                }
            }
        }
        self.path = None;
    }

    /// Choose the target and the path from `pose` on `grid` at time `t`.
    /// `near`: robot-frame bearings (rad) of the CURRENT scan's obstacles filling the image bottom
    /// (`Scan::near`), `near_half`: their sector half-width (rad). Used for this plan only, never stored in
    /// the grid (a non-persistent layer): the obstacle may be anywhere in the blind disk that way, which a
    /// stored guess would never clear.
    /// Nothing known yet, or the robot outside the grid: no path, no target.
    pub fn plan(&mut self, t: f64, pose: Pose2, grid: &OccupancyGrid, near: &[f64], near_half: f64) {
        if let Some(goal) = self.goal {
            self.plan_goal(pose, grid, near, near_half, goal);
            return;
        }
        let p = self.params;
        let Some(win) = Window::new(grid, pose) else {
            (self.path, self.target) = (None, None);
            return;
        };
        let (h, w, res) = (win.h, win.w, grid.params().res);
        let (trav, cost, in_disk) = self.traversable(&win, res, pose, near, near_half, false);
        let min_cells = ((p.min_frontier_m / res).round_ties_even() as usize).max(1);
        let min_unknown = (p.min_unknown_m2 / (res * res)).round_ties_even() as usize;
        let fmask = frontier_cells(&win.obst, &win.free, h, w, min_cells, min_unknown);
        // the length (m) of each frontier cell's group, for gain_k (its blind-disk cells included)
        let group_m: Vec<f64> = if p.gain_k > 0.0 {
            group_sizes(&fmask, h, w)
                .into_iter()
                .map(|n| n as f64 * res)
                .collect()
        } else {
            Vec::new()
        };
        let cells: Vec<usize> = fmask
            .iter()
            .enumerate()
            .filter_map(|(c, &f)| (f && !in_disk[c]).then_some(c))
            .collect();
        // Only the costs of the frontier cells and the path to the chosen one are read below: the search
        // stops once they are all known (see dijkstra_to), which saves the far side of a large known map.
        let start = win.robot[0] * w + win.robot[1];
        let (d, pred) = dijkstra_to(&trav, &cost, h, w, res, start, &cells);
        let centres: Vec<Point2> = cells.iter().map(|&c| win.centre(grid, c)).collect();
        // cost of each frontier cell: the path to it + the turn toward it, divided by its group's gain
        let base: Vec<f64> = cells
            .iter()
            .zip(&centres)
            .map(|(&c, q)| {
                let bearing = (q[1] - pose.y).atan2(q[0] - pose.x) - pose.theta;
                let cost = d[c] + p.turn_k * wrap_angle(bearing).abs();
                if group_m.is_empty() {
                    cost
                } else {
                    cost / (1.0 + p.gain_k * group_m[c])
                }
            })
            .collect();
        self.banned.retain(|&(tb, _)| t - tb < p.ban_s);
        self.frontier.clone_from(&centres);

        // Selection. It starts again after lifting or adding a ban, or giving a target up.
        let k = loop {
            let mut fc = base.clone();
            for (c, centre) in fc.iter_mut().zip(&centres) {
                if self.given_up.iter().any(|g| distance(*centre, *g) < p.ban_r) {
                    *c = f64::INFINITY; // given up from near: explored for good, never retried
                }
            }
            let reachable = fc.iter().any(|c| c.is_finite());
            for (_, q) in &self.banned {
                for (c, centre) in fc.iter_mut().zip(&centres) {
                    if distance(*centre, *q) < p.ban_r {
                        *c = f64::INFINITY;
                    }
                }
            }
            if !fc.iter().any(|c| c.is_finite()) {
                if reachable {
                    // only banned ones left: retry the oldest rather than stop
                    self.banned.remove(0);
                    continue;
                }
                // No reachable frontier (d holds the whole search then: no target cell settled it early), or
                // only given-up ones (then d may not: no look again, they were looked at from near)
                let only_given_up = base.iter().any(|c| c.is_finite());
                if self.look_again_m > 0.0
                    && !only_given_up
                    && self.choose_viewpoint(t, &win, grid, &d, &pred, &cells, &centres)
                {
                    return;
                }
                (self.done, self.path, self.target, self.look) = (true, None, None, None);
                return;
            }
            (self.done, self.look) = (false, None);
            let mut k = argmin(fc.iter().copied());
            if let Some(target) = self.target {
                // hysteresis: keep the current target if it is still a frontier
                let same = |c: usize| distance(centres[c], target) < SAME_TARGET_M;
                if (0..fc.len()).any(|c| same(c) && fc[c].is_finite()) {
                    let kc = argmin((0..fc.len()).map(|c| if same(c) { fc[c] } else { f64::INFINITY }));
                    if fc[k] >= p.keep_ratio * fc[kc] {
                        k = kc;
                    }
                }
            }
            match self.target {
                Some(target) if distance(centres[k], target) <= p.ban_r => {
                    if t - self.target_since > p.target_timeout_s {
                        // the same target for too long: give it up and choose again
                        self.ban(t);
                        continue;
                    }
                }
                _ => (self.target_since, self.near_since) = (t, None),
            }
            // near it, facing it, and still a frontier after near_timeout_s: the camera cannot see it from here
            // (the timer starts with this plan for a new target, so only a kept one is given up). Facing: robot
            // 1, 2026-11-29, timed from "near" alone, targets were given up while the robot was still turning to
            // them (a 140 deg turn takes ~6 s): it spun from one nearby target to the next and declared the
            // exploration done in a room it had not seen.
            let q = centres[k];
            let facing = wrap_angle((q[1] - pose.y).atan2(q[0] - pose.x) - pose.theta).abs()
                < NEAR_FACING_DEG.to_radians();
            if p.near_m > 0.0 && facing && distance([pose.x, pose.y], q) < p.near_m {
                let since = *self.near_since.get_or_insert(t);
                if t - since > p.near_timeout_s {
                    self.given_up.push(q);
                    (self.target, self.path) = (None, None);
                    continue;
                }
            } else {
                self.near_since = None; // not near, or not facing it (turning to it): the clock starts again
            }
            break k;
        };
        self.target = Some(centres[k]);
        self.path = Some(back_track(&win, grid, &pred, cells[k]));
    }

    /// (traversable, cost per metre, within `blind` of the robot) of the window's cells. Traversable: known
    /// free (or, with `unknown`, not known as an obstacle either: goal mode) and at least `clear` from any
    /// obstacle cell, plus the blind disk around the robot minus the sectors where the current scan has an
    /// obstacle filling the image bottom, plus the cells within `clear` of the robot that are not obstacles.
    /// Cost per metre: 1 + soft_k near obstacles (fading over soft_m).
    fn traversable(
        &self,
        win: &Window,
        res: f64,
        pose: Pose2,
        near: &[f64],
        near_half: f64,
        unknown: bool,
    ) -> (Vec<bool>, Vec<f64>, Vec<bool>) {
        let p = self.params;
        let (h, w) = (win.h, win.w);
        let (r0i, r0j) = (win.robot[0] as f64, win.robot[1] as f64);
        // Only the cells within `reach` cells of the robot's (along i and along j) can be in the blind disk
        // or within `clear` of the robot: the distance to the robot is not computed elsewhere.
        let reach = (p.blind.max(p.clear) / res).ceil() + 1.0;
        let d_robot = |c: usize| {
            let (di, dj) = ((c / w) as f64 - r0i, (c % w) as f64 - r0j);
            (di.abs() <= reach && dj.abs() <= reach).then(|| (di.hypot(dj) * res, di, dj))
        };

        let dist: Vec<f64> = distance_transform(&win.obst, h, w)
            .into_iter()
            .map(|d| d * res)
            .collect();
        let mut in_disk = vec![false; h * w]; // within `blind` of the robot
        let mut trav = vec![false; h * w];
        for c in 0..h * w {
            let (mut blind, mut at_robot) = (false, false);
            if let Some((d, di, dj)) = d_robot(c) {
                in_disk[c] = d < p.blind;
                at_robot = d < p.clear;
                // The blind disk is assumed free because the camera never sees it, but where an obstacle
                // fills the image bottom, it IS in the blind disk: the collision monitor places it at the
                // clearance radius and holds the robot, so a path leaving that way stalls. Those sectors are
                // dropped from the blind disk, widened on each side by the angle the clearance subtends at
                // each distance.
                blind = in_disk[c] && {
                    let rel = dj.atan2(di) - pose.theta;
                    let half = near_half + p.clear.atan2(d.max(res));
                    !near.iter().any(|&b| wrap_angle(rel - b).abs() < half)
                };
            }
            let open = win.free[c] || (unknown && !win.obst[c]);
            trav[c] = ((open || blind) && dist[c] >= p.clear) || (at_robot && !win.obst[c]);
        }
        // the robot's own path (its centre's cells and one cell around): it came that way, so it can go back
        // whatever the scans said since (OccupancyGrid::driven); the collision monitor still sees the scan
        for c in 0..h * w {
            if win.driven[c] {
                trav[c] = true;
                for &(di, dj, _) in &NEIGHBOURS {
                    if let Some(nb) = neighbour(c, h, w, di, dj) {
                        trav[nb] = true;
                    }
                }
            }
        }
        // costly cells: a cost wherever the robot's body would overlap one (within `clear`), as the prior walls
        let d_costly = win
            .costly
            .iter()
            .any(|&b| b)
            .then(|| distance_transform(&win.costly, h, w));
        let cost: Vec<f64> = dist
            .iter()
            .enumerate()
            .map(|(c, &d)| {
                let on = d_costly.as_ref().is_some_and(|dc| dc[c] * res < p.clear);
                1.0 + p.soft_k * (1.0 - (d - p.clear) / p.soft_m).clamp(0.0, 1.0)
                    + if on { COSTLY_K } else { 0.0 }
            })
            .collect();
        (trav, cost, in_disk)
    }

    /// Goal mode's plan ([`Self::set_goal`]): on the whole grid, unknown cells traversable, its prior walls a
    /// cost; arrived within GOAL_AT_M of the goal (and still arrived up to GOAL_LEAVE_M); a goal cell too near an
    /// obstacle moves to the nearest
    /// traversable cell within GOAL_SNAP_M; no path (obstacles of this run, or the goal outside the grid):
    /// unreachable.
    fn plan_goal(
        &mut self,
        pose: Pose2,
        grid: &OccupancyGrid,
        near: &[f64],
        near_half: f64,
        goal: (Point2, f64),
    ) {
        let (g, _) = goal;
        self.look = None;
        let d = distance(g, [pose.x, pose.y]);
        if d <= GOAL_AT_M || (self.arrived && d <= GOAL_LEAVE_M) {
            (self.done, self.arrived, self.unreachable, self.path, self.target) =
                (true, true, false, None, Some(g));
            return;
        }
        self.arrived = false;
        self.target = Some(g);
        let Some(win) = Window::whole(grid, pose) else {
            (self.path, self.target) = (None, None);
            return;
        };
        match self.path_to_goal(&win, grid, pose, near, near_half, g) {
            Some(path) => (self.done, self.unreachable, self.path) = (false, false, Some(path)),
            None => (self.done, self.unreachable, self.path) = (true, true, None),
        }
    }

    /// Goal mode: the path on `win` from the robot to the goal cell (or the nearest traversable cell within
    /// GOAL_SNAP_M of it), or None.
    fn path_to_goal(
        &self,
        win: &Window,
        grid: &OccupancyGrid,
        pose: Pose2,
        near: &[f64],
        near_half: f64,
        g: Point2,
    ) -> Option<Vec<Point2>> {
        let (h, w, res) = (win.h, win.w, grid.params().res);
        let (mut trav, mut cost, _) = self.traversable(win, res, pose, near, near_half, true);
        // The prior (a saved map's walls) where the scans have not seen the cell free: a cost, not an obstacle.
        // Robot 1, 2026-11-28: the saved map, merged from runs that drifted, had walls 0.3-0.5 m thick and
        // doorways smeared shut; as obstacles they left no path, and the plan without them went straight
        // through the walls. Costed, the plan crosses as little saved wall as it can (the corridor, then the
        // thinnest part of a smeared doorway); a door closed in the saved map but open today stays possible.
        // Where neither the saved map nor the scans have been is not traversable (with a saved map): robot 1,
        // 2026-11-29, at a cost (+2/m) the plan to a room this START had not seen went out of the flat through a
        // gap of the saved map's dotted walls, round the outside and back in through another (9.7 m, 241 of its
        // 298 points on cells unknown to the live map). The saved walls cost within clear + PRIOR_WALL_EXTRA_M:
        // gaps up to ~0.56 m in the voted walls are closed, real doorways (>= 0.7 m) stay open.
        let (l, thr, prior) = (grid.log_odds(), grid.params().thr as f32, grid.prior());
        let wall: Vec<bool> = (0..h * w)
            .map(|c| prior[c] == PRIOR_WALL && l[c] >= -thr)
            .collect();
        if prior.iter().any(|&v| v != PRIOR_NONE) {
            let d_wall = distance_transform(&wall, h, w);
            // distance to the nearest cell the saved map observed: its cell centres, moved into this grid's
            // frame (rotated), leave single empty cells inside what it saw; those are not "never seen"
            let seen: Vec<bool> = prior.iter().map(|&v| v != PRIOR_NONE).collect();
            let d_seen = distance_transform(&seen, h, w);
            for (c, ((cost, d), ds)) in cost.iter_mut().zip(d_wall).zip(d_seen).enumerate() {
                if d * res < self.params.clear + PRIOR_WALL_EXTRA_M {
                    *cost += PRIOR_K; // the robot's body would overlap a saved wall here (or a gap in it)
                }
                if ds * res > PRIOR_SEEN_GAP_M && !win.free[c] && !win.driven[c] {
                    trav[c] = false; // never seen by the saved map nor this START: outside the known flat
                }
            }
        }
        let gij = grid.cell(g);
        let target = (gij.iter().all(|&c| c >= 0 && c < grid.n() as i64)).then(|| {
            let gc = gij[0] as usize * w + gij[1] as usize;
            if trav[gc] {
                return Some(gc);
            }
            // the nearest traversable cell within GOAL_SNAP_M
            let r = (GOAL_SNAP_M / res).ceil() as i64;
            let mut best: Option<(f64, usize)> = None;
            for i in (gij[0] - r).max(0)..=(gij[0] + r).min(h as i64 - 1) {
                for j in (gij[1] - r).max(0)..=(gij[1] + r).min(w as i64 - 1) {
                    let d = ((i - gij[0]) as f64).hypot((j - gij[1]) as f64) * res;
                    let c = i as usize * w + j as usize;
                    if d <= GOAL_SNAP_M && trav[c] && best.is_none_or(|b| d < b.0) {
                        best = Some((d, c));
                    }
                }
            }
            best.map(|b| b.1)
        });
        let start = win.robot[0] * w + win.robot[1];
        target.flatten().and_then(|gc| {
            let (d, pred) = dijkstra_to(&trav, &cost, h, w, res, start, &[gc]);
            d[gc].is_finite().then(|| back_track(win, grid, &pred, gc))
        })
    }

    /// Look again (no reachable frontier): choose a viewpoint, set it as the target with its path and return
    /// true; false if there is none left. A viewpoint is a reached cell (d finite) between `blind` (closer,
    /// the camera would not see the frontier) and look_again_m from a frontier cell that is not within
    /// look_again_m + blind of a viewpoint already used (the rest of a frontier group just beyond look_again_m
    /// was seen by that full look too: obstacles are mapped up to 2.5 m), and not within SAME_TARGET_M of
    /// one; the current look's frontier first (hysteresis, as for the frontier targets), then the viewpoint
    /// nearest to its frontier cell (as close as the camera sees: bad masks are those of a far floor; a
    /// sealed doorway in the closed-loop sim reopened in 1 of 3 seeds when the cheapest path chose, ~1.2 m
    /// away), then the cheapest path. A viewpoint not reached within target_timeout_s is given
    /// up. No line-of-sight test: the full look there turns all the way round, and each viewpoint is used
    /// once, so a poor one costs one look.
    #[allow(clippy::too_many_arguments)]
    fn choose_viewpoint(
        &mut self,
        t: f64,
        win: &Window,
        grid: &OccupancyGrid,
        d: &[f64],
        pred: &[u32],
        cells: &[usize],
        centres: &[Point2],
    ) -> bool {
        let (h, w, res) = (win.h as isize, win.w as isize, grid.params().res);
        let (r_max, r_min) = (self.look_again_m, self.params.blind);
        let rc = (r_max / res).ceil() as isize;
        loop {
            // best: (not the current look's frontier, distance to the frontier, path cost, viewpoint cell,
            // frontier point)
            let mut best: Option<(bool, f64, f64, usize, Point2)> = None;
            for (&c, &f) in cells.iter().zip(centres) {
                if self.looked.iter().any(|&q| distance(q, f) <= r_max + r_min) {
                    continue;
                }
                let other = !self.look.is_some_and(|l| distance(l, f) < SAME_TARGET_M);
                let (ci, cj) = ((c / win.w) as isize, (c % win.w) as isize);
                for i in (ci - rc).max(0)..=(ci + rc).min(h - 1) {
                    for j in (cj - rc).max(0)..=(cj + rc).min(w - 1) {
                        let r = ((i - ci) as f64).hypot((j - cj) as f64) * res;
                        let v = (i * w + j) as usize;
                        if r < r_min || r > r_max || !d[v].is_finite() {
                            continue;
                        }
                        let q = win.centre(grid, v);
                        if self.looked.iter().any(|&u| distance(u, q) < SAME_TARGET_M) {
                            continue; // looked from (about) there already
                        }
                        if best.is_none_or(|b| (other, r, d[v]) < (b.0, b.1, b.2)) {
                            best = Some((other, r, d[v], v, f));
                        }
                    }
                }
            }
            let Some((other, _, _, v, f)) = best else {
                return false;
            };
            if other || self.target.is_none() {
                self.target_since = t; // a new look
            } else if t - self.target_since > self.params.target_timeout_s {
                self.looked_again(); // not reached in time: give it up and choose again
                continue;
            }
            self.done = false;
            (self.look, self.target) = (Some(f), Some(win.centre(grid, v)));
            self.path = Some(back_track(win, grid, pred, v));
            return true;
        }
    }

    /// Fixed-frame heading from `pose` to the path point `lookahead` ahead: the first point at least that far
    /// from the robot, from the path point nearest to it on (the last point if the path ends before).
    /// None without a path, or standing on that point.
    pub fn heading(&self, pose: Pose2) -> Option<f64> {
        let path = self.path.as_deref().filter(|p| !p.is_empty())?;
        let xy = [pose.x, pose.y];
        let nearest = argmin(path.iter().map(|&q| distance(q, xy)));
        let q = path[nearest..]
            .iter()
            .find(|&&q| distance(q, xy) >= self.params.lookahead)
            .unwrap_or(&path[path.len() - 1]);
        (distance(*q, xy) >= 1e-6).then(|| (q[1] - xy[1]).atan2(q[0] - xy[0]))
    }
}

/// The part of the grid a plan works on: the box of the known cells and the robot's cell, with a margin of
/// 3 cells (so that the known floor is surrounded by unknown cells where the grid allows).
struct Window {
    /// Cell of the grid at the window's [0, 0].
    lo: [usize; 2],
    h: usize,
    w: usize,
    /// The robot's cell in the window.
    robot: [usize; 2],
    /// Obstacle and free cells, row-major (h, w).
    obst: Vec<bool>,
    free: Vec<bool>,
    /// Costly cells ([`OccupancyGrid::forbid`]), row-major (h, w): a cost of the plan (COSTLY_K), not obstacles.
    costly: Vec<bool>,
    /// Driven cells ([`OccupancyGrid::driven`]), row-major (h, w): traversable (with a cell around) whatever the
    /// scans say since.
    driven: Vec<bool>,
}

impl Window {
    /// None if the grid holds no known cell yet, or the robot is outside the grid.
    fn new(grid: &OccupancyGrid, pose: Pose2) -> Option<Self> {
        grid.origin()?;
        let (n, l, thr) = (grid.n(), grid.log_odds(), grid.params().thr as f32);
        let rij = grid.cell([pose.x, pose.y]);
        if rij.iter().any(|&c| c < 0 || c >= n as i64) {
            return None;
        }
        let rij = [rij[0] as usize, rij[1] as usize];
        // box of the known cells: [min, max] along i and j
        let (mut min, mut max) = ([usize::MAX; 2], [0; 2]);
        for (i, row) in l.chunks_exact(n).enumerate() {
            for (j, &l) in row.iter().enumerate() {
                if l > thr || l < -thr {
                    min = [min[0].min(i), min[1].min(j)];
                    max = [max[0].max(i), max[1].max(j)];
                }
            }
        }
        if min[0] == usize::MAX {
            return None;
        }
        let lo = [0, 1].map(|a| min[a].min(rij[a]).saturating_sub(3));
        let hi = [0, 1].map(|a| (max[a].max(rij[a]) + 4).min(n));
        let (h, w) = (hi[0] - lo[0], hi[1] - lo[1]);
        // costly cells (OccupancyGrid::forbid): a cost of the plan (traversable), as in OccupancyGrid::masks
        let forbidden = grid.forbidden();
        let crop = |pick: fn(f32, f32, bool) -> bool| -> Vec<bool> {
            (0..h * w)
                .map(|c| {
                    let idx = (lo[0] + c / w) * n + lo[1] + c % w;
                    pick(l[idx], thr, forbidden[idx])
                })
                .collect()
        };
        Some(Self {
            lo,
            h,
            w,
            robot: [rij[0] - lo[0], rij[1] - lo[1]],
            obst: crop(|l, thr, _| l > thr),
            free: crop(|l, thr, _| l < -thr),
            costly: crop(|_, _, b| b),
            driven: {
                let dr = grid.driven();
                (0..h * w)
                    .map(|c| dr[(lo[0] + c / w) * n + lo[1] + c % w])
                    .collect()
            },
        })
    }

    /// Goal mode: the whole grid (a goal may lie beyond what this START has seen); its prior (a saved map's
    /// walls) is a cost of the plan, not an obstacle ([`FrontierPlanner::path_to_goal`]). None before the
    /// first update or with the robot outside the grid.
    fn whole(grid: &OccupancyGrid, pose: Pose2) -> Option<Self> {
        grid.origin()?;
        let n = grid.n();
        let rij = grid.cell([pose.x, pose.y]);
        if rij.iter().any(|&c| c < 0 || c >= n as i64) {
            return None;
        }
        let (obst, free) = grid.masks();
        Some(Self {
            lo: [0, 0],
            h: n,
            w: n,
            robot: [rij[0] as usize, rij[1] as usize],
            obst,
            free,
            costly: grid.forbidden().to_vec(),
            driven: grid.driven().to_vec(),
        })
    }

    /// Fixed-frame centre of the window cell of row-major index `c`.
    fn centre(&self, grid: &OccupancyGrid, c: usize) -> Point2 {
        grid.centre([(self.lo[0] + c / self.w) as i64, (self.lo[1] + c % self.w) as i64])
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_room as room;
    use super::*;
    use crate::occupancy_grid::OccupancyGridParams;

    fn grid_of(rows: &[&str], what: char) -> Vec<bool> {
        rows.iter()
            .flat_map(|r| r.chars().map(move |c| c == what))
            .collect()
    }

    /// Goal mode in the test room (door 0.8 m at x = +1): a plan from its centre to `goal`.
    fn goal_plan(grid: &OccupancyGrid, goal: Point2) -> FrontierPlanner {
        let mut p = FrontierPlanner::new(FrontierParams::default()).unwrap();
        p.set_goal(Some((goal, 0.0)));
        p.plan(0.0, Pose2::new(0.0, 0.0, 0.0), grid, &[], 0.0);
        p
    }

    /// Fixed-frame points of a prior wall along x = x0 for y in [y0, y1].
    fn prior_wall(x0: f64, y0: f64, y1: f64) -> Vec<Point2> {
        (0..=((y1 - y0) / 0.025) as usize)
            .map(|k| [x0, y0 + k as f64 * 0.025])
            .collect()
    }

    /// A saved map that observed the whole test grid (6 x 6 m about the origin): its cell centres.
    fn seen_all() -> Vec<Point2> {
        (0..120)
            .flat_map(|i| (0..120).map(move |j| [-2.975 + i as f64 * 0.05, -2.975 + j as f64 * 0.05]))
            .collect()
    }

    #[test]
    fn goal_mode_never_plans_where_neither_the_saved_map_nor_the_scans_have_been() {
        // Robot 1, 2026-11-29: at a cost, the plan went out of the flat through a gap of the saved walls and
        // round the outside. The test room's door (x = +1) opens on space the saved map observed only up to
        // x = 1.5 here: a goal beyond is unreachable, one within it is reached.
        let mut g = room(0.8);
        let seen: Vec<Point2> = seen_all().into_iter().filter(|p| p[0] < 1.5).collect();
        g.set_prior(&[], &seen);
        assert!(goal_plan(&g, [2.5, 0.0]).unreachable());
        let p = goal_plan(&g, [1.3, 0.0]);
        assert!(!p.unreachable() && p.path().is_some());
    }

    #[test]
    fn goal_mode_does_not_slip_through_a_gap_of_a_dotted_saved_wall() {
        // a saved wall at x = 2 with a 0.4 m gap at y in [-0.2, 0.2], all of it observed: the plan to (2.5, 0)
        // goes round the wall's end (y > 1.2) rather than through the gap, which a voted wall leaves
        let mut g = room(0.8);
        let mut wall = prior_wall(2.0, -3.0, -0.2);
        wall.extend(prior_wall(2.0, 0.2, 1.2));
        g.set_prior(&wall, &seen_all());
        let p = goal_plan(&g, [2.5, 0.0]);
        let crossing: Vec<&Point2> = p
            .path()
            .unwrap()
            .iter()
            .filter(|q| (q[0] - 2.0).abs() < 0.05)
            .collect();
        assert!(
            !crossing.is_empty() && crossing.iter().all(|q| q[1] > 1.2),
            "{crossing:?}"
        );
    }

    #[test]
    fn goal_mode_plans_through_unknown_space_to_the_goal() {
        let g = room(0.8);
        let p = goal_plan(&g, [2.2, 0.0]); // beyond the door, never seen
        let path = p.path().expect("a path through the unknown");
        assert!(!p.done() && !p.arrived() && !p.unreachable());
        assert!(distance(*path.last().unwrap(), [2.2, 0.0]) < 0.05);
        // through the door: where the path crosses the wall (x = 1), it is in the doorway
        assert!(path
            .iter()
            .filter(|q| (q[0] - 1.05).abs() < 0.05)
            .all(|q| q[1].abs() < 0.4));
    }

    #[test]
    fn goal_mode_goes_around_prior_walls_unless_seen_free() {
        let mut g = room(0.8);
        // a saved map's wall at x = 2 from y = -3 to 1.2: the way to (2.5, 0) goes round its end
        g.set_prior(&prior_wall(2.0, -3.0, 1.2), &seen_all());
        let p = goal_plan(&g, [2.5, 0.0]);
        let crossing: Vec<&Point2> = p
            .path()
            .unwrap()
            .iter()
            .filter(|q| (q[0] - 2.0).abs() < 0.05)
            .collect();
        assert!(!crossing.is_empty() && crossing.iter().all(|q| q[1] > 1.2));
        // the same wall seen free now (a door open today): straight through
        let n = g.n();
        let mut l = g.log_odds().to_vec();
        for (c, v) in l.iter_mut().enumerate() {
            let (x, y) = ((c / n) as f64 * 0.05 - 2.975, (c % n) as f64 * 0.05 - 2.975);
            if x > 1.1 && x < 2.6 && y.abs() < 0.5 {
                *v = -2.0;
            }
        }
        let prior: Vec<Point2> = prior_wall(2.0, -3.0, 1.2);
        g.set_map([-3.0, -3.0], &l);
        g.set_prior(&prior, &seen_all());
        let p = goal_plan(&g, [2.5, 0.0]);
        assert!(p.path().unwrap().iter().all(|q| q[1].abs() < 0.6));
    }

    /// A corridor x in [-1, 2.6], |y| < 0.5 (walls around), with a 0.5 m opening at x = 0.8 on the +y side (a
    /// sliver: just wide enough to reach its middle) and a 1.2 m one at x in [1.3, 2.5] on the -y side (a
    /// doorway), unknown beyond both.
    fn two_openings() -> OccupancyGrid {
        openings(true, true)
    }

    /// The corridor of [`two_openings`], its sliver and its doorway open or walled.
    fn openings(sliver_open: bool, door_open: bool) -> OccupancyGrid {
        let mut g = OccupancyGrid::new(OccupancyGridParams {
            size_m: 6.0,
            ..Default::default()
        })
        .unwrap();
        let n = g.n();
        let l: Vec<f32> = (0..n * n)
            .map(|c| {
                let (x, y) = ((c / n) as f64 * 0.05 - 2.975, (c % n) as f64 * 0.05 - 2.975);
                let inside = (-1.0..2.6).contains(&x) && y.abs() < 0.5;
                let sliver = sliver_open && (0.55..1.05).contains(&x) && y > 0.0;
                let door = door_open && (1.3..2.5).contains(&x) && y < 0.0;
                if inside {
                    -2.0
                } else if (-1.1..2.7).contains(&x) && y.abs() < 0.6 && !sliver && !door {
                    2.0
                } else {
                    0.0
                }
            })
            .collect();
        g.set_map([-3.0, -3.0], &l);
        g
    }

    #[test]
    fn a_place_banned_give_up_bans_times_is_given_up_and_the_exploration_can_end() {
        // Robot 1, 2026-11-29: two unreachable doorway targets alternated every target_timeout_s
        let g = openings(true, false); // only the sliver (0.5 m: one ban covers it)
        let mut p = FrontierPlanner::new(FrontierParams {
            give_up_bans: 2,
            ..Default::default()
        })
        .unwrap();
        let pose = Pose2::new(0.0, 0.0, 0.0);
        p.plan(0.0, pose, &g, &[], 0.0);
        assert!(p.target().is_some());
        p.ban(1.0); // blocked once: banned, retried (the only one left)
        p.plan(2.0, pose, &g, &[], 0.0);
        assert!(p.target().is_some() && p.given_up().is_empty());
        p.ban(3.0); // blocked again: given up for good
        assert_eq!(p.given_up().len(), 1);
        for t in [4.0, 70.0, 140.0] {
            // nothing left: done, not retried even once the bans expired
            p.plan(t, pose, &g, &[], 0.0);
            assert!(p.done() && p.target().is_none());
        }
    }

    #[test]
    fn gain_k_prefers_a_wide_opening_to_a_nearer_sliver() {
        // Robot 1, 2026-11-29: the living-room door lost to the kitchen's slivers just ahead
        let g = two_openings();
        let target = |gain_k: f64| {
            let mut p = FrontierPlanner::new(FrontierParams {
                gain_k,
                ..Default::default()
            })
            .unwrap();
            p.plan(0.0, Pose2::new(-0.6, 0.0, 0.0), &g, &[], 0.0);
            p.target().unwrap()
        };
        let near = target(0.0);
        assert!((0.55..1.05).contains(&near[0]) && near[1] > 0.0, "{near:?}");
        let wide = target(3.0);
        assert!((1.3..2.5).contains(&wide[0]) && wide[1] < 0.0, "{wide:?}");
    }

    #[test]
    fn a_target_still_a_frontier_once_near_is_banned_after_near_timeout_s() {
        // a frontier the camera cannot see from where the robot gets (here: the robot stays put next to it)
        let g = two_openings();
        let mut p = FrontierPlanner::new(FrontierParams {
            near_m: 1.0,
            near_timeout_s: 3.0,
            ..Default::default()
        })
        .unwrap();
        let pose = Pose2::new(0.6, 0.0, std::f64::consts::FRAC_PI_2); // facing the sliver ~0.6 m away
        p.plan(0.0, pose, &g, &[], 0.0);
        let first = p.target().unwrap();
        assert!(first[1] > 0.0, "{first:?}");
        p.plan(2.0, pose, &g, &[], 0.0);
        assert_eq!(p.target(), Some(first)); // kept for near_timeout_s
        p.plan(3.5, pose, &g, &[], 0.0);
        let next = p.target().unwrap();
        assert!(next[1] < 0.0 && p.banned().is_empty(), "{next:?}"); // given up: the doorway now
                                                                     // the doorway the same way from beside it: nothing left, done (given up for good, not retried)
        let by_door = Pose2::new(1.9, 0.0, -std::f64::consts::FRAC_PI_2);
        p.plan(4.0, by_door, &g, &[], 0.0);
        p.plan(10.0, by_door, &g, &[], 0.0);
        p.plan(10.5, by_door, &g, &[], 0.0);
        assert!(p.done() && p.target().is_none());
    }

    #[test]
    fn a_near_target_is_not_given_up_while_the_robot_does_not_face_it() {
        // Robot 1, 2026-11-29: timed from "near" alone, targets were given up while the robot turned to them
        let g = two_openings();
        let mut p = FrontierPlanner::new(FrontierParams {
            near_m: 1.0,
            near_timeout_s: 3.0,
            ..Default::default()
        })
        .unwrap();
        // both openings within near_m, neither in front (the robot faces down the corridor, -x): whichever is
        // the target, it is not given up however long the robot stays (it would be turning to it)
        let away = Pose2::new(0.8, 0.0, std::f64::consts::PI);
        for t in [0.0, 5.0, 10.0, 20.0, 40.0] {
            p.plan(t, away, &g, &[], 0.0);
        }
        assert!(p.given_up().is_empty() && !p.done() && p.target().is_some());
    }

    #[test]
    fn a_doorway_sealed_after_the_robot_drove_through_it_stays_passable() {
        // Robot 1, 2026-11-29: a few frames took the open doorway for an obstacle once the robot was inside
        let mut g = room(0.8);
        let n = g.n();
        let mut l = g.log_odds().to_vec();
        for (c, v) in l.iter_mut().enumerate() {
            let (x, y) = ((c / n) as f64 * 0.05 - 2.975, (c % n) as f64 * 0.05 - 2.975);
            if (0.95..1.1).contains(&x) && y.abs() < 0.5 {
                *v = 2.0; // the doorway, now "seen" as an obstacle
            }
        }
        g.set_map([-3.0, -3.0], &l);
        assert!(goal_plan(&g, [2.5, 0.0]).unreachable());
        // the robot had come in that way: its path through the doorway
        let path: Vec<Point2> = (0..=50).map(|k| [2.5 - k as f64 * 0.05, 0.0]).collect();
        assert!(g.drive(&path) > 0);
        let p = goal_plan(&g, [2.5, 0.0]);
        assert!(!p.unreachable() && p.path().is_some());
        // only along it: the sealed doorway's other cells stay obstacles
        let crossing: Vec<&Point2> = p
            .path()
            .unwrap()
            .iter()
            .filter(|q| (q[0] - 1.0).abs() < 0.05)
            .collect();
        assert!(crossing.iter().all(|q| q[1].abs() <= 0.1), "{crossing:?}");
    }

    #[test]
    fn a_costly_strip_is_gone_round_when_there_is_another_way_else_crossed() {
        // Robot 1, 2026-11-29: a step the base tipped on, marked costly (forbid) across the way to the goal from
        // y = -0.3 to 0.3; going round its end is a ~1 m detour: taken
        let mut g = room(0.8);
        let strip = prior_wall(1.5, -0.3, 0.3);
        g.forbid(&strip);
        let p = goal_plan(&g, [2.5, 0.0]);
        let crossing: Vec<&Point2> = p
            .path()
            .unwrap()
            .iter()
            .filter(|q| (q[0] - 1.5).abs() < 0.05)
            .collect();
        assert!(
            !crossing.is_empty() && crossing.iter().all(|q| q[1].abs() > 0.3),
            "{crossing:?}"
        );
        // the strip across the whole room: crossed all the same (a cost, not a wall)
        g.forbid(&prior_wall(1.5, -3.0, 3.0));
        let p = goal_plan(&g, [2.5, 0.0]);
        assert!(!p.unreachable() && p.path().is_some());
    }

    #[test]
    fn goal_mode_crosses_a_smeared_saved_map_where_it_is_thinnest() {
        // Robot 1, 2026-11-28: a saved map merged from drifted runs, its wall a 0.3 m band across the whole
        // grid (x = 2.0 to 2.3) and its doorway (|y| < 0.4) smeared shut by a thin line of points (x = 2.15):
        // no gap of 2 x clear anywhere. The plan crosses at the doorway, not straight through the band.
        let mut g = room(0.8);
        let mut pts = Vec::new();
        for k in 0..=12 {
            let x = 2.0 + k as f64 * 0.025;
            pts.extend(prior_wall(x, -3.0, -0.4));
            pts.extend(prior_wall(x, 0.4, 3.0));
        }
        pts.extend(prior_wall(2.15, -0.4, 0.4));
        g.set_prior(&pts, &seen_all());
        let p = goal_plan(&g, [2.6, 1.5]);
        assert!(!p.done() && !p.unreachable());
        let crossing: Vec<&Point2> = p
            .path()
            .unwrap()
            .iter()
            .filter(|q| (q[0] - 2.15).abs() < 0.05)
            .collect();
        assert!(
            !crossing.is_empty() && crossing.iter().all(|q| q[1].abs() < 0.45),
            "{crossing:?}"
        );
    }

    #[test]
    fn goal_mode_arrived_or_unreachable() {
        let mut g = room(0.8);
        let p = goal_plan(&g, [0.1, 0.05]);
        assert!(p.done() && p.arrived() && !p.unreachable() && p.path().is_none());
        let mut box_pts = prior_wall(2.0, -0.5, 0.5);
        box_pts.extend(prior_wall(2.8, -0.5, 0.5));
        box_pts
            .extend((0..=32).flat_map(|k| [[2.0 + k as f64 * 0.025, -0.5], [2.0 + k as f64 * 0.025, 0.5]]));
        // boxed in by the saved map's walls only (a door closed then, maybe open now): a path all the same
        g.set_prior(&box_pts, &seen_all());
        let p = goal_plan(&g, [2.4, 0.0]);
        assert!(!p.done() && !p.unreachable() && p.path().is_some());
        // boxed in by costly cells too (a step the base tipped on): a cost, still a path
        g.forbid(&box_pts);
        let p = goal_plan(&g, [2.4, 0.0]);
        assert!(!p.done() && !p.unreachable() && p.path().is_some());
        let p = goal_plan(&g, [9.0, 0.0]); // outside the grid
        assert!(p.done() && p.unreachable());
    }

    #[test]
    fn goal_mode_stays_arrived_until_the_robot_is_clearly_away() {
        // robot 1, 2026-11-28: the base rolled a few cm past GOAL_AT_M turning to the goal's heading, and the
        // goto went back and forth between arrived and going
        let g = room(0.8);
        let mut p = goal_plan(&g, [0.1, 0.05]); // the robot at the origin: arrived
        assert!(p.arrived());
        p.plan(1.0, Pose2::new(-0.12, 0.0, 0.0), &g, &[], 0.0); // 0.23 m away: still arrived
        assert!(p.arrived() && p.done() && p.path().is_none());
        p.plan(2.0, Pose2::new(-0.3, 0.0, 0.0), &g, &[], 0.0); // 0.40 m away: on the way again
        assert!(!p.arrived() && !p.done() && p.path().is_some());
        p.plan(3.0, Pose2::new(-0.12, 0.0, 0.0), &g, &[], 0.0); // not arrived before: GOAL_AT_M again
        assert!(!p.arrived());
    }

    fn count(mask: &[bool]) -> usize {
        mask.iter().filter(|&&m| m).count()
    }

    #[test]
    fn early_stop_gives_the_targets_and_their_paths_exactly() {
        // a pseudo-random field: obstacles, varied costs (many equal totals on a grid)
        let (h, w) = (60, 80);
        let mut x = 12345u32;
        let mut rnd = || {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 8) as f64 / (1u32 << 24) as f64
        };
        let trav: Vec<bool> = (0..h * w).map(|_| rnd() > 0.25).collect();
        let cost: Vec<f64> = (0..h * w).map(|_| 1.0 + (rnd() * 3.0).floor()).collect();
        let start = (0..h * w).find(|&c| trav[c] && c > 30 * w + 40).unwrap();
        let (d, pred) = dijkstra(&trav, &cost, h, w, 0.05, start);
        // targets near the start, one of them not traversable, one not reachable (if any), the start itself
        let mut near: Vec<usize> = (0..h * w).filter(|&c| d[c] < 0.4 && c % 7 == 0).collect();
        near.push(start);
        near.extend((0..h * w).find(|&c| !trav[c]));
        near.sort_unstable();
        near.dedup();
        let (d2, pred2) = dijkstra_to(&trav, &cost, h, w, 0.05, start, &near);
        for &c in &near {
            assert_eq!(d2[c].to_bits(), d[c].to_bits());
            let mut q = c as u32;
            while q != NO_PRED && d[c].is_finite() {
                assert_eq!(pred2[q as usize], pred[q as usize]);
                q = pred[q as usize];
            }
        }
        // and it did stop early: far cells were not reached
        let reached = |d: &[f64]| d.iter().filter(|x| x.is_finite()).count();
        assert!(reached(&d2) < reached(&d) / 2, "{} {}", reached(&d2), reached(&d));
        // an unreachable traversable target: the whole search, identical
        let island = (0..h * w).find(|&c| trav[c] && d[c].is_infinite());
        if let Some(island) = island {
            assert_eq!(dijkstra_to(&trav, &cost, h, w, 0.05, start, &[island]).1, pred);
        }
        assert_eq!(dijkstra_to(&trav, &cost, h, w, 0.05, start, &[]), (d, pred));
    }

    #[test]
    fn bad_parameters_are_errors() {
        let ok = FrontierParams::default();
        assert_eq!(ok.validate(), Ok(()));
        let nan = f64::NAN;
        for p in [
            FrontierParams { replan_s: nan, ..ok },
            FrontierParams { replan_s: -1.0, ..ok },
            FrontierParams { lookahead: nan, ..ok },
            FrontierParams { soft_m: 0.0, ..ok },
            FrontierParams { clear: -0.1, ..ok },
            FrontierParams {
                blind: f64::INFINITY,
                ..ok
            },
            FrontierParams {
                target_timeout_s: 0.0,
                ..ok
            },
            FrontierParams { ban_r: nan, ..ok },
        ] {
            let err = FrontierPlanner::new(p).expect_err("invalid");
            assert!(err.0.starts_with("FrontierParams."), "{err}");
        }
    }

    #[test]
    fn frontier_needs_an_unknown_4_neighbour_and_a_minimum_size() {
        // '.' free, '#' obstacle, ' ' unknown
        let rows = ["##### ", "#...# ", "#.... ", "#...# ", "##### "];
        let (obst, free) = (grid_of(&rows, '#'), grid_of(&rows, '.'));
        let fr = frontier_cells(&obst, &free, 5, 6, 1, 0);
        // only the free cell in the gap touches unknown by an edge
        assert!(count(&fr) == 1 && fr[2 * 6 + 4]);
        assert_eq!(count(&frontier_cells(&obst, &free, 5, 6, 2, 0)), 0);
    }

    #[test]
    fn small_unknown_holes_make_no_frontier() {
        let rows = ["#####", "#...#", "#. .#", "#...#", "#####"];
        let (obst, free) = (grid_of(&rows, '#'), grid_of(&rows, '.'));
        // 4 free cells touch the hole by an edge; they form one 8-connected group
        assert_eq!(count(&frontier_cells(&obst, &free, 5, 5, 4, 0)), 4);
        assert_eq!(count(&frontier_cells(&obst, &free, 5, 5, 5, 0)), 0);
        assert_eq!(count(&frontier_cells(&obst, &free, 5, 5, 4, 2)), 0);
    }

    /// Distance to the nearest obstacle, by trying them all.
    fn brute_distance(obst: &[bool], h: usize, w: usize) -> Vec<f64> {
        (0..h * w)
            .map(|c| {
                let d2 = (0..h * w)
                    .filter(|&o| obst[o])
                    .map(|o| (c / w).abs_diff(o / w).pow(2) + (c % w).abs_diff(o % w).pow(2))
                    .min()
                    .unwrap();
                (d2 as f64).sqrt()
            })
            .collect()
    }

    #[test]
    fn distance_transform_is_exact() {
        // pseudo-random obstacle patterns (linear congruential generator), several densities and shapes
        let mut state = 12345u64;
        let mut rand = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        let cases = [
            (1, 1, 1.0),
            (1, 9, 0.2),
            (9, 1, 0.2),
            (17, 23, 0.02),
            (30, 12, 0.3),
            (25, 25, 0.004),
        ];
        for (h, w, density) in cases {
            let mut obst: Vec<bool> = (0..h * w).map(|_| rand() < density).collect();
            obst[(h / 2) * w + w / 2] = true; // at least one
            assert_eq!(
                distance_transform(&obst, h, w),
                brute_distance(&obst, h, w),
                "{h} x {w}"
            );
        }
        // no obstacle: the distance to cell (-1, 0)
        let (r2, r5, r8) = (2f64.sqrt(), 5f64.sqrt(), 8f64.sqrt());
        assert_eq!(distance_transform(&[false; 6], 2, 3), [1.0, r2, r5, 2.0, r5, r8]);
    }

    #[test]
    fn dijkstra_goes_around_walls_and_equal_costs_leave_by_decreasing_index() {
        // '#' not traversable; cells 0..12 row by row, start = 4 (left of the wall)
        let rows = ["....", ".##.", "...."];
        let trav = grid_of(&rows, '.');
        let (d, pred) = dijkstra(&trav, &[1.0; 12], 3, 4, 1.0, 4);
        assert_eq!((d[4], pred[4]), (0.0, NO_PRED));
        assert_eq!((d[5], pred[5]), (f64::INFINITY, NO_PRED));
        assert_eq!((d[0], d[1], d[2]), (1.0, SQRT_2, SQRT_2 + 1.0));
        // cell 7, behind the wall, costs the same through the top (2) and the bottom (10): cells 2 and 10
        // tie, the larger index leaves the queue first and becomes the predecessor
        assert_eq!(d[2], d[10]);
        assert_eq!((d[7], pred[7]), (d[2] + SQRT_2, 10));
        // an edge costs its length x the mean cost of its two cells
        let mut cost = [1.0; 12];
        cost[0] = 3.0;
        let (d, _) = dijkstra(&trav, &cost, 3, 4, 0.5, 4);
        assert_eq!(d[0], 0.5 * 2.0);
    }

    #[test]
    fn plans_through_the_door() {
        let g = room(0.8);
        let mut pl = FrontierPlanner::new(FrontierParams::default()).unwrap();
        let pose = Pose2::new(-0.5, 0.5, 0.0);
        pl.plan(0.0, pose, &g, &[], 0.0);
        assert!(!pl.done());
        let target = pl.target().unwrap();
        assert!(target[0] > 0.9 && target[1].abs() < 0.4);
        let path = pl.path().unwrap();
        assert_eq!(path[path.len() - 1], target);
        assert_eq!(g.cell(path[0]), g.cell([pose.x, pose.y]));
        // consecutive path points are neighbouring cells
        assert!(path.windows(2).all(|s| distance(s[0], s[1]) < 0.05 * 1.5));
        let h = pl.heading(pose).unwrap();
        assert!(-std::f64::consts::FRAC_PI_2 < h && h < 0.1); // toward the door: right and ahead
        assert!(pl.frontier().iter().all(|q| q[0] > 0.9 && q[1].abs() < 0.4));
    }

    #[test]
    fn closed_or_too_narrow_means_done() {
        for door_w in [0.0, 0.25] {
            let mut pl = FrontierPlanner::new(FrontierParams::default()).unwrap();
            pl.plan(0.0, Pose2::default(), &room(door_w), &[], 0.0);
            assert!(pl.done() && pl.path().is_none() && pl.target().is_none());
            assert_eq!(pl.heading(Pose2::default()), None);
        }
    }

    /// A planner with look again at 1.2 m.
    fn looking_again() -> FrontierPlanner {
        let mut pl = FrontierPlanner::new(FrontierParams::default()).unwrap();
        pl.look_again_m = 1.2;
        pl
    }

    #[test]
    fn look_again_gives_a_viewpoint_near_an_unreachable_frontier_once() {
        // door 0.3 m: a frontier (6 cells) but too narrow to pass (clearance <= 0.158 < 0.18): done without
        // look again
        let g = room(0.3);
        let far = Pose2::new(-0.8, -0.8, 0.0);
        let mut pl = FrontierPlanner::new(FrontierParams::default()).unwrap();
        pl.plan(0.0, far, &g, &[], 0.0);
        assert!(pl.done() && !pl.frontier().is_empty());
        // with it: a viewpoint 0.5-1.2 m from the door's frontier, with a path from the robot
        let mut pl = looking_again();
        pl.plan(0.0, far, &g, &[], 0.0);
        let (f, v) = (pl.look_again().unwrap(), pl.target().unwrap());
        assert!(!pl.done() && f[0] > 0.9 && f[1].abs() < 0.2);
        assert!((0.5 - 0.05..=1.2 + 0.05).contains(&distance(f, v)), "{f:?} {v:?}");
        let path = pl.path().unwrap();
        assert_eq!(
            (g.cell(path[0]), path[path.len() - 1]),
            (g.cell([far.x, far.y]), v)
        );
        // as close to the door's frontier as the camera sees (blind = 0.5 m), not the nearest to the robot
        assert!(distance(f, v) < 0.5 + 0.06, "{f:?} {v:?}");
        // looked from there: no other viewpoint for the same frontier, done
        pl.looked_again();
        pl.plan(1.0, Pose2::new(v[0], v[1], 0.0), &g, &[], 0.0);
        assert!(pl.done() && pl.look_again().is_none() && pl.target().is_none());
    }

    #[test]
    fn look_again_viewpoint_can_be_where_the_robot_stands_and_is_given_up_on_timeout() {
        let g = room(0.3);
        let mut pl = looking_again();
        // 0.5 m from the door's frontier (x 0.975): here is the viewpoint
        pl.plan(0.0, Pose2::new(0.475, 0.0, 0.0), &g, &[], 0.0);
        assert_eq!(g.cell(pl.target().unwrap()), g.cell([0.475, 0.0]));
        // a farther robot that never gets to its viewpoint: given up after target_timeout_s, then done
        let mut pl = looking_again();
        let far = Pose2::new(-0.8, -0.8, 0.0);
        pl.plan(0.0, far, &g, &[], 0.0);
        let v = pl.target().unwrap();
        pl.plan(20.0, far, &g, &[], 0.0);
        assert_eq!(pl.target(), Some(v)); // kept
        pl.plan(31.0, far, &g, &[], 0.0);
        // given up: the door's frontier is within 1.2 + 0.5 m of the used viewpoint: none left
        assert!(pl.done() && pl.target().is_none());
        // a ban (blocked twice) gives it up too
        let mut pl = looking_again();
        pl.plan(0.0, far, &g, &[], 0.0);
        pl.ban(1.0);
        assert!(pl.banned().is_empty());
        pl.plan(2.0, far, &g, &[], 0.0);
        assert!(pl.done());
    }

    #[test]
    fn a_reachable_frontier_comes_before_look_again() {
        let mut pl = looking_again();
        pl.plan(0.0, Pose2::new(-0.5, 0.5, 0.0), &room(0.8), &[], 0.0);
        assert!(!pl.done() && pl.look_again().is_none());
        assert!(pl.target().unwrap()[0] > 0.9);
    }

    #[test]
    fn nothing_known_or_robot_outside_gives_no_plan() {
        let mut pl = FrontierPlanner::new(FrontierParams::default()).unwrap();
        let empty = OccupancyGrid::new(OccupancyGridParams::default()).unwrap();
        pl.plan(0.0, Pose2::default(), &empty, &[], 0.0);
        assert!(!pl.done() && pl.path().is_none());
        pl.plan(0.0, Pose2::new(10.0, 0.0, 0.0), &room(0.8), &[], 0.0);
        assert!(!pl.done() && pl.path().is_none());
    }

    #[test]
    fn timeout_bans_the_target_and_the_only_frontier_is_retried() {
        let g = room(0.8);
        let mut pl = FrontierPlanner::new(FrontierParams {
            target_timeout_s: 5.0,
            ..Default::default()
        })
        .unwrap();
        pl.plan(0.0, Pose2::default(), &g, &[], 0.0);
        let first = pl.target().unwrap();
        pl.plan(6.0, Pose2::default(), &g, &[], 0.0);
        // not reached: banned; the door is the only frontier, so the ban is lifted at once
        assert!(!pl.done() && pl.banned().is_empty());
        assert!(distance(pl.target().unwrap(), first) < 0.5);
    }
}
