//! Port of runtime/slam_live.py: the navigator in the SLAM-corrected frame ([slam] live, off by default).
//!
//! The shadow's worker publishes a [`Correction`] each time a loop closure re-optimised the current chunk's
//! pose graph: the map <- odom correction at each of the chunk's frames. [`Live`], in the perception loop:
//!   - `pose()`: the navigator's pose is T o odometry, T the correction in use (constant between swaps);
//!   - `poll()`, after each navigator step: on a new correction, the navigator's grid is copied and rebuilt in
//!     a thread (every keyframe moved to its corrected pose, then replay; never in the perception loop). Once
//!     done, the keyframes the navigator took meanwhile are added to the copy (moved likewise), the copy
//!     replaces the navigator's grid, and the new T is used from the next frame on: pose and map change
//!     together.
//!
//! Every keyframe of the navigator's grid holds the pose H(t_k) o q_k (q_k its odometry pose), H = `held`, the
//! last correction applied; a new correction C moves each to C(t_k) o H(t_k)^-1 o pose_k (see slam_live.py).
//!
//! Python reads `shadow.correction` and `len(shadow.chunks)` from the loop's thread without a lock (the
//! worker replaces the correction object, never changes it). Here the shadow shares them through
//! [`LiveShared`].

use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use navette_core::geometry::Pose2;
use navette_core::occupancy_grid::OccupancyGrid;

use super::{compose, inverse, wrap, Pose3, SlamLive};
use crate::controller::Log;
use crate::nav_loop::{grid_map, grid_map_mut, Nav};

/// A chunk's corrections after its version-th loop closure: frame times `t` and map <- odom corrections `T`.
/// Built by the shadow's worker, never changed afterwards.
#[derive(Clone, Debug, PartialEq)]
pub struct Correction {
    /// The chunk's index (None: the constant correction a [`Live`] holds before its first rebuild).
    pub chunk: Option<usize>,
    pub version: usize,
    pub t: Vec<f64>,
    pub big_t: Vec<Pose3>,
}

impl Correction {
    pub fn new(chunk: Option<usize>, version: usize, t: Vec<f64>, big_t: Vec<Pose3>) -> Self {
        Self {
            chunk,
            version,
            t,
            big_t,
        }
    }

    /// The last correction (`T[-1]`).
    pub fn last(&self) -> Pose3 {
        *self.big_t.last().expect("a correction has at least one frame")
    }

    /// The correction of the frame nearest `time` (slam_live.py `Correction.at` for one time).
    pub fn at(&self, time: f64) -> Pose3 {
        let n = self.t.len();
        if n == 1 {
            return self.big_t[0];
        }
        // np.searchsorted (side left): the first index with t[i] >= time, clipped to [1, n - 1]
        let i = self.t.partition_point(|&v| v < time).clamp(1, n - 1);
        // the nearer of the two neighbours
        let i = if (time - self.t[i - 1]) < (self.t[i] - time) {
            i - 1
        } else {
            i
        };
        self.big_t[i]
    }
}

/// slam_live.py `moved`: keyframe poses at `times`, holding the correction `held`, moved to the correction c:
/// C(t) o H(t)^-1 o pose.
pub fn moved(c: &Correction, held: &Correction, times: &[f64], poses: &[Pose3]) -> Vec<Pose3> {
    times
        .iter()
        .zip(poses)
        .map(|(&t, &p)| compose(c.at(t), compose(inverse(held.at(t)), p)))
        .collect()
}

/// What the shadow shares with its [`Live`]: its latest published correction and its number of chunks
/// (Python: `shadow.correction`, `len(shadow.chunks)`).
#[derive(Debug, Default)]
pub struct LiveShared {
    pub correction: Option<Arc<Correction>>,
    pub n_chunks: usize,
}

pub type SharedLive = Arc<Mutex<LiveShared>>;

type Rebuilt = Result<(OccupancyGrid, f64), String>;

struct Job {
    correction: Arc<Correction>,
    t_last: f64,
    thread: JoinHandle<Rebuilt>,
}

fn pose3(p: &Pose2) -> Pose3 {
    [p.x, p.y, p.theta]
}

fn pose2(p: Pose3) -> Pose2 {
    Pose2::new(p[0], p[1], p[2])
}

/// slam_live.py `SlamLive`.
pub struct Live {
    shared: SharedLive,
    log: Log,
    last_t: f64,
    last_odom: Pose3,
    pub status: String,
    chunk: usize,
    t_start: f64,
    held: Arc<Correction>,
    applied: Option<(Option<usize>, usize)>,
    job: Option<Job>,
    /// rebuilds started so far (the job under way's number: an identity for the bindings)
    jobs: u64,
}

impl Live {
    pub fn new(shared: SharedLive, log: Log) -> Self {
        let mut s = Self {
            shared,
            log,
            last_t: f64::NEG_INFINITY,
            last_odom: [0.0; 3],
            status: "SLAM live".into(),
            chunk: 0,
            t_start: f64::NEG_INFINITY,
            held: Arc::new(Correction::new(None, 0, vec![0.0], vec![[0.0; 3]])),
            applied: None,
            job: None,
            jobs: 0,
        };
        s.start(false);
        s
    }

    /// (chunk, version) of the correction applied last, None: none (Python: `applied`).
    pub fn applied(&self) -> Option<(Option<usize>, usize)> {
        self.applied
    }

    /// The correction the navigator's keyframes hold, per frame (Python: `held`).
    pub fn held_correction(&self) -> Arc<Correction> {
        self.held.clone()
    }

    /// A map rebuild is under way (Python: `job is not None`).
    pub fn rebuilding(&self) -> bool {
        self.job.is_some()
    }

    /// The rebuild's thread is still working (Python: `job["thread"].is_alive()`).
    pub fn rebuild_running(&self) -> bool {
        self.job.as_ref().is_some_and(|j| !j.thread.is_finished())
    }

    /// The rebuild under way's number (1, 2, ...: an identity), None: none.
    pub fn job_serial(&self) -> Option<u64> {
        self.job.as_ref().map(|_| self.jobs)
    }

    /// Wait for the rebuild under way, if any, to finish (10 s at most; tests: Python's
    /// `job["thread"].join(10)`). The swap is still the next poll's.
    pub fn wait_rebuild(&self) {
        if let Some(j) = &self.job {
            let t_end = Instant::now() + std::time::Duration::from_secs(10);
            while !j.thread.is_finished() && Instant::now() < t_end {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    }

    fn snapshot(&self) -> (Option<Arc<Correction>>, usize) {
        let g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        (g.correction.clone(), g.n_chunks)
    }

    fn finish(&mut self, grid: Option<&mut OccupancyGrid>) {
        let job = self.job.take().expect("a job");
        let c = job.correction;
        let result = job
            .thread
            .join()
            .unwrap_or_else(|_| Err("the rebuild thread panicked".into()));
        let (mut rebuilt, ms) = match result {
            Ok(r) => r,
            Err(e) => {
                // not retried: the next loop closure brings a new one
                self.applied = Some((c.chunk, c.version));
                (self.log)(&format!("slam live: map rebuild failed: {e}"));
                return;
            }
        };
        let Some(grid) = grid else {
            return; // a job only starts for a navigator with a grid
        };
        let kfs = grid.keyframes();
        let times: Vec<f64> = kfs.iter().map(|k| k.t).collect();
        // taken during the rebuild: np.searchsorted(times, t_last, side="right")
        let start = times.partition_point(|&v| v <= job.t_last);
        // (they were taken with held's newest value, which held.at gives after its last frame)
        let tail_poses: Vec<Pose3> = kfs[start..].iter().map(|k| pose3(&k.pose)).collect();
        let tail = moved(&c, &self.held, &times[start..], &tail_poses);
        // OccupancyGrid.append_keyframes: as update(force=True), same scan, sigma, height, range
        for (k, p) in kfs[start..].iter().zip(tail) {
            rebuilt.update(k.t, pose2(p), &k.scan, k.sigma, k.h, k.max_range, true);
        }
        std::mem::swap(grid, &mut rebuilt); // OccupancyGrid.swap
        self.use_correction(c, times.len(), ms);
    }

    /// c is now held by every keyframe (rebuilt) and gives the poses from the next frame on.
    fn use_correction(&mut self, c: Arc<Correction>, n_keyframes: usize, ms: f64) {
        let q = self.last_odom;
        let (a, b) = (compose(self.held.last(), q), compose(c.last(), q));
        let jump_m = (b[0] - a[0]).hypot(b[1] - a[1]);
        let jump_deg = wrap(b[2] - a[2]).to_degrees().abs();
        self.applied = Some((c.chunk, c.version));
        if let Some(k) = c.chunk {
            self.chunk = k;
        }
        self.status = format!("SLAM live: corrected {jump_m:.2} m {jump_deg:.0} deg");
        (self.log)(&format!(
            "slam live: loop {} of chunk {}: pose moved {jump_m:.2} m {jump_deg:.1} deg, map rebuilt from \
             {n_keyframes} keyframes in {ms:.0} ms",
            c.version,
            c.chunk.map_or("None".to_string(), |k| k.to_string())
        ));
        self.held = c;
    }
}

impl SlamLive for Live {
    fn start(&mut self, keep: bool) {
        if keep {
            return;
        }
        let (c, n_chunks) = self.snapshot();
        self.chunk = n_chunks.saturating_sub(1);
        self.t_start = self.last_t;
        let same = c.as_ref().filter(|c| c.chunk == Some(self.chunk));
        // the correction the grid's keyframes hold: one constant T until the first rebuild
        let t = same.map_or([0.0; 3], |c| c.last());
        self.held = Arc::new(Correction::new(None, 0, vec![0.0], vec![t]));
        self.applied = same.map(|c| (c.chunk, c.version));
        self.job = None; // a rebuild under way is dropped (its thread finishes on its own)
    }

    fn pose(&mut self, t: f64, pose: (f64, f64, f64)) -> (f64, f64, f64) {
        self.last_t = t;
        self.last_odom = [pose.0, pose.1, pose.2];
        let p = compose(self.held.last(), self.last_odom);
        (p[0], p[1], p[2])
    }

    fn poll(&mut self, nav: &mut dyn Nav) {
        if let Some(job) = &self.job {
            if !job.thread.is_finished() {
                return;
            }
            // the map lent by the navigator (with_grid_mut: a Python navigator's, behind its lock)
            grid_map_mut(nav, |g| self.finish(g));
        }
        let (c, _) = self.snapshot();
        let Some(c) = c else { return };
        if Some((c.chunk, c.version)) == self.applied || c.t.is_empty() {
            return;
        }
        if c.chunk != Some(self.chunk) && c.t[0] < self.t_start {
            return; // a chunk this navigator did not drive in
        }
        let copy = grid_map(nav, |g| g.filter(|g| !g.keyframes().is_empty()).cloned());
        let Some(mut copy) = copy else {
            // nothing mapped yet (or a navigator without a map): only the pose changes
            self.use_correction(c, 0, 0.0);
            return;
        };
        let t_last = copy.keyframes().last().expect("not empty").t;
        let (correction, held) = (c.clone(), self.held.clone());
        let thread = std::thread::Builder::new()
            .name("navette-slam-live".into())
            .spawn(move || -> Rebuilt {
                let t0 = Instant::now();
                let kfs = copy.keyframes();
                let times: Vec<f64> = kfs.iter().map(|k| k.t).collect();
                let poses: Vec<Pose3> = kfs.iter().map(|k| pose3(&k.pose)).collect();
                let new = moved(&correction, &held, &times, &poses);
                for (k, p) in copy.keyframes_mut().iter_mut().zip(new) {
                    k.pose = pose2(p);
                }
                copy.replay();
                Ok((copy, t0.elapsed().as_secs_f64() * 1e3))
            })
            .expect("spawn the slam live rebuild");
        self.jobs += 1;
        self.job = Some(Job {
            correction: c,
            t_last,
            thread,
        });
    }

    fn status(&self) -> String {
        self.status.clone()
    }

    fn held(&self) -> Pose3 {
        self.held.last()
    }
}
