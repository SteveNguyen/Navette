//! Port of runtime/slam_shadow.py: SLAM in shadow mode (docs/SLAM.md, version 2; config [slam], off by default).
//! The run builds a map, saves it per home, and relocalises in it on START when its pose is unsure. Nothing here
//! changes what the robot does, except the relocalisation turn in place at such a START (`RelocLook`, slam/mod.rs).
//! With [slam] live, the navigator's pose and map follow the current chunk's loop closures (slam::live; published
//! by `publish`). See slam_shadow.py's docstring for the why of each part (chunks, the reference, confirmed
//! chunks, refinement, placement updates, retry while driving, keyframe images, inspection files, threaded mode);
//! the measured settings are the constants below.
//!
//! Threads. Python's SlamShadow is one object read and written by the perception loop and its worker thread
//! without locks. Here the state the worker works on is [`ShadowCore`] (behind a mutex the worker holds for each
//! job), and what the loop reads while the worker works (status, the relocalising and saving flags, the picture,
//! the chunks' places and frames, the published correction) is published by the core after each job into a
//! small shared part, so that the loop never waits for a relocalisation or a save. The handling detector is
//! shared (the loop feeds it, the worker clears it), as in Python.
//!
//! Test injection (the Python tests monkeypatch module functions): [`Hooks`] (the relocalisers, the landmark
//! builder, refine_agree, `_refine`, `_locate`, the relocalisation worker), [`ShadowCore::trim`] (`TRIM`) and
//! [`ShadowCore::xfeat`] / [`ShadowCore::camera`].

use std::collections::{BTreeMap, HashMap};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use navette_core::geometry::Point2;
use navette_core::scan::Scan;
use navette_vision::image::Gray;
use serde_json::{json, Value};

use super::frontend::{SlamFrontEnd, Submap};
use super::georeloc::{build_landmarks, GeoParams};
use super::live::{Correction, Live, LiveShared, SharedLive};
use super::mapstore::{self, SavedMap};
use super::maptools::{self, lm_moved, merge, prior_layers, trim, MapCheck, PRIOR_WALL_FRAC};
use super::places::{
    orb_features, Entry, FloorCamera, PlaceDB, PlaceResult, Rel, View, Vocabulary, N_FEATURES,
};
use super::reloc::{local, map_layers, RelocParams};
use super::reloc_worker::{
    entries_info, load_map, relocalise_reference, EntriesInfo, Extras, RelocWorker, Relocaliser,
    Relocalisers, WorkerFactory, WorkerPaths,
};
use super::view::{jpeg, SlamView};
use super::xfeat::FeatureExtractor;
use super::{compose, inverse, wrap, Pose3, Slam, SlamLive};
use crate::config::{Config, Slam as SlamCfg};
use crate::controller::{panic_message, Log};
use crate::handling::HandlingDetector;
use crate::interfaces::ImuSample;
use crate::numpy::py_hypot;
use crate::slam::data::py_float_repr;
use crate::slam::metrics::np_mean;

pub use maptools::{CELL_M, TRIM};

/// frames waiting for the worker (~40 s at 7.5 Hz) before new ones are dropped
pub const MAX_QUEUE: usize = 300;
/// place keyframes: driven this far
pub const KF_MOVE_M: f64 = 0.5;
/// ... at least this long after the last one
pub const KF_GAP_S: f64 = 0.3;
/// Scan refinement of an accepted image vote (refine_agree; see slam_shadow.py for the offline measures).
/// The second fit: the look + the submaps begun within this distance driven after it
pub const REFINE_M: f64 = 1.0;
/// ... or what is closed when this far driven (a long open submap)
pub const REFINE_MAX_M: f64 = 3.0;
/// the two fits must agree within this ...
pub const REFINE_AGREE_M: f64 = 0.2;
pub const REFINE_AGREE_DEG: f64 = 5.0;
/// ... and the second stay this close to the vote
pub const REFINE_MAX_JUMP_M: f64 = 1.0;
/// the fits' window around the vote
pub const REFINE_XY_M: f64 = 2.5;
pub const REFINE_TH_DEG: f64 = 15.0;
/// Retry while driving (a chunk without a place): every RETRY_M driven, the last RETRY_VIEWS place keyframes.
pub const RETRY_M: f64 = 2.0;
pub const RETRY_VIEWS: usize = 12;
/// Placement updates: a full look's placement within these of the chunk's joins its fixes.
pub const FIX_GATE_M: f64 = 0.5;
pub const FIX_GATE_DEG: f64 = 10.0;
/// a full look with fewer views (stopped early) is not relocalised
pub const FIX_MIN_VIEWS: usize = 6;
/// the page's map picture: redrawn this often while mapping (and after a relocalisation / handling)
pub const VIEW_S: f64 = 3.0;

/// slam/matches.csv's columns.
pub const MATCH_COLS: [&str; 18] = [
    "t",
    "chunk",
    "query",
    "kind",
    "ref",
    "guess_x",
    "guess_y",
    "guess_th_deg",
    "dx",
    "dy",
    "dth_deg",
    "score",
    "n",
    "n_obs",
    "sigma_xy",
    "sigma_th_deg",
    "accepted",
    "reason",
];

// ------------------------------------------------------------------ Python's formatting

/// f"{x:.{prec}f}", f"{x:+.{prec}f}" with plus ("nan", "inf" as Python writes them).
pub fn pyf(x: f64, prec: usize, plus: bool) -> String {
    let sign = if plus && (x.is_nan() || x >= 0.0 && !x.is_sign_negative()) {
        "+"
    } else {
        ""
    };
    if x.is_nan() {
        return format!("{sign}nan");
    }
    if x.is_infinite() {
        return if x > 0.0 {
            format!("{sign}inf")
        } else {
            "-inf".into()
        };
    }
    format!("{sign}{x:.prec$}")
}

fn f2(x: f64) -> String {
    pyf(x, 2, false)
}

fn f0(x: f64) -> String {
    pyf(x, 0, false)
}

/// A JSON value as Python's json.dump writes it (floats as repr, NaN / Infinity, keys in order).
#[derive(Clone, Debug, PartialEq)]
pub enum PyJson {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<PyJson>),
    Dict(Vec<(String, PyJson)>),
}

impl PyJson {
    fn floats(v: &[f64]) -> Self {
        PyJson::List(v.iter().map(|&x| PyJson::Float(x)).collect())
    }

    fn opt_floats(v: Option<&[f64]>) -> Self {
        v.map_or(PyJson::Null, Self::floats)
    }

    fn write(&self, out: &mut String, indent: usize, level: usize) {
        let pad = |out: &mut String, l: usize| {
            out.push('\n');
            out.push_str(&" ".repeat(indent * l));
        };
        match self {
            PyJson::Null => out.push_str("null"),
            PyJson::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            PyJson::Int(i) => out.push_str(&i.to_string()),
            PyJson::Float(x) => out.push_str(&match py_float_repr(*x).as_str() {
                "nan" => "NaN".to_string(),
                "inf" => "Infinity".to_string(),
                "-inf" => "-Infinity".to_string(),
                s => s.to_string(),
            }),
            PyJson::Str(s) => {
                out.push_str(&super::data::py_json_dumps(&Value::String(s.clone())));
            }
            PyJson::List(a) if a.is_empty() => out.push_str("[]"),
            PyJson::List(a) => {
                out.push('[');
                for (k, x) in a.iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    pad(out, level + 1);
                    x.write(out, indent, level + 1);
                }
                pad(out, level);
                out.push(']');
            }
            PyJson::Dict(d) if d.is_empty() => out.push_str("{}"),
            PyJson::Dict(d) => {
                out.push('{');
                for (k, (key, x)) in d.iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    pad(out, level + 1);
                    out.push_str(&super::data::py_json_dumps(&Value::String(key.clone())));
                    out.push_str(": ");
                    x.write(out, indent, level + 1);
                }
                pad(out, level);
                out.push('}');
            }
        }
    }

    /// json.dump(self, f, indent=indent).
    pub fn dumps_indent(&self, indent: usize) -> String {
        let mut s = String::new();
        self.write(&mut s, indent, 0);
        s
    }
}

/// One row of Python's csv.writer (QUOTE_MINIMAL, "\r\n").
fn csv_row(fields: &[String]) -> String {
    let mut s = String::new();
    for (k, f) in fields.iter().enumerate() {
        if k > 0 {
            s.push(',');
        }
        if f.contains([',', '"', '\r', '\n']) || (fields.len() == 1 && f.is_empty()) {
            s.push('"');
            s.push_str(&f.replace('"', "\"\""));
            s.push('"');
        } else {
            s.push_str(f);
        }
    }
    s.push_str("\r\n");
    s
}

// ------------------------------------------------------------------ module functions

/// A new place keyframe at (t, x, y, camera heading)? last: the previous one (t, x, y, cam) or None.
pub fn place_keyframe(
    last: Option<(f64, f64, f64, f64)>,
    t: f64,
    x: f64,
    y: f64,
    cam: f64,
    view_deg: f64,
) -> bool {
    let Some(last) = last else { return true };
    if t - last.0 < KF_GAP_S {
        return false;
    }
    py_hypot(x - last.1, y - last.2) >= KF_MOVE_M || wrap(cam - last.3).to_degrees().abs() >= view_deg
}

/// Is the scan refinement of an image vote trusted? (ok, reason). look_fit: the floor-scan fit of the look's
/// submaps alone, driven_fit: of the look + REFINE_M driven after it (map poses, or None when there was nothing
/// to fit). See slam_shadow.py.
pub fn refine_agree(vote: Pose3, look_fit: Option<Pose3>, driven_fit: Option<Pose3>) -> (bool, String) {
    let (Some(a), Some(b)) = (look_fit, driven_fit) else {
        return (false, "no fit".into());
    };
    let d = py_hypot(a[0] - b[0], a[1] - b[1]);
    let dth = wrap(a[2] - b[2]).to_degrees().abs();
    if d > REFINE_AGREE_M || dth > REFINE_AGREE_DEG {
        return (false, format!("fits disagree by {} m {} deg", f2(d), f0(dth)));
    }
    let jump = py_hypot(b[0] - vote[0], b[1] - vote[1]);
    if jump > REFINE_MAX_JUMP_M {
        return (false, format!("fit {} m from the vote", f2(jump)));
    }
    (true, "ok".into())
}

fn expanduser(p: &str) -> PathBuf {
    if p == "~" || p.starts_with("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(p.trim_start_matches('~').trim_start_matches('/'));
        }
    }
    PathBuf::from(p)
}

fn ps(p: &Path) -> String {
    p.display().to_string()
}

// ------------------------------------------------------------------ chunks and looks

/// A look's scan refinement waiting (Python's `c.refine` dict).
#[derive(Clone, Debug, PartialEq)]
pub struct Refine {
    pub vote: Pose3,
    pub anchor: Pose3,
    /// the look's first front-end frame
    pub start: i64,
    /// the chunk's frames when the look ended
    pub end: usize,
    /// the look's inspection folder number (0: none)
    pub look_n: usize,
    pub retry: bool,
    pub anchor_frame: Option<i64>,
}

/// A relocalisation look (Python's look dicts): the views and their anchor (x, y, camera heading in odom).
#[derive(Clone, Debug)]
pub struct Look {
    pub anchor: Pose3,
    pub views: Vec<View>,
    pub grays: Vec<Gray>,
    /// the last view's heading relative to the anchor
    pub last: Option<f64>,
    pub start: i64,
    pub anchor_frame: Option<i64>,
    pub retry: bool,
    /// a full look's chunk (a placement fix)
    pub chunk: Option<u64>,
}

/// The frames between two handlings: their own SLAM front end and keyframe images, in the odometry frame
/// (slam_shadow.py `Chunk`).
#[derive(Clone, Debug)]
pub struct Chunk {
    /// an identity (Python: the object's)
    pub id: u64,
    pub fe: SlamFrontEnd,
    pub db: PlaceDB,
    /// (t, x, y, camera heading) of the last place keyframe
    pub last_kf: Option<(f64, f64, f64, f64)>,
    /// map <- this chunk's loop-corrected frame, once known (see slam_shadow.py)
    pub t: Option<Pose3>,
    /// T exact enough to merge
    pub confirmed: bool,
    pub frames: usize,
    /// odometry distance driven at each frame (fe's frame indices)
    pub cum: Vec<f64>,
    pub last_odom: Option<Pose3>,
    /// fe frame index of each place keyframe (db entry)
    pub kf_frames: Vec<i64>,
    /// cum at the last retry while driving
    pub last_retry: f64,
    /// an accepted look waiting for its scan refinement
    pub refine: Option<Refine>,
    /// placements that agree (T = their mean)
    pub fixes: Vec<Pose3>,
    /// loop closures accepted so far (the version of its published correction)
    pub loops: usize,
    /// its front end's matches written to slam/matches.csv so far
    pub n_logged: usize,
}

impl Chunk {
    pub fn new(vocab: Arc<Vocabulary>, id: u64) -> Self {
        Self {
            id,
            fe: SlamFrontEnd::new(None, true).expect("the default SLAM parameters are valid"),
            db: PlaceDB::new(vocab),
            last_kf: None,
            t: None,
            confirmed: false,
            frames: 0,
            cum: Vec::new(),
            last_odom: None,
            kf_frames: Vec::new(),
            last_retry: 0.0,
            refine: None,
            fixes: Vec::new(),
            loops: 0,
            n_logged: 0,
        }
    }

    /// This chunk as a SavedMap in the map frame (T, default its own). Closes its open submap (fe.finish).
    pub fn as_map(&mut self, t: Option<Pose3>) -> Result<SavedMap<PlaceDB>, String> {
        self.as_map_with(t, None)
    }

    /// as_map with the images moved by these corrections (one per front-end frame) instead of the front end's
    /// (the Python tests replace `fe.corrections`).
    pub fn as_map_with(
        &mut self,
        t: Option<Pose3>,
        corrections: Option<&[Pose3]>,
    ) -> Result<SavedMap<PlaceDB>, String> {
        let t = t.or(self.t).ok_or("Chunk.as_map: no T")?;
        self.fe.finish()?;
        let mut m = mapstore::from_frontend::<PlaceDB>(&self.fe, None, None);
        m.poses = m.poses.iter().map(|&p| compose(t, p)).collect();
        let mut db = PlaceDB::new(self.db.vocab.clone());
        let places = match corrections {
            Some(c) => self.places_with(c)?,
            None => self.places(),
        };
        db.extend(&places, t);
        m.places = Some(db);
        Ok(m)
    }

    /// The keyframe images at their loop-corrected poses (chunk frame): each one's odometry pose moved by the
    /// front end's correction at its frame.
    pub fn places(&self) -> PlaceDB {
        let corr = self.fe.corrections();
        self.places_with(&corr).expect("a correction per front-end frame")
    }

    /// places() with the given corrections (one per front-end frame; an image's frame past them: an error, as
    /// Python's IndexError).
    pub fn places_with(&self, corr: &[Pose3]) -> Result<PlaceDB, String> {
        let mut db = PlaceDB::new(self.db.vocab.clone());
        for k in 0..self.db.len() {
            let f = self.kf_frames[k];
            if f < 0 || f as usize >= corr.len() {
                return Err(format!(
                    "IndexError: image {k} at frame {f} of {} corrections",
                    corr.len()
                ));
            }
            let pose = compose(corr[self.kf_frames[k] as usize], self.db.poses[k]);
            db.add(Entry {
                pose,
                kp: self.db.kps[k].clone(),
                desc: self.db.descs[k].clone(),
                tag: self.db.tags[k],
                hist: Some(self.db.hists[k].clone()),
                xf: self.db.xfs[k].clone(),
                att: self.db.atts[k],
                lm: None,
            });
        }
        Ok(db)
    }
}

// ------------------------------------------------------------------ hooks

/// georeloc.build_landmarks(db, camera, only=...) -> landmarks built.
pub type LandmarksFn = dyn Fn(&mut PlaceDB, Option<&FloorCamera>, &[usize]) -> usize + Send + Sync;
/// refine_agree(vote, look_fit, driven_fit).
pub type RefineAgreeFn = dyn Fn(Pose3, Option<Pose3>, Option<Pose3>) -> (bool, String) + Send + Sync;
/// SlamShadow._refine(c, f, look_subs, driven_subs) replaced (nothing else happens: the chunk keeps its T).
pub type RefineFn = dyn Fn(&Chunk, &Refine, &[Submap], &[Submap]) + Send + Sync;
/// SlamShadow._locate(look) replaced: the look's result (no inspection files).
pub type LocateFn = dyn Fn(&Look) -> Result<PlaceResult, String> + Send + Sync;

/// What the Python tests monkeypatch, injectable: None is the real code.
#[derive(Clone, Default)]
pub struct Hooks {
    /// places.relocalise_views, georeloc.relocalise_geo (also passed to the relocalisation worker)
    pub relocalisers: Relocalisers,
    /// georeloc.build_landmarks
    pub build_landmarks: Option<Arc<LandmarksFn>>,
    /// slam_shadow.refine_agree
    pub refine_agree: Option<Arc<RefineAgreeFn>>,
    /// SlamShadow._refine
    pub refine: Option<Arc<RefineFn>>,
    /// SlamShadow._locate
    pub locate: Option<Arc<LocateFn>>,
    /// reloc_worker.RelocWorker (built at construction with reloc_process)
    pub reloc_worker: Option<Arc<WorkerFactory>>,
}

// ------------------------------------------------------------------ shared state

type KeyItem = (u64, usize, Pose3);
/// A chunk's images whose landmarks were built at a save: image index -> landmarks in the image's own frame.
type BuiltLandmarks = HashMap<usize, Option<Vec<[f32; 3]>>>;

/// A chunk as the loop sees it between the worker's jobs.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkSnap {
    pub id: u64,
    pub t: Option<Pose3>,
    pub frames: usize,
    pub confirmed: bool,
}

#[derive(Default)]
struct Pub {
    status: String,
    last: Option<PlaceResult>,
    looks: usize,
    dropped: usize,
    view_jpg: Option<Arc<Vec<u8>>>,
    view_frame: Option<Value>,
    goal: Option<Pose3>,
    saved: bool,
    chunks: Vec<ChunkSnap>,
    written_key: Vec<KeyItem>,
}

struct Shared {
    log: Log,
    handling: Mutex<HandlingDetector>,
    p: Mutex<Pub>,
    relocalising: AtomicBool,
    saving: AtomicBool,
    live: SharedLive,
    saved: Option<Arc<SavedMap<PlaceDB>>>,
    prior: OnceLock<(Vec<Point2>, Vec<Point2>)>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Shared {
    fn log(&self, s: &str) {
        (self.log)(s)
    }
    fn status(&self) -> String {
        lock(&self.p).status.clone()
    }
    fn set_status(&self, s: String) {
        lock(&self.p).status = s;
    }

    /// The saved map's (wall cell centres, observed cell centres), computed once.
    fn prior_points(&self) -> &(Vec<Point2>, Vec<Point2>) {
        self.prior.get_or_init(|| match &self.saved {
            Some(s) => prior_layers(&s.submaps, s.poses.iter().copied(), CELL_M, PRIOR_WALL_FRAC),
            None => (Vec::new(), Vec::new()),
        })
    }

    fn merged_key(chunks: &[ChunkSnap]) -> Vec<KeyItem> {
        chunks
            .iter()
            .filter(|c| c.confirmed && c.frames > 0)
            .filter_map(|c| c.t.map(|t| (c.id, c.frames, t)))
            .collect()
    }

    fn has_reference(&self, include_current: bool) -> bool {
        let p = lock(&self.p);
        let n = if include_current {
            p.chunks.len()
        } else {
            p.chunks.len().saturating_sub(1)
        };
        p.saved || p.chunks[..n].iter().any(|c| c.t.is_some() && c.frames > 0)
    }
}

// ------------------------------------------------------------------ the core: what the worker works on

/// One navigation step's data (`SlamShadow.step`'s arguments).
#[derive(Clone, Debug)]
pub struct StepArgs {
    pub t: f64,
    pub odom: Pose3,
    pub scan: Scan,
    pub cam_h: f64,
    pub cam_heading: f64,
    pub gray: Option<Gray>,
    pub driving: bool,
    pub up_c: Option<[f64; 3]>,
    pub cam_offset: (f64, f64),
    pub full_look: bool,
}

/// The shadow's state (Python's SlamShadow attributes the worker uses). Reached through
/// [`SlamShadow::with_core`] (tests and bindings, as the Python tests set attributes).
pub struct ShadowCore {
    sh: Arc<Shared>,
    pub cfg: SlamCfg,
    pub home: String,
    pub run: String,
    pub vocab: Arc<Vocabulary>,
    pub camera: Option<FloorCamera>,
    /// [slam] reloc = "geo": XFeat features of every keyframe and view, else None
    pub xfeat: Option<Box<dyn FeatureExtractor + Send>>,
    pub maps_dir: PathBuf,
    pub path: PathBuf,
    /// the saved map of the home (never replaced by a save; shared with the loop's prior)
    pub saved: Option<Arc<SavedMap<PlaceDB>>>,
    pub reloc: Option<Box<dyn Relocaliser>>,
    pub out_dir: Option<PathBuf>,
    pub chunks: Vec<Chunk>,
    pub look: Option<Look>,
    pub fix_look: Option<Look>,
    pub hooks: Hooks,
    /// slam_shadow.TRIM
    pub trim: bool,
    written_key: Vec<KeyItem>,
    lms: HashMap<usize, BuiltLandmarks>,
    check: Option<MapCheck>,
    dropped: HashMap<usize, usize>,
    view: Option<SlamView>,
    view_t: f64,
    view_failed: bool,
    next_id: u64,
}

enum Job {
    Step(Box<StepArgs>),
    BeginLook(Pose3),
    EndLook,
    UpdateView,
    PriorPoints,
    Checkpoint,
}

impl Job {
    /// Python's `fn.__name__` (the worker's failure log).
    fn name(&self) -> &'static str {
        match self {
            Job::Step(_) => "_step",
            Job::BeginLook(_) => "_begin_look",
            Job::EndLook => "end_look",
            Job::UpdateView => "_update_view",
            Job::PriorPoints => "prior_points",
            Job::Checkpoint => "_checkpoint",
        }
    }
}

impl ShadowCore {
    fn log(&self, s: &str) {
        self.sh.log(s)
    }

    pub fn status(&self) -> String {
        self.sh.status()
    }

    pub fn set_status(&self, s: impl Into<String>) {
        self.sh.set_status(s.into())
    }

    /// The current chunk.
    pub fn chunk(&self) -> &Chunk {
        self.chunks.last().expect("a chunk")
    }

    pub fn chunk_mut(&mut self) -> &mut Chunk {
        self.chunks.last_mut().expect("a chunk")
    }

    fn new_chunk(&mut self) -> Chunk {
        self.next_id += 1;
        Chunk::new(self.vocab.clone(), self.next_id)
    }

    /// What the loop reads between jobs (after each one).
    fn publish_state(&self) {
        let chunks = self
            .chunks
            .iter()
            .map(|c| ChunkSnap {
                id: c.id,
                t: c.t,
                frames: c.frames,
                confirmed: c.confirmed,
            })
            .collect();
        {
            let mut p = lock(&self.sh.p);
            p.saved = self.saved.is_some();
            p.chunks = chunks;
            p.written_key = self.written_key.clone();
        }
        lock(&self.sh.live).n_chunks = self.chunks.len();
    }

    /// A saved map, or a chunk of this run with a known place and frames (the current one too if asked).
    pub fn has_reference(&self, include_current: bool) -> bool {
        let n = if include_current {
            self.chunks.len()
        } else {
            self.chunks.len() - 1
        };
        self.saved.is_some() || self.chunks[..n].iter().any(|c| c.t.is_some() && c.frames > 0)
    }

    fn run(&mut self, job: Job) -> Result<(), String> {
        match job {
            Job::Step(a) => self.step(*a),
            Job::BeginLook(p) => {
                self.begin_look(p);
                Ok(())
            }
            Job::EndLook => self.end_look().map(|_| ()),
            Job::UpdateView => {
                self.update_view();
                Ok(())
            }
            Job::PriorPoints => {
                self.sh.prior_points();
                Ok(())
            }
            Job::Checkpoint => self.checkpoint(),
        }
    }

    // --- one step

    fn step(&mut self, a: StepArgs) -> Result<(), String> {
        self.after_handling();
        if self.fix_look.is_some() && !(a.full_look && a.driving) {
            // the full look is over
            let look = self.fix_look.take().expect("a full look");
            if look.views.len() >= FIX_MIN_VIEWS && look.chunk == Some(self.chunk().id) {
                self.update_placement(look)?;
            }
        }
        // only frames of a drive or of the relocalisation turn: idle frames add nothing, and the robot may be
        // handled while idle; carried frames never
        if lock(&self.sh.handling).active() || !(a.driving || self.look.is_some()) {
            return Ok(());
        }
        let odom = a.odom;
        {
            let c = self.chunk_mut();
            c.fe.add(a.t, odom, &a.scan, a.cam_h, a.cam_heading, false)?;
        }
        if self.chunk().fe.matches.len() > self.chunk().n_logged {
            self.log_matches(self.chunks.len() - 1, a.t)?;
        }
        if self.cfg.live {
            self.publish(self.chunks.len() - 1);
        }
        {
            let c = self.chunk_mut();
            let next = match (c.cum.last(), c.last_odom) {
                (Some(&last), Some(lo)) => last + py_hypot(odom[0] - lo[0], odom[1] - lo[1]),
                _ => 0.0,
            };
            c.cum.push(next);
            c.last_odom = Some(odom);
            c.frames += 1;
        }
        if self.chunk().refine.is_some() && self.look.is_none() {
            self.try_refine()?;
        }
        let cam = odom[2] + a.cam_heading;
        let att = a
            .up_c
            .map(|u| [u[0], u[1], u[2], a.cam_h, a.cam_offset.0, a.cam_offset.1]);
        if self.look.is_some() {
            let look = self.look.as_ref().expect("a look");
            let rel = wrap(cam - look.anchor[2]);
            if let Some(gray) = &a.gray {
                if look
                    .last
                    .is_none_or(|l| wrap(rel - l).to_degrees().abs() >= self.cfg.view_deg)
                {
                    let (kp, desc) = orb_features(gray, N_FEATURES);
                    let xf = self.xfeat_of(gray)?;
                    let look = self.look.as_mut().expect("a look");
                    look.views.push(View {
                        kp: Some(kp),
                        desc,
                        rel: Rel::Heading(rel),
                        xf,
                        att,
                    });
                    look.grays.push(gray.clone());
                    look.last = Some(rel);
                }
            }
        } else if a.driving
            && a.gray.is_some()
            && place_keyframe(
                self.chunk().last_kf,
                a.t,
                odom[0],
                odom[1],
                cam,
                self.cfg.view_deg,
            )
        {
            let gray = a.gray.as_ref().expect("a frame");
            let (kp, desc) = orb_features(gray, N_FEATURES);
            let xf = self.xfeat_of(gray)?;
            let pose = [odom[0], odom[1], cam];
            let chunk_id = self.chunk().id;
            let has_fix = self.fix_look.is_some();
            let c = self.chunks.last_mut().expect("a chunk");
            c.db.add(Entry {
                pose,
                kp: kp.clone(),
                desc: desc.clone(),
                tag: a.t,
                hist: None,
                xf: xf.clone(),
                att,
                lm: None,
            });
            c.last_kf = Some((a.t, odom[0], odom[1], cam));
            let frame = c.frames as i64 - 1;
            let fix = a.full_look && c.t.is_some() && c.refine.is_none();
            c.kf_frames.push(frame);
            if fix {
                // a full look of a placed chunk: its keyframes are also the views of a placement fix (relative
                // to its first one by odometry), relocalised when the look ends
                if !has_fix {
                    self.fix_look = Some(Look {
                        anchor: pose,
                        views: Vec::new(),
                        grays: Vec::new(),
                        last: None,
                        start: frame,
                        anchor_frame: Some(frame),
                        retry: false,
                        chunk: Some(chunk_id),
                    });
                }
                let fl = self.fix_look.as_mut().expect("a full look");
                let rel = compose(inverse(fl.anchor), pose);
                fl.views.push(View {
                    kp: Some(kp),
                    desc,
                    rel: Rel::Pose(rel),
                    xf,
                    att,
                });
            }
            let c = self.chunk();
            if c.t.is_none()
                && c.kf_frames.len() >= RETRY_VIEWS
                && c.cum.last().copied().unwrap_or(0.0) - c.last_retry >= RETRY_M
                && self.has_reference(false)
            {
                let c = self.chunk_mut();
                c.last_retry = *c.cum.last().expect("frames");
                self.retry()?;
            }
        }
        if a.t - self.view_t >= VIEW_S {
            self.view_t = a.t;
            self.update_view();
        }
        Ok(())
    }

    /// The front end's new matching attempts of chunk k: one row each in <out_dir>/slam/matches.csv, and a log
    /// line per accepted loop closure.
    fn log_matches(&mut self, k: usize, t: f64) -> Result<(), String> {
        let c = &mut self.chunks[k];
        let new: Vec<_> = c.fe.matches[c.n_logged..].to_vec();
        c.n_logged = c.fe.matches.len();
        let nan3 = [f64::NAN; 3];
        let mut rows = Vec::new();
        for m in &new {
            let g = m.guess.unwrap_or(nan3);
            let d = match (m.pose, m.guess) {
                (Some(p), Some(_)) => [p[0] - g[0], p[1] - g[1], wrap(p[2] - g[2]).to_degrees()],
                _ => nan3,
            };
            let refs: Vec<String> = m.refs.iter().map(|r| r.to_string()).collect();
            rows.push(vec![
                pyf(t, 3, false),
                k.to_string(),
                m.query.to_string(),
                m.kind.clone(),
                refs.join(" "),
                pyf(g[0], 3, false),
                pyf(g[1], 3, false),
                pyf(g[2].to_degrees(), 2, false),
                pyf(d[0], 3, false),
                pyf(d[1], 3, false),
                pyf(d[2], 2, false),
                pyf(m.score, 3, false),
                m.n.to_string(),
                m.n_obs.to_string(),
                pyf(m.sigma_xy, 3, false),
                pyf(m.sigma_th.to_degrees(), 2, false),
                (m.accepted as i32).to_string(),
                m.reason.clone(),
            ]);
            if m.accepted {
                self.log(&format!(
                    "slam: loop closure: chunk {k} submap {} ({}) on [{}]: moved {} {} m {} deg (score {}, sigma {} m)",
                    m.query,
                    m.kind,
                    refs.join(", "),
                    pyf(d[0], 2, true),
                    pyf(d[1], 2, true),
                    pyf(d[2], 1, true),
                    f2(m.score),
                    f2(m.sigma_xy)
                ));
            }
        }
        if let Some(out) = &self.out_dir {
            let path = out.join("slam").join("matches.csv");
            std::fs::create_dir_all(out.join("slam")).map_err(|e| e.to_string())?;
            let first = !path.exists();
            let mut s = String::new();
            if first {
                s.push_str(&csv_row(&MATCH_COLS.map(String::from)));
            }
            for r in &rows {
                s.push_str(&csv_row(r));
            }
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .map_err(|e| format!("{}: {e}", ps(&path)))?;
            f.write_all(s.as_bytes()).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// The frame's XFeat features ([slam] reloc = "geo"), else None.
    fn xfeat_of(&mut self, gray: &Gray) -> Result<Option<super::places::XFeatures>, String> {
        match self.xfeat.as_mut() {
            Some(x) => x.features(gray).map(Some),
            None => Ok(None),
        }
    }

    /// [slam] live: after a new loop closure of chunk k, its corrections for the navigator (slam::live).
    fn publish(&mut self, k: usize) {
        let c = &mut self.chunks[k];
        let n = c.fe.matches.iter().filter(|m| m.edge.is_some()).count();
        if n != c.loops {
            c.loops = n;
            let corr = Correction::new(Some(k), n, c.fe.times(), c.fe.corrections());
            lock(&self.sh.live).correction = Some(Arc::new(corr));
        }
    }

    // --- the page's picture (slam::view)

    /// Redraw view_jpg: the saved map, the current chunk placed by its T, the robot. Never fails the step.
    pub fn update_view(&mut self) {
        let r = catch_unwind(AssertUnwindSafe(|| self.draw_view()));
        let err = match r {
            Ok(Ok(())) => return,
            Ok(Err(e)) => e,
            Err(p) => panic_message(&p),
        };
        // the picture must never stop the mapping
        if !self.view_failed {
            self.log(&format!("slam: map view failed: {err}"));
        }
        self.view_failed = true;
    }

    fn draw_view(&mut self) -> Result<(), String> {
        if self.view.is_none() {
            let mp = match &self.saved {
                Some(s) => map_layers(&s.submaps, s.poses.iter().copied()).0,
                None => Vec::new(),
            };
            self.view = Some(SlamView::new(mp));
        }
        let status = self.status();
        let goal = lock(&self.sh.p).goal;
        let c = self.chunks.last().expect("a chunk");
        let img = match (c.t, c.last_odom) {
            (Some(t), Some(last_odom)) => {
                let m = mapstore::from_frontend::<PlaceDB>(&c.fe, None, None);
                let pts = (!m.submaps.is_empty())
                    .then(|| map_layers(&m.submaps, m.poses.iter().map(|&p| compose(t, p))).0);
                // T is map <- corrected: the robot's odometry pose moved by the latest loop correction first
                let robot = compose(t, compose(c.fe.map_to_odom(), last_odom));
                let how = if c.confirmed {
                    "scan-confirmed"
                } else {
                    "images only, ~0.3 m"
                };
                let line2 = format!("grey: saved map  orange: here ({how})");
                let view = self.view.as_mut().expect("a view");
                view.draw(pts.as_deref(), Some(robot), &status, &line2, goal)
            }
            _ => {
                let view = self.view.as_mut().expect("a view");
                view.draw(
                    None,
                    None,
                    &status,
                    "grey: saved map (this stretch not placed yet)",
                    goal,
                )
            }
        };
        let frame = self.view.as_ref().expect("a view").frame();
        let jpg = jpeg(&img, 70);
        let mut p = lock(&self.sh.p);
        p.view_frame = frame;
        p.view_jpg = Some(Arc::new(jpg));
        Ok(())
    }

    // --- the relocalisation look

    fn begin_look(&mut self, cam_pose: Pose3) {
        self.after_handling();
        let frames = self.chunk().frames as i64;
        self.look = Some(Look {
            anchor: cam_pose,
            views: Vec::new(),
            grays: Vec::new(),
            last: None,
            start: frames,
            anchor_frame: Some(frames), // its first frame (next fed)
            retry: false,
            chunk: None,
        });
    }

    /// Relocalise the look's views in the reference; on success the current chunk gets its T.
    pub fn end_look(&mut self) -> Result<Option<PlaceResult>, String> {
        let r = self.end_look_();
        self.sh.relocalising.store(false, Ordering::SeqCst);
        r
    }

    fn end_look_(&mut self) -> Result<Option<PlaceResult>, String> {
        let look = self.look.take();
        match look {
            Some(look) if self.has_reference(false) => self.relocalise(look, "relocalised", false).map(Some),
            _ => {
                self.set_status("relocalisation: no reference");
                Ok(None)
            }
        }
    }

    /// Relocalise while driving: the last RETRY_VIEWS place keyframes as a look whose anchor is the newest.
    fn retry(&mut self) -> Result<(), String> {
        let c = self.chunk();
        let n = c.db.len();
        let anchor = c.db.poses[n - 1];
        let views = (n - RETRY_VIEWS..n)
            .map(|k| View {
                kp: Some(c.db.kps[k].clone()),
                desc: c.db.descs[k].clone(),
                rel: Rel::Pose(compose(inverse(anchor), c.db.poses[k])),
                xf: c.db.xfs[k].clone(),
                att: c.db.atts[k],
            })
            .collect();
        let look = Look {
            anchor,
            views,
            grays: Vec::new(),
            last: None,
            start: c.kf_frames[n - RETRY_VIEWS],
            anchor_frame: Some(c.kf_frames[n - 1]),
            retry: true,
            chunk: None,
        };
        let r = self.relocalise(look, "relocalised while driving", true)?;
        if !r.accepted {
            self.set_status(format!(
                "not relocalised (retrying every {} m driven: {})",
                crate::nav_loop::py_g(RETRY_M),
                r.reason
            ));
        }
        Ok(())
    }

    /// The reference's extras for the worker: every earlier chunk with a known place (arrays, T).
    fn extras(&self) -> Extras {
        self.chunks[..self.chunks.len() - 1]
            .iter()
            .filter_map(|c| c.t.map(|t| (c.places().arrays(), t)))
            .collect()
    }

    /// The look's views relocalised in the reference: the look's anchor pose in the map. With reloc_process: in
    /// the low-priority worker (reloc_worker).
    fn locate(&mut self, look: &Look) -> Result<PlaceResult, String> {
        if let Some(f) = &self.hooks.locate {
            return f(look);
        }
        let use_geo = self.xfeat.is_some();
        let extras = if self.reloc.is_some() {
            self.extras()
        } else {
            Vec::new()
        };
        let (r, note, info) = if let Some(w) = self.reloc.as_mut() {
            match w.relocalise(&look.views, extras, use_geo) {
                Ok(a) => a,
                Err(e) => (
                    PlaceResult {
                        reason: e,
                        ..PlaceResult::default()
                    },
                    None,
                    EntriesInfo::new(),
                ),
            }
        } else {
            let r = self.reference();
            let (res, note) = relocalise_reference(
                &r,
                &look.views,
                self.camera.as_ref(),
                use_geo,
                &self.hooks.relocalisers,
            )?;
            let info = entries_info(&r, &res)?;
            (res, note, info)
        };
        if let Some(n) = note {
            self.log(&format!("slam: {n}"));
        }
        self.inspect(look, &info, &r)?;
        Ok(r)
    }

    /// Chunk k's placement (map <- its corrected frame) from a look: `pose` the look anchor's pose in the map,
    /// `anchor` its odometry pose, at front-end frame `frame` (moved by the loop correction there; the last
    /// frame's if not fed yet, or frame None).
    pub fn placement(c: &Chunk, pose: Pose3, anchor: Pose3, frame: Option<i64>) -> Pose3 {
        Self::placement_with(&c.fe.corrections(), pose, anchor, frame)
    }

    /// placement() given the chunk's corrections (one per front-end frame).
    pub fn placement_with(corr: &[Pose3], pose: Pose3, anchor: Pose3, frame: Option<i64>) -> Pose3 {
        let mut a = anchor;
        if !corr.is_empty() {
            let last = corr.len() as i64 - 1;
            let k = frame.map_or(last, |f| f.max(0).min(last));
            a = compose(corr[k as usize], a);
        }
        compose(pose, inverse(a))
    }

    /// A full look of the placed current chunk relocalised: its placement joins the chunk's fixes when within
    /// FIX_GATE_M / FIX_GATE_DEG of its T; T = the fixes' mean (heading: circular). confirmed unchanged.
    fn update_placement(&mut self, look: Look) -> Result<(), String> {
        if !self.has_reference(false) {
            return Ok(());
        }
        let r = self.locate(&look)?;
        if !r.accepted {
            self.log(&format!(
                "slam: full look not relocalised ({}): placement unchanged",
                r.reason
            ));
            return Ok(());
        }
        let pose = r.pose.ok_or("an accepted result without a pose")?;
        let c = self.chunk();
        let tk = Self::placement(c, pose, look.anchor, look.anchor_frame);
        let t = c.t.ok_or("a full look of an unplaced chunk")?;
        let (d, dth) = (
            py_hypot(tk[0] - t[0], tk[1] - t[1]),
            wrap(tk[2] - t[2]).to_degrees(),
        );
        if d > FIX_GATE_M || dth.abs() > FIX_GATE_DEG {
            self.log(&format!(
                "slam: full look placed {} m {} deg from the placement: not used",
                f2(d),
                pyf(dth, 1, true)
            ));
            return Ok(());
        }
        let mut fixes = if c.fixes.is_empty() {
            vec![t]
        } else {
            c.fixes.clone()
        };
        fixes.push(tk);
        let col = |k: usize| fixes.iter().map(|f| f[k]).collect::<Vec<f64>>();
        let sins: Vec<f64> = col(2).iter().map(|h| h.sin()).collect();
        let coss: Vec<f64> = col(2).iter().map(|h| h.cos()).collect();
        let new = [
            np_mean(&col(0)),
            np_mean(&col(1)),
            np_mean(&sins).atan2(np_mean(&coss)),
        ];
        let nf = fixes.len();
        let c = self.chunk_mut();
        c.fixes = fixes;
        c.t = Some(new);
        let status = format!(
            "placement refined by {} full look(s): moved {} m {} deg",
            nf - 1,
            f2(py_hypot(new[0] - t[0], new[1] - t[1])),
            pyf(wrap(new[2] - t[2]).to_degrees(), 1, true)
        );
        self.set_status(status.clone());
        self.log(&format!("slam: {status}"));
        self.update_view();
        Ok(())
    }

    /// The look's views voted in the reference; on success the current chunk gets its T (not confirmed: the
    /// scan refinement may confirm it).
    fn relocalise(&mut self, look: Look, what: &str, quiet_fail: bool) -> Result<PlaceResult, String> {
        let r = self.locate(&look)?;
        lock(&self.sh.p).last = Some(r.clone());
        let looks = lock(&self.sh.p).looks;
        let status = if r.accepted {
            let pose = r.pose.ok_or("an accepted result without a pose")?;
            let c = self.chunk();
            let t = Self::placement(c, pose, look.anchor, look.anchor_frame);
            let end = c.frames;
            let c = self.chunk_mut();
            c.t = Some(t);
            c.fixes = vec![t];
            c.confirmed = false;
            c.refine = Some(Refine {
                vote: pose,
                anchor: look.anchor,
                start: look.start,
                end,
                look_n: looks,
                retry: look.retry,
                anchor_frame: look.anchor_frame,
            });
            lock(&self.sh.handling).clear();
            format!(
                "{what}: x {} y {} heading {} deg ({} of {} views)",
                f2(pose[0]),
                f2(pose[1]),
                f0(pose[2].to_degrees()),
                r.cluster,
                look.views.len()
            )
        } else {
            format!("not relocalised: {} ({} views)", r.reason, look.views.len())
        };
        self.set_status(status.clone());
        if r.accepted || !quiet_fail {
            self.log(&format!("slam: {status}"));
        }
        self.update_view();
        Ok(r)
    }

    /// The place database to relocalise in: the saved map's and every earlier chunk's with a known place.
    pub fn reference(&self) -> PlaceDB {
        let mut db = PlaceDB::new(self.vocab.clone());
        if let Some(p) = self.saved.as_ref().and_then(|s| s.places.as_ref()) {
            db.extend(p, [0.0; 3]);
        }
        for c in &self.chunks[..self.chunks.len() - 1] {
            if let Some(t) = c.t {
                db.extend(&c.places(), t);
            }
        }
        db
    }

    /// The look's views and votes in <out_dir>/slam/look_<n>/ (info: {entry: (tag, pose)} of the voted map
    /// images).
    fn inspect(&mut self, look: &Look, info: &EntriesInfo, r: &PlaceResult) -> Result<(), String> {
        let Some(out) = self.out_dir.clone() else {
            return Ok(());
        };
        let n = {
            let mut p = lock(&self.sh.p);
            p.looks += 1;
            p.looks
        };
        let d = out.join("slam").join(format!("look_{n}"));
        std::fs::create_dir_all(&d).map_err(|e| format!("{}: {e}", ps(&d)))?;
        for (k, g) in look.grays.iter().enumerate() {
            let p = d.join(format!("view_{k:02}.jpg"));
            std::fs::write(&p, navette_vision::jpeg::encode_gray(g, 85))
                .map_err(|e| format!("{}: {e}", ps(&p)))?;
        }
        let mut votes = Vec::new();
        for v in &r.all_votes {
            let (tag, pose) = info
                .get(&v.entry)
                .ok_or_else(|| format!("KeyError: {}", v.entry))?;
            votes.push(PyJson::Dict(vec![
                ("view".into(), PyJson::Int(v.view as i64)),
                ("entry".into(), PyJson::Int(v.entry as i64)),
                ("entry_tag".into(), PyJson::Float(*tag)),
                ("entry_pose".into(), PyJson::floats(pose)),
                ("inliers".into(), PyJson::Int(v.weight as i64)),
                ("pose".into(), PyJson::floats(&[v.x, v.y, v.theta])),
                ("in_cluster".into(), PyJson::Bool(r.entries.contains(&v.entry))),
            ]));
        }
        let views = look
            .views
            .iter()
            .map(|v| match v.rel {
                Rel::Heading(h) => PyJson::Float(h),
                Rel::Pose(p) => PyJson::floats(&p),
            })
            .collect();
        let j = PyJson::Dict(vec![
            ("anchor".into(), PyJson::floats(&look.anchor)),
            ("views".into(), PyJson::List(views)),
            ("votes".into(), PyJson::List(votes)),
            ("accepted".into(), PyJson::Bool(r.accepted)),
            ("reason".into(), PyJson::Str(r.reason.clone())),
            ("pose".into(), PyJson::opt_floats(r.pose.as_ref().map(|p| &p[..]))),
            ("cluster".into(), PyJson::Int(r.cluster as i64)),
            ("second".into(), PyJson::Int(r.second as i64)),
        ]);
        let p = d.join("votes.json");
        std::fs::write(&p, j.dumps_indent(1)).map_err(|e| format!("{}: {e}", ps(&p)))
    }

    // --- scan refinement of an accepted look (refine_agree)

    /// Refine the current chunk's place once the look's submaps and REFINE_M driven after it are closed (or
    /// REFINE_MAX_M driven, with what is closed then).
    fn try_refine(&mut self) -> Result<(), String> {
        let c = self.chunk();
        let f = c.refine.clone().expect("a refinement waiting");
        if f.end == 0 || f.end >= c.cum.len() {
            return Ok(()); // not driven yet after the look
        }
        let at_end = c.cum[f.end - 1];
        let closed: Vec<&Submap> =
            c.fe.submaps
                .iter()
                .filter(|s| s.points.is_some() && s.first >= f.start)
                .collect();
        let look: Vec<&Submap> = closed
            .iter()
            .copied()
            .filter(|s| s.first < f.end as i64)
            .collect();
        let after: Vec<&Submap> = closed
            .iter()
            .copied()
            .filter(|s| s.first >= f.end as i64 && c.cum[s.first as usize] - at_end < REFINE_M)
            .collect();
        let covered = after
            .iter()
            .map(|s| c.cum[s.last.expect("closed") as usize])
            .fold(None, |m: Option<f64>, x| {
                Some(m.map_or(x, |m| if x > m { x } else { m }))
            })
            .unwrap_or(at_end)
            - at_end;
        if covered < REFINE_M && c.cum.last().expect("frames") - at_end < REFINE_MAX_M {
            return Ok(());
        }
        let (a, b): (Vec<Submap>, Vec<Submap>) = if f.retry {
            // a retry's "look" is the stretch its views were taken along: two independent fits instead, its
            // first half, and its second half + the drive
            let mid = 0.5 * (c.cum[f.start as usize] + at_end);
            let first: Vec<Submap> = look
                .iter()
                .filter(|s| c.cum[s.first as usize] < mid)
                .map(|s| (*s).clone())
                .collect();
            let second = look
                .iter()
                .filter(|s| !first.iter().any(|x| x == **s))
                .chain(after.iter())
                .map(|s| (*s).clone())
                .collect();
            (first, second)
        } else {
            let l: Vec<Submap> = look.iter().map(|s| (*s).clone()).collect();
            let d = l
                .iter()
                .cloned()
                .chain(after.iter().map(|s| (*s).clone()))
                .collect();
            (l, d)
        };
        self.chunk_mut().refine = None;
        self.refine(&f, &a, &b)
    }

    /// Fit the look alone and the look + drive in the floor-scan reference around the vote; when the fits
    /// agree (refine_agree), the second gives the chunk's place. Each fit's points: one per CELL_M cell.
    fn refine(&mut self, f: &Refine, look_subs: &[Submap], driven_subs: &[Submap]) -> Result<(), String> {
        if let Some(h) = &self.hooks.refine {
            h(self.chunk(), f, look_subs, driven_subs);
            return Ok(());
        }
        let t0 = Instant::now();
        let (vote, anchor) = (f.vote, f.anchor);
        let (subs, poses) = self.scan_reference()?;
        let (rp, ro) = map_layers(&subs, poses.iter().copied());
        let params = RelocParams {
            local_xy_m: REFINE_XY_M,
            local_th_deg: REFINE_TH_DEG,
            max_cond_m: 0.15,
            ..RelocParams::default()
        };
        let fit = |sms: &[Submap]| -> Result<Option<Pose3>, String> {
            if sms.is_empty() {
                return Ok(None);
            }
            // the submaps' points in the look's anchor frame
            let mut pts: Vec<Point2> = Vec::new();
            for s in sms {
                let r = compose(inverse(anchor), s.anchor_odom);
                for p in s.points.iter().flatten() {
                    let q = compose(r, [p[0], p[1], 0.0]);
                    pts.push([q[0], q[1]]);
                }
            }
            // one point per cell, kept where it is (np.unique(..., return_index=True): the first point of
            // each cell, in the cells' sorted order)
            let mut first: BTreeMap<[i64; 2], usize> = BTreeMap::new();
            for (i, p) in pts.iter().enumerate() {
                let cell = [(p[0] / CELL_M).floor() as i64, (p[1] / CELL_M).floor() as i64];
                first.entry(cell).or_insert(i);
            }
            let pts: Vec<Point2> = first.values().map(|&i| pts[i]).collect();
            Ok(local(&rp, &ro, &pts, vote, Some(&params), true)?.pose)
        };
        let a = fit(look_subs)?;
        let b = fit(driven_subs)?;
        let (ok, why) = match &self.hooks.refine_agree {
            Some(h) => h(vote, a, b),
            None => refine_agree(vote, a, b),
        };
        let status = if ok {
            let b = b.expect("agreeing fits");
            let c = self.chunk();
            let t = Self::placement(c, b, anchor, f.anchor_frame);
            let c = self.chunk_mut();
            c.t = Some(t);
            c.fixes = vec![t]; // the refined placement replaces the vote's as the first fix
            c.confirmed = true;
            format!(
                "relocalised, refined: x {} y {} heading {} deg ({} m, {} deg from the images)",
                f2(b[0]),
                f2(b[1]),
                f0(b[2].to_degrees()),
                f2(py_hypot(b[0] - vote[0], b[1] - vote[1])),
                f0(wrap(b[2] - vote[2]).to_degrees().abs())
            )
        } else {
            format!("relocalised (images; scan refinement not used: {why})")
        };
        self.set_status(status.clone());
        self.log(&format!(
            "slam: {status}, {} s",
            pyf(t0.elapsed().as_secs_f64(), 1, false)
        ));
        self.update_view();
        if let (Some(out), true) = (&self.out_dir, f.look_n > 0) {
            let d = out.join("slam").join(format!("look_{}", f.look_n));
            std::fs::create_dir_all(&d).map_err(|e| format!("{}: {e}", ps(&d)))?;
            let j = PyJson::Dict(vec![
                ("vote".into(), PyJson::floats(&vote)),
                ("look_fit".into(), PyJson::opt_floats(a.as_ref().map(|p| &p[..]))),
                (
                    "driven_fit".into(),
                    PyJson::opt_floats(b.as_ref().map(|p| &p[..])),
                ),
                ("used".into(), PyJson::Bool(ok)),
                ("reason".into(), PyJson::Str(why)),
                ("look_submaps".into(), PyJson::Int(look_subs.len() as i64)),
                ("driven_submaps".into(), PyJson::Int(driven_subs.len() as i64)),
            ]);
            let p = d.join("refine.json");
            std::fs::write(&p, j.dumps_indent(1)).map_err(|e| format!("{}: {e}", ps(&p)))?;
        }
        Ok(())
    }

    /// (submaps, map poses) to fit in: the saved map's and every earlier confirmed chunk's.
    fn scan_reference(&mut self) -> Result<(Vec<Submap>, Vec<Pose3>), String> {
        let (mut subs, mut poses) = (Vec::new(), Vec::new());
        if let Some(s) = &self.saved {
            subs.extend(s.submaps.iter().cloned());
            poses.extend(s.poses.iter().copied());
        }
        let n = self.chunks.len() - 1;
        for c in &mut self.chunks[..n] {
            if let (Some(t), true, true) = (c.t, c.confirmed, c.frames > 0) {
                c.fe.finish()?;
                let m = mapstore::from_frontend::<PlaceDB>(&c.fe, None, None);
                subs.extend(m.submaps);
                poses.extend(m.poses.iter().map(|&p| compose(t, p)));
            }
        }
        Ok((subs, poses))
    }

    // --- saving: at every STOP (checkpoint) and at the end of the run (save)

    /// What the home map written would hold: the confirmed chunks (each one's frames and place).
    fn merged_key(&self) -> Vec<KeyItem> {
        self.chunks
            .iter()
            .filter(|c| c.confirmed && c.frames > 0)
            .filter_map(|c| c.t.map(|t| (c.id, c.frames, t)))
            .collect()
    }

    fn checkpoint(&mut self) -> Result<(), String> {
        let r = self.write(false);
        self.sh.saving.store(false, Ordering::SeqCst);
        r.map(|_| ())
    }

    /// The home map = the saved one + every confirmed chunk (moved by its T), written when it differs from the
    /// last write. final: also each chunk in its own frame (run folder) and the unconfirmed ones apart.
    pub fn write(&mut self, final_: bool) -> Result<Vec<PathBuf>, String> {
        std::fs::create_dir_all(&self.maps_dir).map_err(|e| format!("{}: {e}", ps(&self.maps_dir)))?;
        let mut written: Vec<PathBuf> = Vec::new();
        let mut spans: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        let meta = json!({"runs": [self.run.clone()]});
        let (y, mo, d, h, mi, s, _) = crate::wall::local_now();
        let stamp = format!("{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}");
        let key = self.merged_key();
        let mut merged: Vec<(usize, SavedMap<PlaceDB>, Vec<usize>)> = Vec::new();
        for k in 0..self.chunks.len() {
            if self.chunks[k].frames == 0 {
                continue;
            }
            let confirmed = self.chunks[k].t.is_some() && self.chunks[k].confirmed;
            if !final_ && !confirmed {
                continue;
            }
            let ct = self.chunks[k].t;
            let mut m = self.chunks[k].as_map(Some(ct.unwrap_or([0.0; 3])))?;
            m.meta = meta.clone();
            m.sub_runs = Some(vec![self.run.clone(); m.submaps.len()]);
            let t_json = ct.map_or(Value::Null, |t| json!(t.to_vec()));
            if let (true, Some(out)) = (final_, &self.out_dir) {
                // inspection: the chunk in its own frame, its T in the meta
                let mut own = self.chunks[k].as_map(Some([0.0; 3]))?;
                let mut om = meta.as_object().expect("a dict").clone();
                om.insert("chunk".into(), json!(k));
                om.insert("T".into(), t_json.clone());
                own.meta = Value::Object(om);
                let dir = out.join("slam");
                std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", ps(&dir)))?;
                mapstore::save(dir.join(format!("chunk_{k}.npz")), &own)?;
            }
            if !confirmed {
                let p = self
                    .maps_dir
                    .join(format!("{}.unmerged-{stamp}-{k}.npz", self.home));
                // placed by an image vote alone, or not
                m.meta.as_object_mut().expect("a dict").insert("T".into(), t_json);
                mapstore::save(&p, &m)?;
                written.push(p);
                continue;
            }
            let mut kept_img: Vec<usize> = (0..m.places.as_ref().map_or(0, |p| p.len())).collect();
            if let Some(saved) = &self.saved {
                // its submaps that disagree with the saved map: not merged, nor trimming
                if self.check.is_none() {
                    self.check = Some(MapCheck::new(saved));
                }
                let n_all = m.submaps.len();
                let (m2, kept, n_bad) = self
                    .check
                    .as_ref()
                    .expect("built")
                    .consistent_part(m, &self.chunks[k].kf_frames);
                m = m2;
                kept_img = kept;
                if n_bad > 0 && self.dropped.get(&k) != Some(&n_bad) {
                    self.dropped.insert(k, n_bad);
                    self.log(&format!(
                        "slam: {n_bad} of the {n_all} submaps of chunk {k} disagree with the saved map (drift?): \
                         not merged, with their images"
                    ));
                }
            }
            merged.push((k, m, kept_img));
        }
        // home: None while it is the saved map (Python: `home is self.saved`)
        let mut home: Option<SavedMap<PlaceDB>> = None;
        // the saved map's submaps this run's cover go (trim; its images stay), when TRIM is on
        if self.trim && self.saved.is_some() && !merged.is_empty() {
            home = self.trimmed(&merged)?;
        }
        for (k, m, kept_img) in merged {
            let base = home.as_ref().or(self.saved.as_deref());
            let n0 = base.and_then(|h| h.places.as_ref()).map_or(0, |p| p.len());
            let next = match base {
                None => m, // merge appends m's images after home's
                Some(h) => merge(h, &m),
            };
            home = Some(next);
            spans.push((k, n0, kept_img));
        }
        if let (Some(home), true) = (home.as_mut(), key != self.written_key) {
            if let Value::Object(o) = &mut home.meta {
                if !o.contains_key("home") {
                    o.insert("home".into(), json!(self.home));
                }
            }
            if let (true, Some(camera), Some(db)) =
                (self.xfeat.is_some(), self.camera.as_ref(), home.places.as_mut())
            {
                // the 3D points of this run's map images for the PnP relocalisation (see slam_shadow.py): the
                // saved map's images keep theirs, and a chunk's images built at an earlier save of this run keep
                // theirs too (kept in the image's own frame, moved to its current pose)
                let t0 = Instant::now();
                let mut todo = Vec::new();
                for (k, n0, idx) in &spans {
                    let built = self.lms.entry(*k).or_default();
                    for (pos, j) in idx.iter().enumerate() {
                        match built.get(j) {
                            Some(lm) => db.lms[n0 + pos] = lm_moved(lm.as_deref(), db.poses[n0 + pos], false),
                            None => todo.push(n0 + pos),
                        }
                    }
                }
                let n_lm = match &self.hooks.build_landmarks {
                    Some(h) => h(db, self.camera.as_ref(), &todo),
                    None => build_landmarks(db, camera, &GeoParams::default(), 640, Some(&todo)),
                };
                for (k, n0, idx) in &spans {
                    // the ones just built, kept for the next save
                    let built = self.lms.entry(*k).or_default();
                    for (pos, j) in idx.iter().enumerate() {
                        if !built.contains_key(j) {
                            built.insert(
                                *j,
                                lm_moved(db.lms[n0 + pos].as_deref(), db.poses[n0 + pos], true),
                            );
                        }
                    }
                }
                let n_img = db.len();
                self.log(&format!(
                    "slam: {n_lm} landmarks in the {} new images of {n_img}, {} s",
                    todo.len(),
                    f0(t0.elapsed().as_secs_f64())
                ));
            }
            mapstore::save(&self.path, home)?;
            written.push(self.path.clone());
            self.written_key = key;
        }
        let names: Vec<String> = written.iter().map(|p| ps(p)).collect();
        self.log(&format!(
            "slam: saved {}",
            if names.is_empty() {
                "nothing new".to_string()
            } else {
                names.join(", ")
            }
        ));
        if !final_ && !written.is_empty() {
            let base = home.as_ref().or(self.saved.as_deref());
            let n = base.and_then(|h| h.places.as_ref()).map_or(0, |p| p.len());
            self.set_status(format!("map saved ({n} images)"));
        }
        Ok(written)
    }

    /// The saved map without the submaps this run's cover (trim); the previous run's kept; None: unchanged.
    /// The first time a home loses submaps, its file as it was is copied to <home>.before-trim.npz.
    fn trimmed(
        &self,
        merged: &[(usize, SavedMap<PlaceDB>, Vec<usize>)],
    ) -> Result<Option<SavedMap<PlaceDB>>, String> {
        let saved = self.saved.as_deref().expect("a saved map");
        let subs: Vec<Submap> = merged
            .iter()
            .flat_map(|(_, m, _)| m.submaps.iter().cloned())
            .collect();
        let poses: Vec<Pose3> = merged
            .iter()
            .flat_map(|(_, m, _)| m.poses.iter().copied())
            .collect();
        let runs_meta: Vec<String> = saved
            .meta
            .get("runs")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
            .unwrap_or_default();
        let before: Vec<&String> = runs_meta.iter().filter(|r| **r != self.run).collect();
        let protect: Vec<&str> = before.last().map(|r| vec![r.as_str()]).unwrap_or_default();
        let keep = trim(saved, &subs, &poses, &protect);
        if keep.len() == saved.submaps.len() {
            return Ok(None);
        }
        let backup = self.maps_dir.join(format!("{}.before-trim.npz", self.home));
        if self.path.exists() && !backup.exists() {
            copy2(&self.path, &backup)?;
        }
        let runs = saved.runs_of_submaps();
        self.log(&format!(
            "slam: map trimmed: {} of its {} submaps covered by this run's {}",
            saved.submaps.len() - keep.len(),
            saved.submaps.len(),
            subs.len()
        ));
        Ok(Some(SavedMap {
            submaps: keep.iter().map(|&k| saved.submaps[k].clone()).collect(),
            poses: keep.iter().map(|&k| saved.poses[k]).collect(),
            places: saved.places.clone(),
            meta: saved.meta.clone(),
            sub_runs: Some(keep.iter().map(|&k| runs[k].clone()).collect()),
        }))
    }

    /// A handling seen (and not cleared): the current chunk ends; the next one's place is unknown.
    fn after_handling(&mut self) {
        {
            let mut h = lock(&self.sh.handling);
            if !h.handled || h.active() {
                return;
            }
            h.clear();
        }
        if self.chunk().frames == 0 {
            // nothing mapped since the last place was known: only its place is lost
            if self.has_reference(false) {
                self.chunk_mut().t = None;
            }
            return;
        }
        let c = self.new_chunk();
        self.chunks.push(c);
        lock(&self.sh.live).n_chunks = self.chunks.len();
        let status = "handled: pose unsure, relocalising at the next START".to_string();
        self.set_status(status.clone());
        self.log(&format!("slam: {status}"));
        self.update_view();
    }
}

/// shutil.copy2: the file and its modification time.
fn copy2(from: &Path, to: &Path) -> Result<(), String> {
    std::fs::copy(from, to).map_err(|e| format!("{}: {e}", ps(to)))?;
    if let Ok(t) = std::fs::metadata(from).and_then(|m| m.modified()) {
        if let Ok(f) = std::fs::File::options().write(true).open(to) {
            let _ = f.set_modified(t);
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ the shadow: the loop's handle

struct Worker {
    tx: Option<Sender<Option<Job>>>,
    pending: Arc<AtomicUsize>,
    thread: Option<JoinHandle<()>>,
}

/// slam_shadow.py `SlamShadow`: the loop's handle on the shadow (its worker, with threaded).
pub struct SlamShadow {
    sh: Arc<Shared>,
    core: Arc<Mutex<ShadowCore>>,
    worker: Option<Worker>,
    log: Log,
}

/// SlamShadow's construction options (Python's keyword arguments).
#[derive(Clone, Default)]
pub struct ShadowOptions {
    /// the run's name (in the map's meta)
    pub run: String,
    /// the work in a worker thread fed by a queue (the runtime)
    pub threaded: bool,
    /// the run folder (inspection files), or None
    pub out_dir: Option<PathBuf>,
    /// relocalisations in the low-priority relocalisation thread (reloc_worker)
    pub reloc_process: bool,
    pub hooks: Hooks,
}

impl SlamShadow {
    /// cfg: the robot config (its [slam] table and the adapter's calib); home: the map's name.
    pub fn new(cfg: &Config, home: &str, log: Log, opts: ShadowOptions) -> Result<Self, String> {
        let scfg = cfg.slam.clone();
        let vocab = Arc::new(Vocabulary::load(&scfg.vocab)?);
        let calib = cfg
            .adapter
            .get("calib")
            .and_then(|v| v.as_str())
            .filter(|c| !c.is_empty())
            .map(PathBuf::from);
        let calib = calib.filter(|c| c.exists());
        let camera = calib.as_ref().map(FloorCamera::from_calib).transpose()?;
        // [slam] reloc = "geo": XFeat features of every keyframe and view; without the model, the calibration
        // or onnxruntime, the ORB votes as before
        let mut xfeat: Option<Box<dyn FeatureExtractor + Send>> = None;
        if scfg.reloc == "geo" {
            let missing = format!(
                "slam: reloc 'geo' needs {} and the camera calibration: ORB votes instead",
                scfg.xfeat_model
            );
            if camera.is_some() && Path::new(&scfg.xfeat_model).exists() {
                match make_xfeat(&scfg.xfeat_model, scfg.xfeat_width.max(0) as usize) {
                    Ok(x) => xfeat = Some(x),
                    Err(e) => log(&format!("{missing} ({e})")),
                }
            } else {
                log(&missing);
            }
        }
        let maps_dir = expanduser(&scfg.maps_dir);
        let path = maps_dir.join(format!("{home}.npz"));
        let saved = if path.exists() {
            Some(Arc::new(load_map(&path, &vocab)?))
        } else {
            None
        };
        let reloc: Option<Box<dyn Relocaliser>> = opts.reloc_process.then(|| {
            let paths = WorkerPaths {
                map: Some(path.clone()),
                vocab: PathBuf::from(&scfg.vocab),
                calib: calib.clone(),
            };
            match &opts.hooks.reloc_worker {
                Some(f) => f(paths, log.clone()),
                None => Box::new(RelocWorker::with_relocalisers(
                    paths,
                    log.clone(),
                    opts.hooks.relocalisers.clone(),
                )) as Box<dyn Relocaliser>,
            }
        });
        let status = format!(
            "map {home}: {}",
            match &saved {
                Some(s) => format!(
                    "{} submaps, {} images",
                    s.submaps.len(),
                    s.places.as_ref().map_or(0, |p| p.len())
                ),
                None => "new".into(),
            }
        );
        let sh = Arc::new(Shared {
            log: log.clone(),
            handling: Mutex::new(HandlingDetector::default()),
            p: Mutex::new(Pub {
                status: status.clone(),
                ..Pub::default()
            }),
            relocalising: AtomicBool::new(false),
            saving: AtomicBool::new(false),
            live: Arc::new(Mutex::new(LiveShared::default())),
            saved: saved.clone(),
            prior: OnceLock::new(),
        });
        let mut core = ShadowCore {
            sh: sh.clone(),
            cfg: scfg,
            home: home.to_string(),
            run: opts.run.clone(),
            vocab: vocab.clone(),
            camera,
            xfeat,
            maps_dir,
            path,
            saved: saved.clone(),
            reloc,
            out_dir: opts.out_dir.clone(),
            chunks: Vec::new(),
            look: None,
            fix_look: None,
            hooks: opts.hooks.clone(),
            trim: TRIM,
            written_key: Vec::new(),
            lms: HashMap::new(),
            check: None,
            dropped: HashMap::new(),
            view: None,
            view_t: f64::NEG_INFINITY,
            view_failed: false,
            next_id: 0,
        };
        let mut first = core.new_chunk();
        if saved.is_none() {
            // no map yet: this chunk's frame is the map frame
            first.t = Some([0.0; 3]);
            first.confirmed = true;
        }
        core.chunks.push(first);
        core.publish_state();
        let core = Arc::new(Mutex::new(core));
        let mut s = Self {
            sh,
            core,
            worker: None,
            log: log.clone(),
        };
        if opts.threaded {
            s.start_worker();
            if saved.is_some() {
                // a goto's prior, ready before its START (1.4 s on the CM4, 124 submaps)
                s.submit(Job::PriorPoints)?;
            }
        }
        if saved.is_some() {
            // the page's grey map (and so its goal button, view_frame) at launch
            s.submit(Job::UpdateView)?;
        }
        log(&format!("slam: {status}"));
        Ok(s)
    }

    fn start_worker(&mut self) {
        let (tx, rx) = mpsc::channel::<Option<Job>>();
        let pending = Arc::new(AtomicUsize::new(0));
        let (core, sh, pend) = (self.core.clone(), self.sh.clone(), pending.clone());
        let thread = std::thread::Builder::new()
            .name("navette-slam".into())
            .spawn(move || {
                while let Ok(item) = rx.recv() {
                    pend.fetch_sub(1, Ordering::SeqCst);
                    let Some(job) = item else { return };
                    let name = job.name();
                    let end_look = matches!(job, Job::EndLook);
                    let r = catch_unwind(AssertUnwindSafe(|| {
                        let mut c = lock(&core);
                        let r = c.run(job);
                        c.publish_state();
                        r
                    }));
                    let err = match r {
                        Ok(Ok(())) => continue,
                        Ok(Err(e)) => e,
                        Err(p) => panic_message(&p),
                    };
                    // the shadow must never take the run down
                    sh.log(&format!("slam: {name} failed: {err}"));
                    if end_look {
                        sh.relocalising.store(false, Ordering::SeqCst);
                    }
                }
            })
            .expect("spawn the SLAM shadow's worker");
        self.worker = Some(Worker {
            tx: Some(tx),
            pending,
            thread: Some(thread),
        });
    }

    /// Run a job: inline (its error returned), or queued for the worker (a backlog over MAX_QUEUE drops the
    /// new frame, logged).
    fn submit(&self, job: Job) -> Result<(), String> {
        let Some(w) = &self.worker else {
            let mut c = lock(&self.core);
            let r = c.run(job);
            c.publish_state();
            return r;
        };
        if matches!(job, Job::Step(_)) && w.pending.load(Ordering::SeqCst) > MAX_QUEUE {
            let n = {
                let mut p = lock(&self.sh.p);
                p.dropped += 1;
                p.dropped
            };
            if n == 1 || n % 100 == 0 {
                self.sh.log(&format!("slam: worker behind, {n} frames dropped"));
            }
            return Ok(());
        }
        if let Some(tx) = &w.tx {
            w.pending.fetch_add(1, Ordering::SeqCst);
            if tx.send(Some(job)).is_err() {
                w.pending.fetch_sub(1, Ordering::SeqCst);
            }
        }
        Ok(())
    }

    /// The core, locked (waits for the worker's job under way): Python's attribute access. What is changed is
    /// published to the loop afterwards.
    pub fn with_core<R>(&self, f: impl FnOnce(&mut ShadowCore) -> R) -> R {
        let mut c = lock(&self.core);
        let r = f(&mut c);
        c.publish_state();
        r
    }

    /// The core's mutex (the bindings).
    pub fn core(&self) -> &Arc<Mutex<ShadowCore>> {
        &self.core
    }

    // --- inputs (the caller's thread)

    pub fn add_imu(&self, samples: &[ImuSample]) {
        let mut h = lock(&self.sh.handling);
        for s in samples {
            let a = s.acc;
            h.add_accel(s.t, (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt());
        }
    }

    /// The base is up (standing, driving, sitting down): handling detection pauses.
    pub fn set_moving(&self, on: bool, t: f64) {
        lock(&self.sh.handling).set_balancing(on, Some(t));
    }

    /// The wheels turned on the spot (runtime.stuck_check): the odometry is not trusted from there, as after a
    /// handling: the current chunk ends and the next START relocalises.
    pub fn mark_stuck(&self, t: f64) {
        let mut h = lock(&self.sh.handling);
        h.events.push((t, Some(t)));
        h.handled = true;
    }

    /// A saved map, or a chunk of this run with a known place and frames (the current one too if asked).
    pub fn has_reference(&self, include_current: bool) -> bool {
        self.sh.has_reference(include_current)
    }

    /// START should relocalise first: a reference exists and the current chunk's place in it is unknown. Never
    /// waits for the worker: a handling it has not processed yet counts.
    pub fn needs_reloc(&self) -> bool {
        let handled = {
            let h = lock(&self.sh.handling);
            h.handled && !h.active()
        };
        if handled {
            return self.sh.has_reference(true);
        }
        let current_unplaced = lock(&self.sh.p).chunks.last().is_some_and(|c| c.t.is_none());
        current_unplaced && self.sh.has_reference(false)
    }

    /// One navigation step's data (see [`StepArgs`]).
    pub fn step(&self, a: StepArgs) -> Result<(), String> {
        self.submit(Job::Step(Box::new(a)))
    }

    /// cam_pose: (x, y, camera heading) in odom at the look's start: its anchor.
    pub fn begin_look(&self, cam_pose: Pose3) -> Result<(), String> {
        self.sh.set_status("relocalising: turning".into());
        self.submit(Job::BeginLook(cam_pose))
    }

    /// End the look and relocalise (in the worker if threaded); relocalising is true until it is done.
    pub fn request_end_look(&self) -> Result<(), String> {
        self.sh.relocalising.store(true, Ordering::SeqCst);
        self.submit(Job::EndLook)
    }

    /// End the look now, in the caller's thread (Python's `end_look()`): the result, or None (no reference).
    pub fn end_look(&self) -> Result<Option<PlaceResult>, String> {
        self.with_core(|c| c.end_look())
    }

    /// The page's goal (x, y, heading; map frame) or None: drawn on the picture (redrawn now, even idle).
    pub fn set_goal(&self, goal: Option<Pose3>) -> Result<(), String> {
        lock(&self.sh.p).goal = goal;
        self.submit(Job::UpdateView)
    }

    /// The saved map's (wall cell centres, observed cell centres), map frame (empty without a saved map):
    /// a goal's plan prior. Computed once.
    pub fn prior_points(&self) -> (Vec<Point2>, Vec<Point2>) {
        self.sh.prior_points().clone()
    }

    /// The robot stopped (IDLE): save the home map now if it would change, in the worker (after the frames
    /// queued before it); saving is true until it is written.
    pub fn request_checkpoint(&self) -> Result<(), String> {
        {
            let p = lock(&self.sh.p);
            if Shared::merged_key(&p.chunks) == p.written_key || self.sh.saving.load(Ordering::SeqCst) {
                return Ok(());
            }
        }
        self.sh.saving.store(true, Ordering::SeqCst);
        self.sh.set_status("saving the map".into());
        self.submit(Job::Checkpoint)
    }

    /// Let the worker finish its queue (at most timeout_s), then stop it (and the relocalisation worker).
    pub fn close_timeout(&mut self, timeout_s: f64) {
        if let Some(mut w) = self.worker.take() {
            if let Some(tx) = w.tx.take() {
                w.pending.fetch_add(1, Ordering::SeqCst);
                let _ = tx.send(None);
            }
            if let Some(th) = w.thread.take() {
                let t_end = Instant::now() + Duration::from_secs_f64(timeout_s);
                while !th.is_finished() && Instant::now() < t_end {
                    std::thread::sleep(Duration::from_millis(5));
                }
                if th.is_finished() {
                    let _ = th.join();
                }
            }
            // Python keeps its queue: later submissions are never run
            self.worker = Some(Worker {
                tx: None,
                pending: w.pending,
                thread: None,
            });
        }
        if let Ok(mut c) = self.core.try_lock() {
            if let Some(mut r) = c.reloc.take() {
                r.close();
            }
        }
    }

    /// close(timeout_s=60).
    pub fn close(&mut self) {
        self.close_timeout(60.0)
    }

    /// End of the run: merge the chunks with a known place into the home map and save it (unless a checkpoint
    /// already wrote the same); the others apart. Returns the paths written. Stops the worker first.
    pub fn save(&mut self) -> Result<Vec<PathBuf>, String> {
        self.close();
        self.with_core(|c| c.write(true))
    }

    // --- what the loop reads

    pub fn status(&self) -> String {
        self.sh.status()
    }
    /// The last relocalisation's result.
    pub fn last(&self) -> Option<PlaceResult> {
        lock(&self.sh.p).last.clone()
    }
    /// Looks written to the inspection folder so far.
    pub fn looks(&self) -> usize {
        lock(&self.sh.p).looks
    }
    pub fn relocalising(&self) -> bool {
        self.sh.relocalising.load(Ordering::SeqCst)
    }
    /// The requested end of look failed before the worker took it (the loop's wrapper: as `Slam`'s
    /// request_end_look).
    pub fn clear_relocalising(&self) {
        self.sh.relocalising.store(false, Ordering::SeqCst);
    }
    pub fn saving(&self) -> bool {
        self.sh.saving.load(Ordering::SeqCst)
    }
    /// Frames dropped with the worker behind.
    pub fn dropped(&self) -> usize {
        lock(&self.sh.p).dropped
    }
    /// Jobs waiting for (or in) the worker; 0 when not threaded (Python: `_q.qsize()`, which does not count
    /// the job under way).
    pub fn pending(&self) -> usize {
        self.worker
            .as_ref()
            .map_or(0, |w| w.pending.load(Ordering::SeqCst))
    }
    /// [slam] live: the current chunk's latest published corrections.
    pub fn correction(&self) -> Option<Arc<Correction>> {
        lock(&self.sh.live).correction.clone()
    }
    pub fn view_jpg(&self) -> Option<Arc<Vec<u8>>> {
        lock(&self.sh.p).view_jpg.clone()
    }
    pub fn view_frame(&self) -> Option<Value> {
        lock(&self.sh.p).view_frame.clone()
    }
    pub fn goal(&self) -> Option<Pose3> {
        lock(&self.sh.p).goal
    }
    /// The chunks as the loop sees them (id, T, frames, confirmed), the current one last.
    pub fn chunk_snaps(&self) -> Vec<ChunkSnap> {
        lock(&self.sh.p).chunks.clone()
    }
    /// The shared state a [`Live`] reads (correction, number of chunks).
    pub fn live_shared(&self) -> SharedLive {
        self.sh.live.clone()
    }
    /// The run's log.
    pub fn log(&self) -> Log {
        self.log.clone()
    }
}

impl Drop for SlamShadow {
    fn drop(&mut self) {
        if let Some(w) = &mut self.worker {
            if let Some(tx) = w.tx.take() {
                let _ = tx.send(None);
            }
        }
    }
}

#[cfg(feature = "xfeat")]
fn make_xfeat(model: &str, width: usize) -> Result<Box<dyn FeatureExtractor + Send>, String> {
    // onnxruntime not found panics inside `ort` (load-dynamic): a reason, not a crash
    let r = catch_unwind(|| super::xfeat::XFeat::new(model, width, 500, 0.05, 1));
    match r {
        Ok(Ok(x)) => Ok(Box::new(x)),
        Ok(Err(e)) => Err(e),
        Err(p) => Err(panic_message(&p)),
    }
}

#[cfg(not(feature = "xfeat"))]
fn make_xfeat(_model: &str, _width: usize) -> Result<Box<dyn FeatureExtractor + Send>, String> {
    Err("built without the xfeat feature (onnxruntime)".into())
}

// ------------------------------------------------------------------ the loop's trait

impl Slam for SlamShadow {
    fn chunk_id(&self) -> u64 {
        lock(&self.sh.p).chunks.last().map_or(0, |c| c.id)
    }

    fn request_checkpoint(&mut self) {
        if let Err(e) = SlamShadow::request_checkpoint(self) {
            self.sh.log(&format!("slam: _checkpoint failed: {e}"));
        }
    }

    fn add_imu(&mut self, samples: &[ImuSample]) {
        SlamShadow::add_imu(self, samples)
    }

    fn set_moving(&mut self, moving: bool, t: f64) {
        SlamShadow::set_moving(self, moving, t)
    }

    fn needs_reloc(&self) -> bool {
        SlamShadow::needs_reloc(self)
    }

    fn relocalising(&self) -> bool {
        SlamShadow::relocalising(self)
    }

    fn mark_stuck(&mut self, t: f64) {
        SlamShadow::mark_stuck(self, t)
    }

    fn step(
        &mut self,
        t: f64,
        pose: (f64, f64, f64),
        scan: &Scan,
        cam_h: f64,
        cam_heading: f64,
        gray: Option<(usize, usize, Vec<u8>)>,
        driving: bool,
        up_c: [f64; 3],
        cam_offset: (f64, f64),
        full_look: bool,
    ) {
        let a = StepArgs {
            t,
            odom: [pose.0, pose.1, pose.2],
            scan: scan.clone(),
            cam_h,
            cam_heading,
            gray: gray.map(|(w, h, d)| Gray::new(w, h, d)),
            driving,
            up_c: Some(up_c),
            cam_offset,
            full_look,
        };
        if let Err(e) = SlamShadow::step(self, a) {
            self.sh.log(&format!("slam: _step failed: {e}"));
        }
    }

    fn status(&self) -> String {
        SlamShadow::status(self)
    }

    fn view_jpg(&self) -> Option<Arc<Vec<u8>>> {
        SlamShadow::view_jpg(self)
    }

    fn view_frame(&self) -> Option<Value> {
        SlamShadow::view_frame(self)
    }

    fn goal(&self) -> Option<Pose3> {
        SlamShadow::goal(self)
    }

    fn set_goal(&mut self, goal: Option<Pose3>) {
        if let Err(e) = SlamShadow::set_goal(self, goal) {
            self.sh.log(&format!("slam: _update_view failed: {e}"));
        }
    }

    fn save(&mut self) -> Result<(), String> {
        SlamShadow::save(self).map(|_| ())
    }

    fn chunk_placement(&self) -> Option<Pose3> {
        lock(&self.sh.p).chunks.last().and_then(|c| c.t)
    }

    fn chunk_correction(&self) -> Option<Pose3> {
        let n = lock(&self.sh.p).chunks.len();
        let c = lock(&self.sh.live).correction.clone()?;
        (c.chunk.is_some_and(|k| k + 1 == n)).then(|| c.last())
    }

    fn prior_points(&self) -> (Vec<Point2>, Vec<Point2>) {
        SlamShadow::prior_points(self)
    }

    fn begin_look(&mut self, pose: Pose3) {
        if let Err(e) = SlamShadow::begin_look(self, pose) {
            self.sh.log(&format!("slam: _begin_look failed: {e}"));
        }
    }

    fn request_end_look(&mut self) {
        if let Err(e) = SlamShadow::request_end_look(self) {
            self.sh.log(&format!("slam: end_look failed: {e}"));
            self.sh.relocalising.store(false, Ordering::SeqCst);
        }
    }

    fn make_live(&mut self) -> Box<dyn SlamLive> {
        Box::new(Live::new(self.sh.live.clone(), self.log.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_formats() {
        assert_eq!(pyf(0.5, 0, false), "0");
        assert_eq!(pyf(1.5, 0, false), "2");
        assert_eq!(pyf(0.123, 2, true), "+0.12");
        assert_eq!(pyf(-0.0, 2, true), "-0.00");
        assert_eq!(pyf(f64::NAN, 3, false), "nan");
        assert_eq!(pyf(f64::NAN, 1, true), "+nan");
        let j = PyJson::Dict(vec![
            ("a".into(), PyJson::floats(&[1.0, 0.5])),
            ("b".into(), PyJson::List(vec![])),
            ("c".into(), PyJson::Null),
        ]);
        assert_eq!(
            j.dumps_indent(1),
            "{\n \"a\": [\n  1.0,\n  0.5\n ],\n \"b\": [],\n \"c\": null\n}"
        );
        assert_eq!(csv_row(&["a".into(), "b,c".into(), "".into()]), "a,\"b,c\",\r\n");
    }
}
