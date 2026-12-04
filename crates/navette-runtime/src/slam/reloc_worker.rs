//! Port of runtime/reloc_worker.py: relocalisations at the lowest CPU priority (slam::shadow).
//!
//! Why (robot 1, 2026-11-27): a relocalisation (13 views: XFeat matching and PnP against the map, ~15 s on the
//! CM4) ran in the shadow's thread, inside the navigation loop's process: the loop's steps went from 0.13 s to
//! 0.4-0.65 s and the watchdog stopped the base. The Python runs it in a process of its own at nice 19 (the GIL
//! was shared too). Here there is no GIL: it runs in a dedicated **thread** at the lowest priority (Linux: its
//! own nice 19, `setpriority(PRIO_PROCESS, gettid(), 19)`; macOS: the thread's background band; elsewhere
//! nothing), single-threaded (the relocalisation code is), so the kernel serves the loop first and the loop keeps
//! its timing. A relocalisation takes longer when the CPU is busy.
//!
//! The thread is started once and loads the saved map itself; a request carries the look's views and this run's
//! placed stretches (PlaceDB arrays and their T, as the Python pickles them). A silent worker makes that
//! relocalisation fail cleanly (the next one starts a new worker); a thread cannot be killed, so a silent one
//! is abandoned (it ends on its own when its request is done, its reply dropped). DIFFERENCES.md: "thread, not
//! process".

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::georeloc::{relocalise_geo, GeoParams};
use super::mapstore::{self, SavedMap};
use super::npz::NpyArray;
use super::places::{relocalise_views, FloorCamera, PlaceDB, PlaceParams, PlaceResult, View, Vocabulary};
use super::Pose3;
use crate::controller::{panic_message, Log};

/// A relocalisation slower than this counts as failed (CM4, busy: ~15-40 s expected).
pub const REQUEST_TIMEOUT_S: f64 = 180.0;
pub const NICE: i32 = 19;

/// A relocaliser of a look's views in a reference database (places.relocalise_views, georeloc.relocalise_geo,
/// or a test's stand-in). An `Err`: what raised.
pub type RelocFn =
    dyn Fn(&PlaceDB, &[View], Option<&FloorCamera>) -> Result<PlaceResult, String> + Send + Sync;

/// The relocalisers [`relocalise_reference`] calls: None, the real ones. Tests (and the Python bindings, which
/// reproduce the Python tests' monkeypatching of `places.relocalise_views` / `georeloc.relocalise_geo`) give
/// their own.
#[derive(Clone, Default)]
pub struct Relocalisers {
    pub votes: Option<Arc<RelocFn>>,
    pub geo: Option<Arc<RelocFn>>,
}

impl Relocalisers {
    fn votes(
        &self,
        r: &PlaceDB,
        views: &[View],
        camera: Option<&FloorCamera>,
    ) -> Result<PlaceResult, String> {
        match &self.votes {
            Some(f) => f(r, views, camera),
            None => Ok(relocalise_views(r, views, &PlaceParams::default(), None, camera)),
        }
    }

    fn geo(&self, r: &PlaceDB, views: &[View], camera: Option<&FloorCamera>) -> Result<PlaceResult, String> {
        match &self.geo {
            Some(f) => f(r, views, camera),
            None => {
                // Python: relocalise_geo(ref, views, None) raises (camera.K of None)
                let camera = camera.ok_or("relocalise_geo: no camera calibration")?;
                Ok(relocalise_geo(r, views, camera, &GeoParams::default(), None, 640))
            }
        }
    }
}

/// The relocalisation the shadow runs on a reference PlaceDB: georeloc when asked and possible (every reference
/// image and every view with XFeat features), else the ORB votes. -> (result, note or None). The same in the
/// shadow's thread and in the worker.
pub fn relocalise_reference(
    reference: &PlaceDB,
    views: &[View],
    camera: Option<&FloorCamera>,
    use_geo: bool,
    rel: &Relocalisers,
) -> Result<(PlaceResult, Option<String>), String> {
    if use_geo && reference.has_xfeat() && views.iter().all(|v| v.xf.is_some()) {
        return Ok((rel.geo(reference, views, camera)?, None));
    }
    let note = use_geo.then(|| "the reference has images without XFeat features: ORB votes".to_string());
    Ok((rel.votes(reference, views, camera)?, note))
}

/// {entry: (tag, pose)} of the map images a result's votes name.
pub type EntriesInfo = BTreeMap<usize, (f64, Pose3)>;

/// The map images a result's votes name: {entry: (tag, pose)} (the look's inspection file). A vote naming an
/// entry the reference does not have is an error (Python: IndexError).
pub fn entries_info(reference: &PlaceDB, result: &PlaceResult) -> Result<EntriesInfo, String> {
    let mut info = BTreeMap::new();
    for v in &result.all_votes {
        let e = v.entry;
        if e >= reference.len() {
            return Err(format!(
                "IndexError: vote on entry {e} of a reference of {}",
                reference.len()
            ));
        }
        info.insert(e, (reference.tags[e], reference.poses[e]));
    }
    Ok(info)
}

/// The saved map of `path` with its place database (Python's `mapstore.load(path, vocab)`).
pub fn load_map(path: &Path, vocab: &Arc<Vocabulary>) -> Result<SavedMap<PlaceDB>, String> {
    let m = mapstore::load(path)?;
    m.map_places(|raw| {
        let k = raw.stored_vocab_k().unwrap_or(0);
        if k != vocab.k as i64 {
            return Err(format!(
                "{}: map made with a {k}-word vocabulary, given {}",
                path.display(),
                vocab.k
            ));
        }
        PlaceDB::from_arrays(vocab.clone(), &raw.arrays)
    })
}

/// A request's placed stretches: (PlaceDB arrays, T).
pub type Extras = Vec<(Vec<(String, NpyArray)>, Pose3)>;
/// A relocalisation's answer: (result, note, entries info).
pub type Answer = (PlaceResult, Option<String>, EntriesInfo);

/// What the shadow needs of its relocalisation worker ([`RelocWorker`], or a test's stand-in).
pub trait Relocaliser: Send {
    /// One relocalisation, or the error that made it fail (the worker died or did not answer in time).
    fn relocalise(&mut self, views: &[View], extras: Extras, use_geo: bool) -> Result<Answer, String>;
    fn close(&mut self);
}

enum Msg {
    Request(u64, Vec<View>, Extras, bool),
    Stop,
    /// tests: the thread ends now (as a killed process)
    Exit,
    /// tests: the thread stops answering for this long (as a SIGSTOPped process)
    Stall(Duration),
}

enum Reply {
    Ready,
    Answer(u64, Result<Answer, String>),
}

struct Proc {
    requests: Sender<Msg>,
    replies: Receiver<Reply>,
    thread: JoinHandle<()>,
}

/// The files a worker loads (Python's `args`).
#[derive(Clone, Debug, PartialEq)]
pub struct WorkerPaths {
    /// the saved map (None or missing: this run's stretches only)
    pub map: Option<PathBuf>,
    pub vocab: PathBuf,
    pub calib: Option<PathBuf>,
}

const NICE_UNSET: i32 = i32::MIN;

/// The relocalisation thread (reloc_worker.py `RelocWorker`).
pub struct RelocWorker {
    pub paths: WorkerPaths,
    log: Log,
    proc: Option<Proc>,
    n: u64,
    pub ready: bool,
    relocalisers: Relocalisers,
    /// the worker thread's priority once set (Linux: its nice value; macOS: NICE when the background band was
    /// set)
    nice: Arc<AtomicI32>,
}

/// This thread at the lowest priority: its nice value (macOS: NICE once in the background band), or None.
fn lower_priority() -> Option<i32> {
    #[cfg(target_os = "linux")]
    // SAFETY: plain syscalls on this thread's id
    unsafe {
        let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
        if libc::setpriority(libc::PRIO_PROCESS, tid, NICE) != 0 {
            return None;
        }
        Some(libc::getpriority(libc::PRIO_PROCESS, tid))
    }
    #[cfg(target_os = "macos")]
    // SAFETY: a plain syscall on the calling thread
    unsafe {
        // the thread's background band (lowest CPU and I/O priority); setpriority(PRIO_PROCESS) would lower
        // the whole process
        (libc::setpriority(libc::PRIO_DARWIN_THREAD, 0, libc::PRIO_DARWIN_BG) == 0).then_some(NICE)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    None
}

type Setup = (Arc<Vocabulary>, Option<PlaceDB>, Option<FloorCamera>);

fn serve(
    paths: WorkerPaths,
    rel: Relocalisers,
    requests: Receiver<Msg>,
    replies: Sender<Reply>,
    nice: Arc<AtomicI32>,
) {
    if let Some(p) = lower_priority() {
        nice.store(p, Ordering::SeqCst);
    }
    // the saved map loaded once (a failure: every request fails with it, as the Python process's start would)
    let setup = (|| -> Result<Setup, String> {
        let vocab = Arc::new(Vocabulary::load(&paths.vocab)?);
        let saved = match &paths.map {
            Some(p) if p.exists() => load_map(p, &vocab)?.places,
            _ => None,
        };
        let camera = paths.calib.as_ref().map(FloorCamera::from_calib).transpose()?;
        Ok((vocab, saved, camera))
    })();
    if replies.send(Reply::Ready).is_err() {
        return;
    }
    while let Ok(msg) = requests.recv() {
        let (n, views, extras, use_geo) = match msg {
            Msg::Request(n, v, e, g) => (n, v, e, g),
            Msg::Stop | Msg::Exit => return,
            Msg::Stall(d) => {
                std::thread::sleep(d);
                continue;
            }
        };
        let answer = catch_unwind(AssertUnwindSafe(|| -> Result<Answer, String> {
            let (vocab, saved, camera) = setup.as_ref().map_err(|e| e.clone())?;
            let mut r = PlaceDB::new(vocab.clone());
            if let Some(s) = saved {
                r.extend(s, [0.0; 3]);
            }
            for (arrays, t) in &extras {
                let a: BTreeMap<String, NpyArray> = arrays.iter().cloned().collect();
                r.extend(&PlaceDB::from_arrays(vocab.clone(), &a)?, *t);
            }
            let (res, note) = relocalise_reference(&r, &views, camera.as_ref(), use_geo, &rel)?;
            let info = entries_info(&r, &res)?;
            Ok((res, note, info))
        }))
        .unwrap_or_else(|p| Err(panic_message(&p)));
        // reported to the shadow, which logs it; the worker serves the next request
        if replies.send(Reply::Answer(n, answer)).is_err() {
            return;
        }
    }
}

impl RelocWorker {
    /// The worker for this map (None / missing: this run's stretches only), vocabulary and calibration.
    pub fn new(paths: WorkerPaths, log: Log) -> Self {
        Self::with_relocalisers(paths, log, Relocalisers::default())
    }

    /// As `new`, relocalising with these relocalisers (tests).
    pub fn with_relocalisers(paths: WorkerPaths, log: Log, relocalisers: Relocalisers) -> Self {
        let mut w = Self {
            paths,
            log,
            proc: None,
            n: 0,
            ready: false,
            relocalisers,
            nice: Arc::new(AtomicI32::new(NICE_UNSET)),
        };
        w.start();
        w
    }

    fn start(&mut self) {
        let (req_tx, req_rx) = mpsc::channel();
        let (rep_tx, rep_rx) = mpsc::channel();
        let (paths, rel) = (self.paths.clone(), self.relocalisers.clone());
        self.nice = Arc::new(AtomicI32::new(NICE_UNSET));
        let nice = self.nice.clone();
        let thread = std::thread::Builder::new()
            .name("navette-reloc".into())
            .spawn(move || serve(paths, rel, req_rx, rep_tx, nice))
            .expect("spawn the relocalisation thread");
        self.proc = Some(Proc {
            requests: req_tx,
            replies: rep_rx,
            thread,
        });
        self.ready = false;
    }

    /// The worker runs (Python: `proc is not None and proc.is_alive()`).
    pub fn alive(&self) -> bool {
        self.proc.as_ref().is_some_and(|p| !p.thread.is_finished())
    }

    /// A worker is held, alive or not (Python: `proc is not None`).
    pub fn has_proc(&self) -> bool {
        self.proc.is_some()
    }

    /// The worker thread's priority once it set it (see the field), else None.
    pub fn nice(&self) -> Option<i32> {
        Some(self.nice.load(Ordering::SeqCst)).filter(|&n| n != NICE_UNSET)
    }

    /// (PlaceResult, note, {entry: (tag, pose)}) of one relocalisation, or the error (the worker died or did
    /// not answer in time: it is restarted for the next request).
    pub fn relocalise_timeout(
        &mut self,
        views: &[View],
        extras: Extras,
        use_geo: bool,
        timeout_s: f64,
    ) -> Result<Answer, String> {
        if !self.alive() {
            (self.log)("slam: relocalisation worker not running: restarted");
            if self.proc.is_some() {
                self.close(); // the dead one's channels
            }
            self.start();
        }
        self.n += 1;
        let n = self.n;
        let p = self.proc.as_ref().expect("started");
        let _ = p.requests.send(Msg::Request(n, views.to_vec(), extras, use_geo));
        let deadline = Instant::now() + Duration::from_secs_f64(timeout_s.max(0.0));
        let value = loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let reply = self.proc.as_ref().expect("started").replies.recv_timeout(left);
            match reply {
                Ok(Reply::Ready) => self.ready = true,
                Ok(Reply::Answer(tag, v)) if tag == n => break v,
                Ok(Reply::Answer(..)) => {}
                // the timeout; or a thread that ended without answering (Python: a process killed during the
                // request is silent until the timeout; here it is known at once)
                Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => {
                    self.close();
                    return Err(format!("relocalisation worker silent for {timeout_s:.0} s"));
                }
            }
        };
        value.map_err(|e| format!("relocalisation worker: {e}"))
    }

    /// Stop the worker: it ends after the request under way, if any (waited for 2 s at most, then abandoned:
    /// a thread cannot be killed).
    pub fn close(&mut self) {
        let Some(p) = self.proc.take() else { return };
        let _ = p.requests.send(Msg::Stop);
        let t_end = Instant::now() + Duration::from_secs(2);
        while !p.thread.is_finished() && Instant::now() < t_end {
            std::thread::sleep(Duration::from_millis(5));
        }
        if p.thread.is_finished() {
            let _ = p.thread.join();
        }
    }

    /// Tests: the worker thread ends now, as a killed process.
    #[doc(hidden)]
    pub fn kill_for_test(&mut self) {
        if let Some(p) = &self.proc {
            let _ = p.requests.send(Msg::Exit);
            let t_end = Instant::now() + Duration::from_secs(5);
            while !p.thread.is_finished() && Instant::now() < t_end {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    /// Tests: the worker stops answering for this long, as a SIGSTOPped process.
    #[doc(hidden)]
    pub fn stall_for_test(&mut self, d: Duration) {
        if let Some(p) = &self.proc {
            let _ = p.requests.send(Msg::Stall(d));
        }
    }
}

impl Relocaliser for RelocWorker {
    fn relocalise(&mut self, views: &[View], extras: Extras, use_geo: bool) -> Result<Answer, String> {
        self.relocalise_timeout(views, extras, use_geo, REQUEST_TIMEOUT_S)
    }

    fn close(&mut self) {
        RelocWorker::close(self)
    }
}

impl Drop for RelocWorker {
    fn drop(&mut self) {
        if let Some(p) = self.proc.take() {
            let _ = p.requests.send(Msg::Stop);
        }
    }
}

/// Builds the shadow's relocalisation worker from its files and log: [`RelocWorker::new`], or a test's
/// stand-in (the Python tests monkeypatch `reloc_worker.RelocWorker`).
pub type WorkerFactory = dyn Fn(WorkerPaths, Log) -> Box<dyn Relocaliser> + Send + Sync;
