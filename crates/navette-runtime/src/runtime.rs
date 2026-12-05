//! Running the loop on a robot and controlling it: the Rust form of `python/navette/runtime/cli.py`
//! (`run_robot`, `load_config`, its options) and of the status page's API (`page.py` `add_routes`), without
//! the HTTP server: an embedding daemon serves the page from its own, answering each request with
//! [`RuntimeHandle::serve`] (the page, its routes and the preview picture: [`crate::page`]).
//!
//! ```text
//! let handle = Runtime::spawn(robot, &cfg, options)?;   // the loop in its perception thread, nothing moves
//! handle.control(Control::Start { mode: None });        // POST /api/start
//! let s = handle.poll();                                // GET /api/status: the page's heartbeat + status
//! handle.control(Control::Stop);                        // POST /api/stop
//! let r = handle.serve(&page::Request { method, path, content_type, body }); // any page route
//! handle.shutdown()?;                                   // stop, park, close: the end of run_robot
//! ```
//!
//! The page dead-man (config page.timeout_s, > 0): while STARTING / DRIVING the controller halts the run if
//! nothing calls [`RuntimeHandle::poll`] (or a teleop request) for that long, as the page's poll is its
//! heartbeat in Python. A daemon driving the robot without a page sets page.timeout_s = 0
//! ([`Options::page_timeout_s`]), as Python's API-only runs do.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use serde::Serialize;

use crate::clock;
use crate::config::{self, Config, ConfigError};
use crate::controller::{Controller, CtrlState, Log, Snapshot};
use crate::interfaces::Robot;
use crate::keyframes::KeyframeSelector;
use crate::nav_loop::{self, locked, Joystick, RunArgs, RunError, SharedStatus, StatusSnapshot, View};
use crate::page::{self, PageServer};
use crate::slam::shadow::{ShadowOptions, SlamShadow};
use crate::slam::SharedSlam;
use crate::up::default_up_filter;

/// cli.py `SESSION_RE`: a session name the dataset import can use as is.
pub fn valid_session(text: &str) -> bool {
    let b = text.as_bytes();
    let first = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit();
    let rest = |c: u8| first(c) || c == b'_' || c == b'-';
    !b.is_empty() && b.len() <= 32 && first(b[0]) && b[1..].iter().all(|&c| rest(c))
}

/// `--record`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Record {
    /// every frame saved (the run replays)
    #[default]
    All,
    /// only frames 0.5 m / 20 deg apart (navette.runtime.keyframes), no replay
    Keyframes,
}

/// cli.py's options for a robot run (`build_parser`), as a struct. None: the config's value.
#[derive(Clone)]
pub struct Options {
    /// `--out`: parent of the run folders (a run folder `<out>/<YYYYmmdd-HHMMSS>/` is made)
    pub out: PathBuf,
    /// `--behaviour`: explore, forward or teleop
    pub behaviour: Option<String>,
    /// `--forward-v` (m/s)
    pub forward_v: Option<f64>,
    /// `--session`: stored in meta.json ([a-z0-9][a-z0-9_-]{0,31})
    pub session: Option<String>,
    /// `--record`
    pub record: Record,
    /// `--slam`, `--slam-live`: the SLAM shadow for this run (as load_config; `[slam]` enabled in the config
    /// does the same)
    pub slam: bool,
    pub slam_live: bool,
    /// `--home`: the map's name (with [slam]): `<maps_dir>/<home>.npz`
    pub home: String,
    /// The onnxruntime library for [slam] reloc = "geo" (XFeat), loaded before the shadow is made; None:
    /// `ORT_DYLIB_PATH` or the system's (without one, the ORB votes, logged)
    pub ort_dylib: Option<PathBuf>,
    /// `--dry-run`: nothing moves the base. The adapter must also be opened so (its base only reads), as
    /// cli.py passes dry_run to the adapter's open.
    pub dry_run: bool,
    /// `--no-base`: no base at all. cli.py opens the adapter without its base; here the robot is opened by the
    /// caller, which must then give one without a base (refused otherwise).
    pub no_base: bool,
    /// `--v-max`, `--w-max`, `--stale-s`, `--port`, `--page-timeout-s`: config overrides
    pub v_max: Option<f64>,
    pub w_max: Option<f64>,
    pub stale_s: Option<f64>,
    pub port: Option<i64>,
    pub page_timeout_s: Option<f64>,
    /// The run's log (cli.py: print with "[  t.tt] " since the start). None: that.
    pub log: Option<Log>,
}

impl Options {
    pub fn new(out: impl Into<PathBuf>) -> Self {
        Self {
            out: out.into(),
            behaviour: None,
            forward_v: None,
            session: None,
            record: Record::All,
            slam: false,
            slam_live: false,
            home: "home".into(),
            ort_dylib: None,
            dry_run: false,
            no_base: false,
            v_max: None,
            w_max: None,
            stale_s: None,
            port: None,
            page_timeout_s: None,
            log: None,
        }
    }
}

/// cli.py `load_config`: the robot config with the options' overrides.
pub fn load_config(path: impl AsRef<Path>, options: &Options) -> Result<Config, ConfigError> {
    let path = path.as_ref();
    let mut cfg = config::load(path)?;
    apply_overrides(&mut cfg, options)?;
    if options.slam || options.slam_live {
        if cfg.slam.vocab.is_empty() {
            return Err(ConfigError(format!(
                "--slam: {} has no [slam] table (vocab)",
                path.display()
            )));
        }
        cfg.slam.enabled = true;
    }
    if options.slam_live {
        cfg.slam.live = true;
    }
    Ok(cfg)
}

/// The overrides of load_config on a config already loaded (Python's `cfg.replace`: no validation either).
pub fn apply_overrides(cfg: &mut Config, options: &Options) -> Result<(), ConfigError> {
    if let Some(v) = options.v_max {
        cfg.controller.v_max = v;
    }
    if let Some(v) = options.w_max {
        cfg.controller.w_max = v;
    }
    if let Some(v) = options.stale_s {
        cfg.perception.stale_s = v;
    }
    if let Some(v) = options.port {
        cfg.page.port = v;
    }
    if let Some(v) = options.page_timeout_s {
        cfg.page.timeout_s = v;
    }
    Ok(())
}

/// A control of the run: the page's POSTs (page.py).
#[derive(Clone, Debug, PartialEq)]
pub enum Control {
    /// POST /api/start: {"mode": one of the run's modes} or {} (the current mode)
    Start { mode: Option<String> },
    /// POST /api/stop
    Stop,
    /// POST /api/goal: the goto mode's goal (the saved map's frame)
    Goal { x: f64, y: f64, theta: f64 },
    /// POST /api/teleop: the joystick's request (m/s, rad/s); also the page's heartbeat
    Teleop { v: f64, w: f64 },
}

/// A control's answer: page.py's JSON body and its HTTP status code (200, 400 or 409).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ControlReply {
    pub ok: bool,
    pub status: String,
    #[serde(skip)]
    pub code: u16,
}

impl ControlReply {
    fn ok(status: impl Into<String>) -> Self {
        Self {
            ok: true,
            status: status.into(),
            code: 200,
        }
    }
    fn refused(code: u16, status: impl Into<String>) -> Self {
        Self {
            ok: false,
            status: status.into(),
            code,
        }
    }
}

/// GET /api/status: the controller's snapshot and the loop's status in one (Python merges the two dicts).
#[derive(Clone, Debug, Serialize)]
pub struct StatusReply {
    #[serde(flatten)]
    pub ctrl: Snapshot,
    #[serde(flatten)]
    pub run: StatusSnapshot,
}

/// Python's repr of a str (single quotes unless it holds one and no double quote).
pub fn py_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

fn py_list(items: &[String]) -> String {
    format!(
        "[{}]",
        items.iter().map(|s| py_repr(s)).collect::<Vec<_>>().join(", ")
    )
}

/// What the page's routes use (page.py add_routes' arguments).
#[derive(Clone)]
pub struct Page {
    pub ctrl: Arc<Controller>,
    pub status: SharedStatus,
    pub joystick: Arc<Joystick>,
}

impl Page {
    /// page.py's POST routes.
    pub fn control(&self, c: Control) -> ControlReply {
        match c {
            Control::Start { mode } => {
                if let Some(mode) = mode {
                    let mut st = locked(&self.status);
                    if !st.modes.contains(&mode) {
                        return ControlReply::refused(
                            400,
                            format!("mode {} not offered: {}", py_repr(&mode), py_list(&st.modes)),
                        );
                    }
                    if mode == "goto" && st.goal.is_none() {
                        return ControlReply::refused(400, "set a goal on the map first");
                    }
                    // the mode of a START: never changed under a running one
                    if self.ctrl.state() == CtrlState::Idle {
                        st.behaviour = mode;
                    }
                }
                let (ok, msg) = self.ctrl.start();
                ControlReply {
                    ok,
                    status: msg,
                    code: 200,
                }
            }
            Control::Goal { x, y, theta } => {
                if !(x.is_finite() && y.is_finite() && theta.is_finite()) {
                    return ControlReply::refused(400, "x, y and theta must be finite numbers");
                }
                let mut st = locked(&self.status);
                if !st.modes.iter().any(|m| m == "goto") {
                    return ControlReply::refused(409, "no goto in this run (needs [slam])");
                }
                // never moved under a running goto
                if self.ctrl.state() != CtrlState::Idle && st.behaviour == "goto" {
                    return ControlReply::refused(409, "STOP first to change the goal");
                }
                st.goal = Some([x, y, theta]);
                ControlReply::ok(format!("goal x {x:.2} y {y:.2}: START in the Goto mode"))
            }
            Control::Stop => {
                self.ctrl.stop("STOP (page)");
                ControlReply::ok("stopping")
            }
            Control::Teleop { v, w } => {
                if locked(&self.status).behaviour != "teleop" {
                    return ControlReply::refused(409, "not in the teleop mode");
                }
                if !(v.is_finite() && w.is_finite()) {
                    return ControlReply::refused(400, "v and w must be finite numbers");
                }
                self.ctrl.page_alive(); // the joystick page is alive
                self.joystick.set(v, w);
                ControlReply::ok("ok")
            }
        }
    }

    /// GET /api/status: the page's poll is its heartbeat (Controller page dead-man).
    pub fn poll(&self) -> StatusReply {
        self.ctrl.page_alive();
        self.snapshot()
    }

    /// The status without the heartbeat.
    pub fn snapshot(&self) -> StatusReply {
        StatusReply {
            ctrl: self.ctrl.snapshot(),
            run: locked(&self.status).snapshot(),
        }
    }
}

/// Why the runtime did not start or ended badly.
#[derive(Debug)]
pub enum RuntimeError {
    Config(String),
    Io(std::io::Error),
    Run(RunError),
    /// the perception thread panicked (message)
    Panic(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RuntimeError::Config(e) => f.write_str(e),
            RuntimeError::Io(e) => write!(f, "{e}"),
            RuntimeError::Run(e) => write!(f, "{e}"),
            RuntimeError::Panic(e) => write!(f, "perception thread panicked: {e}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

/// The default log: cli.py main_robot's (seconds since the start, flushed; a closed terminal is ignored).
pub fn default_log() -> Log {
    let t_start = clock::monotonic();
    Arc::new(move |msg: &str| {
        use std::io::Write;
        let _ = writeln!(std::io::stdout(), "[{:7.2}] {msg}", clock::monotonic() - t_start);
        let _ = std::io::stdout().flush();
    })
}

/// The runtime on a robot.
pub struct Runtime;

impl Runtime {
    /// cli.py `run_robot` in a perception thread: a run folder `<options.out>/<YYYYmmdd-HHMMSS>/`, the loop on
    /// `robot` (already open) until [`RuntimeHandle::shutdown`], then the robot closed (`hooks.close()`).
    /// `cfg`: from [`load_config`] (or [`config::load`] + [`apply_overrides`]). Returns once the controller
    /// exists (IDLE: nothing moves before a START), or the error that ended the run before that.
    pub fn spawn(robot: Robot, cfg: &Config, options: Options) -> Result<RuntimeHandle, RuntimeError> {
        let mut cfg = cfg.clone();
        if options.slam || options.slam_live {
            if cfg.slam.vocab.is_empty() {
                return Err(RuntimeError::Config(
                    "--slam: the config has no [slam] table (vocab)".into(),
                ));
            }
            cfg.slam.enabled = true;
        }
        if options.slam_live {
            cfg.slam.live = true;
        }
        let cfg = &cfg;
        if options.no_base && robot.base.is_some() {
            return Err(RuntimeError::Config(
                "--no-base: open the robot without its base".into(),
            ));
        }
        if let Some(s) = &options.session {
            if !valid_session(s) {
                return Err(RuntimeError::Config(format!(
                    "{}: expected [a-z0-9][a-z0-9_-]{{0,31}}",
                    py_repr(s)
                )));
            }
        }
        if let Some(b) = &options.behaviour {
            if !config::BEHAVIOURS.contains(&b.as_str()) {
                return Err(RuntimeError::Config(format!(
                    "--behaviour: invalid choice: {} (choose from {})",
                    py_repr(b),
                    config::BEHAVIOURS
                        .iter()
                        .map(|s| py_repr(s))
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
        }
        let log = options.log.clone().unwrap_or_else(default_log);
        let behaviour = options
            .behaviour
            .clone()
            .unwrap_or_else(|| cfg.behaviour.default.clone());
        let forward_v = options.forward_v.unwrap_or(cfg.behaviour.forward_v);
        // before anything is opened (here: before the run folder)
        let make_navigator =
            nav_loop::default_navigator(cfg, &behaviour, forward_v).map_err(RuntimeError::Config)?;
        let (y, mo, d, h, mi, s, _) = crate::wall::local_now();
        let out_dir = options
            .out
            .join(format!("{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}"));
        std::fs::create_dir_all(&options.out).map_err(RuntimeError::Io)?;
        std::fs::create_dir(&out_dir).map_err(RuntimeError::Io)?; // os.makedirs: refuses an existing folder
        log(&format!("run folder {}", out_dir.display()));

        // cli.py run_robot: the SLAM shadow of --home (threaded, its relocalisations in their own low-priority
        // thread, inspection files in the run folder; saved at the loop's exit)
        let mut slam: Option<SharedSlam> = None;
        if cfg.slam.enabled {
            #[cfg(feature = "xfeat")]
            if let Some(d) = &options.ort_dylib {
                if let Err(e) = crate::slam::xfeat::init_onnxruntime(d) {
                    log(&format!("slam: onnxruntime not loaded: {e}"));
                }
            }
            let run = out_dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let opts = ShadowOptions {
                run,
                threaded: true,
                out_dir: Some(out_dir.clone()),
                reloc_process: true,
                ..ShadowOptions::default()
            };
            let sh = SlamShadow::new(cfg, &options.home, log.clone(), opts).map_err(RuntimeError::Config)?;
            slam = Some(Arc::new(Mutex::new(Box::new(sh) as Box<dyn crate::slam::Slam>)));
        }
        let stop = Arc::new(AtomicBool::new(false));
        let (page_tx, page_rx) = mpsc::channel::<Page>();
        let page_cfg = cfg.page.clone();
        let cfg = cfg.clone();
        let (stop2, out2, log2) = (stop.clone(), out_dir.clone(), log.clone());
        let keyframes = (options.record == Record::Keyframes).then(KeyframeSelector::default);
        let args = RunArgs {
            behaviour: Some(behaviour),
            forward_v: Some(forward_v),
            dry_run: options.dry_run,
            on_page: Some(Box::new(move |ctrl, status, joystick| {
                let _ = page_tx.send(Page {
                    ctrl,
                    status,
                    joystick,
                });
            })),
            log: log.clone(),
            session: options.session.clone(),
            keyframes,
            slam,
            ..Default::default()
        };
        let thread = thread::Builder::new()
            .name("navette-perception".into())
            .spawn(move || {
                let mut robot = robot;
                let r = nav_loop::run(
                    &mut robot,
                    &cfg,
                    &out2,
                    &stop2,
                    make_navigator,
                    Box::new(default_up_filter),
                    args,
                );
                // close_robot (Python: under a 30 s deadline that dumps the stacks and exits the process; not
                // ported, the embedding daemon owns the process)
                robot.hooks.close();
                drop(robot);
                if let Err(e) = &r {
                    log2(&format!("run ended: {e}"));
                }
                r
            })
            .map_err(RuntimeError::Io)?;
        match page_rx.recv() {
            Ok(page) => Ok(RuntimeHandle {
                server: PageServer::new(page, &page_cfg),
                stop,
                thread: Mutex::new(Some(thread)),
                out_dir,
            }),
            // the run ended before its controller existed: its error
            Err(_) => Err(match thread.join() {
                Ok(Err(e)) => RuntimeError::Run(e),
                Ok(Ok(())) => RuntimeError::Config("the run ended before it started".into()),
                Err(p) => RuntimeError::Panic(crate::controller::panic_message(&p)),
            }),
        }
    }
}

/// The running loop: control it, read its status, stop it.
pub struct RuntimeHandle {
    server: PageServer,
    stop: Arc<AtomicBool>,
    thread: Mutex<Option<JoinHandle<Result<(), RunError>>>>,
    out_dir: PathBuf,
}

impl RuntimeHandle {
    /// A control (the page's POSTs).
    pub fn control(&self, c: Control) -> ControlReply {
        self.server.page().control(c)
    }

    /// GET /api/status: heartbeat (page dead-man) + status.
    pub fn poll(&self) -> StatusReply {
        self.server.page().poll()
    }

    /// The status, without counting as a heartbeat.
    pub fn snapshot(&self) -> StatusReply {
        self.server.page().snapshot()
    }

    /// The data of the page's preview picture (every page.preview_s), None before the first.
    pub fn view(&self) -> Option<Arc<View>> {
        locked(&self.server.page().status).view.clone()
    }

    /// One request of the status page (any route: [`crate::page`] lists them), answered: the embedding
    /// daemon's HTTP server sends back the response's status, headers and body.
    pub fn serve(&self, req: &page::Request) -> page::Response {
        self.server.handle(req)
    }

    /// The preview picture (JPEG) of the latest [`View`] (GET /api/preview.jpg), drawn once per View; None
    /// before the first.
    pub fn preview_jpeg(&self) -> Option<Arc<Vec<u8>>> {
        self.server.preview_jpeg()
    }

    /// The controller, the loop's status and the joystick, for another START / STOP source.
    pub fn page(&self) -> &Page {
        self.server.page()
    }

    /// The run folder.
    pub fn out_dir(&self) -> &Path {
        &self.out_dir
    }

    /// The perception thread has ended (camera end, error).
    pub fn finished(&self) -> bool {
        locked(&self.thread).as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// Stop the run (Python: Ctrl-C / SIGTERM): the loop stops the base, waits for it to park (at most
    /// STOP_WAIT_S), writes meta.json, and the robot is closed. Returns the run's error, if any.
    pub fn shutdown(&self) -> Result<(), RuntimeError> {
        self.stop.store(true, Ordering::SeqCst);
        let Some(t) = locked(&self.thread).take() else {
            return Ok(());
        };
        match t.join() {
            Ok(r) => r.map_err(RuntimeError::Run),
            Err(p) => Err(RuntimeError::Panic(crate::controller::panic_message(&p))),
        }
    }
}

impl Drop for RuntimeHandle {
    /// Dropping the handle shuts the run down (the base stopped and parked).
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}
