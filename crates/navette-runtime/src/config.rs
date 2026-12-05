//! Robot config: one TOML file per robot (robots/<name>.toml) -> typed parameters. Port of
//! `python/navette/config.py`: the same files, keys, types, ranges, defaults (none: every key is required,
//! except the optional `[slam]` table) and error messages.
//!
//! Every robot parameter the runtime uses comes from this file; a missing or misspelled key is an error at
//! load time, not a silent fallback. The `[adapter]` table is the adapter's own: it is kept as a TOML table,
//! with the entries named in `adapter.paths` resolved against the config file's folder.
//!
//! ```no_run
//! let cfg = navette_runtime::config::load("robots/reachy_poussah.toml").unwrap();
//! let safety = cfg.safety_params();
//! ```
//!
//! Python's `Config.replace(section, **values)` is plain field assignment on a clone here (the fields are
//! public); like Python's, it does not validate again.

use std::fmt;
use std::path::{Component, Path, PathBuf};

use navette_core::collision_monitor::SafetyParams;
use serde::Serialize;
use toml::Value;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RobotCfg {
    pub name: String,
    /// Python: the module with open(cfg, out_dir, ...) and open_replay(cfg, run_dir). Kept as given.
    pub adapter: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Footprint {
    /// m, circle around the base frame's origin that contains the robot
    pub radius: f64,
    /// m, extra clearance kept by the collision monitor
    pub margin: f64,
}

/// Collision monitor. Stopping distance planned at speed v: v * latency + v^2 / (2 decel), with
/// latency = perception.stale_s + base_lag_s (Config::safety_params).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Safety {
    pub v_max: f64,
    pub decel: f64,
    pub base_lag_s: f64,
    pub unseen_m: f64,
    pub reverse_max: f64,
    pub step: f64,
    pub n_speeds: i64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Perception {
    pub stale_s: f64,
    pub imu_max_age_s: f64,
    pub up_g_s: f64,
    pub near_k: i64,
    pub near_n: i64,
    pub pose_at_capture: bool,
    pub map_size_m: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CameraCfg {
    pub body_z: f64,
    pub blind_m: f64,
}

/// Exploration behaviour (the arc controller). See config.py for each key.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Explore {
    pub v_set: Vec<f64>,
    pub near_known: bool,
    pub spin_flip_deg: f64,
    pub spin_lead_s: f64,
    pub spin_accel: f64,
    pub spin_w_min: f64,
    pub blocked_s: f64,
    pub blocked_progress: bool,
    pub progress_m: f64,
    pub progress_deg: f64,
    pub recover_replan: bool,
    pub recover_hold_s: f64,
    pub look360_m: f64,
    pub look_again_m: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Behaviour {
    /// "explore", "forward" or "teleop"
    pub default: String,
    pub forward_v: f64,
    pub resume_n: i64,
    pub resume_margin: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Teleop {
    pub timeout_s: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ControllerCfg {
    pub v_max: f64,
    pub w_max: f64,
    pub cmd_hz: f64,
    pub start_timeout_s: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Page {
    /// Python: the status page's port. The Rust runtime serves no page (the embedding daemon does): kept for
    /// the same files and meta.json.
    pub port: i64,
    /// s, halt a run if the page (the control handle's polls) has been silent this long; 0 = off
    pub timeout_s: f64,
    /// s between two previews (here: the snapshot's map view, see `runtime::Snapshot::view`)
    pub preview_s: f64,
}

/// Head glance at the ground just ahead (only used if the adapter provides a Head).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Glance {
    pub n_frames: i64,
    pub settle_s: f64,
    pub cooldown_s: f64,
    pub moved_m: f64,
    pub turned_deg: f64,
    pub retries: i64,
}

/// SLAM shadow mode (slam::shadow). Optional table: absent = off ([`SLAM_OFF`]); read and checked as Python
/// does so that the same files load.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Slam {
    pub enabled: bool,
    pub maps_dir: String,
    pub vocab: String,
    pub look_w: f64,
    pub look_deg: f64,
    pub view_deg: f64,
    pub live: bool,
    pub reloc: String,
    pub xfeat_model: String,
    pub xfeat_width: i64,
}

/// Python's `SLAM_OFF`.
pub fn slam_off() -> Slam {
    Slam {
        enabled: false,
        maps_dir: "~/navette/maps".into(),
        vocab: String::new(),
        look_w: 0.4,
        look_deg: 380.0,
        view_deg: 30.0,
        live: false,
        reloc: "votes".into(),
        xfeat_model: String::new(),
        xfeat_width: 320,
    }
}

/// Map only standing still, looking around with the head (`[survey]`; runtime::survey). For a robot whose
/// camera shakes while it moves (a legged robot): its frames are only put into the map while the base has been
/// still for `still_s` (unless `map_moving`); while it drives it plans and checks its commands against that map
/// and its current scan. Every `every_m` driven or `every_deg` turned (and at each START) it stops, waits to be
/// still, and looks around: straight ahead, then to `yaw_deg` left and right with the head, either at discrete
/// poses (`n_frames` frames each) or in a continuous sweep at `yaw_rate_dps`; then, with `turn_deg`, it turns
/// in place that much and looks again. Optional table: absent = off ([`survey_off`]), and nothing changes.
/// Within it, n_frames, yaw_rate_dps, turn_deg, turn_w and map_moving may be left out: their defaults are the
/// discrete survey of before.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Survey {
    pub enabled: bool,
    /// s the base must have been still (no command sent, odometry under still_v and still_w) for its frames
    /// to be mapped
    pub still_s: f64,
    /// m/s and rad/s: odometry speeds that count as still
    pub still_v: f64,
    pub still_w: f64,
    /// m driven or deg turned since the last survey that start the next one (0: never on that count)
    pub every_m: f64,
    pub every_deg: f64,
    /// deg of head yaw each side (0: straight ahead only, no head move)
    pub yaw_deg: f64,
    /// frames into the map at each head pose
    pub n_frames: i64,
    /// s after each head move, on top of the head's move_s (continuous: also mapped straight ahead before the
    /// sweep)
    pub settle_s: f64,
    /// deg/s of a continuous head sweep, ahead -> yaw_deg left -> yaw_deg right -> ahead, every still frame
    /// into the map; 0 (default): the discrete poses, n_frames each
    pub yaw_rate_dps: f64,
    /// deg turned in place (left) after a look, then a second look (default 0: one look, no turn)
    pub turn_deg: f64,
    /// rad/s of that turn, at most (it slows down over its last 30 deg; default 0.5)
    pub turn_w: f64,
    /// true: a navigator step maps its frame while the base moves too (a gait that steadies the head); the
    /// surveys still happen. Default false: only once still for still_s
    pub map_moving: bool,
}

/// `[survey]` absent: off.
pub fn survey_off() -> Survey {
    Survey {
        enabled: false,
        still_s: 0.0,
        still_v: 0.02,
        still_w: 0.05,
        every_m: 0.0,
        every_deg: 0.0,
        yaw_deg: 0.0,
        n_frames: 1,
        settle_s: 0.0,
        yaw_rate_dps: 0.0,
        turn_deg: 0.0,
        turn_w: 0.5,
        map_moving: false,
    }
}

pub const RELOC_METHODS: [&str; 2] = ["votes", "geo"];
pub const BEHAVIOURS: [&str; 3] = ["explore", "forward", "teleop"];

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Config {
    pub path: String,
    pub robot: RobotCfg,
    pub footprint: Footprint,
    pub safety: Safety,
    pub perception: Perception,
    pub camera: CameraCfg,
    pub explore: Explore,
    pub behaviour: Behaviour,
    pub teleop: Teleop,
    pub controller: ControllerCfg,
    pub page: Page,
    pub glance: Glance,
    /// Optional table, Rust runtime only: absent = off.
    pub survey: Survey,
    /// The adapter's own table (Python: a dict), `paths` resolved.
    pub adapter: toml::Table,
    pub slam: Slam,
}

impl Config {
    /// navette_core's SafetyParams. The latency is the oldest perception the watchdog lets drive
    /// (perception.stale_s) plus the base's own lag: raising one raises the planned stopping distance.
    pub fn safety_params(&self) -> SafetyParams {
        let s = &self.safety;
        SafetyParams {
            radius: self.footprint.radius,
            margin: self.footprint.margin,
            v_max: s.v_max,
            decel: s.decel,
            latency: self.perception.stale_s + s.base_lag_s,
            unseen_m: s.unseen_m,
            reverse_max: s.reverse_max,
            step: s.step,
            n_speeds: s.n_speeds as usize,
        }
    }

    /// Python's `dataclasses.asdict(cfg)`, for meta.json. `survey` (Rust only) is left out when off and as
    /// an absent table leaves it, so that a config without one gives Python's dict.
    pub fn as_dict(&self) -> serde_json::Value {
        let mut v = serde_json::to_value(self).expect("a config serialises");
        if self.survey == survey_off() {
            if let serde_json::Value::Object(m) = &mut v {
                m.shift_remove("survey");
            }
        }
        v
    }
}

/// A config file that cannot be used (Python: ValueError).
#[derive(Clone, Debug, PartialEq)]
pub struct ConfigError(pub String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Float,
    Int,
    Str,
    Bool,
    /// A list of speeds (Python: the field type `tuple`).
    Tuple,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Float => "float",
            Kind::Int => "int",
            Kind::Str => "str",
            Kind::Bool => "bool",
            Kind::Tuple => "tuple",
        }
    }
}

use Kind::{Bool, Float, Int, Str, Tuple};

/// The tables and their fields in Python's dataclass order (`_SECTIONS`).
const SECTIONS: [(&str, &[(&str, Kind)]); 11] = [
    ("robot", &[("name", Str), ("adapter", Str)]),
    ("footprint", &[("radius", Float), ("margin", Float)]),
    (
        "safety",
        &[
            ("v_max", Float),
            ("decel", Float),
            ("base_lag_s", Float),
            ("unseen_m", Float),
            ("reverse_max", Float),
            ("step", Float),
            ("n_speeds", Int),
        ],
    ),
    (
        "perception",
        &[
            ("stale_s", Float),
            ("imu_max_age_s", Float),
            ("up_g_s", Float),
            ("near_k", Int),
            ("near_n", Int),
            ("pose_at_capture", Bool),
            ("map_size_m", Float),
        ],
    ),
    ("camera", &[("body_z", Float), ("blind_m", Float)]),
    (
        "explore",
        &[
            ("v_set", Tuple),
            ("near_known", Bool),
            ("spin_flip_deg", Float),
            ("spin_lead_s", Float),
            ("spin_accel", Float),
            ("spin_w_min", Float),
            ("blocked_s", Float),
            ("blocked_progress", Bool),
            ("progress_m", Float),
            ("progress_deg", Float),
            ("recover_replan", Bool),
            ("recover_hold_s", Float),
            ("look360_m", Float),
            ("look_again_m", Float),
        ],
    ),
    (
        "behaviour",
        &[
            ("default", Str),
            ("forward_v", Float),
            ("resume_n", Int),
            ("resume_margin", Float),
        ],
    ),
    ("teleop", &[("timeout_s", Float)]),
    (
        "controller",
        &[
            ("v_max", Float),
            ("w_max", Float),
            ("cmd_hz", Float),
            ("start_timeout_s", Float),
        ],
    ),
    (
        "page",
        &[("port", Int), ("timeout_s", Float), ("preview_s", Float)],
    ),
    (
        "glance",
        &[
            ("n_frames", Int),
            ("settle_s", Float),
            ("cooldown_s", Float),
            ("moved_m", Float),
            ("turned_deg", Float),
            ("retries", Int),
        ],
    ),
];

/// Tables that may be absent (`_OPTIONAL`; then their *_OFF default).
const SLAM_FIELDS: &[(&str, Kind)] = &[
    ("enabled", Bool),
    ("maps_dir", Str),
    ("vocab", Str),
    ("look_w", Float),
    ("look_deg", Float),
    ("view_deg", Float),
    ("live", Bool),
    ("reloc", Str),
    ("xfeat_model", Str),
    ("xfeat_width", Int),
];

/// `[survey]`, optional (Rust runtime only).
const SURVEY_FIELDS: &[(&str, Kind)] = &[
    ("enabled", Bool),
    ("still_s", Float),
    ("still_v", Float),
    ("still_w", Float),
    ("every_m", Float),
    ("every_deg", Float),
    ("yaw_deg", Float),
    ("n_frames", Int),
    ("settle_s", Float),
    ("yaw_rate_dps", Float),
    ("turn_deg", Float),
    ("turn_w", Float),
    ("map_moving", Bool),
];

/// `[survey]` keys that may be left out: [`survey_off`]'s value then (the behaviour of before they existed).
const SURVEY_OPTIONAL: &[&str] = &["n_frames", "yaw_rate_dps", "turn_deg", "turn_w", "map_moving"];

/// `[survey]` as given, its optional keys that are left out set to [`survey_off`]'s values.
fn survey_defaults(raw: &Value) -> Value {
    let mut v = raw.clone();
    if let Value::Table(t) = &mut v {
        let off = survey_off();
        for key in SURVEY_OPTIONAL {
            if !t.contains_key(*key) {
                let d = match *key {
                    "n_frames" => Value::Integer(off.n_frames),
                    "yaw_rate_dps" => Value::Float(off.yaw_rate_dps),
                    "turn_deg" => Value::Float(off.turn_deg),
                    "turn_w" => Value::Float(off.turn_w),
                    "map_moving" => Value::Boolean(off.map_moving),
                    _ => unreachable!(),
                };
                t.insert((*key).to_owned(), d);
            }
        }
    }
    v
}

/// Ranges: every number is finite and >= 0; these are > 0 (`_POSITIVE`).
fn positive(section: &str, key: &str) -> bool {
    let keys: &[&str] = match section {
        "safety" => &["v_max", "decel", "step", "n_speeds"],
        "slam" => &["look_w", "look_deg", "view_deg"],
        "perception" => &["stale_s", "imu_max_age_s", "near_k", "near_n", "map_size_m"],
        "camera" => &["body_z"],
        "explore" => &["spin_w_min"],
        "teleop" => &["timeout_s"],
        "controller" => &["v_max", "w_max", "cmd_hz", "start_timeout_s"],
        "page" => &["port"],
        "glance" => &["n_frames"],
        "survey" => &["still_v", "still_w", "n_frames", "turn_w"],
        _ => &[],
    };
    keys.contains(&key)
}

/// Python's `repr(x)` of a float.
fn py_float(x: f64) -> String {
    if x.is_nan() {
        "nan".into()
    } else if x.is_infinite() {
        if x > 0.0 { "inf" } else { "-inf" }.into()
    } else {
        format!("{x:?}")
    }
}

/// Python's `repr` of a value as tomllib gives it (str, int, float, bool, list, dict).
fn py_repr(v: &Value) -> String {
    match v {
        Value::String(s) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
        Value::Integer(i) => i.to_string(),
        Value::Float(f) => py_float(*f),
        Value::Boolean(b) => if *b { "True" } else { "False" }.into(),
        Value::Datetime(d) => d.to_string(),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Table(t) => format!(
            "{{{}}}",
            t.iter()
                .map(|(k, v)| format!("'{k}': {}", py_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Python's repr of a sorted list of names: ['a', 'b'].
fn py_list(keys: &[String]) -> String {
    format!(
        "[{}]",
        keys.iter()
            .map(|k| format!("'{k}'"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// A number of a table, as Python sees it: an int or a float (bool is not a number).
fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Integer(i) => Some(*i as f64),
        Value::Float(f) => Some(*f),
        _ => None,
    }
}

/// One table checked (`_section`): every field present, no other key, the right type (ints accepted as
/// floats; bool is not a number), the ranges. Returns the table (validated).
fn section<'a>(name: &str, fields: &[(&str, Kind)], raw: &'a Value) -> Result<&'a toml::Table, String> {
    // a table given as something else: Python's set(raw) fails differently; here: not a table
    let Some(table) = raw.as_table() else {
        return Err(format!("[{name}]: expected a table"));
    };
    let names: Vec<&str> = fields.iter().map(|(n, _)| *n).collect();
    let mut missing: Vec<String> = names
        .iter()
        .filter(|n| !table.contains_key(**n))
        .map(|n| n.to_string())
        .collect();
    let mut extra: Vec<String> = table
        .keys()
        .filter(|k| !names.contains(&k.as_str()))
        .cloned()
        .collect();
    missing.sort();
    extra.sort();
    if !missing.is_empty() || !extra.is_empty() {
        let parts: Vec<String> = [("missing", &missing), ("unknown", &extra)]
            .iter()
            .filter(|(_, keys)| !keys.is_empty())
            .map(|(what, keys)| format!("{what} {}", py_list(keys)))
            .collect();
        return Err(format!("[{name}]: {}", parts.join("; ")));
    }
    for &(key, kind) in fields {
        let v = &table[key];
        match kind {
            Tuple => {
                // a list of speeds
                let ok = match v {
                    Value::Array(a) => {
                        !a.is_empty()
                            && a.iter()
                                .all(|x| number(x).is_some_and(|x| x.is_finite() && x > 0.0))
                    }
                    _ => false,
                };
                if !ok {
                    return Err(format!(
                        "[{name}] {key} = {}: expected a non-empty list of numbers > 0",
                        py_repr(v)
                    ));
                }
                continue;
            }
            Bool => {
                // a switch: true or false only
                if !v.is_bool() {
                    return Err(format!("[{name}] {key} = {}: expected bool", py_repr(v)));
                }
                continue;
            }
            _ => {}
        }
        let type_ok = match kind {
            Float => matches!(v, Value::Integer(_) | Value::Float(_)),
            Int => matches!(v, Value::Integer(_)),
            Str => matches!(v, Value::String(_)),
            _ => unreachable!(),
        };
        if !type_ok {
            return Err(format!(
                "[{name}] {key} = {}: expected {}",
                py_repr(v),
                kind.name()
            ));
        }
        if kind != Str {
            let x = number(v).expect("checked above");
            let pos = positive(name, key);
            if !(x.is_finite() && if pos { x > 0.0 } else { x >= 0.0 }) {
                return Err(format!(
                    "[{name}] {key} = {}: must be finite and {}",
                    py_repr(v),
                    if pos { "> 0" } else { ">= 0" }
                ));
            }
        }
    }
    if name == "page" && table["port"].as_integer().is_some_and(|p| p > 65535) {
        return Err(format!(
            "[page] port = {}: must be at most 65535",
            py_repr(&table["port"])
        ));
    }
    if name == "perception" {
        let (k, n) = (&table["near_k"], &table["near_n"]);
        if k.as_integer() > n.as_integer() {
            return Err(format!(
                "[perception] near_k = {}: must be at most near_n ({})",
                py_repr(k),
                py_repr(n)
            ));
        }
    }
    Ok(table)
}

fn f(t: &toml::Table, key: &str) -> f64 {
    number(&t[key]).expect("validated")
}

fn i(t: &toml::Table, key: &str) -> i64 {
    t[key].as_integer().expect("validated")
}

fn b(t: &toml::Table, key: &str) -> bool {
    t[key].as_bool().expect("validated")
}

fn s(t: &toml::Table, key: &str) -> String {
    t[key].as_str().expect("validated").to_owned()
}

/// Python's `os.path.normpath`: `.` and `..` resolved lexically.
fn normpath(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        out.push(".");
    }
    out
}

/// Python's `os.path.abspath`.
fn abspath(p: &Path) -> PathBuf {
    if p.is_absolute() {
        normpath(p)
    } else {
        normpath(&std::env::current_dir().unwrap_or_default().join(p))
    }
}

fn path_string(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// Read and check a robot config (Python: `config.load`).
pub fn load(path: impl AsRef<Path>) -> Result<Config, ConfigError> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).map_err(|e| ConfigError(format!("{}: {e}", path.display())))?;
    parse(&text, path)
}

/// [`load`] of a config's text, as if read from `path` (its messages name it, and the adapter's files resolve
/// against its folder): for a daemon that carries its robot config in its binary.
pub fn parse(text: &str, path: impl AsRef<Path>) -> Result<Config, ConfigError> {
    let path = path.as_ref();
    let shown = path.display().to_string();
    let raw: toml::Table = text.parse().map_err(|e| ConfigError(format!("{shown}: {e}")))?;
    let known: Vec<&str> = SECTIONS.iter().map(|(n, _)| *n).collect();
    let mut unknown: Vec<String> = raw
        .keys()
        .filter(|k| !known.contains(&k.as_str()) && !["slam", "survey", "adapter"].contains(&k.as_str()))
        .cloned()
        .collect();
    let mut absent: Vec<String> = known
        .iter()
        .filter(|n| !raw.contains_key(**n))
        .map(|n| n.to_string())
        .collect();
    unknown.sort();
    absent.sort();
    if !unknown.is_empty() || !absent.is_empty() {
        let parts: Vec<String> = [("missing tables", &absent), ("unknown tables", &unknown)]
            .iter()
            .filter(|(_, keys)| !keys.is_empty())
            .map(|(what, keys)| format!("{what} {}", py_list(keys)))
            .collect();
        return Err(ConfigError(format!("{shown}: {}", parts.join("; "))));
    }
    let err = |e: String| ConfigError(format!("{shown}: {e}"));
    let mut tables = Vec::new();
    for (name, fields) in SECTIONS {
        tables.push(section(name, fields, &raw[name]).map_err(err)?);
    }
    let survey = match raw.get("survey") {
        Some(v) => {
            let filled = survey_defaults(v);
            let t = section("survey", SURVEY_FIELDS, &filled).map_err(err)?;
            Survey {
                enabled: b(t, "enabled"),
                still_s: f(t, "still_s"),
                still_v: f(t, "still_v"),
                still_w: f(t, "still_w"),
                every_m: f(t, "every_m"),
                every_deg: f(t, "every_deg"),
                yaw_deg: f(t, "yaw_deg"),
                n_frames: i(t, "n_frames"),
                settle_s: f(t, "settle_s"),
                yaw_rate_dps: f(t, "yaw_rate_dps"),
                turn_deg: f(t, "turn_deg"),
                turn_w: f(t, "turn_w"),
                map_moving: b(t, "map_moving"),
            }
        }
        None => survey_off(),
    };
    if survey.yaw_deg > 90.0 {
        return Err(ConfigError(format!(
            "{shown}: [survey] yaw_deg = {}: must be at most 90",
            survey.yaw_deg
        )));
    }
    let slam_table = match raw.get("slam") {
        Some(v) => Some(section("slam", SLAM_FIELDS, v).map_err(err)?),
        None => None,
    };
    let [robot, footprint, safety, perception, camera, explore, behaviour, teleop, controller, page, glance] =
        tables[..]
    else {
        unreachable!()
    };
    let default = s(behaviour, "default");
    if !BEHAVIOURS.contains(&default.as_str()) {
        return Err(ConfigError(format!(
            "{shown}: [behaviour] default must be 'explore', 'forward' or 'teleop'"
        )));
    }
    let folder = abspath(path).parent().map(Path::to_path_buf).unwrap_or_default();
    let mut adapter = match raw.get("adapter") {
        Some(Value::Table(t)) => t.clone(),
        Some(other) => {
            return Err(ConfigError(format!(
                "{shown}: [adapter] must be a table, got {}",
                py_repr(other)
            )))
        }
        None => toml::Table::new(),
    };
    // files of the adapter, relative to the config file
    let paths: Vec<String> = match adapter.get("paths") {
        Some(Value::Array(a)) => a.iter().filter_map(|k| k.as_str().map(str::to_owned)).collect(),
        _ => Vec::new(),
    };
    for key in paths {
        let Some(rel) = adapter.get(&key).and_then(Value::as_str) else {
            return Err(ConfigError(format!(
                "{shown}: [adapter] paths names '{key}', which is not a string"
            )));
        };
        let resolved = path_string(&normpath(&folder.join(rel)));
        adapter.insert(key, Value::String(resolved));
    }
    let mut slam = match slam_table {
        Some(t) => Slam {
            enabled: b(t, "enabled"),
            maps_dir: s(t, "maps_dir"),
            vocab: s(t, "vocab"),
            look_w: f(t, "look_w"),
            look_deg: f(t, "look_deg"),
            view_deg: f(t, "view_deg"),
            live: b(t, "live"),
            reloc: s(t, "reloc"),
            xfeat_model: s(t, "xfeat_model"),
            xfeat_width: i(t, "xfeat_width"),
        },
        None => slam_off(),
    };
    if slam_table.is_some() {
        if !slam.vocab.is_empty() {
            slam.vocab = path_string(&normpath(&folder.join(&slam.vocab)));
        }
        if !RELOC_METHODS.contains(&slam.reloc.as_str()) {
            return Err(ConfigError(format!(
                "{shown}: [slam] reloc must be one of {}",
                RELOC_METHODS.join(", ")
            )));
        }
        if slam.reloc == "geo" && slam.xfeat_model.is_empty() {
            return Err(ConfigError(format!(
                "{shown}: [slam] reloc = 'geo' needs xfeat_model"
            )));
        }
        if !slam.xfeat_model.is_empty() {
            slam.xfeat_model = path_string(&normpath(&folder.join(&slam.xfeat_model)));
        }
    }
    Ok(Config {
        path: path_string(&abspath(path)),
        robot: RobotCfg {
            name: s(robot, "name"),
            adapter: s(robot, "adapter"),
        },
        footprint: Footprint {
            radius: f(footprint, "radius"),
            margin: f(footprint, "margin"),
        },
        safety: Safety {
            v_max: f(safety, "v_max"),
            decel: f(safety, "decel"),
            base_lag_s: f(safety, "base_lag_s"),
            unseen_m: f(safety, "unseen_m"),
            reverse_max: f(safety, "reverse_max"),
            step: f(safety, "step"),
            n_speeds: i(safety, "n_speeds"),
        },
        perception: Perception {
            stale_s: f(perception, "stale_s"),
            imu_max_age_s: f(perception, "imu_max_age_s"),
            up_g_s: f(perception, "up_g_s"),
            near_k: i(perception, "near_k"),
            near_n: i(perception, "near_n"),
            pose_at_capture: b(perception, "pose_at_capture"),
            map_size_m: f(perception, "map_size_m"),
        },
        camera: CameraCfg {
            body_z: f(camera, "body_z"),
            blind_m: f(camera, "blind_m"),
        },
        explore: Explore {
            v_set: explore["v_set"]
                .as_array()
                .expect("validated")
                .iter()
                .map(|x| number(x).expect("validated"))
                .collect(),
            near_known: b(explore, "near_known"),
            spin_flip_deg: f(explore, "spin_flip_deg"),
            spin_lead_s: f(explore, "spin_lead_s"),
            spin_accel: f(explore, "spin_accel"),
            spin_w_min: f(explore, "spin_w_min"),
            blocked_s: f(explore, "blocked_s"),
            blocked_progress: b(explore, "blocked_progress"),
            progress_m: f(explore, "progress_m"),
            progress_deg: f(explore, "progress_deg"),
            recover_replan: b(explore, "recover_replan"),
            recover_hold_s: f(explore, "recover_hold_s"),
            look360_m: f(explore, "look360_m"),
            look_again_m: f(explore, "look_again_m"),
        },
        behaviour: Behaviour {
            default,
            forward_v: f(behaviour, "forward_v"),
            resume_n: i(behaviour, "resume_n"),
            resume_margin: f(behaviour, "resume_margin"),
        },
        teleop: Teleop {
            timeout_s: f(teleop, "timeout_s"),
        },
        controller: ControllerCfg {
            v_max: f(controller, "v_max"),
            w_max: f(controller, "w_max"),
            cmd_hz: f(controller, "cmd_hz"),
            start_timeout_s: f(controller, "start_timeout_s"),
        },
        page: Page {
            port: i(page, "port"),
            timeout_s: f(page, "timeout_s"),
            preview_s: f(page, "preview_s"),
        },
        glance: Glance {
            n_frames: i(glance, "n_frames"),
            settle_s: f(glance, "settle_s"),
            cooldown_s: f(glance, "cooldown_s"),
            moved_m: f(glance, "moved_m"),
            turned_deg: f(glance, "turned_deg"),
            retries: i(glance, "retries"),
        },
        survey,
        adapter,
        slam,
    })
}
