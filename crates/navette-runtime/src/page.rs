//! The status page (`python/navette/runtime/page.py`): the page itself, one source for Python and Rust, and its
//! routes for an embedding daemon's own HTTP server.
//!
//! The page (HTML + JS) is `assets/page.html`; [`page_html`] fills in its periods. Python's page.py serves
//! the same text from the bindings (`navette._core._rt.page_html`), so the two serve the identical page.
//!
//! # Routes
//!
//! An embedder serves these (Python: page.py `add_routes`, FastAPI); [`PageServer::handle`] answers all of
//! them from a [`Page`] (or [`RuntimeHandle::serve`](crate::runtime::RuntimeHandle::serve)), so the daemon
//! only plugs it into its HTTP server: method, path, Content-Type and body in; status, headers and body out.
//! JSON bodies are compact (`{"ok":true,"status":"stopping"}`), `Content-Type: application/json`.
//!
//! ```text
//! GET  /               200 text/html; charset=utf-8, Cache-Control: no-store: page_html(page.timeout_s,
//!                      page.preview_s). The page polls /api/status every poll_period(timeout_s) and reloads
//!                      /api/preview.jpg (and /api/slam.jpg when the status says slam_map) every
//!                      max(1, round(preview_s / poll)) polls.
//! GET  /api/status     200 JSON: Page::poll() (a StatusReply: the controller's snapshot and the loop's status,
//!                      one object: state, reason, v, w, v_max, w_max, dry_run, base {state, fault,
//!                      low_battery, notice} or null, notice, hz, frames, imu, nav_state, cam_h, pitch, message,
//!                      behaviour, modes, slam_frame, goal, goal_state, goal_path, v_req, w_req, v_ok, w_ok,
//!                      slam_map (bool), + Rust's pose, scan, target, frontier, path, ms). Every call is a
//!                      heartbeat of the controller's page dead-man (page.timeout_s).
//! POST /api/start      body {"mode": one of the status' "modes"} or {} / no body / not JSON (the current
//!                      mode): Page::control(Control::Start). 200 {"ok", "status"} (ok false: the controller
//!                      refused, e.g. "not idle (DRIVING)"); 400 for a mode not offered, or goto without a goal.
//! POST /api/goal       body {"x", "y", "theta"} (numbers; the saved map's frame): Control::Goal. 200 {"ok":
//!                      true, "status"}; 400 {"ok": false, ...} for a body without the three or with a value
//!                      that is not a finite number; 409 in a run without goto, or while a goto runs.
//! POST /api/stop       Control::Stop: 200 {"ok": true, "status": "stopping"}. Body ignored.
//! POST /api/teleop     body {"v": m/s, "w": rad/s}: Control::Teleop (also a heartbeat). 409 outside the teleop
//!                      mode (checked before the body), 400 for a bad body or a value that is not a finite
//!                      number; 200 {"ok": true, "status": "ok"}.
//! GET  /api/preview.jpg  200 image/jpeg, Cache-Control: no-store: the latest View drawn by crate::preview
//!                      (RuntimeHandle::view; drawn once per View, on demand); 503 "no preview" (text/plain)
//!                      before the first.
//! GET  /api/slam.jpg   200 image/jpeg, Cache-Control: no-store: the SLAM shadow's picture (Status::slam_map);
//!                      503 "no SLAM map" without one.
//! ```
//!
//! **The Content-Type rule**: the four POSTs answer 415 `{"ok": false, "status": "Content-Type must be
//! application/json"}` unless the request's Content-Type, up to its first ';', trimmed and lower-cased, is
//! `application/json` (checked first, before the body or the mode). The page has no authentication: requiring JSON means another web page open on a phone
//! on the same WiFi cannot send them with a plain form or a "simple" fetch, as a cross-origin JSON POST needs a
//! CORS preflight, which this server does not answer. **An embedder must not add CORS headers** (nor answer
//! OPTIONS) on these routes. Our own page is same-origin, so its buttons work.
//!
//! Anything else: 404 `{"detail": "Not Found"}`, or 405 `{"detail": "Method Not Allowed"}` for a known path
//! with another method (FastAPI's answers). A query string (`/api/preview.jpg?1712345` from the page) is
//! ignored.
//!
//! Differences from FastAPI, for bodies Python and Rust parse differently: Python's json accepts NaN /
//! Infinity literals (then "must be finite numbers", 400), serde_json refuses them (then the "expected ..."
//! 400); a non-string, non-null "mode" is refused as not offered with a JSON-ish repr of it.

use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::config;
use crate::nav_loop::{locked, View};
use crate::preview;
use crate::runtime::{py_repr, Control, ControlReply, Page};

/// The page as page.py held it, with its placeholders (__POLL_MS__, __PREVIEW_EVERY__, __JOY_MS__,
/// __STOP_RETRY_MS__, __STOP_TRY_MS__).
pub const TEMPLATE: &str = include_str!("../assets/page.html");

/// The page's poll period (s), unless the page dead-man needs it shorter.
pub const POLL_S: f64 = 0.5;
/// Joystick send period while the thumb is down (~10 Hz; the operator's dead-man is teleop.timeout_s).
pub const JOY_MS: i64 = 100;
/// A STOP press is sent again this often until the status shows it (confirmStop) ...
pub const STOP_RETRY_MS: i64 = 300;
/// ... for at most this long; then the page says "STOP NOT CONFIRMED".
pub const STOP_TRY_MS: i64 = 10000;

/// Poll period (s) of the page for a page dead-man of timeout_s (the config's page.timeout_s; 0 = off):
/// POLL_S, or a quarter of the timeout if that is shorter, so that the dead-man sees at least three polls in
/// its time whatever the config says (a timeout under the fixed 0.5 s halted every run).
pub fn poll_period(timeout_s: f64) -> f64 {
    if timeout_s > 0.0 {
        POLL_S.min(timeout_s / 4.0)
    } else {
        POLL_S
    }
}

/// Python's str(round(x)) (half to even).
fn py_round_str(x: f64) -> String {
    format!("{}", x.round_ties_even() as i64)
}

/// The page for a config's page.timeout_s and page.preview_s, as served (page.py page_html: the same text).
pub fn page_html(timeout_s: f64, preview_s: f64) -> String {
    let poll_s = poll_period(timeout_s);
    let every = (preview_s / poll_s).round_ties_even().max(1.0);
    TEMPLATE
        .replace("__POLL_MS__", &py_round_str(poll_s * 1000.0))
        .replace("__PREVIEW_EVERY__", &py_round_str(every))
        .replace("__JOY_MS__", &JOY_MS.to_string())
        .replace("__STOP_RETRY_MS__", &STOP_RETRY_MS.to_string())
        .replace("__STOP_TRY_MS__", &STOP_TRY_MS.to_string())
}

/// An HTTP request as the route helper needs it.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    /// "GET", "POST", ... (case-sensitive, as HTTP)
    pub method: &'a str,
    /// the request target; a query string is ignored
    pub path: &'a str,
    /// the Content-Type header, if any
    pub content_type: Option<&'a str>,
    pub body: &'a [u8],
}

/// The answer: status code, Content-Type, whether to send `Cache-Control: no-store`, body.
#[derive(Clone, Debug, PartialEq)]
pub struct Response {
    pub status: u16,
    pub content_type: &'static str,
    pub no_store: bool,
    pub body: Vec<u8>,
}

pub const JSON: &str = "application/json";
pub const HTML: &str = "text/html; charset=utf-8";
pub const JPEG: &str = "image/jpeg";
pub const TEXT: &str = "text/plain; charset=utf-8";

impl Response {
    /// The headers to send besides Content-Length: Content-Type, and Cache-Control when no_store.
    pub fn headers(&self) -> Vec<(&'static str, &'static str)> {
        let mut h = vec![("Content-Type", self.content_type)];
        if self.no_store {
            h.push(("Cache-Control", "no-store"));
        }
        h
    }

    fn json(status: u16, v: &impl serde::Serialize) -> Self {
        Self {
            status,
            content_type: JSON,
            no_store: false,
            body: serde_json::to_vec(v).unwrap_or_else(|e| format!("{{\"detail\":\"{e}\"}}").into_bytes()),
        }
    }

    fn reply(r: &ControlReply) -> Self {
        Self::json(r.code, r)
    }

    fn refused(code: u16, status: &str) -> Self {
        Self::json(code, &serde_json::json!({"ok": false, "status": status}))
    }

    fn jpeg(jpg: Option<Arc<Vec<u8>>>, missing: &str) -> Self {
        match jpg {
            Some(j) => Self {
                status: 200,
                content_type: JPEG,
                no_store: true,
                body: j.as_ref().clone(),
            },
            None => Self {
                status: 503,
                content_type: TEXT,
                no_store: false,
                body: missing.as_bytes().to_vec(),
            },
        }
    }
}

/// A View and its preview JPEG.
type Drawn = (Arc<View>, Arc<Vec<u8>>);

/// The routes of one run: the Page (controller, status, joystick), the page's periods and the preview's
/// cache (one JPEG per View, drawn when first asked for).
pub struct PageServer {
    page: Page,
    timeout_s: f64,
    preview_s: f64,
    preview: Mutex<Option<Drawn>>,
}

/// The routes [`PageServer::handle`] answers, and their methods.
pub const ROUTES: [(&str, &str); 8] = [
    ("GET", "/"),
    ("GET", "/api/status"),
    ("POST", "/api/start"),
    ("POST", "/api/goal"),
    ("POST", "/api/stop"),
    ("POST", "/api/teleop"),
    ("GET", "/api/preview.jpg"),
    ("GET", "/api/slam.jpg"),
];

/// 415 unless the request says JSON (see the module's doc: no cross-origin simple requests).
fn not_json(content_type: Option<&str>) -> Option<Response> {
    let ct = content_type
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    (ct != JSON).then(|| Response::refused(415, "Content-Type must be application/json"))
}

/// Python's repr of a JSON value (as json.loads gives it).
fn py_value_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => py_repr(s),
        Value::Array(a) => format!("[{}]", a.iter().map(py_value_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("{}: {}", py_repr(k), py_value_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The body's numbers at `keys`: None if the body is not a JSON object holding them all (Python: KeyError /
/// TypeError / ValueError); Some(None) if one is not a number (a bool is not one).
fn numbers(body: &[u8], keys: &[&str]) -> Option<Option<Vec<f64>>> {
    let v: Value = serde_json::from_slice(body).ok()?;
    let o = v.as_object()?;
    let vals: Vec<&Value> = keys.iter().map(|k| o.get(*k)).collect::<Option<_>>()?;
    Some(vals.iter().map(|v| v.as_f64()).collect())
}

impl PageServer {
    /// The routes of `page` for the config's page section (timeout_s, preview_s: the page's periods).
    pub fn new(page: Page, cfg: &config::Page) -> Self {
        Self {
            page,
            timeout_s: cfg.timeout_s,
            preview_s: cfg.preview_s,
            preview: Mutex::new(None),
        }
    }

    pub fn page(&self) -> &Page {
        &self.page
    }

    /// GET /: the page.
    pub fn html(&self) -> String {
        page_html(self.timeout_s, self.preview_s)
    }

    /// GET /api/preview.jpg: the latest View drawn (crate::preview), drawn once per View; None before the
    /// first.
    pub fn preview_jpeg(&self) -> Option<Arc<Vec<u8>>> {
        let view = locked(&self.page.status).view.clone()?;
        let mut cache = locked(&self.preview);
        if let Some((v, jpg)) = cache.as_ref() {
            if Arc::ptr_eq(v, &view) {
                return Some(jpg.clone());
            }
        }
        let jpg = Arc::new(preview::jpeg(&view));
        *cache = Some((view, jpg.clone()));
        Some(jpg)
    }

    /// Answer one request (see the module's doc for each route).
    pub fn handle(&self, req: &Request) -> Response {
        let path = req.path.split(['?', '#']).next().unwrap_or("");
        let known = ROUTES.iter().any(|(_, p)| *p == path);
        match (req.method, path) {
            ("GET", "/") => Response {
                status: 200,
                content_type: HTML,
                // the page differs between runs (poll period): never an earlier run's page
                no_store: true,
                body: self.html().into_bytes(),
            },
            ("GET", "/api/status") => Response::json(200, &self.page.poll()),
            ("GET", "/api/preview.jpg") => Response::jpeg(self.preview_jpeg(), "no preview"),
            ("GET", "/api/slam.jpg") => {
                Response::jpeg(locked(&self.page.status).slam_map.clone(), "no SLAM map")
            }
            ("POST", "/api/start" | "/api/goal" | "/api/stop" | "/api/teleop") => {
                if let Some(r) = not_json(req.content_type) {
                    return r;
                }
                self.post(path, req.body)
            }
            _ if known => Response::json(405, &serde_json::json!({"detail": "Method Not Allowed"})),
            _ => Response::json(404, &serde_json::json!({"detail": "Not Found"})),
        }
    }

    fn post(&self, path: &str, body: &[u8]) -> Response {
        match path {
            "/api/start" => {
                // {"mode": one of status.modes}, or {} / no body / not JSON: the current mode
                let mode = serde_json::from_slice::<Value>(body)
                    .ok()
                    .and_then(|v| v.as_object().and_then(|o| o.get("mode").cloned()))
                    .unwrap_or(Value::Null);
                let mode = match mode {
                    Value::Null => None,
                    Value::String(s) => Some(s),
                    other => {
                        let modes = locked(&self.page.status).modes.clone();
                        let list = modes.iter().map(|m| py_repr(m)).collect::<Vec<_>>().join(", ");
                        return Response::refused(
                            400,
                            &format!("mode {} not offered: [{list}]", py_value_repr(&other)),
                        );
                    }
                };
                Response::reply(&self.page.control(Control::Start { mode }))
            }
            "/api/goal" => match numbers(body, &["x", "y", "theta"]) {
                None => Response::refused(400, r#"expected {"x", "y", "theta"}"#),
                Some(None) => Response::refused(400, "x, y and theta must be finite numbers"),
                Some(Some(g)) => Response::reply(&self.page.control(Control::Goal {
                    x: g[0],
                    y: g[1],
                    theta: g[2],
                })),
            },
            "/api/stop" => Response::reply(&self.page.control(Control::Stop)),
            _ => {
                // /api/teleop: the mode first, then the body (page.py's order)
                if locked(&self.page.status).behaviour != "teleop" {
                    return Response::refused(409, "not in the teleop mode");
                }
                match numbers(body, &["v", "w"]) {
                    None => Response::refused(400, r#"expected {"v": number, "w": number}"#),
                    Some(None) => Response::refused(400, "v and w must be finite numbers"),
                    Some(Some(q)) => {
                        Response::reply(&self.page.control(Control::Teleop { v: q[0], w: q[1] }))
                    }
                }
            }
        }
    }
}
