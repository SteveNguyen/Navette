//! The status page (navette_runtime::page): the page's text, the routes an embedder serves, and the preview
//! picture (navette_runtime::preview), on synthetic data.

use std::sync::{Arc, Mutex};

use navette_runtime::config;
use navette_runtime::controller::{Controller, ControllerParams};
use navette_runtime::interfaces::Image;
use navette_runtime::nav_loop::{GridView, Joystick, NavOut, ScanView, Status, View};
use navette_runtime::page::{self, page_html, poll_period, PageServer, Request, Response};
use navette_runtime::preview::{self, NO_PICTURE};
use navette_runtime::runtime::Page;
use serde_json::Value;

// ------------------------------------------------------------------------------------------------ the page

#[test]
fn poll_period_follows_the_page_timeout() {
    assert_eq!(poll_period(2.0), 0.5);
    assert_eq!(poll_period(0.0), 0.5);
    assert_eq!(poll_period(30.0), 0.5);
    assert!((poll_period(0.4) - 0.1).abs() < 1e-12);
}

#[test]
fn page_text_fills_in_the_periods() {
    let html = page_html(2.0, 2.0); // the reference robot: every 0.5 s, a preview every 4th poll
    assert!(html.contains("setInterval(poll, 500)") && html.contains("n++ % 4 === 0"));
    assert!(!html.contains("__"), "a placeholder left");
    assert!(html.contains("setInterval(send, 100)") && html.contains("10000, 300, () => stopId !== id"));
    let html = page_html(0.4, 2.0);
    assert!(html.contains("setInterval(poll, 100)") && html.contains("n++ % 20 === 0"));
    // the microduck: a preview_s under the poll period is every poll
    assert!(page_html(2.0, 0.08).contains("n++ % 1 === 0"));
    // Python's round(): half to even (1.5 -> 2, 2.5 -> 2; a 0.5 ms poll is 0)
    assert!(page_html(2.0, 0.75).contains("n++ % 2 === 0"));
    assert!(page_html(2.0, 1.25).contains("n++ % 2 === 0"));
    assert!(page_html(0.002, 1.0).contains("setInterval(poll, 0)"));
    // the JS's own escapes are the served text's (page.py held them as "\\n" in a Python string)
    assert!(html.contains(r"notes.join('\n')"));
}

// ------------------------------------------------------------------------------------------------ routes

fn server(behaviour: &str, modes: &[&str]) -> PageServer {
    let ctrl = Controller::new(
        None,
        0.15,
        0.5,
        ControllerParams {
            dry_run: true,
            log: Arc::new(|_: &str| {}),
            ..Default::default()
        },
    );
    let status = Status::new(behaviour, modes.iter().map(|m| m.to_string()).collect());
    let page = Page {
        ctrl: Arc::new(ctrl),
        status: Arc::new(Mutex::new(status)),
        joystick: Arc::new(Joystick::new(navette_runtime::clock::system())),
    };
    let cfg = config::Page {
        port: 8000,
        timeout_s: 2.0,
        preview_s: 2.0,
    };
    PageServer::new(page, &cfg)
}

fn get(s: &PageServer, path: &str) -> Response {
    s.handle(&Request {
        method: "GET",
        path,
        content_type: None,
        body: b"",
    })
}

fn post(s: &PageServer, path: &str, body: &str) -> Response {
    s.handle(&Request {
        method: "POST",
        path,
        content_type: Some("application/json"),
        body: body.as_bytes(),
    })
}

fn json(r: &Response) -> Value {
    assert_eq!(r.content_type, "application/json");
    serde_json::from_slice(&r.body).unwrap()
}

#[test]
fn the_page_and_the_status() {
    let s = server("explore", &[]);
    let r = get(&s, "/");
    assert_eq!((r.status, r.content_type, r.no_store), (200, page::HTML, true));
    assert_eq!(r.body, page_html(2.0, 2.0).into_bytes());
    assert!(r.headers().contains(&("Cache-Control", "no-store")));
    let r = get(&s, "/api/status?t=1"); // a query string is ignored
    assert_eq!(r.status, 200);
    let j = json(&r);
    assert_eq!(j["state"], "IDLE");
    assert_eq!(j["v_max"], 0.15);
    assert_eq!(j["dry_run"], true);
    assert_eq!(j["base"], Value::Null);
    assert_eq!(j["modes"], serde_json::json!(["explore"]));
    assert_eq!(j["slam_map"], false);
}

#[test]
fn posts_need_a_json_content_type() {
    let s = server("explore", &[]);
    for path in ["/api/start", "/api/stop", "/api/goal", "/api/teleop"] {
        for ct in [
            None,
            Some("text/plain"),
            Some("application/x-www-form-urlencoded"),
        ] {
            let r = s.handle(&Request {
                method: "POST",
                path,
                content_type: ct,
                body: b"{}",
            });
            assert_eq!(r.status, 415, "{path} {ct:?}");
            assert_eq!(
                r.body,
                br#"{"ok":false,"status":"Content-Type must be application/json"}"#.to_vec()
            );
        }
    }
    // the media type only, any case, parameters ignored
    let r = s.handle(&Request {
        method: "POST",
        path: "/api/stop",
        content_type: Some(" Application/JSON ; charset=utf-8"),
        body: b"",
    });
    assert_eq!(
        (r.status, r.body),
        (200, br#"{"ok":true,"status":"stopping"}"#.to_vec())
    );
}

#[test]
fn start_takes_a_mode_among_those_offered() {
    let s = server("explore", &["explore", "goto", "teleop"]);
    let r = post(&s, "/api/start", r#"{"mode": "forward"}"#);
    assert_eq!(r.status, 400);
    assert_eq!(
        json(&r)["status"],
        "mode 'forward' not offered: ['explore', 'goto', 'teleop']"
    );
    let r = post(&s, "/api/start", r#"{"mode": 3}"#);
    assert_eq!(
        (r.status, json(&r)["status"].as_str().unwrap()),
        (400, "mode 3 not offered: ['explore', 'goto', 'teleop']")
    );
    let r = post(&s, "/api/start", r#"{"mode": "goto"}"#);
    assert_eq!(
        (r.status, json(&r)["status"].as_str().unwrap()),
        (400, "set a goal on the map first")
    );
    let r = post(&s, "/api/start", r#"{"mode": "teleop"}"#);
    assert_eq!((r.status, json(&r)["ok"].as_bool()), (200, Some(true)));
    assert_eq!(json(&get(&s, "/api/status"))["behaviour"], "teleop");
    // not idle any more
    let r = post(&s, "/api/start", "not json"); // not JSON: the current mode
    assert_eq!(r.status, 200);
    assert_eq!(json(&r)["ok"], false);
}

#[test]
fn goal_needs_three_finite_numbers_and_the_goto_mode() {
    let s = server("explore", &["explore", "goto"]);
    for body in ["", "[1, 2, 3]", r#"{"x": 1, "y": 2}"#, "{"] {
        let r = post(&s, "/api/goal", body);
        assert_eq!(
            (r.status, json(&r)["status"].as_str().unwrap()),
            (400, r#"expected {"x", "y", "theta"}"#)
        );
    }
    let r = post(&s, "/api/goal", r#"{"x": true, "y": 2, "theta": 0}"#);
    assert_eq!(
        (r.status, json(&r)["status"].as_str().unwrap()),
        (400, "x, y and theta must be finite numbers")
    );
    let r = post(&s, "/api/goal", r#"{"x": 1, "y": 2.5, "theta": 0.1}"#);
    assert_eq!(r.status, 200);
    assert_eq!(json(&r)["status"], "goal x 1.00 y 2.50: START in the Goto mode");
    assert_eq!(
        json(&get(&s, "/api/status"))["goal"],
        serde_json::json!([1.0, 2.5, 0.1])
    );
    let r = post(
        &server("explore", &["explore"]),
        "/api/goal",
        r#"{"x": 1, "y": 2, "theta": 0}"#,
    );
    assert_eq!(
        (r.status, json(&r)["status"].as_str().unwrap()),
        (409, "no goto in this run (needs [slam])")
    );
}

#[test]
fn teleop_only_in_the_teleop_mode_with_finite_numbers() {
    let s = server("explore", &["explore", "teleop"]);
    let r = post(&s, "/api/teleop", "bad"); // the mode is checked before the body
    assert_eq!(
        (r.status, json(&r)["status"].as_str().unwrap()),
        (409, "not in the teleop mode")
    );
    let s = server("teleop", &["teleop"]);
    let r = post(&s, "/api/teleop", r#"{"v": 0.1}"#);
    assert_eq!(
        (r.status, json(&r)["status"].as_str().unwrap()),
        (400, r#"expected {"v": number, "w": number}"#)
    );
    let r = post(&s, "/api/teleop", r#"{"v": "fast", "w": 0}"#);
    assert_eq!(
        (r.status, json(&r)["status"].as_str().unwrap()),
        (400, "v and w must be finite numbers")
    );
    let r = post(&s, "/api/teleop", r#"{"v": 0.1, "w": -0.2}"#);
    assert_eq!(
        (r.status, r.body),
        (200, br#"{"ok":true,"status":"ok"}"#.to_vec())
    );
}

#[test]
fn pictures_503_until_there_is_one_and_unknown_routes() {
    let s = server("explore", &[]);
    let r = get(&s, "/api/preview.jpg");
    assert_eq!(
        (r.status, r.content_type, r.body.as_slice()),
        (503, page::TEXT, b"no preview".as_slice())
    );
    let r = get(&s, "/api/slam.jpg");
    assert_eq!((r.status, r.body.as_slice()), (503, b"no SLAM map".as_slice()));
    s.page().status.lock().unwrap().slam_map = Some(Arc::new(b"\xff\xd8slam".to_vec()));
    let r = get(&s, "/api/slam.jpg");
    assert_eq!((r.status, r.content_type, r.no_store), (200, page::JPEG, true));
    assert_eq!(r.body, b"\xff\xd8slam".to_vec());
    assert!(json(&get(&s, "/api/status"))["slam_map"].as_bool().unwrap());

    s.page().status.lock().unwrap().view = Some(Arc::new(view(None)));
    let r = get(&s, &format!("/api/preview.jpg?{}", 123));
    assert_eq!((r.status, r.content_type, r.no_store), (200, page::JPEG, true));
    assert_eq!(&r.body[..2], b"\xff\xd8");
    // drawn once per View
    assert!(Arc::ptr_eq(
        &s.preview_jpeg().unwrap(),
        &s.preview_jpeg().unwrap()
    ));

    let r = get(&s, "/nope");
    assert_eq!(
        (r.status, json(&r)),
        (404, serde_json::json!({"detail": "Not Found"}))
    );
    let r = get(&s, "/api/stop");
    assert_eq!(
        (r.status, json(&r)),
        (405, serde_json::json!({"detail": "Method Not Allowed"}))
    );
    let r = post(&s, "/", "{}");
    assert_eq!(r.status, 405);
}

// ------------------------------------------------------------------------------------------------ preview

const POSE: [f64; 3] = [1.0, 2.0, 0.0];

/// A 10 m map from (-2, -1) at 5 cm: free over x 0..1, y 0..1; obstacles over x 1.5..1.7, y 2.0..2.2; the
/// rest unknown. A scan with an obstacle 1 m left and the seen floor ending 1 m right; a frontier cell and a
/// path. The floor: the mask's lower half (mask 64 x 36).
fn view(image: Option<Image>) -> View {
    let (res, n) = (0.05, 200usize);
    let (mut obstacle, mut free) = (vec![false; n * n], vec![false; n * n]);
    for i in 40..60 {
        for j in 20..40 {
            free[i * n + j] = true;
        }
    }
    for i in 70..74 {
        for j in 60..64 {
            obstacle[i * n + j] = true;
        }
    }
    let (mw, mh) = (64, 36);
    let floor: Vec<bool> = (0..mw * mh).map(|k| k / mw >= mh / 2).collect();
    View {
        t: 1.0,
        mask_shape: (mh, mw),
        floor,
        under: None,
        grid: Some(GridView {
            x0: -2.0,
            y0: -1.0,
            res,
            n,
            obstacle,
            free,
            forbidden: vec![false; n * n],
        }),
        pose: POSE,
        out: NavOut::new(0.1, -0.2, 0.12, -0.2, "EXPLORE", false),
        cam_h: 0.123,
        pitch: 12.5,
        text: "DRIVING sent v 0.10 w -0.20 9.0 Hz".into(),
        scan: Some(ScanView {
            bearing_deg: vec![90.0, -90.0, 0.0],
            seen: vec![true, true, false],
            obstacle: vec![1.0, f64::INFINITY, 0.5],
            near: vec![false; 3],
            floor: vec![1.5, 1.0, 0.5],
            closest: vec![0.2; 3],
        }),
        frontier: vec![[2.5, 0.5]],
        path: Some(vec![[0.0, 3.5], [0.0, 4.0]]),
        image,
    }
}

fn px(img: &navette_vision::image::Bgr, (c, r): (i32, i32)) -> [u8; 3] {
    let i = (r as usize * img.w + c as usize) * 3;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

#[test]
fn preview_layout_and_colours_without_a_picture() {
    let v = view(None);
    let img = preview::render(&v);
    assert_eq!((img.w, img.h), (1000, 360));
    let at = |q: [f64; 2]| px(&img, preview::map_pixel(&v, q));
    // the robot at the map's centre: its circle (r 9 px, 2 px thick) and heading (x: up)
    assert_eq!(preview::map_pixel(&v, [POSE[0], POSE[1]]), (820, 180));
    assert_eq!(px(&img, (820, 171)), preview::ROBOT);
    assert_eq!(px(&img, (820, 175)), preview::ROBOT);
    assert_eq!(px(&img, (811, 180)), preview::ROBOT);
    assert_eq!(at([1.6, 2.1]), preview::OBSTACLE);
    assert_eq!(at([0.5, 0.5]), preview::FREE);
    assert_eq!(at([3.0, 4.0]), preview::UNKNOWN);
    // scan ends: an obstacle 1 m left (red), the seen floor ending 1 m right (green); the unseen sector none
    assert_eq!(at([1.0, 3.0]), preview::SCAN_OBSTACLE);
    assert_eq!(at([1.0, 1.0]), preview::SCAN_FLOOR);
    assert_eq!(at([2.5, 0.5]), preview::FRONTIER);
    assert_eq!(at([0.0, 3.75]), preview::PATH);
    // the camera half: grey NO_PICTURE, the floor (lower half) tinted green as cv2.addWeighted(0.6, +100 G)
    assert_eq!(px(&img, (630, 150)), [NO_PICTURE; 3]);
    assert_eq!(px(&img, (630, 300)), [36, 136, 36]);
    // the caption: white text at the top left
    assert!((0..60).any(|r| (8..300).any(|c| px(&img, (c, r)) == [255, 255, 255])));
    assert_eq!(
        preview::caption(&v),
        "EXPLORE v 0.10 w -0.20 (req 0.12 -0.20) h 0.123 pitch 12.5"
    );
}

#[test]
fn preview_with_a_picture_and_the_under_mask() {
    let image = Image {
        width: 64,
        height: 36,
        channels: 3,
        data: [10u8, 20, 30].repeat(64 * 36),
    };
    let mut v = view(Some(image));
    v.under = Some((0..64 * 36).map(|k| k % 64 >= 32).collect()); // the right half
    let img = preview::render(&v);
    assert_eq!(px(&img, (100, 150)), [10, 20, 30]); // the picture, untouched
    assert_eq!(px(&img, (100, 300)), [6, 112, 18]); // floor: 0.6 x + (0, 100, 0)
    assert_eq!(px(&img, (630, 150)), [4, 118, 162]); // under: 0.4 x + (0, 110, 150)
    assert_eq!(px(&img, (630, 300)), [2, 155, 157]); // both: under over floor's tint
    let jpg = preview::jpeg(&v);
    let mut dec = zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(&jpg[..]));
    let pixels = dec.decode().expect("a JPEG");
    assert_eq!(dec.dimensions(), Some((1000, 360)));
    assert_eq!(pixels.len(), 1000 * 360 * 3);
}

#[test]
fn preview_without_a_map() {
    let mut v = view(None);
    v.grid = None;
    v.scan = None;
    let img = preview::draw_map(&v, preview::MAP_HALF_M, preview::MAP_SIZE);
    assert_eq!((img.w, img.h), (360, 360));
    assert_eq!(px(&img, (5, 5)), preview::UNKNOWN);
}
