"""Status page endpoints (navette.runtime.page); skipped where fastapi / httpx are not installed."""
import json
import math
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from navette.runtime import controller as lr  # noqa: E402
from navette.runtime import page  # noqa: E402
from navette.runtime.loop import Joystick, NavOut, Status  # noqa: E402
from navette.testing.fakes import FakeBase, FakeWorld, ManualClock  # noqa: E402


def client(base=None, **kw):
    ctrl = lr.Controller(base, 0.15, 0.5, dry_run=True, log=lambda m: None, **kw)
    status = Status()
    app = page.new_app()
    page.add_routes(app, ctrl, status)
    return TestClient(app), ctrl, status


def test_page_and_status():
    c, ctrl, status = client()
    r = c.get("/")
    assert "START" in r.text and r.headers["cache-control"] == "no-store"  # never an earlier run's page
    s = c.get("/api/status").json()
    assert s["state"] == "IDLE" and s["v_max"] == 0.15 and s["dry_run"] and s["base"] is None
    assert c.get("/api/preview.jpg").status_code == 503
    status.preview = b"\xff\xd8jpeg"
    r = c.get("/api/preview.jpg")
    assert r.status_code == 200 and r.content == b"\xff\xd8jpeg" and r.headers["content-type"] == "image/jpeg"


def test_slam_map_picture_only_when_there_is_one():
    c, ctrl, status = client()
    assert not c.get("/api/status").json()["slam_map"] and c.get("/api/slam.jpg").status_code == 503
    assert 'id="slammap"' in c.get("/").text
    status.slam_map = b"\xff\xd8slam"
    assert c.get("/api/status").json()["slam_map"]
    r = c.get("/api/slam.jpg")
    assert r.status_code == 200 and r.content == b"\xff\xd8slam" and r.headers["content-type"] == "image/jpeg"


def test_poll_period_follows_the_page_timeout():
    """The page's poll is the heartbeat of the page dead-man: with a fixed 0.5 s, a page.timeout_s under it
    halted every run."""
    assert page.poll_period(2.0) == 0.5 and page.poll_period(0.0) == 0.5 and page.poll_period(30.0) == 0.5
    assert page.poll_period(0.4) == pytest.approx(0.1)
    html = page.page_html(2.0, 2.0)  # the reference robot's config: every 0.5 s, a preview every 4th poll
    assert "setInterval(poll, 500)" in html and "n++ % 4 === 0" in html and "__" not in html
    html = page.page_html(0.4, 2.0)
    assert "setInterval(poll, 100)" in html and "n++ % 20 === 0" in html
    ctrl = lr.Controller(None, 0.15, 0.5, log=lambda m: None)
    app = page.new_app()
    page.add_routes(app, ctrl, Status(), timeout_s=0.8, preview_s=1.0)
    assert "setInterval(poll, 200)" in TestClient(app).get("/").text


# sha256 of page_html(timeout_s, preview_s) as page.py served it before the page moved to the Rust runtime
# (crates/navette-runtime assets/page.html, src/page.rs): the page served stays byte-identical. Covers the
# rounding ties (round half to even: a preview every 1.5 or 2.5 polls is every 2nd; a 0.5 ms poll is 0), the
# microduck's preview_s 0.08 (under a poll: every poll) and a page dead-man off (0) or negative.
PAGE_SHA256 = [
    (2.0, 2.0, "813d24475e74d57afbee7628ef7bdf321db0b7a2b0bc0d8e2603165dbf5c7023"),
    (0.4, 2.0, "fffe7c5cc11470a68b808d213489a59ed787238330865a803836b06434ab6bd9"),
    (0.8, 1.0, "44d2271b4b83f07ed390d7e203e4a7d5a4761c665e06b637b1a7879b09d4517c"),
    (0.0, 2.0, "813d24475e74d57afbee7628ef7bdf321db0b7a2b0bc0d8e2603165dbf5c7023"),
    (30.0, 0.08, "2ddd8c413c336f168cdfa1ffe3cb32a0dc3234b36fa2468963a489abbb526909"),
    (2.0, 0.08, "2ddd8c413c336f168cdfa1ffe3cb32a0dc3234b36fa2468963a489abbb526909"),
    (2.0, 0.75, "77fbf4b787a3f400e1eea3568f2cc81445072e51d4d7ecf67ad17e8b4d6b1bc7"),
    (2.0, 1.25, "77fbf4b787a3f400e1eea3568f2cc81445072e51d4d7ecf67ad17e8b4d6b1bc7"),
    (0.002, 1.0, "eb0ef9532b05ea06865480e0bc76baad7945e49aab73fb101a2da6513651882d"),
    (-1.0, 3.0, "a6db42a4d7798974b89a05db0117b39fc9f51bb40d82a651400dbb55cd730993"),
]


@pytest.mark.parametrize("timeout_s,preview_s,sha", PAGE_SHA256)
def test_the_page_served_is_byte_identical_to_the_python_one(timeout_s, preview_s, sha):
    import hashlib

    assert hashlib.sha256(page.page_html(timeout_s, preview_s).encode()).hexdigest() == sha

ZOOM_SCENARIOS = """
const v0 = {s: 2, tx: 10, ty: -20};
const pic = (v, px, py) => [(px - v.tx) / v.s, (py - v.ty) / v.s];  // the picture's point under a screen point
const z = zoomAt(v0, 1.5, 100, 50, 0.5, 12);
const capped = zoomAt(v0, 100, 0, 0, 0.5, 12);
console.log(JSON.stringify({before: pic(v0, 100, 50), after: pic(z, 100, 50), s: z.s, capped: capped.s}));
"""


def test_the_slam_map_zooms_about_the_fingers_and_has_a_fit_button():
    """The SLAM map's zoom (zoomAt, run with Node): the picture's point under the fingers / the mouse stays there;
    the scale stays within its bounds."""
    import shutil
    import subprocess

    html = page.page_html(2.0, 2.0)
    assert 'id="mapbox"' in html and 'onclick="mapFit()"' in html
    if shutil.which("node") is None:
        pytest.skip("no node")
    js = html[html.index("// BEGIN zoomAt"):html.index("// END zoomAt")]
    r = subprocess.run(["node", "-e", js + ZOOM_SCENARIOS], capture_output=True, text=True, timeout=30)
    out = json.loads(r.stdout)
    assert out["after"] == pytest.approx(out["before"]) and out["s"] == pytest.approx(3.0) and out["capped"] == 12


GOAL_SCENARIOS = """
const f = {x_max: 5.0, y_max: 3.0, k: 40.0, top: 40};
const g = goalOf(f, 80, 120, 81, 120);
console.log(JSON.stringify({tap: g, left: goalOf(f, 80, 120, 40, 120), down: goalOf(f, 80, 120, 80, 160),
                            back: picOf(f, g.x, g.y)}));
"""


def test_the_goal_from_a_press_and_drag_on_the_slam_map():
    """goalOf (Node): the picture pixel -> the map frame as slam_view draws it (x up, y left), the heading along
    the drag."""
    import shutil
    import subprocess

    html = page.page_html(2.0, 2.0)
    assert 'id="goalbtn"' in html
    if shutil.which("node") is None:
        pytest.skip("no node")
    js = html[html.index("// BEGIN goalOf"):html.index("// END goalOf")]
    out = json.loads(subprocess.run(["node", "-e", js + GOAL_SCENARIOS], capture_output=True, text=True,
                                    timeout=30).stdout)
    # pixel (col 80, row 120): x = 5 - 80 / 40 = 3, y = 3 - 80 / 40 = 1
    assert (out["tap"]["x"], out["tap"]["y"], out["tap"]["theta"]) == (3.0, 1.0, 0)
    assert out["left"]["theta"] == pytest.approx(math.pi / 2)    # dragged left on the picture: +y
    assert abs(out["down"]["theta"]) == pytest.approx(math.pi)   # dragged down: -x
    assert out["back"] == pytest.approx([80, 120])               # picOf (the overlay): goalOf's inverse
    assert 'id="mapover"' in html and "drawOverlay(s)" in html


def test_goal_and_the_goto_mode():
    ctrl = lr.Controller(None, 0.15, 0.5, dry_run=True, log=lambda m: None)
    status = Status("explore", ["explore", "relocalise", "goto", "teleop"])
    app = page.new_app()
    page.add_routes(app, ctrl, status, joystick=Joystick())
    c = TestClient(app)
    r = c.post("/api/start", json={"mode": "goto"})
    assert r.status_code == 400 and "goal" in r.json()["status"] and ctrl.state == "IDLE"
    for bad in ({"x": 1.0, "y": 2.0}, {"x": "1", "y": 2.0, "theta": 0.0}, {"x": float("nan"), "y": 0, "theta": 0}):
        r = c.post("/api/goal", content=json.dumps(bad), headers={"Content-Type": "application/json"})
        assert r.status_code == 400 and status.goal is None
    assert c.post("/api/goal", json={"x": 1.5, "y": -0.5, "theta": 1.0}).json()["ok"]
    assert status.goal == (1.5, -0.5, 1.0) and c.get("/api/status").json()["goal"] == [1.5, -0.5, 1.0]
    assert c.post("/api/start", json={"mode": "goto"}).json()["ok"] and status.behaviour == "goto"
    assert c.post("/api/goal", json={"x": 0, "y": 0, "theta": 0}).status_code == 409  # not under a running goto
    app2 = page.new_app()
    page.add_routes(app2, lr.Controller(None, 0.15, 0.5, dry_run=True, log=lambda m: None), Status("explore"))
    c2 = TestClient(app2)
    assert c2.post("/api/goal", json={"x": 0, "y": 0, "theta": 0}).status_code == 409  # no goto without [slam]


def test_start_stop():
    c, ctrl, _ = client()
    assert c.post("/api/start", json={}).json() == {"ok": True, "status": "starting"}
    assert c.post("/api/start", json={}).json()["ok"] is False  # not idle
    ctrl.tick()
    ctrl.set_nav(NavOut(0.3, 0.0, 0.3, 0.0, "DRIVE", False), ctrl.clock(), ctrl.run)
    ctrl.tick()
    assert c.get("/api/status").json()["v"] == pytest.approx(0.15)
    assert c.post("/api/stop", json={}).json()["ok"]
    ctrl.tick()
    s = c.get("/api/status").json()
    assert s["state"] == "IDLE" and s["reason"] == "STOP (page)" and s["v"] == 0


STOP_SCENARIOS = """
let t = 0;
const now = () => t, sleep = async (ms) => { t += ms; };
function fakeFetch(lostStops) {  // the controller: DRIVING until a STOP gets through
  const f = async (url, opts) => {
    if (url === '/api/stop') {
      f.sent++;
      if (f.sent <= lostStops) throw new Error('network');
      f.state = 'STOPPING';
      return {json: async () => ({ok: true})};
    }
    return {json: async () => ({state: f.state})};
  };
  f.sent = 0; f.state = 'DRIVING';
  return f;
}
(async () => {
  const out = {};
  let f = fakeFetch(1);
  out.lostOnce = [await confirmStop(f, sleep, now, 10000, 300, () => false), f.sent];
  t = 0; f = fakeFetch(1e9);
  out.allLost = [await confirmStop(f, sleep, now, 10000, 300, () => false), f.sent, t];
  t = 0; f = fakeFetch(1e9);
  out.started = [await confirmStop(f, sleep, now, 10000, 300, () => f.sent >= 3), f.sent];
  t = 0; f = fakeFetch(0); f.state = 'IDLE';
  out.idle = [await confirmStop(f, sleep, now, 10000, 300, () => false), f.sent];
  console.log(JSON.stringify(out));
})();
"""


def test_the_stop_button_sends_again_until_the_robot_confirms():
    """Robot test 2026-11-24: a STOP press was lost over a flaky WiFi, the robot kept exploring. The page's
    confirmStop (run here with Node, the page's own code) resends until the status shows STOPPING / IDLE."""
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("no node")
    html = page.page_html(2.0, 2.0)
    js = html[html.index("// BEGIN confirmStop"):html.index("// END confirmStop")]
    r = subprocess.run(["node", "-e", js + STOP_SCENARIOS], capture_output=True, text=True, timeout=30)
    out = json.loads(r.stdout)
    assert out["lostOnce"] == [True, 2]               # the lost one is sent again
    ok, sent, t = out["allLost"]
    assert not ok and 30 <= sent <= 36 and t >= 10000  # every 300 ms for 10 s, then "not confirmed"
    assert out["started"] == [False, 3]               # START pressed: no more STOP sent
    assert out["idle"] == [True, 1]
    assert 'onclick="stopButton()"' in html and "STOP NOT CONFIRMED" in html and "__" not in html


@pytest.mark.parametrize("kw", [{}, {"data": {"a": "1"}}, {"content": "{}", "headers": {"Content-Type": "text/plain"}}])
def test_start_stop_need_a_json_request(kw):
    """What a cross-origin page can send without a CORS preflight (no body, a form, text/plain) is refused;
    nothing starts."""
    c, ctrl, _ = client()
    r = c.post("/api/start", **kw)
    assert r.status_code == 415 and ctrl.state == "IDLE"
    assert c.post("/api/stop", **kw).status_code == 415
    assert "access-control-allow-origin" not in {k.lower() for k in r.headers}
    assert "application/json" in c.get("/").text  # our own page sends JSON


def teleop_client(**kw):
    ctrl = lr.Controller(None, 0.15, 0.5, dry_run=True, log=lambda m: None, **kw)
    status, joystick = Status("teleop"), Joystick()
    app = page.new_app()
    page.add_routes(app, ctrl, status, joystick=joystick)
    return TestClient(app), ctrl, status, joystick


def test_the_page_shows_the_joystick_in_the_teleop_mode():
    c, *_ = teleop_client()
    html = c.get("/").text
    assert 'id="pad"' in html and "__" not in html and "s.behaviour === 'teleop'" in html
    assert "setInterval(send, 100)" in html  # ~10 Hz while the thumb is down
    assert "user-scalable=no" in html and "touch-action: none" in html  # a phone: no zoom, no scroll on the pad


def test_start_takes_the_mode_of_the_page_among_those_offered():
    ctrl = lr.Controller(None, 0.15, 0.5, dry_run=True, log=lambda m: None)
    status = Status("explore", ["explore", "relocalise", "teleop"])
    app = page.new_app()
    page.add_routes(app, ctrl, status, joystick=Joystick())
    c = TestClient(app)
    assert c.get("/api/status").json()["modes"] == ["explore", "relocalise", "teleop"]
    assert c.post("/api/teleop", json={"v": 0.1, "w": 0.0}).status_code == 409  # not in the teleop mode
    r = c.post("/api/start", json={"mode": "wander"})
    assert r.status_code == 400 and ctrl.state == "IDLE" and status.behaviour == "explore"
    assert c.post("/api/start", json={"mode": "teleop"}).json()["ok"] and status.behaviour == "teleop"
    assert c.post("/api/teleop", json={"v": 0.1, "w": 0.0}).json()["ok"]
    c.post("/api/start", json={"mode": "relocalise"})  # not idle: refused, the running mode unchanged
    assert status.behaviour == "teleop"
    ctrl.stop()
    ctrl.tick()
    assert c.post("/api/start", json={}).json()["ok"] and status.behaviour == "teleop"  # no mode: the current one


def test_teleop_endpoint_sets_the_joystick_and_shows_the_allowed_speed():
    c, ctrl, status, joystick = teleop_client()
    assert joystick.get() is None
    assert c.post("/api/teleop", json={"v": 0.12, "w": -0.3}).json()["ok"]
    v, w, t = joystick.get()
    assert (v, w) == (0.12, -0.3) and t == pytest.approx(time.monotonic(), abs=1.0)
    assert c.post("/api/teleop", json={"v": 0, "w": 0}).json()["ok"] and joystick.get()[:2] == (0.0, 0.0)
    # the status shows the behaviour, what was asked and what the collision monitor allowed
    status.v_req, status.w_req, status.v_ok, status.w_ok = 0.15, 0.0, 0.0, 0.0
    s = c.get("/api/status").json()
    assert s["behaviour"] == "teleop" and (s["v_req"], s["v_ok"]) == (0.15, 0.0)


@pytest.mark.parametrize("body", [{"v": "0.1", "w": 0}, {"v": 0.1}, {"v": float("nan"), "w": 0}, {"v": True, "w": 0},
                                  [0.1, 0.0], "x"])
def test_teleop_endpoint_refuses_bad_values(body):
    c, _, _, joystick = teleop_client()
    # json.dumps writes NaN as is (not JSON, but Python's parser takes it): refused as not finite
    r = c.post("/api/teleop", content=json.dumps(body), headers={"Content-Type": "application/json"})
    assert r.status_code == 400 and joystick.get() is None


def test_teleop_endpoint_needs_json_and_the_teleop_mode():
    c, _, _, joystick = teleop_client()
    r = c.post("/api/teleop", content='{"v": 0.1, "w": 0}', headers={"Content-Type": "text/plain"})
    assert r.status_code == 415 and joystick.get() is None
    c, *_ = client()
    assert c.post("/api/teleop", json={"v": 0.1, "w": 0.0}).status_code == 409


def test_teleop_post_is_a_page_heartbeat():
    clock = ManualClock()
    c, ctrl, _, _ = teleop_client(clock=clock, page_timeout_s=2.0)
    assert c.post("/api/start", json={}).json()["ok"]
    for k in range(60):  # 3 s, no status poll, the joystick posting every 0.5 s
        clock.t += 0.05
        ctrl.set_nav(NavOut(0.1, 0.0, 0.1, 0.0, "TELEOP", False), clock.t, ctrl.run)
        ctrl.tick()
        if k % 10 == 0:
            c.post("/api/teleop", json={"v": 0.1, "w": 0.0})
    assert ctrl.state == "DRIVING"


def test_status_poll_is_the_page_dead_man_heartbeat_and_shows_the_base():
    clock = ManualClock()
    base = FakeBase(FakeWorld(clock))
    base.low_battery = True
    c, ctrl, _ = client(base, clock=clock, page_timeout_s=2.0)
    assert c.post("/api/start", json={}).json()["ok"]
    for k in range(60):  # 3 s, the page polling every 0.5 s
        clock.t += 0.05
        ctrl.set_nav(NavOut(0.1, 0.0, 0.1, 0.0, "DRIVE", False), clock.t, ctrl.run)
        ctrl.tick()
        if k % 10 == 0:
            s = c.get("/api/status").json()
    assert s["state"] == "DRIVING" and s["base"] == {"state": "DRIVING", "fault": "", "low_battery": True, "notice": ""}
    for _ in range(45):  # the page gone for 2.25 s
        clock.t += 0.05
        ctrl.set_nav(NavOut(0.1, 0.0, 0.1, 0.0, "DRIVE", False), clock.t, ctrl.run)
        ctrl.tick()
    s = c.get("/api/status").json()
    assert s["state"] == "IDLE" and "phone page" in s["reason"] and s["base"]["state"] == "STOPPED"
