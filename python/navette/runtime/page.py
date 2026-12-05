"""Status page of the robot loop (navette.runtime.loop): START, STOP, a status line and a camera + map
preview; the mode of the next START (explore, relocalise, teleop); in the teleop mode, a touch joystick. Served by the robot over WiFi, by the CLI (uvicorn on page.port) or
by the robot's own app server.

  GET  /              the page (polls /api/status every poll_period(page.timeout_s), reloads
                      /api/preview.jpg every page.preview_s)
  GET  /api/status    controller (state, last watchdog / stop reason, v / w sent, speed cap, dry run, base
                      state) + loop (Hz, IMU source, behaviour and its state, camera height / pitch, the last
                      step's request v_req / w_req and what the collision monitor allowed of it, v_ok / w_ok).
                      Every call is a heartbeat of the controller's page dead-man.
  POST /api/start     START: {"ok", "status"}; body {"mode": one of /api/status "modes"} (the page's mode
                      buttons: explore, relocalise, goto, teleop) or {} (the current mode); 400 for a mode not
                      offered, or goto without a goal.
  POST /api/goal      {"x", "y", "theta"}: the goto mode's goal in the saved map's frame (the page: "goal" on the
                      SLAM map, press where to go and drag toward the heading; goalOf); 409 in a run without
                      goto, or while a goto runs.
                      All three POSTs need Content-Type: application/json:
  POST /api/stop      STOP:  {"ok", "status"}   415 otherwise. The page's STOP button sends it again until
                      /api/status shows STOPPING or IDLE (confirmStop: STOP_RETRY_MS, up to STOP_TRY_MS)
  POST /api/teleop    {"v": m/s, "w": rad/s}: the operator's request (teleop mode only: 409 otherwise; 400 if v
                      or w is not a finite number). Also a heartbeat. The navigator holds it for teleop.timeout_s
                      (operator dead-man) and sends it through the collision monitor like any request.
The page has no authentication. Requiring JSON means another web page open on a phone on the same WiFi cannot
send them with a plain form or a "simple" fetch: a cross-origin JSON POST needs a CORS preflight, which this
server does not answer (no CORS middleware: keep it that way). Our own page is same-origin, so its buttons work.
  GET  /api/preview.jpg  latest camera | map view, 503 before the first one
  GET  /api/slam.jpg  the SLAM shadow's picture (runtime.slam_view: the saved home map and the current stretch
                      placed in it), 503 without one; shown under the preview when /api/status says slam_map,
                      in a window where it zooms (pinch, wheel, + / - buttons) and pans (drag); "fit" shows it
                      whole (also each time it is redrawn, until the operator zooms or pans)

Joystick (shown in the teleop mode): one thumb, up = forward, sideways = turn (right = clockwise), scaled to the
controller's caps (v_max, w_max of /api/status); sent every JOY_MS while the thumb is down, (0, 0) once on
release. Shown: what the joystick sends and what the robot is allowed (v_ok, w_ok), "HELD" when the collision
monitor holds a forward request.

The page's HTML / JS is the Rust runtime's (crates/navette-runtime assets/page.html); a Rust daemon embedding the
runtime serves the same routes with navette_runtime::page (PageServer, RuntimeHandle::serve), whose doc lists them
too: keep the two in step.

fastapi is imported here only (robot side; it is in the dev dependency group for the tests).
"""
import math

# The page itself (HTML + JS) and its periods are the Rust runtime's (crates/navette-runtime assets/page.html,
# src/page.rs, bound in navette._core._rt): Python and an embedding Rust daemon serve the identical page.
from navette._core._rt import page_html as _page_html
from navette._core._rt import page_JOY_MS as JOY_MS  # noqa: F401
from navette._core._rt import page_poll_period as _poll_period
from navette._core._rt import page_POLL_S as POLL_S  # noqa: F401
from navette._core._rt import page_STOP_RETRY_MS as STOP_RETRY_MS  # noqa: F401
from navette._core._rt import page_STOP_TRY_MS as STOP_TRY_MS  # noqa: F401
from navette._core._rt import page_TEMPLATE as PAGE  # noqa: F401  (with its __PLACEHOLDERS__)


def poll_period(timeout_s):
    """Poll period (s) of the page for a page dead-man of timeout_s (the config's page.timeout_s; 0 = off):
    POLL_S, or a quarter of the timeout if that is shorter, so that the dead-man sees at least three polls
    in its time whatever the config says (a timeout under the fixed 0.5 s halted every run)."""
    return _poll_period(timeout_s)


def page_html(timeout_s=2.0, preview_s=2.0):
    """The page for a config's page.timeout_s and page.preview_s (the joystick: shown in the teleop mode)."""
    return _page_html(timeout_s, preview_s)


def add_routes(app, ctrl, status, timeout_s=2.0, preview_s=2.0, joystick=None):
    """Page routes on a FastAPI app; ctrl: runtime.controller.Controller, status: runtime.loop.Status (its
    behaviour: the current START's mode, its modes: what a START may choose); timeout_s, preview_s: the config's
    page.timeout_s and page.preview_s (the page's poll and preview periods follow them); joystick: the run's
    runtime.loop.Joystick (/api/teleop sets it in the teleop mode only), None: no teleop at all."""
    from fastapi import Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response

    def not_json(request):
        """415 unless the request says JSON (see the module docstring: no cross-origin simple requests)."""
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return JSONResponse({"ok": False, "status": "Content-Type must be application/json"}, status_code=415)
        return None

    @app.get("/", response_class=HTMLResponse)
    def index():
        # no-store: the page differs between runs (joystick or not, poll period); a phone kept showing an earlier
        # run's page without the joystick until reloaded
        return HTMLResponse(page_html(timeout_s, preview_s), headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def get_status():
        ctrl.page_alive()  # the page's poll is its heartbeat (Controller page dead-man)
        return {**ctrl.snapshot(), **status.snapshot()}

    @app.post("/api/start")
    async def start(request: Request):
        if (bad := not_json(request)) is not None:
            return bad
        try:  # {"mode": one of status.modes}, or {} / no body: the current mode
            body = await request.json()
        except ValueError:
            body = {}
        mode = body.get("mode") if isinstance(body, dict) else None
        if mode is not None:
            if mode not in status.modes:
                return JSONResponse({"ok": False, "status": f"mode {mode!r} not offered: {status.modes}"},
                                    status_code=400)
            if mode == "goto" and status.goal is None:
                return JSONResponse({"ok": False, "status": "set a goal on the map first"}, status_code=400)
            if ctrl.state == "IDLE":  # the mode of a START: never changed under a running one
                status.behaviour = mode
        ok, msg = ctrl.start()
        return {"ok": ok, "status": msg}

    @app.post("/api/goal")
    async def goal(request: Request):
        if (bad := not_json(request)) is not None:
            return bad
        try:
            body = await request.json()
            g = (body["x"], body["y"], body["theta"])
        except (ValueError, TypeError, KeyError):
            return JSONResponse({"ok": False, "status": 'expected {"x", "y", "theta"}'}, status_code=400)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in g):
            return JSONResponse({"ok": False, "status": "x, y and theta must be finite numbers"}, status_code=400)
        if "goto" not in status.modes:
            return JSONResponse({"ok": False, "status": "no goto in this run (needs [slam])"}, status_code=409)
        if ctrl.state != "IDLE" and status.behaviour == "goto":  # never moved under a running goto
            return JSONResponse({"ok": False, "status": "STOP first to change the goal"}, status_code=409)
        status.goal = tuple(float(v) for v in g)
        return {"ok": True, "status": f"goal x {g[0]:.2f} y {g[1]:.2f}: START in the Goto mode"}

    @app.post("/api/stop")
    def stop(request: Request):
        if (bad := not_json(request)) is not None:
            return bad
        ctrl.stop("STOP (page)")
        return {"ok": True, "status": "stopping"}

    @app.post("/api/teleop")
    async def teleop(request: Request):
        if (bad := not_json(request)) is not None:
            return bad
        if joystick is None or status.behaviour != "teleop":
            return JSONResponse({"ok": False, "status": "not in the teleop mode"}, status_code=409)
        try:
            body = await request.json()
            v, w = body["v"], body["w"]
        except (ValueError, TypeError, KeyError):
            return JSONResponse({"ok": False, "status": 'expected {"v": number, "w": number}'}, status_code=400)
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (v, w)):
            return JSONResponse({"ok": False, "status": "v and w must be finite numbers"}, status_code=400)
        ctrl.page_alive()  # the joystick page is alive
        joystick.set(v, w)
        return {"ok": True, "status": "ok"}

    @app.get("/api/preview.jpg")
    def preview():
        jpg = status.preview
        if jpg is None:
            return Response(content="no preview", status_code=503)
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/slam.jpg")
    def slam_map():
        jpg = status.slam_map
        if jpg is None:
            return Response(content="no SLAM map", status_code=503)
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def new_app():
    """An empty FastAPI app (CLI): routes are added by loop.run once the controller exists."""
    from fastapi import FastAPI

    return FastAPI()
