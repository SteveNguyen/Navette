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

fastapi is imported here only (robot side; it is in the dev dependency group for the tests).
"""
import math

PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<title>Navette</title>
<style>
 html, body { touch-action: manipulation; }  /* no zoom on a double tap */
 body { font-family: sans-serif; margin: 12px; background: #111; color: #eee; }
 button { font-size: 1.6em; width: 48%; padding: 18px 0; border: 0; border-radius: 8px; color: #fff; }
 #start { background: #2a7a2a; } #stop { background: #b02020; }
 #status { font-family: monospace; white-space: pre-wrap; margin: 10px 0; font-size: 0.95em; }
 img { width: 100%; }
 #teleop { display: none; text-align: center; }
 #pad { position: relative; width: min(80vw, 320px); height: min(80vw, 320px); margin: 10px auto;
        border-radius: 50%; background: #2a2a2a; border: 2px solid #555; touch-action: none;
        user-select: none; -webkit-user-select: none; -webkit-touch-callout: none; }
 #knob { position: absolute; left: 35%; top: 35%; width: 30%; height: 30%; border-radius: 50%;
         background: #3a6ab0; pointer-events: none; }
 #speeds { font-family: monospace; font-size: 1.1em; white-space: pre; }
 .held { color: #ff6060; font-weight: bold; }
 #notice { color: #ff6060; font-weight: bold; white-space: pre-wrap; margin-top: 8px; }
 /* the SLAM map: a window (60 % of the screen's height) the picture is zoomed and panned in */
 #mapbox { display: none; position: relative; overflow: hidden; height: 60vh; margin-top: 8px; background: #222;
           border-radius: 8px; touch-action: none; user-select: none; -webkit-user-select: none; }
 #slammap { position: absolute; left: 0; top: 0; width: auto; max-width: none; transform-origin: 0 0; }
 /* the goal and the planned path, drawn by the page over the picture (in its pixels, the same transform) */
 #mapover { position: absolute; left: 0; top: 0; transform-origin: 0 0; pointer-events: none; overflow: visible; }
 #mapbtns { position: absolute; right: 6px; top: 6px; }
 #mapbtns button { width: 2.2em; font-size: 1.2em; padding: 4px 0; margin-left: 4px; background: #444; }
 /* the mode of the next START */
 #modes { display: flex; gap: 6px; margin-bottom: 8px; }
 #modes button { flex: 1; width: auto; font-size: 1.05em; padding: 10px 0; background: #333; color: #bbb; }
 #modes button.on { background: #2a5a9a; color: #fff; font-weight: bold; }
</style></head><body>
<div id="modes"></div>
<div><button id="start" onclick="startButton()">START</button>
<button id="stop" onclick="stopButton()">STOP</button></div>
<div id="stopnote" class="held"></div>
<div id="notice"></div>
<div id="status">...</div>
<img id="preview" alt="no preview yet">
<div id="mapbox"><img id="slammap" alt="" draggable="false">
 <svg id="mapover" xmlns="http://www.w3.org/2000/svg"><polyline id="ovpath" fill="none" stroke="#e040e0"
  stroke-width="2"/><circle id="ovgoal" r="6" fill="none" stroke="#20c020" stroke-width="3" visibility="hidden"/><line
  id="ovhead" stroke="#20c020" stroke-width="3" visibility="hidden"/></svg>
 <div id="mapbtns"><button id="goalbtn" onclick="armGoal()" style="display: none; width: 3.2em">goal</button><button
  onclick="mapZoom(1.5)">+</button><button onclick="mapZoom(1 / 1.5)">&minus;</button><button
  onclick="mapFit()">fit</button></div></div>
<!-- the joystick last, at the bottom: the thumb on it then does not hide the camera image above -->
<div id="teleop"><div id="speeds">...</div><div id="pad"><div id="knob"></div></div></div>
<script>
async function post(what, body) {
  const r = await fetch('/api/' + what, {method: 'POST', headers: {'Content-Type': 'application/json'},
                                          body: JSON.stringify(body || {})});
  const j = await r.json();
  if (what !== 'teleop') document.getElementById('status').textContent = j.status;
}
// BEGIN confirmStop (tests/test_runtime_page.py runs it with Node)
// STOP until the robot confirms it (robot test 2026-11-24: one STOP press over a flaky WiFi was lost silently while
// the status polls got through, and the robot kept exploring): POST /api/stop, then read /api/status; again every
// retryMs until the controller is STOPPING or IDLE, for at most tryMs. -> true (confirmed) or false (not
// confirmed, or cancelled() became true: a START pressed meanwhile).
async function confirmStop(fetchFn, sleep, now, tryMs, retryMs, cancelled) {
  const tEnd = now() + tryMs;
  while (!cancelled()) {
    try {
      await fetchFn('/api/stop', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'});
      const s = await (await fetchFn('/api/status')).json();
      if (s.state === 'STOPPING' || s.state === 'IDLE') return true;
    } catch (e) {}  // lost: try again
    if (now() >= tEnd) return false;
    await sleep(retryMs);
  }
  return false;
}
// END confirmStop
let stopId = 0;  // the STOP press in progress; START or a newer press supersedes it
async function stopButton() {
  const id = ++stopId, note = document.getElementById('stopnote');
  note.textContent = 'stopping...';
  const ok = await confirmStop(fetch, (ms) => new Promise((r) => setTimeout(r, ms)), Date.now,
                               __STOP_TRY_MS__, __STOP_RETRY_MS__, () => stopId !== id);
  if (stopId === id) note.textContent = ok ? '' : 'STOP NOT CONFIRMED: press STOP again';
}
// the mode of the next START: one button per mode the run offers (/api/status modes); the robot's current one
// is selected until the operator picks another
const MODE_NAMES = {explore: 'Explore', relocalise: 'Relocalise', goto: 'Goto', teleop: 'Teleop', forward: 'Forward'};
let mode = null, modesShown = '';
function showModes(s) {
  if (mode === null) mode = s.behaviour;
  const key = s.modes.join(',') + '|' + mode;
  if (key === modesShown) return;
  modesShown = key;
  const box = document.getElementById('modes');
  box.innerHTML = '';
  for (const m of s.modes) {
    const b = document.createElement('button');
    b.textContent = MODE_NAMES[m] || m;
    b.className = m === mode ? 'on' : '';
    b.onclick = () => { mode = m; showModes(s); };
    box.appendChild(b);
  }
}
function startButton() {
  stopId++;  // a STOP still retrying is cancelled: START is the operator's newer decision
  document.getElementById('stopnote').textContent = '';
  post('start', mode === null ? {} : {mode: mode});
}
function fmt(s) {
  const b = s.base;
  const base = b === null ? 'none' : `${b.state}` + (b.fault ? ' ' + b.fault : '') +
    (b.low_battery ? ' LOW BATTERY' : '');
  const notes = [s.notice, b && b.notice].filter(Boolean);
  document.getElementById('notice').textContent = notes.join('\\n');
  const goal = s.goal ? `\\ngoal x ${s.goal[0].toFixed(2)} y ${s.goal[1].toFixed(2)}` +
    (s.behaviour === 'goto' && s.goal_state ? `  ${s.goal_state}` : '') : '';
  return `${s.dry_run ? 'DRY RUN  ' : ''}${s.state}  ${MODE_NAMES[s.behaviour] || s.behaviour}  ${s.hz} Hz  ` +
    `${s.nav_state}${goal}\\n` +
    `sent v ${s.v.toFixed(2)} w ${s.w.toFixed(2)}  cap ${s.v_max} m/s\\n` +
    `base ${base}\\nIMU ${s.imu}  h ${s.cam_h}  pitch ${s.pitch}\\n` +
    `${s.reason ? 'last: ' + s.reason : ''} ${s.message}`;
}
// joystick: (jx, jy) in the unit disk, scaled to the controller's caps from the last status
let jx = 0, jy = 0, vMax = 0.15, wMax = 0.5, active = null, timer = null, busy = false, last = null;
const pad = document.getElementById('pad'), knob = document.getElementById('knob');
function request() {
  const dead = (a) => Math.abs(a) < 0.1 ? 0 : a;  // a thumb is never exactly centred
  return {v: dead(jy) * vMax, w: -dead(jx) * wMax};
}
function show() {
  const r = pad.getBoundingClientRect().width / 2, q = request();
  knob.style.transform = `translate(${jx * r}px, ${-jy * r}px)`;
  const held = last && last.v_req > 0.01 && last.v_ok < 0.5 * last.v_req;
  document.getElementById('speeds').innerHTML =
    `joystick v ${q.v.toFixed(2)} w ${q.w.toFixed(2)}\\n` +
    (last ? `allowed  v ${last.v_ok.toFixed(2)} w ${last.w_ok.toFixed(2)}` : 'allowed  ...') +
    (held ? '  <span class="held">HELD</span>' : '');
}
async function send(force) {
  if (busy && !force) return;  // the previous one still on its way: skip, do not queue
  busy = true;
  try { await post('teleop', request()); } catch (e) {} finally { busy = false; }
}
function move(e) {
  const r = pad.getBoundingClientRect(), h = r.width / 2;
  let x = (e.clientX - r.left - h) / h, y = -(e.clientY - r.top - h) / h;
  const n = Math.hypot(x, y);
  if (n > 1) { x /= n; y /= n; }
  jx = x; jy = y; show();
}
function release(e) {
  if (active === null || (e && e.pointerId !== active)) return;
  active = null; jx = 0; jy = 0;
  clearInterval(timer); timer = null;
  show(); send(true);
}
{  // the joystick, shown in the teleop mode (poll)
  pad.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    active = e.pointerId; pad.setPointerCapture(e.pointerId); move(e); send(true);
    if (timer === null) timer = setInterval(send, __JOY_MS__);
  });
  pad.addEventListener('pointermove', (e) => { if (e.pointerId === active) move(e); });
  pad.addEventListener('pointerup', release);
  pad.addEventListener('pointercancel', release);
  document.addEventListener('visibilitychange', () => { if (document.hidden) release(); });
  show();
}
// BEGIN zoomAt (tests/test_runtime_page.py runs it with Node)
// The SLAM map's view: screen = translate(tx, ty) scale(s) of the picture. Zooming by k about the screen point
// (px, py) keeps the picture's point under it there: t' = p - k (p - t). s stays within [sMin, sMax].
function zoomAt(v, k, px, py, sMin, sMax) {
  const s = Math.min(sMax, Math.max(sMin, v.s * k));
  const kk = s / v.s;
  return {s: s, tx: px - kk * (px - v.tx), ty: py - kk * (py - v.ty)};
}
// END zoomAt
// BEGIN goalOf (tests/test_runtime_page.py runs it with Node)
// The goal from a press at picture pixel (c0, r0) dragged to (c1, r1) on the SLAM map: x = x_max - (row - top)
// / k, y = y_max - col / k (slam_view.SlamView.frame); the heading along the drag, (col, row) = (-sin h, -cos h);
// a drag under 3 px (a tap): heading 0 (x, up the picture).
function goalOf(f, c0, r0, c1, r1) {
  const dc = c1 - c0, dr = r1 - r0;
  return {x: f.x_max - (r0 - f.top) / f.k, y: f.y_max - c0 / f.k,
          theta: Math.hypot(dc, dr) < 3 ? 0 : Math.atan2(-dc, -dr)};
}
// goalOf's inverse: the picture pixel [col, row] of the map point (x, y)
function picOf(f, x, y) {
  return [(f.y_max - y) * f.k, f.top + (f.x_max - x) * f.k];
}
// END goalOf
// SLAM map: one finger (or the mouse) pans, two fingers pinch, the wheel zooms; "fit" shows the whole map. The
// view stays as it is when the picture is redrawn, unless the operator never moved it (then it is fitted again).
const box = document.getElementById('mapbox'), sm = document.getElementById('slammap');
let mv = {s: 1, tx: 0, ty: 0}, mapMoved = false;
const ptrs = new Map();  // pointerId -> {x, y}
const ov = document.getElementById('mapover');
function mapApply() {
  const t = `translate(${mv.tx}px, ${mv.ty}px) scale(${mv.s})`;
  sm.style.transform = t; ov.style.transform = t;
}
// the goal (circle + heading) and the planned path from the status (map frame), drawn at once: not waiting for
// the picture, which the SLAM worker redraws (robot 1, 2026-11-28: the goal appeared only after a 3 min map save)
function drawOverlay(s) {
  const f = s.slam_frame, g = document.getElementById('ovgoal'), h = document.getElementById('ovhead');
  ov.setAttribute('width', sm.naturalWidth || 1); ov.setAttribute('height', sm.naturalHeight || 1);
  const show = f && s.goal;
  g.setAttribute('visibility', show ? 'visible' : 'hidden'); h.setAttribute('visibility', show ? 'visible' : 'hidden');
  if (show) {
    const [c, r] = picOf(f, s.goal[0], s.goal[1]), L = 18;
    g.setAttribute('cx', c); g.setAttribute('cy', r);
    h.setAttribute('x1', c); h.setAttribute('y1', r);
    h.setAttribute('x2', c - L * Math.sin(s.goal[2])); h.setAttribute('y2', r - L * Math.cos(s.goal[2]));
  }
  document.getElementById('ovpath').setAttribute('points', f && s.goal_path ?
    s.goal_path.map((p) => picOf(f, p[0], p[1]).join(',')).join(' ') : '');
}
function mapFitScale() {
  const w = sm.naturalWidth, h = sm.naturalHeight;
  return w && h ? Math.min(box.clientWidth / w, box.clientHeight / h) : 1;
}
function mapFit() {
  const s = mapFitScale();
  mv = {s: s, tx: (box.clientWidth - s * sm.naturalWidth) / 2, ty: (box.clientHeight - s * sm.naturalHeight) / 2};
  mapMoved = false; mapApply();
}
function mapZoom(k, px, py) {
  const f = mapFitScale();
  mv = zoomAt(mv, k, px === undefined ? box.clientWidth / 2 : px, py === undefined ? box.clientHeight / 2 : py,
              f / 2, f * 12);
  mapMoved = true; mapApply();
}
sm.addEventListener('load', () => { if (!mapMoved) mapFit(); });
box.addEventListener('wheel', (e) => {
  e.preventDefault();
  const r = box.getBoundingClientRect();
  mapZoom(e.deltaY < 0 ? 1.2 : 1 / 1.2, e.clientX - r.left, e.clientY - r.top);
}, {passive: false});
// the goal (Goto mode): "goal" arms one press on the map (the position) dragged toward the heading
let goalArmed = false, goalFrom = null;
function picPoint(e) {  // the picture pixel under a pointer event
  const r = box.getBoundingClientRect();
  return [(e.clientX - r.left - mv.tx) / mv.s, (e.clientY - r.top - mv.ty) / mv.s];
}
function armGoal() {
  goalArmed = !goalArmed;
  document.getElementById('goalbtn').style.background = goalArmed ? '#2a7a2a' : '#444';
  if (goalArmed) document.getElementById('status').textContent = 'press on the map where to go, drag toward the heading';
}
box.addEventListener('pointerdown', (e) => {
  if (e.target.tagName === 'BUTTON') return;
  box.setPointerCapture(e.pointerId);
  if (goalArmed) { goalFrom = picPoint(e); return; }
  ptrs.set(e.pointerId, {x: e.clientX, y: e.clientY});
});
box.addEventListener('pointerup', async (e) => {
  if (!goalArmed || goalFrom === null || !last || !last.slam_frame) return;
  const [c1, r1] = picPoint(e), g = goalOf(last.slam_frame, goalFrom[0], goalFrom[1], c1, r1);
  goalFrom = null; armGoal();
  mode = 'goto'; modesShown = '';
  try { await post('goal', g); } catch (err) {}
});
box.addEventListener('pointermove', (e) => {
  const p = ptrs.get(e.pointerId);
  if (!p) return;
  const r = box.getBoundingClientRect();
  if (ptrs.size === 1) {  // pan
    mv.tx += e.clientX - p.x; mv.ty += e.clientY - p.y;
  } else if (ptrs.size === 2) {  // pinch: zoom by the change of the fingers' distance, about their middle
    const [a, b] = [...ptrs.values()], q = e.pointerId === [...ptrs.keys()][0] ? b : a;
    const d0 = Math.hypot(p.x - q.x, p.y - q.y), d1 = Math.hypot(e.clientX - q.x, e.clientY - q.y);
    if (d0 > 0) {
      const f = mapFitScale();
      mv = zoomAt(mv, d1 / d0, (e.clientX + q.x) / 2 - r.left, (e.clientY + q.y) / 2 - r.top, f / 2, f * 12);
    }
  }
  ptrs.set(e.pointerId, {x: e.clientX, y: e.clientY});
  mapMoved = true; mapApply();
});
for (const ev of ['pointerup', 'pointercancel']) box.addEventListener(ev, (e) => ptrs.delete(e.pointerId));
// the preview only every few polls (page.preview_s): on a robot whose WiFi and Bluetooth share one radio, a
// JPEG every 0.5 s coincided with a 0.9 s stall of the base's telemetry and the page losing its connection
let n = 0;
async function poll() {
  try {
    const s = await (await fetch('/api/status')).json();
    document.getElementById('status').textContent = fmt(s);
    vMax = s.v_max; wMax = s.w_max; last = s;
    showModes(s);
    document.getElementById('goalbtn').style.display = s.modes.includes('goto') && s.slam_frame ? '' : 'none';
    drawOverlay(s);
    const teleop = s.behaviour === 'teleop';
    document.getElementById('teleop').style.display = teleop ? 'block' : 'none';
    if (teleop) show(); else if (active !== null) release();
  } catch (e) { document.getElementById('status').textContent = 'no connection'; }
  if (n++ % __PREVIEW_EVERY__ === 0) {
    document.getElementById('preview').src = '/api/preview.jpg?' + Date.now();
    // the SLAM map picture, only in a run with [slam] on
    if (last && last.slam_map) { box.style.display = 'block'; sm.src = '/api/slam.jpg?' + Date.now(); }
  }
}
setInterval(poll, __POLL_MS__); poll();
</script></body></html>
"""


POLL_S = 0.5  # the page's poll period, unless the page dead-man needs it shorter
JOY_MS = 100  # joystick send period while the thumb is down (~10 Hz; the operator's dead-man is teleop.timeout_s)
STOP_RETRY_MS = 300   # a STOP press is sent again this often until the status shows it (confirmStop) ...
STOP_TRY_MS = 10000   # ... for at most this long; then the page says "STOP NOT CONFIRMED"


def poll_period(timeout_s, preview_s=float("inf")):
    """Poll period (s) of the page for a page dead-man of timeout_s (the config's page.timeout_s; 0 = off):
    POLL_S, or a quarter of the timeout if that is shorter, so that the dead-man sees at least three polls
    in its time whatever the config says (a timeout under the fixed 0.5 s halted every run); and no longer
    than the preview period (page.preview_s), so a config that asks for a faster preview gets it."""
    return min(POLL_S, timeout_s / 4 if timeout_s > 0 else POLL_S, preview_s)


def page_html(timeout_s=2.0, preview_s=2.0):
    """The page for a config's page.timeout_s and page.preview_s (the joystick: shown in the teleop mode)."""
    poll_s = poll_period(timeout_s, preview_s)
    return PAGE.replace("__POLL_MS__", str(round(poll_s * 1000))).replace(
        "__PREVIEW_EVERY__", str(max(1, round(preview_s / poll_s)))).replace("__JOY_MS__", str(JOY_MS)).replace(
        "__STOP_RETRY_MS__", str(STOP_RETRY_MS)).replace("__STOP_TRY_MS__", str(STOP_TRY_MS))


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
