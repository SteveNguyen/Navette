"""The duck's daemons: JSON-RPC 2.0 lines over Unix sockets (robotd's and mediad's), and the duck's clock.

Every stream is one connection that sends one request and then reads notifications, one JSON object per line.
A connection that drops (a daemon restarting under an update, the ssh tunnel) is opened again after
RECONNECT_S; the runtime's watchdogs see the silence meanwhile (no IMU sample, no frame, stale odometry).

The duck stamps everything with its CLOCK_MONOTONIC (`t_ns`); the runtime wants time.monotonic() of this
process. DuckClock maps one to the other with the smallest (arrival - stamp) seen over the last WINDOW_S of
robot.state messages: robotd sends each one at its tick, so the smallest is the clock offset plus the
fastest delivery (a few ms over WiFi). A stamp mapped so is never later than its arrival.
"""
import collections
import json
import socket
import threading
import time

RECONNECT_S = 1.0
WINDOW_S = 10.0  # clock offset: minimum over this much of the recent robot.state arrivals


class DuckClock:
    """Duck CLOCK_MONOTONIC nanoseconds -> this process's time.monotonic() seconds."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._seen = collections.deque()  # (arrival, arrival - stamp)
        self._lock = threading.Lock()
        self.offset = None

    def observe(self, t_ns, arrival=None):
        """A robot.state stamped t_ns arrived (now, or at `arrival`)."""
        arrival = self.clock() if arrival is None else arrival
        d = arrival - t_ns * 1e-9
        with self._lock:
            self._seen.append((arrival, d))
            while self._seen and arrival - self._seen[0][0] > WINDOW_S:
                self._seen.popleft()
            self.offset = min(x for _, x in self._seen)

    def local(self, t_ns):
        """t_ns on this clock; None before the first robot.state."""
        with self._lock:
            return None if self.offset is None else t_ns * 1e-9 + self.offset


def request(method, params=None, id=1):
    msg = {"jsonrpc": "2.0", "id": id, "method": method}
    if params is not None:
        msg["params"] = params
    return msg


def notification(method, params):
    return {"jsonrpc": "2.0", "method": method, "params": params}


class Feed(threading.Thread):
    """One subscription, kept open: sends `req` on `path`, hands each notification named `method` (its params) to
    `on_message`. `why` says why it is not flowing, None while it is."""

    def __init__(self, path, req, method, on_message, log=print, name="duck-feed"):
        super().__init__(name=name, daemon=True)
        self.path, self.req, self.method, self.on_message, self.log = path, req, method, on_message, log
        self.stop_event = threading.Event()
        self.why = "not connected yet"
        self._sock = None

    def run(self):
        said = None
        while not self.stop_event.is_set():
            why = self._once()
            if self.stop_event.is_set():
                return
            self.why = why
            if why != said:
                self.log(f"{self.name}: {why}; retrying")
                said = why
            self.stop_event.wait(RECONNECT_S)

    def _once(self):
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(0.5)
            s.connect(self.path)
        except OSError as e:
            return f"cannot connect to {self.path}: {e}"
        self._sock = s
        try:
            s.sendall((json.dumps(self.req) + "\n").encode())
            buf = b""
            while not self.stop_event.is_set():
                try:
                    chunk = s.recv(65536)
                except socket.timeout:
                    continue
                if not chunk:
                    return f"{self.path} closed the stream"
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    msg = json.loads(line)
                    if "id" in msg and msg.get("error"):
                        return f"{self.req['method']} refused: {msg['error'].get('message')}"
                    if msg.get("method") == self.method and "params" in msg:
                        self.why = None
                        self.on_message(msg["params"])
            return "stopped"
        except (OSError, ValueError) as e:
            return f"{self.path}: {e!r}"
        finally:
            self._sock = None
            s.close()

    def stop(self):
        self.stop_event.set()


class Commands:
    """robotd's command connection: hello with a client name (robot.state.move.source then names it), then
    notifications only. send() never blocks for long; a broken connection raises OSError and is reopened at the
    next send."""

    def __init__(self, path, client, api_version, log=print):
        self.path, self.client, self.api_version, self.log = path, client, api_version, log
        self._sock = None
        self._lock = threading.Lock()

    def _connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(2.0)
        s.connect(self.path)
        s.sendall((json.dumps(request("hello", {"api_version": self.api_version, "client": self.client})) + "\n")
                  .encode())
        answer = b""
        while b"\n" not in answer:
            chunk = s.recv(4096)
            if not chunk:
                raise OSError("robotd closed the connection after hello")
            answer += chunk
        reply = json.loads(answer.split(b"\n", 1)[0])
        if reply.get("error"):
            # an older robotd refuses `client`: logged and driven all the same, under no name
            self.log(f"robotd hello: {reply['error'].get('message')}")
        else:
            api = (reply.get("result") or {}).get("api_version")
            if api != self.api_version:
                self.log(f"robotd API {api}, this adapter speaks {self.api_version}")
        # nothing more is read: drain whatever robotd says so its buffer never fills
        threading.Thread(target=_drain, args=(s,), daemon=True).start()
        s.settimeout(0.5)
        return s

    def send(self, method, params):
        with self._lock:
            if self._sock is None:
                self._sock = self._connect()
            try:
                self._sock.sendall((json.dumps(notification(method, params)) + "\n").encode())
            except OSError:
                self._sock.close()
                self._sock = None
                raise

    def close(self):
        with self._lock:
            if self._sock is not None:
                self._sock.close()
                self._sock = None


def _drain(s):
    try:
        while s.recv(4096):
            pass
    except OSError:
        pass


def call(path, method, params=None, timeout_s=3.0):
    """One request on its own connection, its result (a read such as robot.model). Raises OSError, or
    RuntimeError with the daemon's refusal."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout_s)
        s.connect(path)
        s.sendall((json.dumps(request(method, params)) + "\n").encode())
        buf = b""
        while True:
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                msg = json.loads(line) if line.strip() else {}
                if msg.get("id") == 1:
                    if msg.get("error"):
                        raise RuntimeError(f"{method}: {msg['error'].get('message')}")
                    return msg.get("result")
            chunk = s.recv(65536)
            if not chunk:
                raise OSError(f"{path} closed before answering {method}")
            buf += chunk
