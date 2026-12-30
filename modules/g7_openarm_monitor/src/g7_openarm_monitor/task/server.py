"""The monitor in a browser: the page, and its reports as server-sent events.

Without a console, reading is all a browser can do: only GET is answered. With one, POST /do
asks it for one of its actions, and is answered only with the console's key in a header.
POST /keys says which keys are held to drive the base, many times a second.
Another web page cannot send that header, and does not know the key.
The standard library is enough, so nothing has to be installed for it.
"""

# ruff: noqa: RUF001 (the page is in Chinese)
from __future__ import annotations

import contextlib
import json
import queue
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from g7_openarm_optitrack.calibration import Calibration

from .console import Console
from .monitor import UPDATE_HZ, Monitor
from .programs import ProgramError
from .session import SessionError
from .sources import ReplaySource

PAGE = Path(__file__).parent / "page"
SCRIPTS = (
    *("core.js", "robot.js", "bodies.js", "places.js", "scene.js", "curves.js"),
    *("console.js", "calibrate.js", "drive.js", "layout.js", "app.js"),
)
FILES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
} | {f"/{name}": (name, "text/javascript") for name in SCRIPTS}
KEY_HEADER = "X-Console-Key"
LONGEST_REQUEST = 10_000  # bytes
BACKLOG_S = 60.0  # a browser that opens the page late still sees this much
WAITING = 20  # reports a slow browser may be behind before it is dropped


class Reports:
    """Runs the monitor and hands every report to the browsers that listen."""

    def __init__(self, monitor: Monitor, console: Console | None = None) -> None:
        self._monitor, self.console = monitor, console
        self._lock = threading.Lock()
        self._past: deque[dict[str, Any]] = deque(maxlen=int(BACKLOG_S * UPDATE_HZ))
        self._listeners: list[queue.Queue[str]] = []
        self._calibration: Calibration | None = None  # new, for the next update
        if console and console.calibrator:
            console.calibrator.on_new = self._use

    def _use(self, calibration: Calibration) -> None:
        self._calibration = calibration

    @staticmethod
    def _event(name: str, data: Any) -> str:
        return f"event: {name}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"

    def listen(self) -> queue.Queue[str]:
        with self._lock:
            q: queue.Queue[str] = queue.Queue(WAITING)
            q.put(self._event("hello", self._monitor.hello()))
            if self.console:
                q.put(self._event("console", self.console.state()))
            if self._past:
                q.put(self._event("snaps", list(self._past)))
            self._listeners.append(q)
            return q

    def forget(self, q: queue.Queue[str]) -> None:
        with self._lock, contextlib.suppress(ValueError):
            self._listeners.remove(q)

    def _send(self, event: str) -> None:
        for q in list(self._listeners):
            try:
                q.put_nowait(event)
            except queue.Full:  # the browser reconnects by itself and gets the backlog
                self._listeners.remove(q)
                with contextlib.suppress(queue.Empty):
                    while True:
                        q.get_nowait()
                q.put_nowait("")

    def update(self) -> None:
        source = self._monitor.source
        now = source.now()
        if self._calibration:
            with self._lock:
                self._monitor.recalibrate(self._calibration)
                self._calibration = None
                self._past.clear()  # their positions are told in the old base_link
                self._send(self._event("hello", self._monitor.hello()))
        if isinstance(source, ReplaySource) and now > source.stop:
            source.rewind()
            now = source.now()
            with self._lock:
                self._monitor.restart(source.start)
                self._past.clear()
                self._send(self._event("hello", self._monitor.hello()))
        snap = self._monitor.step(now)
        with self._lock:
            self._past.append(snap)
            self._send(self._event("snaps", [snap]))
        if self.console:
            self.console.step(snap, self._monitor.hello)
            self.tell()

    def tell(self) -> None:
        """What the console does now, to every browser."""
        assert self.console
        event = self._event("console", self.console.state())
        with self._lock:
            self._send(event)

    def run(self) -> None:
        """Until interrupted. An update that takes too long delays the next, none are piled up."""
        due = time.monotonic()
        while True:
            self.update()
            due = max(due + 1.0 / UPDATE_HZ, time.monotonic())
            time.sleep(max(due - time.monotonic(), 0.0))


def _handler(reports: Reports) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            path = self.path.partition("?")[0]
            what, _, name = path[1:].partition("/")
            if path == "/events":
                self._events()
            elif reports.console and what in ("camera", "output", "trial", "video"):
                self._console(reports.console, what, unquote(name))
            elif path in FILES:
                name, kind = FILES[path]
                body = (PAGE / name).read_bytes()
                self._head(kind, len(body))
                self.wfile.write(body)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def _console(self, console: Console, what: str, name: str) -> None:
            try:
                if what == "camera":
                    body, kind = console.picture(name), "image/jpeg"
                elif what == "output":
                    body = json.dumps(console.programs.output(name)).encode()
                    kind = "application/json"
                elif what == "trial":
                    body, kind = console.trials.review(name), "application/json"
                else:
                    trial, _, camera = name.partition("/")
                    body, kind = console.trials.video(trial, camera).read_bytes(), "video/mp4"
            except (OSError, SessionError):
                body = None
            if body is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self._head(kind, len(body), "gzip" if what == "trial" else None)
            self.wfile.write(body)

        def do_POST(self) -> None:
            console, size = reports.console, self.headers.get("Content-Length", "")
            if console is None:
                self.send_error(HTTPStatus.NOT_IMPLEMENTED)
                return
            if (
                self.path not in ("/do", "/keys")
                or not size.isdigit()
                or int(size) > LONGEST_REQUEST
            ):
                self.close_connection = True
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            text = self.rfile.read(int(size))
            if not console.may_act(self.headers.get(KEY_HEADER)):
                self._answer(HTTPStatus.FORBIDDEN, "這個視窗只能看，請用終端機印出的網址開啟")
                return
            try:
                asked = json.loads(text)
                if not isinstance(asked, dict):
                    raise ValueError
            except ValueError:
                self._answer(HTTPStatus.BAD_REQUEST, "看不懂的要求")
                return
            try:
                if self.path == "/keys":  # not told to every browser: it comes too often
                    self._answer(HTTPStatus.OK, "", console.driver.keys(asked))
                    return
                console.act(asked)
            except (ProgramError, SessionError) as e:
                self._answer(HTTPStatus.CONFLICT, str(e))
                return
            reports.tell()
            self._answer(HTTPStatus.OK, "")

        def _answer(
            self, status: HTTPStatus, problem: str, more: dict[str, Any] | None = None
        ) -> None:
            body = json.dumps({"problem": problem} | (more or {}), ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _head(self, kind: str, length: int | None, encoding: str | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            text = "; charset=utf-8" if kind.startswith("text/") else ""
            self.send_header("Content-Type", kind + text)
            if encoding:
                self.send_header("Content-Encoding", encoding)
            self.send_header("Cache-Control", "no-store")
            if length is not None:
                self.send_header("Content-Length", str(length))
            else:
                self.send_header("Connection", "close")
            self.end_headers()

        def _events(self) -> None:
            self._head("text/event-stream", None)
            self.close_connection = True
            q = reports.listen()
            try:
                while event := q.get():
                    self.wfile.write(event.encode())
                    self.wfile.flush()
            except OSError:
                pass  # the browser is gone
            finally:
                reports.forget(q)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


def serve(
    monitor: Monitor, host: str, port: int, console: Console | None = None
) -> tuple[Reports, ThreadingHTTPServer]:
    """The server runs in its own thread; ``reports.run()`` does the work."""
    reports = Reports(monitor, console)
    server = ThreadingHTTPServer((host, port), _handler(reports))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return reports, server
