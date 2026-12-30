"""One address for everything: our data, the list of recordings, and LeRobot's page.

    /                                               the list (page.py)
    /recordings/<task>/episode_3, /datasets/...     LeRobot's page, from site.py
    /files/datasets/<org>/<name>/resolve/<rev>/...  the files it asks for, as the Hub names them
    /replay/<task>/<trial>                          one recording in the console's 3D view

Only reading: there is no address that changes anything. The browser is told to load nothing
from, and send nothing to, any other computer (CSP), so the recordings stay here.
"""

from __future__ import annotations

import mimetypes
import re
import tempfile
import traceback
from collections.abc import Callable
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from g7_openarm_contact import recording
from g7_openarm_monitor.task import export

from .library import Library, Recorded
from .page import render
from .site import Site
from .trials import calibration

CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; "
    "font-src 'self' data:; connect-src 'self' data: blob:; worker-src 'self' blob:; "
    "form-action 'none'; frame-ancestors 'none'; base-uri 'self'"
)
FILES = re.compile(r"/files/datasets/([^/]+)/([^/]+)/resolve/[^/]+/(.+)")
REPLAY = re.compile(r"/replay/([^/]+)/([^/]+)")
PAGES = re.compile(r"/(_next|recordings|datasets)/.+|/favicon\.ico")
HERE = ("localhost", "127.0.0.1", "::1")
PIECE = 1 << 20
NOT_PASSED_ON = {"connection", "keep-alive", "transfer-encoding", "content-length", "host"}


def _range(asked: str | None, size: int) -> tuple[int, int] | None:
    """The bytes from, to (exclusive) of a Range header; None when all of them are wanted.
    Raises ValueError where there are none."""
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", asked or "")
    if match is None or not (match[1] or match[2]):
        return None
    if match[1]:
        start, stop = int(match[1]), int(match[2]) + 1 if match[2] else size
    else:
        start, stop = max(size - int(match[2]), 0), size
    if start >= min(stop, size):
        raise ValueError(asked)
    return start, min(stop, size)


def handler(library: Library, site: Site, only_here: bool) -> type[BaseHTTPRequestHandler]:
    @lru_cache(maxsize=4)
    def replay(path: Path, stamp: int) -> bytes:
        rec = recording.load(path, every_body=True)
        with tempfile.TemporaryDirectory() as folder:
            page = Path(folder) / "replay.html"
            export.write_page([export.reports(rec, calibration(rec))], page)
            return page.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_HEAD(self) -> None:
            self._answer(self._route)

        def do_GET(self) -> None:
            self._answer(self._route)

        def _answer(self, route: Callable[[], None]) -> None:
            try:
                route()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True  # the browser has moved on to another episode
            except (Exception, SystemExit) as e:
                traceback.print_exc()
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, str(e).encode())

        def _route(self) -> None:
            if only_here and urlsplit(f"//{self.headers.get('Host', '')}").hostname not in HERE:
                self._send(HTTPStatus.FORBIDDEN, b"open it as localhost")
                return
            path = unquote(urlsplit(self.path).path)
            if path == "/":
                self._send(HTTPStatus.OK, render(library).encode(), "text/html; charset=utf-8")
            elif match := FILES.fullmatch(path):
                # The page encodes a task that is not in Latin letters twice.
                self._file(library.file(match[1], unquote(match[2]), match[3]))
            elif match := REPLAY.fullmatch(path):
                self._replay(match[1], match[2])
            elif PAGES.fullmatch(path):
                headers = {k: v for k, v in self.headers.items() if k.lower() not in NOT_PASSED_ON}
                status, more, body = site.ask(self.command, self.path, headers)
                kept = {k: v for k, v in more.items() if k.lower() not in NOT_PASSED_ON}
                self._send(status, body, None, kept)
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found")

        def _replay(self, name: str, trial: str) -> None:
            dataset = library.find("recordings", name)
            for known in dataset.trials if isinstance(dataset, Recorded) else ():
                if known.name == trial:
                    page = replay(known.path, known.stamp)
                    self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
                    return
            self._send(HTTPStatus.NOT_FOUND, b"not found")

        def _file(self, found: bytes | Path | None) -> None:
            if found is None:
                self._send(HTTPStatus.NOT_FOUND, b"not found")
                return
            size = len(found) if isinstance(found, bytes) else found.stat().st_size
            name = self.path if isinstance(found, bytes) else found.name
            kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
            try:
                part = _range(self.headers.get("Range"), size)
            except ValueError:
                more = {"Content-Range": f"bytes */{size}"}
                self._send(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, b"", kind, more)
                return
            start, stop = part or (0, size)
            self.send_response(HTTPStatus.PARTIAL_CONTENT if part else HTTPStatus.OK)
            if part:
                self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{size}")
            self.send_header("Accept-Ranges", "bytes")
            self._headers(kind, stop - start)
            if self.command == "HEAD":
                return
            if isinstance(found, bytes):
                self.wfile.write(found[start:stop])
                return
            with found.open("rb") as f:
                f.seek(start)
                while start < stop and (piece := f.read(min(PIECE, stop - start))):
                    self.wfile.write(piece)
                    start += len(piece)

        def _send(
            self,
            status: int,
            body: bytes,
            kind: str | None = "text/plain; charset=utf-8",
            more: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            for name, value in (more or {}).items():
                self.send_header(name, value)
            self._headers(kind, len(body))
            if self.command != "HEAD":
                self.wfile.write(body)

        def _headers(self, kind: str | None, length: int) -> None:
            """The last ones. Without a ``kind``, the answer is the site's and has its own."""
            if kind:
                self.send_header("Content-Type", kind)
                # A trial that is thrown away gives its number to the next one.
                self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(length))
            self.end_headers()

    return Handler


def serve(library: Library, site: Site, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), handler(library, site, host in HERE))
    server.daemon_threads = True
    return server
