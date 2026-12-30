"""Cameras that are plugged into another computer (Thor) than the console's.

    uv run scripts/task_monitor.py cameras          on both, cameras.yaml says which is which

The computer with the cameras reads them, packs the videos and writes them to its own disk
(Service). The console's computer gets small pictures and what the cameras do, says which trial
to record, and copies the videos afterwards (Remote). The arms' signals share the cable and have
to come within 50 ms, so what is sent here is small, is spread out in time and waits for them;
videos are copied only while no trial is recorded.

The times next to a video are those of the console's computer, on whose clock the arms and
OptiTrack are recorded: it keeps asking the other one for the time, and tells it how far its
clock is ahead.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import math
import queue
import re
import secrets
import shutil
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from g7_openarm_config import cameras as layout

from .cameras import NAMES, PREVIEW_HZ, PREVIEWS, SPARES, Cameras, picture, store, watched

PORT = 8766
VERSION = "2"  # of what the two computers say to each other
HEADER = "X-G7-Cameras"  # a web page that somebody has open cannot send it
SERVED = PREVIEWS.with_name(f"{PREVIEWS.name}-served")
ASK_S = 0.25
LEASE_S = 15.0  # without a word from the console the trial ends and the cameras are closed
ALONE_S = 30.0
ANSWER_S = 2.0
START_AGAIN_S = 15.0
LOOK_S = 2.0  # how often the videos that wait are asked for
# Bytes a second. The cable between the lab's computers carries 100 Mbit/s = 12.5e6.
PICTURE_RATE, VIDEO_RATE = 2_000_000, 5_000_000
CHUNK = 1 << 16
DONE, COPIED = "done.json", "copied"
TRIAL, FILE = r"[\w-]{1,80}", r"\w{1,20}\.(?:mp4|csv)"
SO_MAX_PACING_RATE = 47  # linux/socket.h, not in Python's socket module
BULK = 2  # linux/pkt_sched.h TC_PRIO_BULK: sent when nothing else waits
SILENT = "cannot reach the camera program at {address}: {why}"
STARTING = "starting the camera program"
UNSENT = "the choice did not reach the other computer"
SPARE_EVERY = 5  # pictures of a camera that has no place: they are only to tell it from others


# ------------------------------------------------------------- where the cameras are


class Service:
    """Lends the cameras to one console at a time. Without one they are closed, so that HoMMI or
    the policy can have them."""

    def __init__(
        self,
        make: Callable[[Callable[[], float], Callable[[Path, dict[str, Any]], None]], Cameras],
        out: Path,
        address: str,
        port: int = PORT,
        previews: Path = SERVED,
        once: bool = False,
    ) -> None:
        """``make``: opens the cameras. ``once``: ends when no console has come for a while."""
        self._make, self._out, self._previews, self._once = make, out, previews, once
        self._lock = threading.Lock()
        self._holder: str | None = None
        self._heard = -math.inf
        self._came = threading.Event()
        self._ahead: float | None = None
        self._lines: queue.Queue[str | None] | None = None  # to the cameras while they are open
        self._want: str | None = None
        self._last: dict[str, Any] | None = None
        self._server = ThreadingHTTPServer((address, port), _handler(self))
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    # ------------------------------------------------------- what the console asks

    def ask(self, asked: dict[str, Any], heard: float) -> dict[str, Any]:
        """Called four times a second. ``trial`` is what is to be recorded now, so an answer that
        got lost, or a console that starts again, changes nothing."""
        who, trial, ahead = asked.get("who"), asked.get("trial"), asked.get("ahead")
        if not isinstance(who, str) or not who:
            raise ValueError("who asks?")
        if trial is not None and not re.fullmatch(TRIAL, str(trial)):
            raise ValueError(f"not a name for a recording: {trial!r}")
        with self._lock:
            if self._holder not in (None, who) and self._held():
                return {"version": VERSION, "busy": True, "heard": heard, "sent": time.time()}
            if asked.get("bye"):
                self._holder, self._heard = None, -math.inf
                return {"version": VERSION}
            self._holder, self._heard = who, time.monotonic()
            if isinstance(ahead, int | float) and math.isfinite(ahead):
                self._ahead = float(ahead)
            if self._lines is not None and self._ahead is not None and trial != self._want:
                self._want = trial
                if trial is None:
                    self._lines.put("stop")
                elif not (self._out / trial).exists():  # else its video has ended already
                    self._lines.put(f"start {trial}")
            opened, last = self._lines is not None, self._last
        self._came.set()
        status = self._read_status() if opened else None
        answer = {"version": VERSION, "heard": heard, "last": last, "status": status}
        return answer | {"sent": time.time()}

    def tell(self, asked: dict[str, Any]) -> None:
        """What the page says about which camera is where, see Cameras.run."""
        line = asked["line"]
        if line.partition(" ")[0] not in ("look", "layout") or "\n" in line:
            raise ValueError(f"not for the cameras: {line!r}")
        with self._lock:
            if self._holder != asked.get("who") or self._lines is None:
                raise ValueError("the cameras are not open for this console")
            self._lines.put(line)

    def _read_status(self) -> dict[str, Any] | None:
        try:
            status = json.loads((self._previews / "status.json").read_text())
        except (OSError, ValueError):
            return None
        return status | {"age": time.time() - status.pop("updated")}

    def _held(self) -> bool:
        return time.monotonic() - self._heard < LEASE_S

    def picture(self, name: str) -> bytes | None:
        return picture(name, self._previews)

    def waiting(self) -> list[dict[str, Any]]:
        """The trials whose videos have not been copied, oldest first."""
        done = [d for d in self._out.glob(f"*/{DONE}") if not (d.parent / COPIED).exists()]
        done.sort(key=lambda path: path.stat().st_mtime)
        return [
            {
                "trial": path.parent.name,
                "files": {
                    file.name: file.stat().st_size
                    for file in sorted(path.parent.iterdir())
                    if re.fullmatch(FILE, file.name)
                },
            }
            for path in done
        ]

    def file(self, trial: str, name: str) -> Path | None:
        if not re.fullmatch(TRIAL, trial) or not re.fullmatch(FILE, name):
            return None
        path = self._out / trial / name
        return path if path.is_file() and (path.parent / DONE).exists() else None

    def copied(self, trial: str) -> None:
        """They stay on this disk, and are not offered again."""
        if re.fullmatch(TRIAL, trial) and (self._out / trial / DONE).exists():
            (self._out / trial / COPIED).touch()
            print(f"{trial}: copied to the console's computer", flush=True)

    # ------------------------------------------------------------------ the cameras

    def run(self) -> None:
        """Until interrupted, or with ``once`` until nobody asks any more."""
        while self._came.wait(ALONE_S if self._once else None):
            self._came.clear()
            with self._lock:
                if not self._held():
                    continue
                self._lines, self._want = queue.Queue(), None
                lines = self._lines
            print("a console is connected: opening the cameras", flush=True)
            cameras = self._make(lambda: self._ahead or 0.0, self._finished)
            threading.Thread(target=self._watch, args=(lines,), daemon=True).start()
            try:
                cameras.run(lines)
            finally:
                cameras.close()
            print("no console: the cameras are closed", flush=True)

    def _watch(self, lines: queue.Queue[str | None]) -> None:
        while True:
            time.sleep(0.2)
            with self._lock:
                if not self._held():
                    self._lines = None  # from now on nothing is asked of these cameras
                    break
        lines.put("stop")
        lines.put(None)

    def _finished(self, folder: Path, last: dict[str, Any]) -> None:
        store(folder / DONE, json.dumps(last).encode())
        with self._lock:
            self._last = last

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _handler(service: Service) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True
        timeout = 60.0

        def do_POST(self) -> None:
            heard, size = time.time(), self.headers.get("Content-Length", "")
            if not self._allowed() or not size.isdigit() or int(size) > 4096:
                self.close_connection = True
                self._send(HTTPStatus.BAD_REQUEST, b"")
                return
            try:
                asked = json.loads(self.rfile.read(int(size)))
                if self.path == "/ask":
                    self._json(service.ask(asked, heard))
                elif self.path == "/tell":
                    service.tell(asked)
                    self._json({})
                elif self.path == "/copied":
                    service.copied(str(asked["trial"]))
                    self._json({})
                else:
                    self._send(HTTPStatus.NOT_FOUND, b"")
            except (ValueError, KeyError, AttributeError, TypeError) as e:
                self._send(HTTPStatus.BAD_REQUEST, str(e).encode())

        def do_GET(self) -> None:
            if not self._allowed():
                self._send(HTTPStatus.BAD_REQUEST, b"")
                return
            url = urlsplit(self.path)
            match url.path.split("/")[1:]:
                case ["picture", name] if data := service.picture(name):
                    self._pace(PICTURE_RATE)
                    self._send(HTTPStatus.OK, data)
                case ["waiting"]:
                    self._json(service.waiting())
                case ["plugged"]:
                    try:
                        lines = layout.table(layout.load(), layout.plugged())
                    except (ValueError, RuntimeError) as e:
                        lines = [str(e)]
                    self._json(lines)
                case ["sum", trial, name] if path := service.file(trial, name):
                    with path.open("rb") as f:
                        self._json(hashlib.file_digest(f, "sha256").hexdigest())
                case ["video", trial, name] if path := service.file(trial, name):
                    self._file(path, parse_qs(url.query).get("from", ["0"])[0])
                case _:
                    self._send(HTTPStatus.NOT_FOUND, b"")

        def _allowed(self) -> bool:
            return self.headers.get(HEADER) is not None

        def _file(self, path: Path, start: str) -> None:
            self._pace(VIDEO_RATE)
            with path.open("rb") as f:
                left = path.stat().st_size - f.seek(int(start) if start.isdigit() else 0)
                self._send(HTTPStatus.OK, b"", max(left, 0))
                while left > 0 and (data := f.read(min(CHUNK, left))):
                    self.wfile.write(data)
                    left -= len(data)

        def _pace(self, rate: int) -> None:
            """Never faster than this, and behind the arms' packets where they queue."""
            for option, value in ((SO_MAX_PACING_RATE, rate), (socket.SO_PRIORITY, BULK)):
                with contextlib.suppress(OSError):
                    self.connection.setsockopt(socket.SOL_SOCKET, option, value)

        def _json(self, data: Any) -> None:
            self._send(HTTPStatus.OK, json.dumps(data).encode())

        def _send(self, code: HTTPStatus, body: bytes, size: int | None = None) -> None:
            # In one piece: a second small packet would wait for the answer to the first.
            size = len(body) if size is None else size
            head = f"HTTP/1.1 {code.value} {code.phrase}\r\nContent-Length: {size}\r\n"
            head += "Connection: close\r\n" if self.close_connection else ""
            self.wfile.write(head.encode() + b"\r\n" + body)

        def handle(self) -> None:
            with contextlib.suppress(OSError):  # the other computer has gone
                super().handle()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


# -------------------------------------------------------------- where the console is


class Refused(RuntimeError):
    """The other computer answers, but not with what was asked for."""


class OtherVersion(Refused):
    """Older or newer than this program."""


class Line:
    """A connection to the service, made again when it broke."""

    def __init__(self, address: str, port: int) -> None:
        self._address, self._port = address, port
        self._http: http.client.HTTPConnection | None = None

    def ask(self, method: str, path: str, asked: Any = None) -> http.client.HTTPResponse:
        """The answer, unread. Raises OSError when there is none, Refused when it is a no."""
        body = None if asked is None else json.dumps(asked)
        try:
            if self._http is None:
                self._http = http.client.HTTPConnection(self._address, self._port, timeout=ANSWER_S)
            self._http.request(method, path, body, {HEADER: VERSION})
            answer = self._http.getresponse()
        except (OSError, http.client.HTTPException) as e:
            self.close()
            raise OSError(str(e) or type(e).__name__) from e
        if answer.status != HTTPStatus.OK:
            raise Refused(answer.read().decode(errors="replace") or answer.reason)
        return answer

    def get(self, path: str) -> bytes:
        answer = self.ask("GET", path)
        try:
            return answer.read()
        except (OSError, http.client.HTTPException) as e:
            self.close()
            raise OSError(str(e)) from e

    def post(self, path: str, asked: Any) -> Any:
        return json.loads(self.ask("POST", path, asked).read())

    def close(self) -> None:
        if self._http:
            self._http.close()
        self._http = None


class OtherClock:
    """How far another computer's clock is ahead of this one's, from questions and answers.

    The answer that came back fastest says it best: at most half of its way is the error. Both
    clocks are being corrected by their time servers, so old answers do not count."""

    KEEP_S = 5.0
    SLACK_S = 0.0005

    def __init__(self) -> None:
        self._answers: deque[tuple[float, float, float]] = deque()  # when, way, ahead

    def add(self, asked: float, heard: float, sent: float, back: float) -> None:
        way = (back - asked) - (sent - heard)
        ahead = ((heard - asked) + (sent - back)) / 2.0
        # Two answers that cannot both be true: one of the clocks was set in between.
        agree = [a for a in self._answers if abs(a[2] - ahead) < (a[1] + way) / 2.0 + self.SLACK_S]
        self._answers = deque([*agree, (back, way, ahead)])
        while back - self._answers[0][0] > self.KEEP_S:
            self._answers.popleft()

    @property
    def settled(self) -> bool:
        return len(self._answers) > 5

    def best(self) -> tuple[float, float] | None:
        """(ahead, way) [s], None before the first answer."""
        if not self._answers:
            return None
        _, way, ahead = min(self._answers, key=lambda answer: answer[1])
        return ahead, way


class Remote:
    """Stands in for Cameras: the same commands, and the same files in ``previews``."""

    def __init__(
        self,
        address: str,
        out: Path,
        port: int = PORT,
        previews: Path = PREVIEWS,
        start_there: Callable[[], str] | None = None,
    ) -> None:
        """``start_there``: starts the program on the other computer; says why it could not."""
        self._address, self._port, self._out, self._previews = address, port, out, previews
        self._start_there, self._started = start_there, -math.inf
        self._who, self._want = secrets.token_hex(8), None
        self.clock = OtherClock()
        self._heard = time.monotonic()
        self._status: dict[str, Any] = {"cameras": {}}
        self._last: dict[str, Any] | None = None
        self._problem = self._cannot = ""
        self._told: str | None = None
        self._say: queue.Queue[str] = queue.Queue()  # to the cameras there
        self._unsent = ""
        self.copying = Copying(Line(address, port), out, self._may_copy)
        self._stop, self._wake = threading.Event(), threading.Event()
        previews.mkdir(mode=0o700, parents=True, exist_ok=True)
        for old in previews.glob("*.jpg"):
            old.unlink()

    def run(self, lines: queue.Queue[str | None]) -> None:
        """Until the input ends."""
        threads = [
            threading.Thread(target=work, daemon=True)
            for work in (self._talk, self._look, lambda: self.copying.run(self._stop))
        ]
        for thread in threads:
            thread.start()
        try:
            while (line := lines.get()) is not None:
                word, _, trial = line.partition(" ")
                if word == "start" and re.fullmatch(TRIAL, trial):
                    self._want = trial
                elif word == "stop":
                    self._want = None
                elif word in ("look", "layout"):
                    self._say.put(line)
                self._wake.set()
        finally:
            self._want = None
            self._stop.set()
            self._wake.set()
            for thread in threads:
                thread.join(2 * ANSWER_S)
            for path in self._previews.glob("*"):
                path.unlink(missing_ok=True)

    def _may_copy(self) -> bool:
        return self._want is None and not self._problem and self.clock.settled

    # -------------------------------------------------------- what the cameras do

    def _talk(self) -> None:
        line = Line(self._address, self._port)
        while not self._stop.is_set():
            try:
                self._ask(line)
                self._heard, self._problem = time.monotonic(), self._status.get("problem", "")
            except OtherVersion as e:
                self._silent(e)
                self._tell()
                # Left alone it ends, if the page has started it, and then the new one starts.
                with contextlib.suppress(OSError, Refused, ValueError):
                    line.post("/ask", {"who": self._who, "trial": None, "bye": True})
                self._stop.wait(ALONE_S + 5.0)
                continue
            except (OSError, Refused, ValueError, KeyError) as e:
                self._silent(e)
            self._pass_on(line)
            self._tell()
            # A trial may begin at once: until its clock is known the other computer is asked often.
            self._wake.wait(ASK_S if self.clock.settled or self._problem else 0.02)
            self._wake.clear()
        with contextlib.suppress(OSError, Refused, ValueError):
            line.post("/ask", {"who": self._who, "trial": None, "bye": True})
        line.close()

    def _pass_on(self, line: Line) -> None:
        """Not kept for later: by then the person may have seen that nothing happened."""
        while not self._say.empty():
            said = self._say.get()
            try:
                line.post("/tell", {"who": self._who, "line": said})
                lost = False
            except (OSError, Refused, ValueError):
                lost = True
            if said != "look":
                self._unsent = UNSENT if lost else ""

    def _ask(self, line: Line) -> None:
        best = self.clock.best()
        asked = {"who": self._who, "trial": self._want, "ahead": best and best[0]}
        sent = time.time()
        answer = line.post("/ask", asked)
        back = time.time()
        if answer.get("version") != VERSION:
            raise OtherVersion("it is another version: update both computers and start it again")
        if answer.get("busy"):
            raise Refused("another console uses the cameras")
        self.clock.add(sent, answer["heard"], answer["sent"], back)
        self._status = answer["status"] or {"cameras": {}, "age": 0.0}
        self._last = self._status.get("last") or answer["last"]

    def _silent(self, why: Exception) -> None:
        if isinstance(why, OSError) and time.monotonic() - self._heard < ANSWER_S:
            return  # one lost answer is no news
        refused = isinstance(why, Refused)
        text = str(why) if refused else SILENT.format(address=self._address, why=why)
        if self._start_there and isinstance(why, OSError):
            if time.monotonic() - self._started > START_AGAIN_S:
                self._started = time.monotonic()
                print(f"starting the camera program on {self._address}", flush=True)
                self._cannot = self._start_there()
            text = f"cannot start it there: {self._cannot}" if self._cannot else STARTING
        self._status, self._problem = {"cameras": {}, "age": 0.0}, text

    def _tell(self) -> None:
        """The console reads this as if the cameras were here."""
        if self._problem != self._told:
            self._told = self._problem
            print(self._problem or f"connected to {self._address}", flush=True)
        status = dict(self._status)
        best = self.clock.best()
        status |= {
            "updated": time.time() - status.pop("age", 0.0),
            "last": self._last,
            "problem": self._problem,
            "address": self._address,
            "clock": best and [round(1e3 * value, 2) for value in best],
            "copying": self.copying.state(),
        }
        if self._unsent and status.get("setup"):
            status["setup"] = status["setup"] | {"error": self._unsent}
        store(self._previews / "status.json", json.dumps(status).encode())

    def _look(self) -> None:
        line, due, rounds = Line(self._address, self._port), time.monotonic(), 0
        while not self._stop.is_set():
            cameras = (self._status["cameras"] or {}) | (self._status.get("spares") or {})
            rounds += 1
            names = (*NAMES, *(SPARES if rounds % SPARE_EVERY == 0 else ()))
            # Nothing goes over the cable that nobody looks at.
            for name in names if watched(self._previews) else ():
                path = self._previews / f"{name}.jpg"
                if cameras.get(name, {}).get("state") != "ok":
                    path.unlink(missing_ok=True)
                    continue
                with contextlib.suppress(OSError, Refused):
                    store(path, line.get(f"/picture/{name}"))
            due = max(due + 1.0 / PREVIEW_HZ, time.monotonic())
            self._stop.wait(due - time.monotonic())
        line.close()


class Copying:
    """Brings the videos over, one after the other, while ``may`` says so."""

    def __init__(self, line: Line, out: Path, may: Callable[[], bool]) -> None:
        self._line, self._out, self._may = line, out, may
        self._left: dict[str, int] = {}  # bytes by trial
        self._error = ""

    def state(self) -> dict[str, Any] | None:
        """None when everything is here."""
        left = dict(self._left)
        if not left:
            return None
        return {"trials": list(left), "mb": round(sum(left.values()) / 1e6, 1), "on": self._may()}

    def run(self, stop: threading.Event) -> None:
        while not stop.is_set():
            if self._may():
                try:
                    self.round(stop)
                    self._error = ""
                except (OSError, Refused, ValueError) as e:
                    if str(e) != self._error:
                        self._error = str(e)
                        print(f"copying videos: {e}", flush=True)
            stop.wait(LOOK_S)

    def round(self, stop: threading.Event | None = None) -> int:
        """Copies what waits. Returns how many trials were completed."""
        waiting = json.loads(self._line.get("/waiting"))
        self._left = {one["trial"]: sum(one["files"].values()) for one in waiting}
        done = 0
        for one in waiting:
            if not self._trial(one["trial"], one["files"], stop):
                break
            self._left.pop(one["trial"])
            done += 1
        return done

    def _trial(self, trial: str, files: dict[str, int], stop: threading.Event | None) -> bool:
        if not re.fullmatch(TRIAL, trial) or not all(re.fullmatch(FILE, name) for name in files):
            raise ValueError(f"odd names: {trial}, {', '.join(files)}")
        folder = self._out / ".coming" / trial
        folder.mkdir(parents=True, exist_ok=True)
        for name, size in files.items():
            if not self._file(trial, name, size, folder / name, stop):
                return False
        # The person may have thrown the trial away meanwhile.
        thrown = (self._out.parent / "discarded" / f"{trial}.npz").exists()
        goal = self._out / ("discarded" if thrown else ".") / trial
        goal.mkdir(parents=True, exist_ok=True)
        for name in files:
            shutil.move(folder / name, goal / name)
        folder.rmdir()
        self._line.post("/copied", {"trial": trial})
        print(f"{trial}: {len(files)} files copied to {goal}", flush=True)
        return True

    def _file(
        self, trial: str, name: str, size: int, goal: Path, stop: threading.Event | None
    ) -> bool:
        """Goes on where it was interrupted. False when it has to wait again."""
        have = goal.stat().st_size if goal.exists() else 0
        if have > size:
            goal.unlink()
            have = 0
        self._left[trial] -= have
        where = f"{quote(trial)}/{quote(name)}"
        if have < size or not goal.exists():
            answer = self._line.ask("GET", f"/video/{where}?from={have}")
            with goal.open("ab") as f:
                while data := answer.read(CHUNK):
                    f.write(data)
                    self._left[trial] -= len(data)
                    if not self._may() or (stop and stop.is_set()):
                        self._line.close()
                        return False
            if goal.stat().st_size < size:
                raise OSError(f"{trial}/{name} was interrupted, it goes on from there")
        with goal.open("rb") as f:
            same = hashlib.file_digest(f, "sha256").hexdigest()
        if json.loads(self._line.get(f"/sum/{where}")) != same:
            goal.unlink()
            raise OSError(f"{trial}/{name} arrived damaged, it is copied again")
        return True


def reachable(address: str, port: int = PORT) -> bool:
    """Whether a camera program answers there."""
    try:
        Line(address, port).get("/waiting")
    except (OSError, Refused):
        return False
    return True
