"""Records trials of any task: the arms, their commands, and every rigid body in Motive.

One .npz per trial, in the format of g7_openarm_contact/recording.py. This only listens.
The console starts it and writes the commands; at a terminal, Enter starts and stops.

    start {"trial": "pour-0007", "task": "pour the cup", "note": "", "need": ["cup"]}
    stop
    q

``need`` names the rigid bodies the recording is useless without: it does not start while
one is not tracked. The others are recorded all the same. A closed input saves and quits.

What it does is told in a small file that the console reads. The two are separate programs,
so nothing the console does can delay or lose a recording.
"""

from __future__ import annotations

import contextlib
import json
import re
import select
import shutil
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from g7_openarm_contact import calibrations
from g7_openarm_contact.config import ContactConfig
from g7_openarm_contact.recorder import inspect
from g7_openarm_contact.recording import RawRecording
from g7_openarm_contact.sync import estimate_delay
from g7_openarm_optitrack.kinematics import TcpKinematics

from .sources import ROLES, Streams

STALE_S = 3.0  # the recorder writes twice a second; older than this, it is gone
SAVING_S = 60.0  # ... but not while it packs and checks a long recording
SETTINGS = {"trial": str, "task": str, "note": str, "need": list}


class Status:
    """The small file. A full or read-only disk is ignored here: saving the recording itself
    will complain."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._data: dict[str, Any] = {"count": 0, "trial": None, "refused": None, "last": None}

    def write(self, state: str, **more: Any) -> None:
        self._data |= {"state": state, "updated": time.time(), **more}
        partial = self._path.with_name(f".{self._path.name}.partial")
        with contextlib.suppress(OSError):
            self._path.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text(json.dumps(self._data))
            partial.replace(self._path)

    def saved(self, file: str | None, seconds: float, checks: list[str]) -> None:
        last = {"file": file, "trial": self._data["trial"], "seconds": round(seconds, 1)}
        self.write("ready", count=self._data["count"] + bool(file), last=last | {"checks": checks})


def read_status(path: Path) -> dict[str, Any] | None:
    """What the recorder does, None when none is running."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    limit = SAVING_S if data.get("state") == "saving" else STALE_S
    if data.get("state") == "closed" or time.time() - data.get("updated", 0.0) > limit:
        return None
    return data


def slug(task: str) -> str:
    """A task as the beginning of a file name."""
    return re.sub(r"[^\w]+", "-", task).strip("-")[:40] or "trial"


def check(rec: RawRecording, need: list[str], cfg: ContactConfig) -> list[str]:
    """What a recording tells right away, problems first, while it can still be repeated."""
    lines = [f"WARNING {text}" for text in inspect(rec, cfg, True, True, need)]
    delay = estimate_delay(rec, TcpKinematics(), cfg.clean, cfg.sync)
    if delay and delay.std <= cfg.sync.max_delay_std:  # the hands turned enough to tell
        lines.append(delay.describe())
    return lines


def _typed(timeout: float) -> str | None:
    """A line of input, None when none came in time."""
    if not select.select([sys.stdin], [], [], timeout)[0]:
        return None
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    return line.strip()


def _settings(text: str) -> dict[str, Any]:
    asked = json.loads(text) if text else {}
    if not isinstance(asked, dict) or any(
        not isinstance(value, SETTINGS.get(key, ())) for key, value in asked.items()
    ):
        raise ValueError(f"unknown settings in {text!r}")
    if not re.fullmatch(r"[\w-]{1,80}", asked.get("trial", "trial")):
        raise ValueError(f"not a name for a recording: {asked['trial']!r}")
    return asked


def _show(text: str) -> None:
    width = shutil.get_terminal_size().columns - 1
    print(f"\r{text[:width]:<{width}}", end="", flush=True)


class Recorder:
    def __init__(
        self, streams: Streams, cfg: ContactConfig, out: Path, status: Status, task: str = ""
    ) -> None:
        self._streams, self._cfg, self._out, self._status = streams, cfg, out, status
        self._defaults = {"task": task, "note": ""}
        self._running: dict[str, Any] | None = None

    def _missing(self, need: list[str] | None = None) -> dict[str, str]:
        """Without ``need``, every rigid body that Motive streams counts."""
        problems = self._streams.status()
        names = problems if need is None else ["state", "cmd", *need]
        wrong = {name: problems.get(name, "nothing arrives") for name in names}
        return {name: why for name, why in wrong.items() if why}

    def start(self, asked: dict[str, Any]) -> None:
        settings: dict[str, Any] = self._defaults | asked
        now = time.strftime("%Y%m%d-%H%M%S")
        trial = settings.get("trial") or f"{slug(settings['task'])}-{now}"
        need = settings.get("need")
        if missing := self._missing(need):
            print("not started, " + "; ".join(f"{k}: {why}" for k, why in missing.items()))
            self._status.write("ready", refused={"trial": trial, "missing": missing})
            return
        need = [*ROLES, *self._streams.objects()] if need is None else need
        self._running = settings | {"trial": trial, "need": need}
        self._streams.start()
        self._status.write("recording", trial=trial, refused=None)

    def stop(self) -> None:
        assert self._running is not None
        running, self._running = self._running, None
        seconds = self._streams.seconds()
        self._status.write("saving")
        meta = running | {"seconds": round(seconds, 2), "bodies": dict(self._streams.bodies)}
        meta["calibration"] = calibrations.keep()
        rec = self._streams.stop(meta)
        if rec.state is None:
            print("\nnot saved: nothing came from the arms")
            self._status.saved(None, seconds, ["not saved: nothing came from the arms"])
            return
        path = self._out / f"{rec.trial}.npz"
        rec.save(path)
        print(f"\nsaved {seconds:.1f} s: {path}")
        checks = check(rec, running["need"], self._cfg)
        print("\n".join(f"  {line}" for line in checks))
        self._status.saved(path.name, seconds, checks)

    def run(self, typed: Callable[[float], str | None] = _typed) -> None:
        try:
            while True:
                self._streams.look()
                state = "recording" if self._running else "ready"
                seconds = round(self._streams.seconds(), 1)
                bodies = list(self._streams.bodies)
                self._status.write(state, bodies=bodies, missing=self._missing(), seconds=seconds)
                begin = f"RECORDING {seconds:5.1f} s  " if self._running else ""
                _show(begin + self._streams.status_line())
                line = typed(0.5)
                if line is None:
                    continue
                word, _, rest = line.partition(" ")
                if self._running:
                    if word != "start":  # a click that came twice must not end it
                        self.stop()
                elif word == "q":
                    return
                elif word in ("", "start"):
                    try:
                        self.start(_settings(rest))
                    except ValueError as e:
                        print(f"not understood: {e}")
                elif word != "stop":
                    print("Enter: start or stop   q: quit")
        except (KeyboardInterrupt, EOFError):
            pass
        finally:
            if self._running:
                self.stop()
            self._status.write("closed")


def record(streams: Streams, cfg: ContactConfig, out: Path, status: Path, task: str) -> None:
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    print(streams.describe())
    print("and every other rigid body that Motive streams")
    print("Enter: start or stop   q: quit")
    try:
        Recorder(streams, cfg, out, Status(status), task).run()
    finally:
        streams.close()
