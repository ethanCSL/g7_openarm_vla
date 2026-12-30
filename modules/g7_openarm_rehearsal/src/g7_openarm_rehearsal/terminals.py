"""Terminals and the console's page, as the person in the lab would use them, for chain.py."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any


class Failed(RuntimeError):
    """A step of the rehearsal did not do what the lab's instructions say it does."""


def wait_for(what: str, seconds: float, ready: Callable[[], Any], step: float = 0.2) -> Any:
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if found := ready():
            return found
        time.sleep(step)
    raise Failed(f"{what}: not within {seconds:.0f} s")


class Terminal:
    """One command in a terminal of its own."""

    def __init__(self, name: str, command: list[str], folder: Path, env: dict[str, str]) -> None:
        self.name, self.lines = name, []
        logs = folder / "logs" / "rehearsal"
        logs.mkdir(parents=True, exist_ok=True)
        self._log = (logs / f"{name}.log").open("w", buffering=1)
        if command[0].endswith(".py"):
            command = [sys.executable, "-u", *command]
        self.process = subprocess.Popen(
            command,
            cwd=folder,
            env=env | {"PYTHONUNBUFFERED": "1"},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.process.stdout
        rest = ""
        while chunk := os.read(self.process.stdout.fileno(), 4096):
            rest += chunk.decode(errors="replace")
            *lines, rest = re.split(r"[\r\n]+", rest)
            self.lines += lines
            self._log.write("".join(f"{line}\n" for line in lines))
        if rest:
            self.lines.append(rest)
            self._log.write(rest + "\n")

    def say(self, line: str) -> None:
        assert self.process.stdin
        try:
            self.process.stdin.write(f"{line}\n".encode())
            self.process.stdin.flush()
        except OSError as e:
            raise Failed(f"{self.name} has ended: {' / '.join(self.lines[-2:])}") from e

    def find(self, pattern: str, since: int = 0) -> re.Match | None:
        return next((m for line in self.lines[since:] if (m := re.search(pattern, line))), None)

    def expect(self, pattern: str, seconds: float, since: int = 0) -> re.Match:
        def look() -> re.Match | None:
            found = self.find(pattern, since)
            if not found and self.process.poll() is not None:
                time.sleep(0.3)
                if not (found := self.find(pattern, since)):
                    tail = " / ".join(self.lines[-3:])
                    raise Failed(f"{self.name} ended with code {self.process.returncode}: {tail}")
            return found

        return wait_for(f"{self.name}: {pattern!r}", seconds, look)

    def finish(self, seconds: float) -> int:
        try:
            code = self.process.wait(seconds)
        except subprocess.TimeoutExpired as e:
            raise Failed(f"{self.name} still runs after {seconds:.0f} s") from e
        time.sleep(0.2)
        return code

    def stop(self, number: int = signal.SIGINT, seconds: float = 20.0) -> None:
        """Ctrl+C, and the hard way for what is left."""
        for one, wait in ((number, seconds), (signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
            if self.process.poll() is not None:
                break
            try:
                # Ctrl+C reaches every program of the terminal.
                os.killpg(self.process.pid, one)
                self.process.wait(wait)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                continue


class Page:
    """The console's page: what it shows, and its buttons."""

    def __init__(self, address: str, key: str) -> None:
        self._address, self._key = address.rstrip("/"), key
        self.console: dict[str, Any] = {}
        self.snap: dict[str, Any] = {}
        self.hello: dict[str, Any] = {}
        threading.Thread(target=self._listen, daemon=True).start()
        wait_for("the page", 15.0, lambda: self.console and self.snap)

    def _listen(self) -> None:
        while True:
            try:
                with urllib.request.urlopen(f"{self._address}/events", timeout=10) as stream:
                    event = ""
                    for raw in stream:
                        line = raw.decode().strip()
                        if line.startswith("event: "):
                            event = line[7:]
                        elif line.startswith("data: "):
                            data = json.loads(line[6:])
                            if event == "snaps":
                                self.snap = data[-1]
                            else:
                                setattr(self, event, data)
            except OSError:
                time.sleep(0.5)

    def do(self, action: str, **more: Any) -> str:
        """Press a button. What the page says against it, "" when nothing."""
        request = urllib.request.Request(
            f"{self._address}/do",
            json.dumps({"action": action, **more}).encode(),
            {"X-Console-Key": self._key, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                return json.loads(answer.read())["problem"]
        except urllib.error.HTTPError as e:
            return json.loads(e.read())["problem"]

    def keys(self, **asked: Any) -> dict[str, Any]:
        """Which keys are held to drive the base, as the page says many times a second."""
        request = urllib.request.Request(
            f"{self._address}/keys", json.dumps(asked).encode(), {"X-Console-Key": self._key}
        )
        with urllib.request.urlopen(request, timeout=5) as answer:
            return json.loads(answer.read())

    def must(self, action: str, **more: Any) -> None:
        if problem := self.do(action, **more):
            raise Failed(f"the page refuses {action} {more}: {problem}")

    def program(self, name: str) -> dict[str, Any]:
        return self.console["programs"][name]

    def output(self, name: str) -> list[str]:
        with urllib.request.urlopen(f"{self._address}/output/{name}", timeout=10) as answer:
            return json.loads(answer.read())
