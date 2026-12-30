"""Which rigid bodies OptiTrack's driver sends: chosen on the page, kept in the driver's file.

The driver sends the bodies listed in its parameter file, under the names they have in Motive,
and reads the file and Motive's list only when it starts. So a change is written to the file and
the driver is started again. One that was started in another terminal goes on as it was until
somebody ends it: the person there, or this page when it is asked to.
"""

# ruff: noqa: RUF001 (the page is in Chinese)
from __future__ import annotations

import re
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from g7_openarm_monitor.driver_file import (
    DRIVER,
    parameter_files,
    rigid_bodies,
    value,
    with_only,
    write,
)

from .motive import MotiveError, ask
from .programs import ProgramError, Programs
from .session import SessionError

MOST, LONGEST = 100, 64  # bodies, and characters of a name
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_ ]*")
_UNKNOWN = re.compile(r"Unable to find '([^']*)' on NatNet server")


def topic_of(name: str) -> str:
    """The driver's topic for a body of this name."""
    return name.replace(" ", "_")


def why_not(name: Any) -> str:
    """Why a body cannot have this name: with a topic that ROS 2 refuses, the driver would send
    nothing at all. "" where it can."""
    if not isinstance(name, str) or not name or name != name.strip():
        return "名稱前後不能有空白，也不能空著"
    if len(name) > LONGEST:
        return f"名稱不能超過 {LONGEST} 個字"
    if not _NAME.fullmatch(name):
        return "名稱只能用英文字母、數字和底線，而且不能用數字開頭，請先在 Motive 改名"
    return ""


class Bodies:
    """Stepped with every report of the monitor, like the session of trials."""

    def __init__(
        self,
        programs: Programs,
        roles: Mapping[str, str],
        forget: Callable[[set[str]], None] = lambda topics: None,
    ) -> None:
        """``roles``: base and grippers, and what they are called in Motive; these stay.
        ``forget``: makes the monitor stop waiting for topics that are no longer sent."""
        self._programs, self._roles, self._forget = programs, dict(roles), forget
        self._lock = threading.RLock()
        self._files: list[Path] = []  # the first is the one that the driver reads
        self._read: tuple[float, list[str]] = (0.0, [])
        self._gone: set[str] = set()  # topics, until the driver has stopped sending them
        self._motive: list[str] | None = None
        self._why = ""  # Motive's list is not there
        self._problem = ""  # the driver did not start again
        self._looking = False
        self.busy = False  # a program is being started again

    # ------------------------------------------------------------------ file

    def _find(self) -> list[Path]:
        if not self._files or not self._files[0].exists():
            installed, sources = parameter_files(self._programs.settings.mocap.setup)
            found = sorted(installed, key=lambda p: p.name != f"{DRIVER}_params.yaml") + sources
            same: dict[Path, Path] = {}  # colcon build --symlink-install
            for path in found:
                if path.name == found[0].name:
                    same.setdefault(path.resolve(), path)
            self._files = list(same.values())
        return self._files

    def _listed(self) -> tuple[float, list[str]]:
        """When the file was changed, and the bodies in it."""
        path = self._files[0]
        changed = path.stat().st_mtime
        if changed != self._read[0]:
            self._read = changed, rigid_bodies(path.read_text())
        return self._read

    # --------------------------------------------------------------- actions

    def act(self, what: str, asked: dict[str, Any]) -> None:
        """Raises SessionError or ProgramError with what to tell the person."""
        with self._lock:
            if self.busy:
                raise SessionError("正在重啟 OptiTrack 驅動，請稍候")
            if not self._find():
                raise ProgramError("找不到 OptiTrack 驅動的設定檔，請檢查 console.toml 的 [mocap]")
            if what == "look":
                self._look()
            elif what == "set":
                self._set(asked.get("names"))
            elif what == "restart":
                self._restart()
            else:
                raise SessionError(f"沒有 {what!r} 這個動作")

    def _look(self) -> None:
        if self._looking:
            return
        self._looking = True
        text = self._files[0].read_text()

        def look() -> None:
            names, why = None, ""
            try:
                port = int(value(text, "server_command_port") or 1510)
                server, local = value(text, "server_address"), value(text, "local_address")
                names = ask(server or "", port, local or "")
            except (MotiveError, ValueError) as e:
                why = str(e)
            self._motive, self._why, self._looking = names, why, False

        threading.Thread(target=look, daemon=True).start()

    def _set(self, names: Any) -> None:
        if not isinstance(names, list) or len(names) > MOST:
            raise SessionError(f"剛體最多 {MOST} 個")
        topics: dict[str, str] = {}
        for name in names:
            if why := why_not(name):
                raise SessionError(f"「{name}」不能加入：{why}")
            if other := topics.get(topic_of(name)):
                raise SessionError(f"「{other}」和「{name}」會用同一個名稱送出，請先在 Motive 改名")
            topics[topic_of(name)] = name
        if missing := [name for name in self._roles.values() if name not in names]:
            raise SessionError(f"{missing[0]} 是底座或夾爪的剛體，不能移除")
        _, listed = self._listed()
        if sorted(names) == sorted(listed):
            raise SessionError("剛體沒有改動")
        try:
            for path in reversed(self._files):  # what the driver reads comes last
                write(path, with_only(path.read_text(), names))
        except (OSError, ValueError) as e:
            raise ProgramError(f"設定檔沒有改成：{e}") from e
        self._gone |= {topic_of(name) for name in listed}
        self._gone -= set(topics)
        self._problem = ""
        if self._programs.running("mocap"):
            self._restart()

    def _restart(self) -> None:
        """What runs here is started again; what runs in another terminal is taken over."""
        here = self._programs.running("mocap")
        if not here and not self._programs.outside("mocap"):
            raise ProgramError("OptiTrack 驅動沒有在執行")
        self._problem = ""
        self._again("mocap") if here else self._apart(self._programs.take_over_mocap)

    def _again(self, name: str) -> None:
        def again() -> None:
            self._programs.stop(name)
            self._programs.start(name)

        self._apart(again)

    def _apart(self, work: Callable[[], None]) -> None:
        """In a thread: a program takes seconds to end."""
        self.busy = True

        def run() -> None:
            try:
                work()
            except ProgramError as e:
                self._problem = str(e)
            finally:
                self.busy = False

        threading.Thread(target=run, daemon=True).start()

    # ---------------------------------------------------------------- report

    def _behind(self) -> bool:
        """The driver that runs was started before the file was changed."""
        since = self._programs.since("mocap")
        try:
            # Linux tells the start of a process to about 20 ms; the file is read later than that.
            return since is not None and since + 0.1 < self._listed()[0]
        except OSError:  # the file is gone
            return False

    def step(self, idle: bool) -> None:
        """``idle``: no trials are being collected."""
        with self._lock:
            if not self._gone or not idle or self.busy or self._behind():
                return
            self._forget(self._gone)
            self._gone = set()
            # It has its own list of what it heard, and would miss them in every trial.
            if self._programs.running("recorder"):
                self._again("recorder")

    def state(self) -> dict[str, Any]:
        with self._lock:
            try:
                listed = list(self._listed()[1]) if self._find() else None
                behind = listed is not None and self._behind()
            except OSError:
                listed, behind = None, False
            told = "\n".join(self._programs.output("mocap"))
            here = self._programs.running("mocap")
            unknown = set(_UNKNOWN.findall(told)) if here and not behind else set()
            return {
                "listed": listed,
                "fixed": list(self._roles.values()),
                "motive": self._motive,
                "refused": {n: why for n in self._motive or [] if (why := why_not(n))},
                "why": self._why,
                "looking": self._looking,
                "unknown": [name for name in listed or [] if name in unknown],
                "behind": behind,
                "busy": self.busy,
                "problem": self._problem,
            }
