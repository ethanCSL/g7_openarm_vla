"""What the page may do: start and stop programs, collect trials, calibrate, drive the base.

Every request names one of the actions below. The person who opened the page with the key
that `task_monitor.py console` prints can act; anybody else can only watch.
"""

# ruff: noqa: RUF001 (the page is in Chinese)
from __future__ import annotations

import contextlib
import hmac
import json
import secrets
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from g7_openarm_config import cameras as layout

from . import cameras
from .bodies import Bodies
from .calibrate import Calibrator
from .drive import Driver
from .programs import ProgramError, Programs
from .recorder import read_status
from .session import IDLE, Session, SessionError, Trials, check_text
from .settings import ConsoleSettings

READY_S = 10.0  # the recorder hears every stream within this after it starts


class Console:
    def __init__(
        self,
        settings: ConsoleSettings,
        programs: Programs,
        recordings: Path,
        recorder_file: Path,
        previews: Path = cameras.PREVIEWS,
        calibrator: Calibrator | None = None,
        bodies: Bodies | None = None,
    ) -> None:
        self.key = secrets.token_urlsafe(16)
        self.programs, self._recorder_file = programs, recorder_file
        self.calibrator, self.driver = calibrator, Driver(programs)
        self.bodies = bodies or Bodies(programs, {})
        self._previews = previews
        self.trials = Trials(recordings / "console", recordings, recordings / "video")
        self._tasks_file = recordings / "console" / "tasks.json"
        self._task = ""
        self._ignored: dict[str, list[str]] = {}  # by task: the bodies it does without
        with contextlib.suppress(OSError, ValueError, KeyError):
            known = json.loads(self._tasks_file.read_text())
            self._task, self._ignored = known["last"], known["ignored"]
        self._bodies: list[str] = []  # as the monitor sees them
        self.session = Session(
            settings.session,
            self.trials,
            lambda line: programs.say("recorder", line),
            lambda line: programs.say("cameras", line),
            lambda: [body for body in self._bodies if self.needs(body)],
        )
        self._lock = threading.RLock()

    def may_act(self, key: str | None) -> bool:
        return hmac.compare_digest((key or "").encode(), self.key.encode())

    def needs(self, body: str) -> bool:
        """A trial needs every rigid body, but for those that the person has excused for this
        task: Motive streams all it knows, also the ones of another task."""
        return body not in self._ignored.get(self._task, [])

    # --------------------------------------------------------------- actions

    def act(self, asked: dict[str, Any]) -> None:
        """Raises SessionError or ProgramError with what to tell the person."""
        action = asked.get("action")
        if action in ("start", "stop"):
            self._program(action, str(asked.get("program")), asked.get("options") or {})
        elif action == "arms":
            self._arms(str(asked.get("command")))
        elif action == "calibrate":
            self._calibrate(str(asked.get("what")), asked)
        elif action == "drive":
            self._drive(str(asked.get("what")), asked)
        elif action == "begin":
            self._begin(asked.get("settings") or {})
        elif action in ("next", "redo", "finish"):
            with self._lock:
                getattr(self.session, action)()
        elif action == "pause":
            with self._lock:
                self.session.pause(bool(asked.get("on")))
        elif action == "task":
            with self._lock:
                if self.session.phase != IDLE:
                    raise SessionError("正在收資料，停止後才能換任務")
                self._choose(check_text("task", asked.get("task")))
        elif action == "cameras":
            self._place(str(asked.get("what")), asked.get("choice"))
        elif action == "bodies":
            self._list(str(asked.get("what")), asked)
        elif action == "need":
            self._excuse(str(asked.get("body")), not asked.get("on"))
        elif action == "keep":
            with self._lock:
                self.session.keep(str(asked.get("trial")), bool(asked.get("kept")))
        else:
            raise SessionError(f"沒有 {action!r} 這個動作")

    def _arms(self, command: str) -> None:
        with self._lock:
            if self.calibrator and self.calibrator.busy:
                if command != "hold":
                    raise SessionError("正在校正，停止後才能用這個指令")
                with contextlib.suppress(SessionError):  # it stands already
                    self.calibrator.pause()
                    return
            if self.driver.busy:
                if command != "hold":
                    raise SessionError("正在控制底盤，結束後才能用這個指令")
                with contextlib.suppress(SessionError):
                    self.driver.hold()
                    return
        self.programs.command_arms(command)

    def _calibrate(self, what: str, asked: dict[str, Any]) -> None:
        if self.calibrator is None:
            raise SessionError("這裡不能校正")
        with self._lock:
            if what == "begin" and self.session.phase != IDLE:
                raise SessionError("正在收資料，停止後才能校正")
            if what == "begin" and self.driver.busy:
                raise SessionError("正在控制底盤，結束後才能校正")
            self.calibrator.act(what, asked)

    def _drive(self, what: str, asked: dict[str, Any]) -> None:
        with self._lock:
            if what == "begin" and self.session.phase != IDLE:
                raise SessionError("正在收資料，停止後才能控制底盤")
            if what == "begin" and self.calibrator and self.calibrator.busy:
                raise SessionError("正在校正，完成或停止後才能控制底盤")
            self.driver.act(what, asked)

    def _list(self, what: str, asked: dict[str, Any]) -> None:
        with self._lock:
            if self.session.phase != IDLE:
                raise SessionError("正在收資料，停止後才能改剛體")
            if self.calibrator and self.calibrator.busy:
                raise SessionError("正在校正，完成或停止後才能改剛體")
            self.bodies.act(what, asked)

    def _place(self, what: str, choice: Any) -> None:
        """Which camera is where. The camera program does it, on the computer that has them."""
        with self._lock:
            if self.session.phase != IDLE:
                raise SessionError("正在收資料，停止後才能設定相機")
        if what == "look":
            if not self.programs.running("cameras"):
                self.programs.start("cameras")
            self.programs.say("cameras", "look")
            return
        if what == "set":
            try:
                layout.choice(choice)
            except ValueError as e:
                raise SessionError(f"這樣的相機設定不能用：{e}") from e
        elif what == "reset":
            choice = None
        else:
            raise SessionError(f"沒有 {what!r} 這個動作")
        self.programs.say("cameras", f"layout {json.dumps(choice)}")

    def _program(self, action: str, name: str, options: dict[str, str]) -> None:
        if not isinstance(options, dict):
            raise ProgramError("選項格式不對")
        if action == "start":
            self.programs.start(name, options)
            return
        with self._lock:
            if name == "recorder" and self.session.phase != IDLE:
                raise ProgramError("正在收資料，請先按停止收資料")
            if name == "arms" and self.driver.busy:
                self.driver.end()
                return
        # Stopping the arms' console takes a while; the page shows "stopping" meanwhile.
        threading.Thread(target=self._stop, args=(name,), daemon=True).start()

    def _excuse(self, body: str, yes: bool) -> None:
        if body not in self._bodies:
            raise SessionError(f"沒有 {body} 這個剛體")
        ignored = {name for name in self._ignored.get(self._task, []) if name != body}
        self._remember(self._task, ignored | {body} if yes else ignored)

    def _choose(self, task: str) -> None:
        """A task that is new begins with what the last one needed."""
        if task != self._task:
            self._remember(task, self._ignored.get(task, self._ignored.get(self._task, [])))

    def _remember(self, task: str, ignored: Iterable[str]) -> None:
        self._task, self._ignored = task, self._ignored | {task: sorted(ignored)}
        known = {"last": task, "ignored": self._ignored}
        with contextlib.suppress(OSError):
            self._tasks_file.parent.mkdir(parents=True, exist_ok=True)
            self._tasks_file.write_text(json.dumps(known, ensure_ascii=False, indent=1))

    def _stop(self, name: str) -> None:
        with contextlib.suppress(ProgramError):  # it was gone already
            self.programs.stop(name)

    def _begin(self, settings: dict[str, Any]) -> None:
        if self.calibrator and self.calibrator.busy:
            raise SessionError("正在校正，完成或停止後才能收資料")
        if self.driver.busy:
            raise SessionError("正在控制底盤，結束後才能收資料")
        if self.bodies.busy:
            raise SessionError("剛體剛改過，程式正在重啟，請稍候")
        if not self.programs.running("recorder"):
            if read_status(self._recorder_file):
                raise ProgramError("錄檔程式是在別的終端機開的，請先關掉它，或在那裡錄")
            self.programs.start("recorder")
            self._wait_for_recorder()
        with self._lock:
            if self.session.phase == IDLE:
                self._choose(check_text("task", settings.get("task", self._task)))
            self.session.begin({"task": self._task} | settings)

    def _wait_for_recorder(self) -> None:
        """Until it runs and hears what the trial needs, or it is clear that it will not."""
        until = time.monotonic() + READY_S
        while time.monotonic() < until and self.programs.running("recorder"):
            status = read_status(self._recorder_file)
            if status and "bodies" in status:
                wanted = {body for body in self._bodies if self.needs(body)}
                missing = {name for name in status["missing"] if self.needs(name)}
                if not missing and wanted <= set(status["bodies"]):
                    return
            time.sleep(0.1)

    # ---------------------------------------------------------------- report

    def step(self, snap: dict[str, Any], hello: Any) -> None:
        """With every report of the monitor."""
        self._bodies = [name for name in snap["streams"] if name not in ("state", "cmd")]
        with self._lock:
            try:
                seen, arms = cameras.read_status(self._previews), self.programs.arms_now()
                self.session.step(snap, hello, seen, arms)
            except ProgramError as e:  # the recorder went away between two trials
                self.session.interrupted(str(e))
            if self.calibrator:
                self.calibrator.step(snap)
            self.driver.step(snap)
            self.bodies.step(self.session.phase == IDLE)

    def state(self) -> dict[str, Any]:
        with self._lock:
            session, trials = self.session.state(), self.trials.list[-200:]
            calibration = self.calibrator.state() if self.calibrator else None
        seen = cameras.read_status(self._previews)
        return {
            "programs": self.programs.state(),
            "session": session,
            "calibration": calibration,
            "drive": self.driver.state(),
            "trials": trials,
            "cameras": seen["cameras"] if seen else None,
            "spares": seen.get("spares") if seen else None,
            "places": seen.get("setup") if seen else None,
            # Where they are on another computer: what is wrong there, and videos on their way.
            "far": {k: seen.get(k) for k in ("problem", "address", "copying")} if seen else None,
            "task": self._task,
            "tasks": [task for task in self._ignored if task],
            "ignored": self._ignored.get(self._task, []),
            "bodies": self.bodies.state(),
            "terminal": self.programs.terminal_commands(),
        }

    def picture(self, name: str) -> bytes | None:
        if name not in cameras.NAMES and name not in cameras.SPARES:
            return None
        try:
            return (self._previews / f"{name}.jpg").read_bytes()
        except OSError:
            return None

    def close(self) -> None:
        """Whatever goes wrong with one of them, the programs are stopped."""
        try:
            with self._lock:
                if self.session.phase != IDLE:
                    with contextlib.suppress(SessionError, ProgramError):  # e.g. no recorder
                        self.session.finish()
                if self.calibrator:
                    self.calibrator.close()
                self.driver.close()
        finally:
            self.programs.close()
