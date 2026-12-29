"""Calibration from the page: the arms go through the poses, OptiTrack watches, one fit.

    begin -> the arms at a pose, still, captured -> the next pose -> ... -> fit -> look -> use

It replaces three terminals: `real.py` with a `pose next` for every pose, `optitrack.py static
--auto`, and `optitrack.py solve`. The arms' own operator console moves them, as when a person
types there: `home`, `pose N` for the poses of optitrack_poses.toml, which goes slowly and stops
at a joint that is held back, and `pose 0`, back to where `home` ended.
The samples are the ones the page shows, taken still as `static` takes them, and the recording
is kept like one of its.

Two different things come out, and are kept apart (g7_openarm_optitrack/refit.py). Where the
markers sit is what a moved marker changes: it goes into calibration.json, once the person has
looked at it. Joint zeros that are off are in config.toml, on both computers: they are only
told, and written into this computer's file when the person asks for it.
"""

# ruff: noqa: RUF001 (the page is in Chinese)
from __future__ import annotations

import contextlib
import json
import re
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from g7_openarm_contact.recording import RawRecording
from g7_openarm_lowlevel.poses import default_pose_file, load_poses
from g7_openarm_optitrack.calibration import Calibration, CalibrationError
from g7_openarm_optitrack.dataset import CsvLog, Sample, load, new_path
from g7_openarm_optitrack.hardware import (
    command_elsewhere,
    config_offsets,
    corrected,
    this_config,
)
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_optitrack.refit import Refit, moved, refit
from g7_openarm_optitrack.session import StaticSession

from .monitor import LATE_S, LOST
from .programs import ProgramError, Programs
from .session import SessionError
from .sources import LiveSource, ReplaySource

IDLE, PREPARING, MOVING, STILL = "idle", "preparing", "moving", "still"
PAUSED, SOLVING, REVIEW = "paused", "solving", "review"
FEW = 12  # poses that place the markers well enough (0.5 mm) but say nothing of the zeros
ENOUGH = 8  # captured poses that are worth a fit when others were skipped
GOOD_MM = 5.0  # as in lab_check.py: OptiTrack and the joint angles this close are fine
PREPARE_S = 75.0  # the arms' controller loads its model and finds the robot within this
SILENT_S = 10.0  # ... and answers a command within this
HOME_S = 60.0  # `home` does not say that something is in the way: it only never arrives
STEADY_S = 1.0  # as `static --auto`: this long still before a capture
SETTLED_DEG = 0.3  # between two reports: the arms swing a little when their motors take over
UNSTEADY_S = 10.0  # a pose that is not still or not seen after this is left out
SKIPS = 3  # so many in a row are no accident: ask the person
POSE_S = 8.5  # a move and a capture, until this run has shown how long they take
HOLD_S = 0.5  # averaged per capture, as `static`
SAMPLE_HZ = 50.0
LISTEN_S = 1.0
NEAR_S = 0.03  # a stream without a sample this close to the wanted time has a gap there
FRESH_S = 0.6


def samples(rec: RawRecording, arms: tuple[str, ...], at: np.ndarray) -> list[Sample]:
    """The joints and the rigid bodies at each time, left out where one was not there. The
    nearest sample is good enough: only what stands still is used."""
    series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if rec.state is not None:
        series["q"] = (rec.state.t, rec.state.data["q"])
    for role in ("base", *arms):
        if (track := rec.mocap.get(role)) is not None:
            # Motive lost the body: the driver sends zeros or the last pose again.
            seen = np.any(track.pose[:, :3] != 0.0, axis=1)
            seen[1:] &= np.any(track.pose[1:] != track.pose[:-1], axis=1)
            series[role] = (track.t[seen], track.pose[seen])
    if len(series) < 2 + len(arms) or any(len(t) < 2 for t, _ in series.values()):
        return []
    there, values = np.ones(len(at), dtype=bool), {}
    for name, (t, v) in series.items():
        i = np.clip(np.searchsorted(t, at), 1, len(t) - 1)
        i -= at - t[i - 1] < t[i] - at
        there &= np.abs(t[i] - at) <= NEAR_S
        values[name] = v[i]
    half = {"left": slice(0, 7), "right": slice(7, 14)}
    return [
        Sample(
            t=float(at[k]),
            q={arm: values["q"][k, half[arm]] for arm in arms},
            mocap={role: values[role][k] for role in ("base", *arms)},
        )
        for k in np.flatnonzero(there)
    ]


class Captures:
    """The still poses of one run, from the streams that the page already shows."""

    def __init__(
        self, source: LiveSource | ReplaySource, arms: tuple[str, ...], bodies: dict[str, str]
    ) -> None:
        self._source, self.arms = source, arms
        self.log = CsvLog(new_path("static"))
        self.session = StaticSession(TcpKinematics(), arms, self.log, HOLD_S, SAMPLE_HZ, bodies)
        self._until = -np.inf

    def listen(self) -> None:
        now = self._source.now()
        start = max(self._until + 1.0 / SAMPLE_HZ, now - LISTEN_S)
        at = np.arange(start, now - LATE_S, 1.0 / SAMPLE_HZ)
        if len(at):
            self._until = at[-1]
            for sample in samples(self._source.window(now, LISTEN_S + 0.2), self.arms, at):
                self.session.on_sample(sample)

    def still(self) -> bool:
        newest = self.session.latest()
        fresh = newest is not None and self._source.now() - newest.t < FRESH_S
        return fresh and self.session.stillness()[0].ok

    def take(self) -> bool:
        before = len(self.session.captures)
        self.session.capture()
        return len(self.session.captures) > before

    def __len__(self) -> int:
        return len(self.session.captures)

    def base_moved_mm(self) -> float:
        """How far the base's body went during the run. The fit does not mind when the whole
        robot was pushed; a marker plate that came loose looks the same."""
        base = np.stack([c.mocap["base"][:3] for c in self.session.captures])
        return 1000.0 * float(np.linalg.norm(base - base[0], axis=1).max())

    def close(self) -> Path:
        self.log.close()
        if not self.log.rows:
            self.log.path.unlink(missing_ok=True)
        return self.log.path


class Calibrator:
    """Stepped with every report of the monitor, like the session of trials."""

    def __init__(
        self,
        programs: Programs,
        source: LiveSource | ReplaySource,
        arms: tuple[str, ...],
        bodies: dict[str, str],
        file: Path,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """``arms``: those that move. ``bodies``: role -> the name in Motive, for the file.
        ``file``: the calibration in use."""
        self._programs, self._source, self._clock = programs, source, clock
        self._arms, self._bodies, self._file = arms, bodies, file
        self.on_new: Callable[[Calibration], None] = lambda calibration: None
        self.phase = IDLE
        self._message: dict[str, Any] | None = None
        self._streams: dict[str, dict[str, Any]] = {}
        self._captures: Captures | None = None
        self._count = self._target = 0
        self._skipped: list[dict[str, Any]] = []
        self._in_a_row = 0
        self._waiting: list[str] = []
        self._since = self._told = self._began = 0.0
        self._steady: float | None = None
        self._posture: np.ndarray | None = None  # joint angles of the last report [deg]
        self._outcome: Refit | str | None = None
        self._result: dict[str, Any] | None = None
        self._zeros_command = ""
        self._in_use = self._describe_file()
        # How many poses the page may ask for: all, or the first few.
        self._choices: list[int] = []
        with contextlib.suppress(OSError, ValueError):
            count = len(load_poses(default_pose_file()))
            self._choices = [count, FEW] if count > FEW else [count]

    # --------------------------------------------------------------- actions

    @property
    def busy(self) -> bool:
        """The arms are this one's, and nothing else may be asked of them."""
        return self.phase in (PREPARING, MOVING, STILL, PAUSED, SOLVING)

    def act(self, what: str, asked: dict[str, Any]) -> None:
        """Raises SessionError or ProgramError with what to tell the person."""
        if what == "begin":
            self._begin(asked.get("poses"))
        elif what == "pause":
            self.pause()
        elif what == "go":
            self._resume()
        elif what == "stop":
            self._stop()
        elif what in ("accept", "discard", "zeros"):
            if self.phase != REVIEW:
                raise SessionError("現在沒有等你決定的校正結果")
            getattr(self, f"_{what}")()
        else:
            raise SessionError(f"沒有 {what!r} 這個動作")

    def _begin(self, poses: Any) -> None:
        if self.busy:
            raise SessionError("已經在校正了")
        if poses not in self._choices:
            raise SessionError("讀不到姿勢清單 optitrack_poses.toml")
        if self._lost("state"):
            raise SessionError("手臂硬體沒有訊號，請先啟動它（在 Thor 執行 real_robot.py）")
        status = self._programs.arms_now()
        if status and status["mode"] not in ("HOLD", "POSE"):
            raise SessionError("手臂正在動，請先按「停住」")
        # Without the Quest: nothing but `pose` is asked of it.
        if not self._programs.running("arms"):
            self._programs.start("arms", {"script": "real.py"})
        if any(self._lost(role) for role in self._roles):
            with contextlib.suppress(ProgramError):  # it runs, here or in another terminal
                self._programs.start("mocap")
        self._count, self._target, self._skipped, self._in_a_row = poses, 0, [], 0
        self._captures = self._outcome = self._result = self._message = None
        self._zeros_command = ""
        self._programs.hurry = True
        self._to(PREPARING)

    def pause(self, message: dict[str, Any] | None = None) -> None:
        if self.phase not in (MOVING, STILL):
            raise SessionError("現在不能暫停")
        with contextlib.suppress(ProgramError):
            self._programs.say("arms", "hold")
        self._message = message
        self._to(PAUSED)

    def _resume(self) -> None:
        if self.phase != PAUSED:
            raise SessionError("沒有暫停")
        if self._lost("state"):
            raise SessionError("手臂硬體還沒有訊號")
        self._in_a_row = 0
        self._go(self._target)

    def _stop(self) -> None:
        if self.phase not in (PREPARING, MOVING, STILL, PAUSED):
            raise SessionError("沒有在校正")
        with contextlib.suppress(ProgramError):
            self._programs.say("arms", "hold")
        if self._captures is not None and len(self._captures) >= ENOUGH:
            self._solve()  # they are there already, and nothing is used unasked
        else:
            self._end({"code": "stopped"})

    def _accept(self) -> None:
        assert isinstance(self._outcome, Refit) and self._result
        with self._disk():
            if self._file.exists():
                kept = time.strftime("%Y-%m-%d_%H-%M-%S")
                shutil.copy2(self._file, self._file.with_name(f"{kept}-replaced.calib.json"))
            partial = self._file.with_name(f".{self._file.name}.partial")
            self._outcome.markers.save(partial)
            partial.replace(self._file)
        self._in_use = self._describe_file()
        self.on_new(self._outcome.markers)
        self._end({"code": "accepted"})

    def _discard(self) -> None:
        self._end({"code": "discarded"})

    def _zeros(self) -> None:
        """This computer's config.toml. The other's is changed by the command that is shown."""
        assert isinstance(self._outcome, Refit)
        zeros = self._outcome.zeros
        if zeros is None or zeros.verdict != "off":
            raise SessionError("這次的結果不足以修改關節零點")
        path, hardware = this_config()
        rows = config_offsets(zeros.offsets, hardware)
        if path is None or set(rows) != set(zeros.offsets):
            raise SessionError("config.toml 的 [hardware] 裡找不到手臂的零點")
        text = path.read_text()
        try:
            new = corrected(text, rows)
            command = command_elsewhere(text, rows, self._programs.settings.robot.directory)
        except ValueError as e:
            raise SessionError(f"config.toml 的格式和預期不同，沒有改：{e}") from e
        with self._disk():
            shutil.copy2(path, path.with_name(f"{path.name}.before"))
            path.write_text(new)
        self._zeros_command = command
        self._end({"code": "zeros_written"})

    @staticmethod
    @contextlib.contextmanager
    def _disk() -> Any:
        try:
            yield
        except OSError as e:
            raise SessionError(f"寫不進 {e.filename}：{e.strerror}") from e

    # ----------------------------------------------------------------- steps

    @property
    def _roles(self) -> tuple[str, ...]:
        return ("base", *self._arms)

    def _lost(self, stream: str) -> bool:
        return self._streams.get(stream, {"level": LOST})["level"] == LOST

    def _to(self, phase: str) -> None:
        self.phase, self._since, self._steady = phase, self._clock(), None

    def _end(self, message: dict[str, Any]) -> None:
        if self._captures is not None and self.phase not in (SOLVING, REVIEW):
            self._captures.close()
        self._message, self._programs.hurry = message, False
        self._to(IDLE)

    def step(self, snap: dict[str, Any]) -> None:
        self._streams = snap["streams"]
        try:
            if self.phase in (MOVING, STILL, PAUSED) and not self._programs.running("arms"):
                self._end({"code": "arms_ended", "text": self._last_words()})
            elif self.phase == PREPARING:
                self._prepare(snap["arms"])
            elif self.phase in (MOVING, STILL):
                assert self._captures is not None
                self._captures.listen()
                self._move() if self.phase == MOVING else self._capture()
            elif self.phase == SOLVING and self._outcome is not None:
                self._look()
        except Exception as e:  # whatever it is, the arms stand and the rest of the page goes on
            with contextlib.suppress(ProgramError):
                self._programs.say("arms", "hold")
            known = isinstance(e, ProgramError | OSError)
            self._end({"code": "error", "text": str(e) if known else repr(e)})

    def _last_words(self) -> str:
        return (self._programs.output("arms") or [""])[-1][:300]

    def _prepare(self, seen: dict[str, Any] | None) -> None:
        if not self._programs.running("arms"):
            self._end({"code": "arms_ended", "text": self._last_words()})
            return
        status = self._programs.arms_now()
        self._waiting = [name for name in ("state", *self._roles) if self._lost(name)]
        posture, before = np.array(seen["q"]) if seen else None, self._posture
        self._posture = posture
        settled = (
            posture is not None
            and before is not None
            and np.abs(posture - before).max() <= SETTLED_DEG
        )
        if status is None or status["feedback"] != "fresh" or not settled:
            self._waiting.append("arms")
        if self._waiting:
            self._steady = None
            if self._clock() - self._since > PREPARE_S:
                self._end({"code": "not_ready", "missing": self._waiting})
            return
        self._steady = self._steady or self._clock()
        if self._clock() - self._steady >= STEADY_S:
            self._captures = Captures(self._source, self._arms, self._bodies)
            self._began = self._clock()
            self._go(0)

    def _go(self, pose: int) -> None:
        self._target, self._told, self._message = pose, time.monotonic(), None
        self._programs.say("arms", "home" if self._homing else f"pose {pose}")
        self._to(MOVING)

    @property
    def _homing(self) -> bool:
        """The first move, from wherever the arms are."""
        return self._target == 0 and not (self._captures or self._skipped)

    def _move(self) -> None:
        status = self._programs.arms_after(self._told)
        if status is None:
            if self._clock() - self._since > SILENT_S:
                self.pause({"code": "silent"})
            return
        if status["mode"] == ("HOME" if self._homing else "POSE"):
            if self._homing and self._clock() - self._since > HOME_S:
                self.pause({"code": "no_home"})
            return
        # "reached pose 3/28 after ...", or "pose 3/28: arms still moving ...": whether they
        # are still enough is measured anyway.
        there = "default pose reached" if self._homing else rf"(reached )?pose {self._target}\b"
        if status["mode"] == "HOLD" and re.match(there, status["stop"]):
            self._arrived()
        else:
            self.pause(self._why(status["stop"]))

    def _why(self, stop: str) -> dict[str, Any]:
        if m := re.search(r"([LR])([1-7]) is ([\d.]+) deg from its reference", stop):
            joint = 7 * (m[1] == "R") + int(m[2]) - 1
            return {"code": "blocked", "joint": joint, "value": float(m[3])}
        if "feedback lost" in stop:
            return {"code": "feedback"}
        # Refused: the reason was printed, and the arms hold as they were told before.
        return {
            "code": "error",
            "text": stop if "operator hold" not in stop else self._last_words(),
        }

    def _arrived(self) -> None:
        if self._target:
            self._to(STILL)
        elif not self._homing:
            count = len(self._captures or ())
            if count >= ENOUGH:
                self._solve()
            else:
                self._end({"code": "too_few", "count": count})
        else:
            self._go(1)

    def _capture(self) -> None:
        assert self._captures is not None
        now = self._clock()
        if self._captures.still():
            self._steady = self._steady or now
            if now - self._steady >= STEADY_S and self._captures.take():
                self._in_a_row = 0
                self._next()
            return
        self._steady = None
        if now - self._since < UNSTEADY_S:
            return
        hidden = [role for role in self._roles if self._lost(role)]
        why = {"code": "hidden", "bodies": hidden} if hidden else {"code": "unsteady"}
        self._in_a_row += 1
        if self._in_a_row >= SKIPS:
            self.pause(why)  # and this pose again, once the person has looked
            return
        self._skipped.append({"pose": self._target, **why})
        self._next()

    def _next(self) -> None:
        self._go(self._target + 1 if self._target < self._count else 0)

    def _solve(self) -> None:
        assert self._captures is not None
        path = self._captures.close()

        def work() -> None:
            try:
                self._outcome = refit(load(path))
            except CalibrationError as e:
                self._outcome = str(e)
            except Exception as e:  # told on the page: this thread has nobody else to tell
                self._outcome = repr(e)

        self._message, self._outcome = None, None
        self._to(SOLVING)
        threading.Thread(target=work, daemon=True).start()

    def _look(self) -> None:
        found = self._outcome
        assert self._captures is not None and found is not None
        if isinstance(found, str):
            self._end({"code": "no_fit", "text": found})
            return
        new, zeros = found.markers, found.zeros
        new.bodies = self._bodies
        new.save(self._captures.log.path.with_suffix(".calib.json"))
        errors = new.validation["without_offsets"]
        apart = None
        with contextlib.suppress(OSError, ValueError, KeyError):
            apart = {k: _pair(v) for k, v in moved(Calibration.load(self._file), new).items()}
        self._result = {
            "file": str(self._captures.log.path),
            "poses": len(self._captures),
            "arms": {
                arm: {"mm": errors[arm]["rms_mm"], "deg": errors[arm]["rms_deg"]}
                for arm in new.arms
            },
            "good": all(errors[arm]["rms_mm"] <= GOOD_MM for arm in new.arms),
            "moved": apart,
            "base_moved_mm": round(self._captures.base_moved_mm(), 1),
            "zeros": None
            if zeros is None
            else {
                "verdict": zeros.verdict,
                "joints": [
                    {
                        "joint": 7 * (arm == "right") + j - 1,
                        "deg": round(float(np.degrees(zeros.offsets[arm][j - 1])), 2),
                        "std": round(float(np.degrees(zeros.std[arm][j - 1])), 2),
                    }
                    for arm, sure in zeros.sure.items()
                    for j in sure
                ],
                "before": zeros.before,
                "after": zeros.after,
            },
        }
        self._programs.hurry = False
        self._to(REVIEW)

    # ---------------------------------------------------------------- report

    def _describe_file(self) -> dict[str, Any] | None:
        """The calibration in use, as the page shows it."""
        try:
            cal = Calibration.load(self._file)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return None
        seen = cal.validation.get("without_offsets", {})
        return {
            "created": cal.created,
            "poses": max((s.n for s in cal.stats.values()), default=0),
            "arms": {
                arm: round(seen[arm]["rms_mm"] if arm in seen else s.rms_mm, 1)
                for arm, s in cal.stats.items()
            },
            "zeros_in_it": bool(cal.offset_joints),
        }

    def state(self) -> dict[str, Any]:
        taken = len(self._captures or ())
        done = taken + len(self._skipped)
        left = None
        if self.phase in (MOVING, STILL):
            each = (self._clock() - self._began) / done if done > 2 else POSE_S
            left = round(each * max(self._count - done + 1, 1))
        return {
            "phase": self.phase,
            "choices": self._choices,
            "count": self._count,
            "pose": self._target,
            "taken": taken,
            "skipped": self._skipped,
            "waiting": self._waiting if self.phase == PREPARING else [],
            "left_s": left,
            "message": self._message,
            "in_use": self._in_use,
            "good_mm": GOOD_MM,
            "result": self._result if self.phase == REVIEW else None,
            "zeros_command": self._zeros_command,
        }

    def close(self) -> None:
        if self.phase in (MOVING, STILL, PAUSED) and self._captures is not None:
            self._captures.close()


def _pair(apart: tuple[float, float]) -> list[float]:
    return [round(apart[0], 1), round(apart[1], 2)]
