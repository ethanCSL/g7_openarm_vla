"""Collecting trials, one file each, in the order LeRobot records episodes.

    trial -> put the parts back -> trial -> ...

``next`` ends the trial or the wait early, ``redo`` throws the trial away and does it again,
``finish`` ends the session. ``pause`` stops the clock between two trials: never inside one,
so that no file has a hole. The recorder (`contact_data.py record`) and the camera program do
the recording, and are told by name what to record; this only says when. Which task it is,
only the person knows: its description is kept with every trial.

The session lives here and not in the browser, so a page that is closed or reloaded does not
interrupt it.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .recorder import slug
from .settings import SessionSettings

IDLE, STARTING, RECORDING, SAVING, RESET = "idle", "starting", "recording", "saving", "reset"
ANSWER_S = 5.0  # the recorder says within this what became of a command
MISSING_S = 3.0  # what a trial needs has this long to turn up
NO_PICTURE_S = 0.5  # a hole this long in a video is a problem of the trial
AGAIN_S = 0.7  # the recorder tells what it does twice a second
FILMED_S = 15.0
SAVE_S = 60.0  # ... and has packed and checked a recording within this
LABELS = {
    "trials": "次數",
    "trial_s": "每次最長秒數",
    "reset_s": "重設秒數",
    "task": "任務",
    "note": "備註",
}
LONGEST_TEXT = 500


class SessionError(RuntimeError):
    """What the person at the page is told, in the page's language."""


def check_text(key: str, value: Any) -> str:
    if not isinstance(value, str) or len(value) > LONGEST_TEXT:
        raise SessionError(f"{LABELS[key]}不能超過 {LONGEST_TEXT} 個字")
    return value.strip()


def _checked(asked: dict[str, Any], defaults: SessionSettings) -> dict[str, Any]:
    """The settings of a session, as typed into the page."""

    def number(key: str, low: float, high: float) -> float:
        value = asked.get(key, getattr(defaults, key))
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise SessionError(f"{LABELS[key]}要填數字")
        if not low <= value <= high:
            raise SessionError(f"{LABELS[key]}要在 {low:g} 到 {high:g} 之間")
        return value

    return {
        "trials": int(number("trials", 1, 1000)),
        "trial_s": number("trial_s", 3, 600),
        "reset_s": number("reset_s", 0, 3600),
        "task": check_text("task", asked.get("task", "")),
        "note": check_text("note", asked.get("note", "")),
    }


class Trials:
    """What was recorded: a list, and what the monitor said during each trial."""

    def __init__(self, folder: Path, raw: Path, videos: Path) -> None:
        self._folder, self._raw, self._videos = folder, raw, videos
        self._index = folder / "trials.json"
        self.list: list[dict[str, Any]] = []
        with contextlib.suppress(OSError, ValueError):
            self.list = json.loads(self._index.read_text())

    def _save(self) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        partial = self._index.with_name(".trials.partial")
        partial.write_text(json.dumps(self.list, ensure_ascii=False, indent=1))
        partial.replace(self._index)

    def add(self, trial: dict[str, Any], hello: dict[str, Any], snaps: list[dict]) -> None:
        review = {"name": trial["trial"], "hello": hello, "snaps": snaps}
        self._folder.mkdir(parents=True, exist_ok=True)
        with gzip.open(self._folder / f"{trial['trial']}.json.gz", "wt", compresslevel=5) as f:
            json.dump(review, f, separators=(",", ":"))
        self.list.append(trial)
        self._save()

    def _find(self, name: str) -> dict[str, Any]:
        for trial in reversed(self.list):
            if trial["trial"] == name:
                return trial
        raise SessionError(f"沒有 {name} 這一筆")

    def keep(self, name: str, kept: bool) -> None:
        """Files are moved to and from discarded/, never deleted."""
        trial = self._find(name)
        if trial["kept"] == kept:
            return
        for place, file in ((self._raw, f"{name}.npz"), (self._videos, name)):
            pair = (place / "discarded" / file, place / file)
            source, goal = pair if kept else pair[::-1]
            if source.exists():
                goal.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(source, goal)
        trial["kept"] = kept
        self._save()

    def review(self, name: str) -> bytes:
        """The monitor's reports of a trial, gzipped JSON."""
        self._find(name)
        try:
            return (self._folder / f"{name}.json.gz").read_bytes()
        except OSError as e:
            raise SessionError(f"{name} 沒有留下可以回放的紀錄") from e

    def video(self, name: str, camera: str) -> Path:
        trial = self._find(name)
        if camera not in trial["videos"]:
            raise SessionError(f"這一筆沒有 {camera} 的影片")
        return self._videos / ("." if trial["kept"] else "discarded") / name / f"{camera}.mp4"


class Session:
    def __init__(
        self,
        defaults: SessionSettings,
        trials: Trials,
        tell_recorder: Callable[[str], None],
        tell_cameras: Callable[[str], None] | None = None,
        need: Callable[[], list[str]] = list,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """``tell_*``: a line to the program's input. Raises where it does not run.
        ``need``: the rigid bodies that have to be tracked to start a trial."""
        self.defaults, self.trials = defaults, trials
        self._recorder, self._cameras, self._clock = tell_recorder, tell_cameras, clock
        self._need = need
        self.settings = _checked({}, defaults)
        self.phase, self.paused, self.done = IDLE, False, 0
        self.message: dict[str, Any] | None = None
        self.last: str | None = None  # the trial `redo` throws away
        self._trial = self._asked = ""
        self._asked_at = 0.0
        self._since = clock()
        self._left: float | None = None  # of the reset, while paused
        self._finish = self._throw_away = False
        self._filming = False
        self._snaps: list[dict[str, Any]] = []
        self._mode: str | None = None  # of the arms, None where the page did not start them
        self._followed, self._stopped = False, dict[str, str]()

    # --------------------------------------------------------------- the page

    def begin(self, asked: dict[str, Any]) -> None:
        if self.phase != IDLE:
            raise SessionError("已經在收資料了")
        self.settings = _checked(asked, self.defaults)
        self.done, self.paused, self._finish, self.last = 0, False, False, None
        self._start()

    def next(self) -> None:
        if self.phase == RECORDING:
            self._stop()
        elif self.phase == RESET:
            self.paused = False
            self._start()

    def redo(self) -> None:
        """While recording: end it and throw it away. After it: throw the last one away."""
        if self.phase in (RECORDING, SAVING):
            self._throw_away = True
            if self.phase == RECORDING:
                self._stop()
        elif self.last:
            self.trials.keep(self.last, False)
            self.last = None
            self.done = max(self.done - 1, 0)
            self.message = {"code": "redo"}
            if self.phase == IDLE:  # it was the last one of the session
                self._to_reset()

    def pause(self, on: bool) -> None:
        """Takes effect between two trials; a running one is finished first."""
        if on == self.paused or self.phase == IDLE:
            return
        if self.phase == RESET:
            if on:
                self._left = self._remaining()
            else:
                self._since = self._clock() - (self.settings["reset_s"] - (self._left or 0.0))
        self.paused = on

    def finish(self) -> None:
        """The trial that is running is kept, as LeRobot does."""
        if self.phase in (STARTING, RECORDING, SAVING):
            self._finish = True
            if self.phase == RECORDING:
                self._stop()
        elif self.phase == RESET:
            self.message = {"code": "done", "count": self.done}
            self._to(IDLE)

    def keep(self, name: str, kept: bool) -> None:
        self.trials.keep(name, kept)
        if name == self.last and not kept:
            self.last = None

    # ------------------------------------------------------------- the phases

    def _to(self, phase: str) -> None:
        self.phase, self._since = phase, self._clock()

    def _to_reset(self) -> None:
        self._to(RESET)
        self._left = self.settings["reset_s"]

    def _start(self) -> None:
        self._trial = f"{slug(self.settings['task'])}-{time.strftime('%Y%m%d-%H%M%S')}"
        asked = {"trial": self._trial, "need": self._need()}
        asked |= {k: self.settings[k] for k in ("task", "note")}
        self._throw_away, self.message = False, None
        self._ask("start " + json.dumps(asked))
        self._to(STARTING)

    def _ask(self, line: str) -> None:
        self._asked, self._asked_at = line, self._clock()
        self._recorder(line)

    def _stop(self) -> None:
        self._recorder("stop")
        self._tell_cameras("stop")
        self._to(SAVING)

    def _tell_cameras(self, line: str) -> bool:
        if self._cameras is None:
            return False
        with contextlib.suppress(RuntimeError):  # collecting goes on without pictures
            self._cameras(line)
            return True
        return False

    def _remaining(self) -> float:
        return max(self.settings["reset_s"] - (self._clock() - self._since), 0.0)

    def _abandon(self, code: str, **more: Any) -> None:
        """The recorder did not do it: wait, paused, until somebody looks."""
        self._tell_cameras("stop")
        self.message = {"code": code, **more}
        if self.done or code == "refused":
            self._to_reset()
            self.paused = True
        else:
            self._to(IDLE)
        if self._finish:
            self._to(IDLE)

    def interrupted(self, why: str) -> None:
        self.message = {"code": "error", "text": why}
        self._to_reset()
        self.paused = True

    # --------------------------------------------------------------- the clock

    def step(
        self,
        snap: dict[str, Any],
        hello: Callable[[], dict[str, Any]],
        cameras: dict[str, Any] | None = None,
        arms: dict[str, str] | None = None,
    ) -> None:
        """Called with every report of the monitor. ``cameras``: cameras.read_status().
        ``arms``: what the arms' controller says of itself, where the page started it."""
        recorder, waited = snap["recorder"], self._clock() - self._since
        if self.phase == STARTING:
            if recorder and recorder["state"] == "recording" and recorder["trial"] == self._trial:
                self._filming = self._tell_cameras(f"start {self._trial}")
                self._snaps = []
                self._mode, self._followed, self._stopped = None, False, {}
                self._to(RECORDING)
                if self._finish:
                    self._stop()
            elif (no := (recorder or {}).get("refused")) and no["trial"] == self._trial:
                # A marker may be hidden just now: that is no reason to stop a session.
                if waited > MISSING_S:
                    self._abandon("refused", missing=no["missing"])
                elif self._clock() - self._asked_at > AGAIN_S:
                    self._ask(self._asked)
            elif waited > ANSWER_S:
                self._abandon("silent")
        if self.phase == RECORDING:
            self._snaps.append(snap)
            self._watch_arms(arms)
            if recorder is None or recorder["state"] == "ready":
                # It ended by itself, or was ended in its terminal.
                self._tell_cameras("stop")
                self._to(SAVING)
            elif self._clock() - self._since >= self.settings["trial_s"]:
                self._stop()
        elif self.phase == SAVING:
            last = (recorder or {}).get("last")
            filmed = (cameras or {}).get("last") or {}
            if self._filming and filmed.get("trial") != self._trial and waited < FILMED_S:
                return  # the last frames are still being written
            if last and last.get("trial") == self._trial and recorder["state"] != "saving":
                self._saved(last, hello(), cameras)
            elif waited > SAVE_S or (recorder is None and waited > ANSWER_S):
                self._abandon("not_saved")
        elif self.phase == RESET and not self.paused and self._remaining() <= 0.0:
            self._start()

    def _watch_arms(self, arms: dict[str, str] | None) -> None:
        """Arms that stop following stand still, and nothing in the recording says why."""
        if arms is None:
            return
        self._mode = arms["mode"]
        at = f"at {self._clock() - self._since:.0f} s"
        if arms["mode"] == "TRACKING":
            self._followed = True
            if arms["ready"] != "ready":
                self._stopped.setdefault("source", f"{arms['source']} sent nothing {at}")
        elif self._followed:
            self._stopped.setdefault("arms", f"the arms stopped following {at} ({arms['stop']})")

    def _saved(self, last: dict, hello: dict[str, Any], cameras: dict[str, Any] | None) -> None:
        if not last["file"]:
            self._abandon("empty", checks=last["checks"])
            return
        filmed = (cameras or {}).get("last") or {}
        videos = filmed.get("videos", {}) if filmed.get("trial") == self._trial else {}
        problems = [c.removeprefix("WARNING ") for c in last["checks"] if c.startswith("WARNING")]
        problems += self._stopped.values()
        if self._mode is not None and not self._followed:
            problems.append(f"the arms never followed ({self._mode})")
        for name, video in videos.items():
            if video["error"]:
                problems.append(f"{name} camera: {video['error']}")
            elif video["dropped"]:
                problems.append(f"{name} camera: {video['dropped']} frames dropped")
            if video.get("gap", 0.0) > NO_PICTURE_S:
                problems.append(f"{name} camera: no picture for {video['gap']} s")
        if filmed.get("trial") == self._trial:
            for name, why in filmed.get("missing", {}).items():
                problems.append(f"{name} camera: not recorded, {why}")
        trial = {
            "trial": self._trial,
            "at": round(time.time(), 1),
            "seconds": last["seconds"],
            "task": self.settings["task"],
            "note": self.settings["note"],
            "problems": problems,
            "notes": [c for c in last["checks"] if not c.startswith("WARNING")],
            "videos": {k: v["start"] for k, v in videos.items() if v["frames"]},
            "kept": True,
        }
        self.trials.add(trial, hello | {"trial": self._trial}, self._snaps)
        if self._throw_away:
            self.trials.keep(self._trial, False)
            self.last, self.message = None, {"code": "redo"}
        else:
            self.last = self._trial
            self.done += 1
        if self._finish or self.done >= self.settings["trials"]:
            self.message = {"code": "done", "count": self.done}
            self._to(IDLE)
        else:
            self._to_reset()

    def state(self) -> dict[str, Any]:
        out = {
            "phase": self.phase,
            "paused": self.paused,
            "done": self.done,
            "settings": self.settings,
            "last": self.last,
            "message": self.message,
            "seconds": round(self._clock() - self._since, 1),
            "left": None,
        }
        if self.phase == RESET:
            left = self._left if self.paused else self._remaining()
            out["left"] = round(left or 0.0, 1)
        return out
