"""Driving the base from the page's keyboard, and nothing but the base.

One press starts scripts/control_base.py for the joints that Thor drives, and the controller
that turns held keys into a velocity. From then on the page says about ten times a second which
keys are held. A key counts only while this goes on: the base stops when a key is let go, when
the page is hidden or closed, when the connection stalls, and when any program on the way ends.

With Thor in base-only the arms' motors are not commanded at all. With base and arms (wbc) the
arms hold their posture and ride along.
"""

# ruff: noqa: RUF001 (the page is in Chinese)
from __future__ import annotations

import contextlib
import math
import threading
import time
from collections.abc import Callable
from typing import Any

from .programs import ProgramError, Programs
from .session import SessionError

IDLE, STARTING, DRIVING, HELD, ENDING = "idle", "starting", "driving", "held", "ending"

KEYS = "wsadqe"  # as `drive` of scripts/operator_console.py
FULL = (0.1, 0.4)  # m/s and rad/s with the joystick all the way: wbc_node.vr_joy_to_body_command
SPEEDS = {"slow": 0.5, "fast": 1.0}  # shares of it
SCRIPT = "control_base.py"
# What Thor drives -> the control mode that this computer's programs need for it.
MODES = {
    ("base",): "base-only",
    ("base", "left arm"): "left-arm",
    ("base", "right arm"): "right-arm",
    ("base", "left arm", "right arm"): "wbc",
}

LATE_S = 0.5  # a request that was on its way for longer says what was held then, not now
ALONE_S = 10.0  # no page for this long: hold, and ask again before the base moves
PREPARE_S = 60.0  # the programs load
FOLLOW_S = 40.0  # the controller loads its solver


class Driver:
    """Stepped with every report of the monitor, like the session of trials."""

    def __init__(self, programs: Programs, clock: Callable[[], float] = time.monotonic) -> None:
        self._programs, self._clock = programs, clock
        self._lock = threading.RLock()
        self.phase = IDLE
        self._message: dict[str, Any] | None = None
        self._drives: list[str] | None = None  # what Thor drives; None: it is silent
        self._base: dict[str, list[float]] | None = None
        self._page = ""  # the one that drives; others watch
        self._held, self._speed = "", "slow"
        self._asked = False  # the controller to follow the keys
        self._since = self._told = self._heard = 0.0
        self._origin: list[float] | None = None  # where the base was when it began

    @property
    def busy(self) -> bool:
        """The base's program runs, and nothing else may be asked of the robot."""
        return self.phase != IDLE

    # --------------------------------------------------------------- actions

    def act(self, what: str, asked: dict[str, Any]) -> None:
        """Raises SessionError or ProgramError with what to tell the person."""
        with self._lock:
            if what == "begin":
                self._begin(str(asked.get("page") or ""))
            elif what == "hold":
                self.hold()
            elif what == "go":
                self._go(str(asked.get("page") or ""))
            elif what == "end":
                self.end()
            else:
                raise SessionError(f"沒有 {what!r} 這個動作")

    def _begin(self, page: str) -> None:
        if self.busy:
            raise SessionError("已經在控制底盤了")
        if self._drives is None:
            raise SessionError("Thor 沒有訊號，請先在 Thor 用底盤模式啟動 real_robot.py")
        mode = MODES.get(tuple(name for name in self._drives if name != "head"))
        if mode is None:
            raise SessionError("Thor 上的程式沒有開底盤，請照這一頁的步驟改用底盤模式啟動")
        if self._programs.running("arms"):
            if self._programs.options("arms").get("script") != SCRIPT:
                raise ProgramError("手臂控制還開著，請先在「程式」把它停止")
        else:
            self._programs.start("arms", {"script": SCRIPT, "mode": mode})
        self._message, self._origin, self._asked = None, None, False
        self._take(page)

    def _go(self, page: str) -> None:
        if self.phase != HELD:
            raise SessionError("底盤沒有停住")
        self._message = None
        self._take(page)
        self._follow()

    def _take(self, page: str) -> None:
        self._page, self._held, self._heard = page, "", self._clock()
        self._programs.hurry = True
        self._to(STARTING)

    def hold(self, message: dict[str, Any] | None = None) -> None:
        if self.phase not in (STARTING, DRIVING):
            raise SessionError("底盤已經停住了")
        with contextlib.suppress(ProgramError):
            self._programs.say("arms", "hold")
        self._stand(message)

    def end(self) -> None:
        """Hold, and end the programs, so that the arms' own can start again."""
        if self.phase not in (STARTING, DRIVING, HELD):
            raise SessionError("沒有在控制底盤")
        with contextlib.suppress(ProgramError):
            self._programs.say("arms", "hold")
        self._message, self._held = None, ""
        self._to(ENDING)

        def stop() -> None:
            with contextlib.suppress(ProgramError):  # it was gone already
                self._programs.stop("arms")

        threading.Thread(target=stop, daemon=True).start()

    def keys(self, asked: dict[str, Any]) -> dict[str, Any]:
        """What the page holds now. The answer carries this computer's time, which the page's
        next request brings back: so an old request is known without a common clock."""
        now = self._clock()
        with self._lock:
            mine = self.phase == DRIVING and asked.get("page") == self._page
            if mine:
                sent, speed = asked.get("beat"), asked.get("speed")
                fresh = isinstance(sent, int | float) and 0.0 <= now - sent <= LATE_S
                wanted = str(asked.get("keys") or "") if fresh else ""
                held = "".join(key for key in KEYS if key in wanted)
                self._heard = now
                self._speed = speed if speed in SPEEDS else "slow"
                if held:
                    self._programs.say("arms", f"drive {held} {SPEEDS[self._speed]:g}")
                elif self._held:
                    self._programs.say("arms", "drive -")
                self._held = held
        return {"beat": now, "driving": mine}

    # ----------------------------------------------------------------- steps

    def _to(self, phase: str) -> None:
        self.phase, self._since = phase, self._clock()

    def _stand(self, message: dict[str, Any] | None) -> None:
        self._message, self._held, self._programs.hurry = message, "", False
        self._to(HELD)

    def _over(self, message: dict[str, Any] | None) -> None:
        self._message, self._held, self._programs.hurry = message, "", False
        self._to(IDLE)

    def _follow(self) -> None:
        # The answers to `status` carry the time of the question on this clock.
        self._told, self._asked = time.monotonic(), True
        self._programs.say("arms", "wbc start")

    def step(self, snap: dict[str, Any]) -> None:
        with self._lock:
            self._drives, self._base = snap.get("drives"), snap.get("base")
            if self.phase == IDLE:
                return
            if not self._programs.running("arms"):
                ended = self.phase == ENDING
                last = (self._programs.output("arms") or [""])[-1][:300]
                self._over(None if ended else {"code": "ended", "text": last})
                return
            try:
                if self.phase == STARTING:
                    self._start()
                elif self.phase == DRIVING:
                    self._watch()
            except ProgramError as e:
                self._stand({"code": "error", "text": str(e)})

    def _start(self) -> None:
        late = self._clock() - self._since
        if not self._asked:
            status = self._programs.arms_now()
            if status and status["ready"] == "ready" and status["feedback"] == "fresh":
                self._follow()
                self._to(STARTING)
            elif late > PREPARE_S:
                self.hold({"code": "not_ready"})
            return
        status = self._programs.arms_after(self._told)
        if status and status["mode"] == "TRACKING":
            self._programs.hurry, self._heard = False, self._clock()
            self._origin = self._origin or (self._base or {}).get("at")
            self._to(DRIVING)
        elif status and status["mode"] == "HOLD":
            self._stand({"code": "stopped", "text": status["stop"]})
        elif late > FOLLOW_S:
            self.hold({"code": "not_ready"})

    def _watch(self) -> None:
        status = self._programs.arms_after(self._told)
        if status and status["mode"] == "HOLD":
            self._stand({"code": "stopped", "text": status["stop"]})
        elif self._clock() - self._heard > ALONE_S:
            self.hold({"code": "alone"})

    # ---------------------------------------------------------------- report

    def _moved(self) -> list[float] | None:
        """How far the base went since the start: ahead, left [m] and counterclockwise [deg],
        seen from where it began."""
        if self._origin is None or self._base is None:
            return None
        x, y, yaw = self._origin
        dx, dy = self._base["at"][0] - x, self._base["at"][1] - y
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        turned = (self._base["at"][2] - yaw + 180.0) % 360.0 - 180.0
        return [round(c * dx + s * dy, 3), round(c * dy - s * dx, 3), round(turned, 1)]

    def state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "phase": self.phase,
                "message": self._message,
                "drives": self._drives,
                "page": self._page if self.busy else "",
                "loading": self.phase == STARTING and self._asked,
                "keys": self._held,
                "speed": self._speed,
                "speeds": {
                    name: [round(share * full, 3) for full in FULL]
                    for name, share in SPEEDS.items()
                },
                "velocity": self._base["velocity"] if self._base else None,
                "moved": self._moved() if self.busy else None,
            }

    def close(self) -> None:
        with self._lock:
            if self.phase in (STARTING, DRIVING):
                self.hold()
