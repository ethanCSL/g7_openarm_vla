"""One picture of the robot and OptiTrack per update: streams, arms, what needs attention.

The picture is plain JSON. The page draws it, live from the server (server.py) or played
back from a file (export.py); the wording is all in the page (page/core.js). What the arms
are used for is not known here, so it is the same for every task.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from g7_openarm_contact.recorder import MOCAP_LEAST_HZ, ROBOT_HZ
from g7_openarm_contact.recording import JOINT_NAMES, RawRecording
from g7_openarm_lowlevel.reference_generator import POS_MAX, POS_MIN
from g7_openarm_optitrack.calibration import Calibration
from g7_openarm_utils.hardware_link import (
    GROUP_BASE,
    GROUP_LEFT_ARM,
    GROUP_RIGHT_ARM,
    STATUS_CMD_HOLD,
    STATUS_MOTOR_LOST,
    describe_groups,
)

from .feed import Feed
from .recorder import read_status
from .sources import ROLES, LiveSource, ReplaySource

UPDATE_HZ = 5.0
LATE_S = 0.1  # frames younger than this may still be on their way
SILENT_S = 0.5  # nothing for this long: the stream is not there
GAP_S = 0.05  # a longer hole is shown; the lowlevel stops for one in rt/lowstate
LONG_UPDATES = 5  # what has to last to be reported: a joint held back, a gripper off its place
LOST_UPDATES = 3  # a stream without a usable frame for this many updates is reported
QUIET_S = 2.0  # an alert that comes back sooner is not a new event

# The lowlevel stops its reference running ahead of a joint from this error on
# (ReferenceGenerator.generate), so the joint is being held back by something.
HELD_BACK_DEG = float(np.degrees(0.05))
NEAR_LIMIT_DEG = 3.0
OFF_MM = 30.0

OK, GAPS, LOST = range(3)


def _round(values: np.ndarray, digits: int) -> list[float]:
    return [round(float(v), digits) for v in values]


def stream_health(rec: RawRecording, now: float, objects: list[str]) -> dict[str, dict[str, Any]]:
    """Per stream over the last update: OK, GAPS or LOST, the rate, and what is wrong. Of a
    rigid body also the share of the last seconds in which Motive tracked it."""
    out: dict[str, dict[str, Any]] = {}
    stop, start = now - LATE_S, now - LATE_S - 1.0 / UPDATE_HZ
    for name in ("state", "cmd", *ROLES, *objects):
        hz = ROBOT_HZ if name in ("state", "cmd") else MOCAP_LEAST_HZ
        stream = {"state": rec.state, "cmd": rec.cmd}.get(name) or rec.mocap.get(name)
        if stream is None or stream.t[-1] < now - SILENT_S:
            out[name] = {"level": LOST, "hz": 0, "why": "silent"}
            continue
        t = stream.t
        usable = np.ones(len(t), dtype=bool)
        if name in rec.mocap:
            # Motive lost the body: the driver sends zeros or the last pose again.
            pose = rec.mocap[name].pose
            usable = np.any(pose[:, :3] != 0.0, axis=1)
            usable[1:] &= np.any(pose[1:] != pose[:-1], axis=1)
        rate = int(np.count_nonzero((t > stop - 1.0) & (t <= stop)))
        good = t[usable & (t > start) & (t <= stop)]
        start_here = max(start, min(t[0], stop))  # a stream that has only just begun
        level, why = OK, ""
        if len(good) == 0:
            level, why = LOST, "untracked" if name in rec.mocap else "silent"
        elif np.max(np.diff(np.concatenate([[start_here], good, [stop]]))) > max(GAP_S, 3 / hz):
            level = GAPS
        out[name] = {"level": level, "hz": rate, "why": why}
        if name in rec.mocap:
            out[name]["tracked"] = round(float(np.mean(usable)), 3)
    return out


class Monitor:
    def __init__(
        self,
        source: LiveSource | ReplaySource,
        arms: Calibration | None = None,
        recorder_file: Path | None = None,
        off_mm: float = OFF_MM,
    ) -> None:
        """``arms``: the calibration of the grippers' bodies and the joint zeros."""
        self.source, self._calibrated, self._off_mm = source, arms is not None, off_mm
        self._recorder_file = recorder_file
        self._feed = Feed(arms)
        self.needed: Callable[[str], bool] = lambda body: True  # losing it is worth an alert
        self.restart(source.now())

    def restart(self, start: float) -> None:
        self._start = start
        self._lost: dict[str, int] = {}
        self._long = {"held_back": np.zeros(14, dtype=int), "off": np.zeros(2, dtype=int)}
        self._last_alert: dict[str, float] = {}
        self._recorder: dict[str, Any] | None = None
        self._feed.restart()

    def recalibrate(self, arms: Calibration) -> None:
        """From the next step on; `hello` changes with it."""
        self._calibrated = True
        self._feed.recalibrate(arms)
        self._long["off"][:] = 0

    def hello(self) -> dict[str, Any]:
        """What stays the same while the monitor runs, unless it is calibrated again."""
        source = self.source
        meta = source.rec.meta if isinstance(source, ReplaySource) else {}
        return {
            "kind": source.kind,
            "trial": meta.get("trial"),
            "task": meta.get("task"),
            "synthetic": bool(meta.get("synthetic")),
            "seconds": round(source.stop - source.start, 1)
            if isinstance(source, ReplaySource)
            else None,
            "period": 1.0 / UPDATE_HZ,
            "joints": JOINT_NAMES,
            "limits": [
                [round(float(np.degrees(low)), 1), round(float(np.degrees(high)), 1)]
                for low, high in zip(POS_MIN, POS_MAX, strict=True)
            ],
            "held_back_deg": round(HELD_BACK_DEG, 2),
            "off_mm": self._off_mm,
            "feed": self._feed.hello(),
            "calibrated": self._calibrated,
        }

    def step(self, now: float) -> dict[str, Any]:
        objects = self.source.objects()
        rec = self.source.window(now)
        streams = stream_health(rec, now, objects)
        groups = self.source.groups()
        base = self._see_base(rec, now) if groups and groups & GROUP_BASE else None
        if groups and not groups & (GROUP_LEFT_ARM | GROUP_RIGHT_ARM):
            rec.state = rec.cmd = None  # nobody reads the arms' motors: zeros are no angles
        recorder, events = self._see_recorder(now)
        self._lost = {name: count for name, count in self._lost.items() if name in streams}
        for name, health in streams.items():
            was = self._lost.get(name, 0)
            self._lost[name] = was + 1 if health["level"] == LOST else 0
            if self._lost[name] == LOST_UPDATES:
                events.append({"t": now, "event": "stream_lost", "what": name})
            elif was >= LOST_UPDATES and health["level"] != LOST:
                events.append({"t": now, "event": "stream_back", "what": name})
        arms = self._see_arms(rec, now)
        feed = self._feed.update(rec, now - LATE_S, self._start)
        alerts = self._alerts(streams, arms, feed["off"])
        for alert in alerts:
            if alert["code"] == "stream" or alert["level"] == "info":
                continue
            key = f"{alert['code']} {alert.get('joint', alert.get('arm', ''))}"
            if now - self._last_alert.get(key, -np.inf) > QUIET_S:
                events.append({"t": now, "event": "alert", "alert": alert})
            self._last_alert[key] = now
        out = {
            "t": round(now - self._start, 2),
            "clock": round(now, 2) if self.source.kind == "live" else None,
            "streams": streams,
            "arms": arms,
            "drives": describe_groups(groups).split(", ") if groups else None,
            "base": base,
            "feed": feed,
            "recorder": recorder,
            "alerts": alerts,
            "events": [{**e, "t": round(e["t"] - self._start, 2)} for e in events],
        }
        return json.loads(json.dumps(out, allow_nan=False))

    def _see_recorder(self, now: float) -> tuple[dict[str, Any] | None, list[dict]]:
        if self._recorder_file is None:
            return None, []
        before, status = self._recorder, read_status(self._recorder_file)
        self._recorder = status
        events = []
        was = before["state"] if before else None
        state = status["state"] if status else None
        if state == "recording" and was != "recording":
            events.append({"t": now, "event": "rec_start"})
        elif was in ("recording", "saving") and state == "ready":
            last = (status and status["last"]) or {"file": None, "checks": []}
            problems = [c.removeprefix("WARNING ") for c in last["checks"] if "WARNING" in c]
            events.append(
                {"t": now, "event": "rec_saved", "what": last["file"], "problems": problems}
            )
        elif was == "recording" and state is None:
            events.append({"t": now, "event": "rec_gone"})
        return status, events

    @staticmethod
    def _see_base(rec: RawRecording, now: float) -> dict[str, Any] | None:
        """Where the wheels and the IMU put the base, and its velocity: ahead and left [m, m/s],
        counterclockwise [deg, deg/s]. Only while the arms' or the base's program runs."""
        t = rec.extra.get("odom_t")
        if t is None or t[-1] < now - SILENT_S:
            return None
        x, y, _, w, i, j, k = rec.extra["odom_pose"][-1]
        yaw = np.degrees(np.arctan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k)))
        ahead, left, *_, turning = rec.extra["odom_twist"][-1]
        return {
            "at": [*_round(np.array([x, y]), 4), round(float(yaw), 2)],
            "velocity": [*_round(np.array([ahead, left]), 3), round(float(np.degrees(turning)), 1)],
        }

    def _see_arms(self, rec: RawRecording, now: float) -> dict[str, Any] | None:
        """The newest joint angles and commands [deg]; None when the robot is silent."""
        if rec.state is None or rec.state.t[-1] < now - SILENT_S:
            return None
        state = {k: v[-1] for k, v in rec.state.data.items()}
        out: dict[str, Any] = {
            "q": _round(np.degrees(state["q"]), 1),
            "tau": _round(state["tau"], 2),
            "grip": _round(state["grip"], 2),
            "lag": None,
            "grip_cmd": None,
        }
        if rec.cmd is not None and rec.cmd.t[-1] >= now - SILENT_S:
            out["lag"] = _round(np.degrees(rec.cmd.data["q"][-1] - state["q"]), 2)
            out["grip_cmd"] = _round(rec.cmd.data["grip"][-1], 2)
        status = rec.extra.get("state_status")
        if status is not None and len(status):
            out["hold"] = bool(status[-1] & STATUS_CMD_HOLD)
            out["motor_lost"] = bool(np.any(status[-20:] & STATUS_MOTOR_LOST))
        return out

    def _lasting(self, name: str, values: np.ndarray, limit: float) -> np.ndarray:
        """Which values have been beyond the limit for LONG_UPDATES updates."""
        self._long[name] = np.where(np.abs(values) > limit, self._long[name] + 1, 0)
        return self._long[name] >= LONG_UPDATES

    def _alerts(self, streams: dict, arms: dict | None, off: dict) -> list[dict[str, Any]]:
        """What needs attention now, the worst first."""
        critical: list[dict[str, Any]] = []
        warning: list[dict[str, Any]] = []
        for name, count in self._lost.items():
            if count >= LOST_UPDATES and (name in ("state", "cmd") or self.needed(name)):
                alert = {"code": "stream", "what": name, "why": streams[name]["why"]}
                (critical if name == "state" else warning).append(alert)
        if arms:
            if arms.get("motor_lost"):
                critical.append({"code": "motor_lost"})
            if arms.get("hold"):
                warning.append({"code": "hold"})
            lag = np.array(arms["lag"] or np.zeros(14))
            if np.any(long := self._lasting("held_back", lag, HELD_BACK_DEG)):
                j = int(np.argmax(np.where(long, np.abs(lag), 0)))
                warning.append({"code": "held_back", "joint": j, "value": float(lag[j])})
            q = np.array(arms["q"])
            room = np.minimum(q - np.degrees(POS_MIN), np.degrees(POS_MAX) - q)
            if room.min() < NEAR_LIMIT_DEG:
                j = int(np.argmin(room))
                warning.append({"code": "limit", "joint": j, "value": round(float(room[j]), 1)})
        far = np.array([(off[arm] or [0.0])[0] for arm in ("left", "right")])
        for k in np.flatnonzero(self._lasting("off", far, self._off_mm)):
            arm = ("left", "right")[k]
            warning.append({"code": "off", "arm": arm, "value": float(far[k])})
        info = [] if self._calibrated else [{"code": "no_arms"}]
        return [
            {"level": level, **alert}
            for level, group in (("critical", critical), ("warning", warning), ("info", info))
            for alert in group
        ]
