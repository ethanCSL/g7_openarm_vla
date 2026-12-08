"""Recording sessions shared by the live window and the terminal-only mode."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

from . import se3
from .calibration import (
    MIN_SAMPLES,
    Calibration,
    CalibrationError,
    TcpErrors,
    orientation_spread_deg,
    solve,
    tcp_errors,
)
from .dataset import CsvLog, Sample
from .kinematics import TcpKinematics

# A static capture is refused unless, over the hold window, the joints span at most
# STILL_JOINT_DEG and the markers stay within an RMS distance of their mean pose
# (RMS, not peak-to-peak, so OptiTrack noise alone never blocks a capture).
STILL_JOINT_DEG = 0.3
STILL_MARKER_MM = 1.0
STILL_MARKER_DEG = 0.3


def marker_in_base_marker(sample: Sample, arm: str) -> np.ndarray:
    return se3.inv(se3.from_pose(sample.mocap["base"])) @ se3.from_pose(sample.mocap[arm])


@dataclass
class Stillness:
    ok: bool
    text: str


class StaticSession:
    """Hold a pose, capture its average; refit the calibration after every capture."""

    def __init__(
        self,
        kin: TcpKinematics,
        arms: tuple[str, ...],
        log: CsvLog,
        hold_s: float,
        hz: float,
        bodies: dict[str, str],
    ) -> None:
        self.kin = kin
        self.arms = arms
        self.log = log
        self.hold_s = hold_s
        self._min_window = max(3, int(0.6 * hold_s * hz))
        self._history: deque[Sample] = deque(maxlen=int((hold_s + 2.0) * hz))
        self._lock = threading.Lock()
        self.captures: list[Sample] = []
        self.bodies = bodies
        self.cal: Calibration | None = None
        self.cal_error = f"capture at least {MIN_SAMPLES} poses"
        self.errors: dict[str, TcpErrors] = {}
        self.version = 0  # bumps whenever captures or the fit change

    def on_sample(self, sample: Sample) -> None:
        with self._lock:
            self._history.append(sample)

    def latest(self) -> Sample | None:
        with self._lock:
            return self._history[-1] if self._history else None

    def _window(self) -> list[Sample]:
        with self._lock:
            if not self._history:
                return []
            t_end = self._history[-1].t
            return [s for s in self._history if s.t >= t_end - self.hold_s]

    def stillness(self) -> tuple[Stillness, list[Sample]]:
        window = self._window()
        if len(window) < self._min_window:
            return Stillness(False, "waiting for synchronised data"), window
        worst_joint = max(
            np.degrees(np.ptp(np.stack([s.q[arm] for s in window]), axis=0).max())
            for arm in self.arms
        )
        worst_mm = worst_deg = 0.0
        for arm in self.arms:
            M = np.stack([marker_in_base_marker(s, arm) for s in window])
            mean = se3.mean_pose(M)
            dist = np.linalg.norm(M[:, :3, 3] - mean[:3, 3], axis=1) * 1000.0
            rel = np.swapaxes(mean[:3, :3], 0, 1) @ M[:, :3, :3]
            worst_mm = max(worst_mm, float(np.sqrt(np.mean(dist**2))))
            worst_deg = max(worst_deg, float(np.sqrt(np.mean(se3.angle_deg(rel) ** 2))))
        ok = (
            worst_joint <= STILL_JOINT_DEG
            and worst_mm <= STILL_MARKER_MM
            and worst_deg <= STILL_MARKER_DEG
        )
        text = (
            f"{'STILL' if ok else 'MOVING'}  (last {self.hold_s:.1f} s: joints span "
            f"{worst_joint:.2f} deg, markers rms {worst_mm:.2f} mm / {worst_deg:.2f} deg)"
        )
        return Stillness(ok, text), window

    def capture(self) -> str:
        still, window = self.stillness()
        if not still.ok:
            return f"not captured: {still.text}"
        q = {arm: np.mean([s.q[arm] for s in window], axis=0) for arm in self.arms}
        mocap = {
            role: se3.to_pose(
                se3.mean_pose(se3.from_pose(np.stack([s.mocap[role] for s in window])))
            )
            for role in window[0].mocap
        }
        self.captures.append(Sample(t=float(np.mean([s.t for s in window])), q=q, mocap=mocap))
        self.log.write(self.captures[-1])
        self.refit()
        return f"captured pose #{len(self.captures)} ({len(window)} samples averaged)"

    def undo(self) -> str:
        if not self.captures:
            return "nothing to undo"
        self.captures.pop()
        self.log.rewrite(self.captures)
        self.refit()
        return f"removed the last pose, {len(self.captures)} left"

    def fk_and_markers(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        fk, marker = {}, {}
        for arm in self.arms:
            fk[arm] = self.kin.tcp(arm, np.stack([s.q[arm] for s in self.captures]))
            marker[arm] = np.stack([marker_in_base_marker(s, arm) for s in self.captures])
        return fk, marker

    def spread_deg(self) -> dict[str, float]:
        if not self.captures:
            return {arm: 0.0 for arm in self.arms}
        fk, _ = self.fk_and_markers()
        return {arm: orientation_spread_deg(fk[arm]) for arm in self.arms}

    def refit(self) -> None:
        self.version += 1
        self.cal, self.errors = None, {}
        if len(self.captures) < MIN_SAMPLES:
            self.cal_error = f"capture at least {MIN_SAMPLES} poses ({len(self.captures)} so far)"
            return
        fk, marker = self.fk_and_markers()
        try:
            cal = solve(fk, marker)
        except CalibrationError as e:
            self.cal_error = str(e)
            return
        cal.sources = [str(self.log.path)]
        cal.bodies = self.bodies
        self.cal = cal
        self.cal_error = ""
        self.errors = {arm: tcp_errors(cal, arm, fk[arm], marker[arm]) for arm in self.arms}


@dataclass
class LivePoint:
    t: float
    fk: dict[str, np.ndarray]  # arm -> (3,) FK TCP position in base_link
    measured: dict[str, np.ndarray]  # arm -> (3,) OptiTrack TCP (calibrated) or raw marker
    pos_mm: dict[str, float]
    rot_deg: dict[str, float]


class DynamicSession:
    """Log every synchronised sample; keep a rolling window for the live plot."""

    def __init__(
        self,
        kin: TcpKinematics,
        arms: tuple[str, ...],
        log: CsvLog,
        cal: Calibration | None,
        window_s: float,
    ) -> None:
        self.kin = kin
        self.arms = arms
        self.log = log
        self.cal = cal
        self.window_s = window_s
        self._points: deque[LivePoint] = deque()
        self._lock = threading.Lock()

    def on_sample(self, sample: Sample) -> None:
        self.log.write(sample)
        fk, measured, pos_mm, rot_deg = {}, {}, {}, {}
        for arm in self.arms:
            F = self.kin.tcp(arm, sample.q[arm])
            M = marker_in_base_marker(sample, arm)
            fk[arm] = F[:3, 3]
            if self.cal is not None and arm in self.cal.marker_in_tcp:
                err = tcp_errors(self.cal, arm, F[None], M[None])
                measured[arm] = err.measured[0, :3, 3]
                pos_mm[arm] = float(err.pos_mm[0])
                rot_deg[arm] = float(err.rot_deg[0])
            else:
                measured[arm] = M[:3, 3]
                pos_mm[arm] = rot_deg[arm] = float("nan")
        point = LivePoint(sample.t, fk, measured, pos_mm, rot_deg)
        with self._lock:
            self._points.append(point)
            while self._points and self._points[0].t < sample.t - self.window_s:
                self._points.popleft()

    def points(self) -> list[LivePoint]:
        with self._lock:
            return list(self._points)
