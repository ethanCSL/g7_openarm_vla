"""Recording sessions shared by the live window and the terminal-only mode."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field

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
# static --auto: a joint this far from where the last capture was taken means a new
# pose; it is captured once the status stayed STILL this long without a break.
AUTO_MOVE_DEG = 5.0
AUTO_STILL_S = 1.0


def marker_in_base_marker(sample: Sample, arm: str) -> np.ndarray:
    return se3.inv(se3.from_pose(sample.mocap["base"])) @ se3.from_pose(sample.mocap[arm])


@dataclass
class Stillness:
    ok: bool
    text: str


def window_motion(
    q: dict[str, np.ndarray], marker: dict[str, np.ndarray]
) -> tuple[float, float, float]:
    """Over one window of samples, worst over the arms: joint span [deg] (largest
    peak-to-peak of any joint), marker RMS distance from its mean pose [mm] and [deg].

    ``q`` arm -> (n, 7) joint angles; ``marker`` arm -> (n, 4, 4) arm rigid body in
    the base rigid body's frame. A window is STILL when all three are within
    STILL_JOINT_DEG / STILL_MARKER_MM / STILL_MARKER_DEG (``is_still``).
    """
    worst_joint = max(float(np.degrees(np.ptp(v, axis=0).max())) for v in q.values())
    worst_mm = worst_deg = 0.0
    for M in marker.values():
        mean = se3.mean_pose(M)
        dist = np.linalg.norm(M[:, :3, 3] - mean[:3, 3], axis=1) * 1000.0
        rel = np.swapaxes(mean[:3, :3], 0, 1) @ M[:, :3, :3]
        worst_mm = max(worst_mm, float(np.sqrt(np.mean(dist**2))))
        worst_deg = max(worst_deg, float(np.sqrt(np.mean(se3.angle_deg(rel) ** 2))))
    return worst_joint, worst_mm, worst_deg


def is_still(joint_deg: float, marker_mm: float, marker_deg: float) -> bool:
    return (
        joint_deg <= STILL_JOINT_DEG
        and marker_mm <= STILL_MARKER_MM
        and marker_deg <= STILL_MARKER_DEG
    )


def still_samples(
    t: np.ndarray,
    q: dict[str, np.ndarray],
    marker: dict[str, np.ndarray],
    hold_s: float = 0.5,
    hz: float | None = None,
) -> np.ndarray:
    """(N,) True at every sample of a recording where ``static`` would have said STILL.

    The same test as ``StaticSession.stillness``: the window of the last
    ``hold_s`` seconds up to the sample (at least 60 % of its samples present)
    passes ``is_still`` for every arm given. Samples with a non-finite value
    are never still and break the windows they fall in.
    """
    n = len(t)
    if hz is None:
        dt = np.diff(t)
        hz = 1.0 / float(np.median(dt[dt > 0])) if np.any(dt > 0) else 100.0
    min_window = max(3, int(0.6 * hold_s * hz))
    finite = np.isfinite(t).copy()
    for arm in q:
        finite &= np.all(np.isfinite(q[arm]), axis=1)
        finite &= np.all(np.isfinite(marker[arm].reshape(n, -1)), axis=1)
    bad_before = np.concatenate([[0], np.cumsum(~finite)])  # non-finite samples before index
    start = np.searchsorted(t, t - hold_s, side="left")
    out = np.zeros(n, dtype=bool)
    for i in range(n):
        s = start[i]
        if i + 1 - s < min_window or bad_before[i + 1] - bad_before[s] > 0:
            continue
        window_q = {arm: v[s : i + 1] for arm, v in q.items()}
        # Cheap test first: most moving samples fail on the joints alone.
        if max(np.degrees(np.ptp(v, axis=0).max()) for v in window_q.values()) > STILL_JOINT_DEG:
            continue
        out[i] = is_still(*window_motion(window_q, {a: m[s : i + 1] for a, m in marker.items()}))
    return out


def runs(mask: np.ndarray) -> np.ndarray:
    """(N,) label of the stretch of consecutive True samples each sample is in; -1 where False."""
    mask = np.asarray(mask, dtype=bool)
    starts = mask & ~np.concatenate([[False], mask[:-1]])
    labels = np.cumsum(starts) - 1
    return np.where(mask, labels, -1)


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
        worst_joint, worst_mm, worst_deg = window_motion(
            {arm: np.stack([s.q[arm] for s in window]) for arm in self.arms},
            {arm: np.stack([marker_in_base_marker(s, arm) for s in window]) for arm in self.arms},
        )
        ok = is_still(worst_joint, worst_mm, worst_deg)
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
        q = {arm: np.stack([s.q[arm] for s in self.captures]) for arm in self.arms}
        try:
            cal = solve(fk, marker, q=q)
        except CalibrationError as e:
            self.cal_error = str(e)
            return
        cal.sources = [str(self.log.path)]
        cal.bodies = self.bodies
        self.cal = cal
        self.cal_error = ""
        self.errors = {arm: tcp_errors(cal, arm, fk[arm], marker[arm]) for arm in self.arms}


class AutoCapture:
    """``static --auto``: capture each new pose once, without a key press.

    A pose is new when any joint is more than ``move_deg`` from where the last
    capture was taken (at start: from where the arms were). It is captured once
    ``StaticSession.stillness`` has been STILL for ``still_s`` without a break.
    The arms that sit still at start are not captured. A manual capture counts
    as the capture of the current pose; after an undo the current pose is
    captured again once it is still. Only reads the streams: it never moves the
    robot, so the arms are moved by someone else (e.g. the console's pose commands).
    """

    def __init__(
        self, session: StaticSession, move_deg: float = AUTO_MOVE_DEG, still_s: float = AUTO_STILL_S
    ) -> None:
        self.session = session
        self.move_deg = move_deg
        self.still_s = still_s
        self.reference: dict[str, np.ndarray] | None = None
        self.moved = False
        self.still_since: float | None = None
        self.phase = "waiting for data"
        self.status = "auto: waiting for synchronised data"
        self._captures = len(session.captures)

    def _largest_change(self, sample: Sample) -> tuple[str, float]:
        assert self.reference is not None
        joint, change = "", 0.0
        for arm in self.session.arms:
            delta = np.degrees(np.abs(np.asarray(sample.q[arm]) - self.reference[arm]))
            k = int(np.argmax(delta))
            if delta[k] > change:
                joint, change = f"{arm} J{k + 1}", float(delta[k])
        return joint, change

    def _sync_with_manual_keys(self) -> None:
        count = len(self.session.captures)
        if count > self._captures:  # captured by hand: that was this pose
            self.reference = {a: self.session.captures[-1].q[a].copy() for a in self.session.arms}
            self.moved = False
            self.still_since = None
        elif count < self._captures:  # undone: take the current pose again
            self.moved = True
            self.still_since = None
        self._captures = count

    def poll(self, now: float) -> str | None:
        """Call regularly; returns the capture message when it captured."""
        self._sync_with_manual_keys()
        latest = self.session.latest()
        if latest is None:
            return None
        if self.reference is None:
            self.reference = {arm: np.asarray(latest.q[arm]).copy() for arm in self.session.arms}
        if not self.moved:
            joint, change = self._largest_change(latest)
            if change <= self.move_deg:
                self.phase = "waiting for a new pose"
                self.status = (
                    f"auto: waiting for a new pose (largest joint change {change:.1f} deg, "
                    f"needs > {self.move_deg:.0f})"
                )
                return None
            self.moved = True
            self.status = f"auto: {joint} moved {change:.1f} deg: new pose"
        still, _ = self.session.stillness()
        if not still.ok:
            self.still_since = None
            self.phase = "new pose, moving"
            self.status = f"auto: new pose, waiting for {self.still_s:.1f} s STILL"
            return None
        if self.still_since is None:
            self.still_since = now
        if now - self.still_since < self.still_s:
            self.phase = "new pose, still"
            self.status = f"auto: STILL for {now - self.still_since:.1f} of {self.still_s:.1f} s"
            return None
        message = self.session.capture()
        self.still_since = None
        if len(self.session.captures) > self._captures:
            self._captures = len(self.session.captures)
            self.reference = {a: self.session.captures[-1].q[a].copy() for a in self.session.arms}
            self.moved = False
            self.phase = "captured"
            self.status = f"auto: captured pose #{self._captures}, waiting for a new pose"
        else:
            self.status = f"auto: {message}"
        return f"auto: {message}"


@dataclass
class LivePoint:
    t: float
    fk: dict[str, np.ndarray]  # arm -> (3,) FK TCP position in base_link
    measured: dict[str, np.ndarray]  # arm -> (3,) OptiTrack TCP (calibrated) or raw marker
    pos_mm: dict[str, float]
    rot_deg: dict[str, float]
    base_mm: dict[str, float] = field(default_factory=dict)  # error without the corrections


class DynamicSession:
    """Log every synchronised sample; keep a rolling window for the live plot.

    With a ``baseline`` (the same recording's calibration without joint
    offsets), every sample also gets the error without the corrections, and the
    session keeps the running RMS of both.
    """

    def __init__(
        self,
        kin: TcpKinematics,
        arms: tuple[str, ...],
        log: CsvLog,
        cal: Calibration | None,
        window_s: float,
        baseline: Calibration | None = None,
    ) -> None:
        self.kin = kin
        self.arms = arms
        self.log = log
        self.cal = cal
        self.baseline = baseline
        self.window_s = window_s
        self.finished = False  # set by whoever drives the arms
        self._points: deque[LivePoint] = deque()
        self._lock = threading.Lock()
        self._sums = {arm: [0, 0.0, 0.0] for arm in arms}  # n, sum sq corrected, baseline

    def on_sample(self, sample: Sample) -> None:
        self.log.write(sample)
        fk, measured, pos_mm, rot_deg, base_mm = {}, {}, {}, {}, {}
        for arm in self.arms:
            calibrated = self.cal is not None and arm in self.cal.marker_in_tcp
            # FK at q + the calibration's joint offsets (zeros when it has none).
            q = self.cal.model_q(arm, sample.q[arm]) if calibrated else sample.q[arm]
            F = self.kin.tcp(arm, q)
            M = marker_in_base_marker(sample, arm)
            fk[arm] = F[:3, 3]
            if calibrated:
                err = tcp_errors(self.cal, arm, F[None], M[None])
                measured[arm] = err.measured[0, :3, 3]
                pos_mm[arm] = float(err.pos_mm[0])
                rot_deg[arm] = float(err.rot_deg[0])
            else:
                measured[arm] = M[:3, 3]
                pos_mm[arm] = rot_deg[arm] = float("nan")
            if self.baseline is not None and arm in self.baseline.marker_in_tcp:
                F0 = self.kin.tcp(arm, self.baseline.model_q(arm, sample.q[arm]))
                base_mm[arm] = float(tcp_errors(self.baseline, arm, F0[None], M[None]).pos_mm[0])
        point = LivePoint(sample.t, fk, measured, pos_mm, rot_deg, base_mm)
        with self._lock:
            for arm in self.arms:
                if np.isfinite(pos_mm[arm]):
                    sums = self._sums[arm]
                    sums[0] += 1
                    sums[1] += pos_mm[arm] ** 2
                    sums[2] += base_mm.get(arm, 0.0) ** 2
            self._points.append(point)
            while self._points and self._points[0].t < sample.t - self.window_s:
                self._points.popleft()

    def points(self) -> list[LivePoint]:
        with self._lock:
            return list(self._points)

    def running_rms(self) -> dict[str, tuple[int, float, float | None]]:
        """arm -> (samples, RMS with the corrections, RMS without or None) [mm]."""
        with self._lock:
            return {
                arm: (
                    n,
                    float(np.sqrt(sq / n)) if n else float("nan"),
                    float(np.sqrt(sq0 / n)) if n and self.baseline is not None else None,
                )
                for arm, (n, sq, sq0) in self._sums.items()
            }
