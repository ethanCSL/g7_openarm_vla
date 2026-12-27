"""How far a hand gives way under a known weight: newtons without a force sensor.

A weight hung on a gripper pulls straight down with m g. With the arms still, two things tell
of it: the hand stays behind its command, and the motors report more torque. Both are fitted
here against the weights, relative to recordings of the same pose with nothing on the hook:

    lag  = compliance * (force - friction)       [mm]   labels.py judges jams by this lag
    J^T F = tau - tau(empty)                     [Nm]   what the contact model is given

Under too much weight the arm slides down: its controller lets the command follow the joints
once they lag too far. Such recordings are left out, and tell how much the arm can push at most.

The joints' friction takes up the first newtons, so it takes two weights to tell it from the
compliance. It also keeps a hand from going all the way back: empty recordings before and after
show how much.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.gravity import tilt_quat
from g7_openarm_optitrack.kinematics import ARMS, TcpKinematics

from .recording import RawRecording

GRAVITY = 9.81
PROBE = 1e-4  # rad
STILL_DEG_S = 2.0  # a joint faster than this is moved, not pulled
SLID_DEG = 0.5  # a held command that changes more than this
SAME_POSE_DEG = 4.0  # commands further apart than this are not the same pose
WEIGHTS_FILE = "weights.json"


class WeightsError(ValueError):
    pass


@dataclass(frozen=True)
class Hung:
    """One recording: the arm at rest with ``kg`` on its gripper."""

    trial: str
    arm: str
    kg: float
    q: np.ndarray  # (7,) medians
    command: np.ndarray
    tau: np.ndarray
    slid: bool = False  # the controller gave way


@dataclass(frozen=True)
class Compliance:
    """Of one arm in one pose, along gravity."""

    arm: str
    mm_per_n: float
    friction_n: float  # taken up before the hand moves; 0 when only one weight was hung
    scatter_mm: float  # rms, what the line leaves over, the empty recordings included
    torque_ratio: float  # force told by the motors over the real one: 1 is perfect
    torque_error_n: float  # rms, once that ratio is known
    too_much_n: float | None  # the least that made the arm slide down
    newtons: list[float]
    lag_mm: list[float]
    torque_n: list[float]

    def describe(self) -> list[str]:
        lines = [
            f"{self.arm} hand: gives way {self.mm_per_n:.2f} mm per newton beyond "
            f"{self.friction_n:.1f} N of friction, +-{self.scatter_mm:.1f} mm",
            f"  a lag of 10 mm means {10 / self.mm_per_n + self.friction_n:.1f} N"
            if self.mm_per_n > 0
            else "  WARNING it does not give way downwards: is the right arm named?",
        ]
        lines += [
            f"  {n:5.1f} N hung: lag {lag:5.1f} mm, the motors say {told:5.1f} N"
            for n, lag, told in zip(self.newtons, self.lag_mm, self.torque_n, strict=True)
        ]
        if self.too_much_n is not None:
            lines.append(
                f"  the arm slid down under {self.too_much_n:.1f} N: it cannot push harder here"
            )
        good = abs(self.torque_ratio - 1) < 0.3
        lines.append(
            f"  motor torques give {100 * self.torque_ratio:.0f}% of the force, "
            f"+-{self.torque_error_n:.1f} N: "
            + ("good enough as an input" if good else "WARNING rather trust the lag")
        )
        return lines


def read(rec: RawRecording) -> Hung:
    """The still pose of a recording made with --set arm=... --set kg=..."""
    told = rec.meta.get("conditions") or {}
    arm = str(told.get("arm", ""))
    try:
        kg = float(told["kg"])
    except (KeyError, ValueError) as e:
        raise WeightsError(f"{rec.trial}: record it with --set kg=0.5 (0 for empty)") from e
    if arm not in ARMS:
        raise WeightsError(f"{rec.trial}: record it with --set arm=left or --set arm=right")
    if rec.state is None or rec.cmd is None:
        raise WeightsError(f"{rec.trial}: no {'commands' if rec.state else 'state'} of the arms")
    part = slice(0, 7) if arm == "left" else slice(7, 14)
    q, t = rec.state.data["q"][:, part], rec.state.t
    command = rec.cmd.data["q"][:, part]
    seconds = max(t[-1] - t[0], 1e-3)
    if np.degrees(np.ptp(q, axis=0).max()) / seconds > STILL_DEG_S:
        raise WeightsError(f"{rec.trial}: the {arm} arm moved, hold it still")
    return Hung(
        rec.trial,
        arm,
        kg,
        np.median(q, axis=0),
        np.median(command, axis=0),
        np.median(rec.state.data["tau"][:, part], axis=0),
        slid=bool(np.degrees(np.ptp(command, axis=0).max()) > SLID_DEG),
    )


def jacobian(kin: TcpKinematics, arm: str, q: np.ndarray) -> np.ndarray:
    """(3, 7) TCP velocity per joint velocity, in base_link."""
    ends = np.concatenate([q + PROBE * np.eye(7), q - PROBE * np.eye(7)])
    p = kin.tcp(arm, ends)[:, :3, 3]
    return (p[:7] - p[7:]).T / (2 * PROBE)


def fit(
    hung: list[Hung], kin: TcpKinematics, base_tilt: tuple[float, float] = (0.0, 0.0)
) -> list[Compliance]:
    """One Compliance per arm that was recorded. ``base_tilt``: roll, pitch [deg]."""
    base = se3.from_pose(np.r_[np.zeros(3), tilt_quat(*base_tilt)])[:3, :3]
    down = base.T @ np.array([0.0, 0.0, -1.0])
    out = []
    for arm in ARMS:
        mine = [h for h in hung if h.arm == arm]
        if not mine:
            continue
        first = next((h for h in mine if h.kg == 0), None)
        if first is None:
            raise WeightsError(f"{arm}: begin with a recording of nothing, --set kg=0")
        slid = [h.kg * GRAVITY for h in mine if h.slid]
        # After it slid down it stands elsewhere, also for the recordings that follow.
        mine = [
            h
            for h in mine
            if not h.slid and np.degrees(np.abs(h.command - first.command)).max() < SAME_POSE_DEG
        ]
        empty, loaded = [h for h in mine if h.kg == 0], [h for h in mine if h.kg > 0]
        if not loaded:
            raise WeightsError(
                f"{arm}: no weight was held in the pose of the first recording; "
                + ("take a lighter one" if slid else "do not move the arm in between")
            )

        def lag(h: Hung, arm: str = arm) -> float:
            told, seen = kin.tcp(arm, np.stack([h.command, h.q]))[:, :3, 3]
            return float((seen - told) @ down) * 1e3

        zero_lag = [lag(h) for h in empty]
        zero_tau = np.mean([h.tau for h in empty], axis=0)
        J = jacobian(kin, arm, np.median([h.q for h in mine], axis=0))
        # Along gravity only: that the pull is straight down is known.
        along = J.T @ down
        n = np.array([h.kg * GRAVITY for h in loaded])
        lags = np.array([lag(h) for h in loaded]) - np.mean(zero_lag)
        told = np.array([-(h.tau - zero_tau) @ along / (along @ along) for h in loaded])
        if np.ptp(n) > 0:
            slope, at_zero = np.polyfit(n, lags, 1)
            friction = max(-at_zero / slope, 0.0) if slope > 0 else 0.0
        if np.ptp(n) == 0 or friction == 0.0:
            slope, friction = n @ lags / (n @ n), 0.0
        ratio = float(n @ told / (n @ n))
        rest = np.r_[lags - slope * (n - friction), zero_lag - np.mean(zero_lag)]
        order = np.argsort(n)
        out.append(
            Compliance(
                arm=arm,
                mm_per_n=float(slope),
                friction_n=float(friction),
                scatter_mm=float(np.sqrt(np.mean(rest**2))),
                torque_ratio=ratio,
                torque_error_n=float(np.sqrt(np.mean((told - ratio * n) ** 2))),
                too_much_n=min(slid) if slid else None,
                newtons=n[order].round(2).tolist(),
                lag_mm=lags[order].round(2).tolist(),
                torque_n=told[order].round(2).tolist(),
            )
        )
    return out


def save(found: list[Compliance], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({c.arm: asdict(c) for c in found}, indent=2) + "\n")
