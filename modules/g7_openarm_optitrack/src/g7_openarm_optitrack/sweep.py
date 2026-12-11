"""Single-joint sweeps: a plan for the lowlevel's `pose` moves, and where a
recording of them holds one joint turning alone.

Plan (``make_plan``). The arms hold a base pose while one joint at a time goes
to the low end of its range, up to the high end, back down (``cycles`` times),
then back to the middle. Every step is one lowlevel `pose` move, a straight
joint-space line at constant joint speed (pose_mode.py), and consecutive poses
of a sweep differ in that one joint only: each move is a constant-speed sweep
of a single joint. Both arms sweep the same joint together; an arm left out
holds the base. A joint's range is the base +- its amplitude, clipped to the
lowlevel's allowed_range (g7_openarm_lowlevel.poses).

A joint can have a hold: other joints set elsewhere than the base while it
sweeps (``[hold]`` in joint_sweep.toml), so that gravity turns it harder. The
arms move to the hold pose before that joint's sweeps (several joints at once)
and back to the base after them.

Sweeps (``find_sweeps``): stretches of a recording where one joint of an arm
turned and every other joint of that arm stood still, ends trimmed.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .kinematics import ARMS, JOINTS_PER_ARM

FloatArray = npt.NDArray[np.float64]

SPEC_FILE = "joint_sweep.toml"

# Plan.
MIN_RANGE_DEG = 10.0  # a swept joint must cover at least this (after clipping)
INSIDE_RAD = 1e-6  # keep clipped ends this far inside allowed_range (file rounding)
# Estimated time of a `pose` move: InitialPoseSequencer's minimum duration, then
# pose_mode's settle check (SETTLE_TIME plus the reference generator's ramps).
MOVE_MIN_S = 2.0
MOVE_SETTLE_S = 1.5

# Finding sweeps in a recording.
VELOCITY_WINDOW_S = 0.2  # joint velocity from a central difference over this span
MIN_SWEEP_SPEED = 0.02  # rad/s; slower is not a sweep
OTHER_JOINT_RATIO = 0.15  # every other joint of the arm slower than this x the swept one
MIN_SWEEP_SPAN_DEG = 10.0
MIN_SWEEP_S = 1.0
TRIM_S = 0.3  # dropped at both ends of a sweep (the reference generator's ramps)
MERGE_GAP_S = 0.2  # a sweep interrupted shorter than this is one sweep


# --------------------------------------------------------------------- plan

Hold = Mapping[int, float]  # 1-based joint -> angle [rad], the same on both arms


@dataclass(frozen=True)
class SweepSpec:
    """What to sweep (joint_sweep.toml). Angles in radians, ARM_JOINT order."""

    base: FloatArray  # (14,) the pose the arms hold, L1..L7, R1..R7
    amplitude: FloatArray  # (7,) per joint: sweep the base +- this
    joints: tuple[int, ...] = tuple(range(1, JOINTS_PER_ARM + 1))  # 1-based, in order
    arms: tuple[str, ...] = ARMS
    cycles: int = 1  # low -> high -> low this many times per joint
    speed: float | None = None  # rad/s; None: the lowlevel's pose_max_speed
    hold: Mapping[int, Hold] = field(default_factory=dict)  # swept joint -> its hold

    def __post_init__(self) -> None:
        if np.shape(self.base) != (2 * JOINTS_PER_ARM,) or not np.all(np.isfinite(self.base)):
            raise ValueError(f"base must be {2 * JOINTS_PER_ARM} finite angles")
        if np.shape(self.amplitude) != (JOINTS_PER_ARM,) or not np.all(
            np.isfinite(self.amplitude) & (np.asarray(self.amplitude) >= 0.0)
        ):
            raise ValueError(f"amplitude must be {JOINTS_PER_ARM} angles >= 0")
        if not self.joints or len(set(self.joints)) != len(self.joints):
            raise ValueError("joints must be distinct joint numbers")
        if any(not 1 <= j <= JOINTS_PER_ARM for j in self.joints):
            raise ValueError(f"joints are numbered 1-{JOINTS_PER_ARM}, got {self.joints}")
        if not self.arms or any(arm not in ARMS for arm in self.arms):
            raise ValueError(f"arms must be some of {ARMS}, got {self.arms}")
        if self.cycles < 1:
            raise ValueError(f"cycles must be 1 or more, got {self.cycles}")
        if self.speed is not None and not (np.isfinite(self.speed) and self.speed > 0.0):
            raise ValueError(f"speed must be positive, got {self.speed}")
        for joint, hold in self.hold.items():
            if not 1 <= joint <= JOINTS_PER_ARM:
                raise ValueError(f"hold for J{joint}: joints are numbered 1-{JOINTS_PER_ARM}")
            for other, angle in hold.items():
                if not 1 <= other <= JOINTS_PER_ARM or other == joint:
                    raise ValueError(f"hold for J{joint} sets J{other}: not another joint")
                if not np.isfinite(angle):
                    raise ValueError(f"hold for J{joint}: J{other} is not a finite angle")

    def replace(self, **changes: Any) -> SweepSpec:
        values = {
            "base": self.base,
            "amplitude": self.amplitude,
            "joints": self.joints,
            "arms": self.arms,
            "cycles": self.cycles,
            "speed": self.speed,
            "hold": self.hold,
        }
        values.update({k: v for k, v in changes.items() if v is not None})
        return SweepSpec(**values)


def _numbers(value: Any, count: int, what: str) -> FloatArray:
    if (
        not isinstance(value, list)
        or len(value) != count
        or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in value)
    ):
        raise ValueError(f"{what} must be {count} numbers (degrees)")
    return np.deg2rad(np.array(value, dtype=np.float64))


def _joint_number(name: Any, what: str) -> int:
    if not isinstance(name, str) or name[:1] not in ("J", "j") or not name[1:].isdigit():
        raise ValueError(f"{what}: {name!r} is not a joint name like J4")
    return int(name[1:])


def _parse_hold(data: Any) -> dict[int, dict[int, float]]:
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("[hold] must be a table: J5 = { J4 = -60.0, J6 = 25.0 }")
    hold: dict[int, dict[int, float]] = {}
    for name, values in data.items():
        joint = _joint_number(name, "hold")
        if not isinstance(values, dict):
            raise ValueError(f"hold.{name} must be a table of joint angles (degrees)")
        hold[joint] = {}
        for other_name, angle in values.items():
            other = _joint_number(other_name, f"hold.{name}")
            if not isinstance(angle, int | float) or isinstance(angle, bool):
                raise ValueError(f"hold.{name}.{other_name} must be a number (degrees)")
            hold[joint][other] = float(np.deg2rad(angle))
    return hold


def parse_spec(data: dict[str, Any]) -> SweepSpec:
    """joint_sweep.toml contents (degrees) -> SweepSpec (radians)."""
    base = data.get("base")
    if not isinstance(base, dict):
        raise ValueError("missing [base] with left and right")
    q = np.concatenate([_numbers(base.get(arm), JOINTS_PER_ARM, f"base.{arm}") for arm in ARMS])
    amplitude = _numbers(data.get("amplitude"), JOINTS_PER_ARM, "amplitude")
    joints = data.get("joints", list(range(1, JOINTS_PER_ARM + 1)))
    arms = data.get("arms", list(ARMS))
    if not isinstance(joints, list) or not all(type(j) is int for j in joints):
        raise ValueError("joints must be a list of joint numbers")
    if not isinstance(arms, list) or not all(isinstance(a, str) for a in arms):
        raise ValueError("arms must be a list of arm names")
    cycles = data.get("cycles", 1)
    if type(cycles) is not int:
        raise ValueError("cycles must be an integer")
    speed = data.get("speed")
    if speed is not None and (not isinstance(speed, int | float) or isinstance(speed, bool)):
        raise ValueError("speed must be a number (rad/s)")
    return SweepSpec(
        base=q,
        amplitude=amplitude,
        joints=tuple(joints),
        arms=tuple(arms),
        cycles=cycles,
        speed=None if speed is None else float(speed),
        hold=_parse_hold(data.get("hold")),
    )


def load_spec(path: str | Path) -> SweepSpec:
    path = Path(path)
    with path.open("rb") as file:
        data = tomllib.load(file)
    try:
        return parse_spec(data)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def default_spec_file() -> Path:
    """``joint_sweep.toml`` next to the config.toml in use."""
    from g7_openarm_config.loader import find_config_path

    return find_config_path().parent / SPEC_FILE


def hold_text(hold: Hold) -> str:
    return ", ".join(f"J{j} {np.degrees(a):+.0f}" for j, a in sorted(hold.items()))


@dataclass(frozen=True)
class Step:
    """How the arms get to one pose of the plan."""

    joint: int | None  # 1-based joint that turns alone; None: several (base / hold)
    end: str  # "base", "low", "high", or "hold" (into the hold pose of `for_joint`)
    for_joint: int | None = None
    hold: str = ""  # hold_text of the hold

    def describe(self, arms: Sequence[str]) -> str:
        if self.joint is None:
            if self.end == "hold":
                return f"hold for the J{self.for_joint} sweeps: {self.hold}"
            return "base pose"
        side = "+".join(a[0].upper() for a in arms)
        verb = {"low": "down to low", "high": "up to high", "base": "back to the middle"}[self.end]
        return f"{side} J{self.joint} {verb}"


@dataclass
class Plan:
    spec: SweepSpec
    poses: FloatArray  # (N, 14) [rad], the lowlevel's pose 1..N
    steps: list[Step]
    low: FloatArray  # (14,) [rad] low end per joint (the base where not swept)
    high: FloatArray  # (14,)

    def moves(self, start: npt.ArrayLike) -> list[tuple[FloatArray, FloatArray]]:
        """(from, to) of every move, starting at ``start`` (14,)."""
        return list(pairwise([np.asarray(start, dtype=np.float64), *self.poses]))

    def duration(self, start: npt.ArrayLike, speed: float) -> float:
        """Estimated seconds for the whole plan at ``speed`` [rad/s]."""
        total = 0.0
        for a, b in self.moves(start):
            total += max(MOVE_MIN_S, float(np.max(np.abs(b - a))) / speed) + MOVE_SETTLE_S
        return total

    def to_toml(self, header: str = "") -> str:
        """The plan as a lowlevel pose file (``[[pose]]`` tables, degrees)."""
        lines = [f"# {line}".rstrip() for line in header.splitlines()]
        if lines:
            lines.append("")
        for k, (q, step) in enumerate(zip(self.poses, self.steps, strict=True), start=1):
            deg = np.degrees(q)
            lines.append(f"[[pose]] # {k}: {step.describe(self.spec.arms)}")
            for arm, values in (("left", deg[:JOINTS_PER_ARM]), ("right", deg[JOINTS_PER_ARM:])):
                lines.append(f"{arm:5s} = [ " + ", ".join(f"{v:11.6f}" for v in values) + " ]")
            lines.append("")
        return "\n".join(lines)


def _arm_index(arm: str, joint: int) -> int:
    """ARM_JOINT index of a 1-based joint of an arm."""
    return ARMS.index(arm) * JOINTS_PER_ARM + joint - 1


def _outside(q: FloatArray, lower: FloatArray, upper: FloatArray) -> list[str]:
    return [
        f"{'LR'[i // JOINTS_PER_ARM]}{i % JOINTS_PER_ARM + 1} = {np.degrees(q[i]):.1f} deg "
        f"(allowed [{np.degrees(lower[i]):.1f}, {np.degrees(upper[i]):.1f}])"
        for i in range(2 * JOINTS_PER_ARM)
        if not lower[i] <= q[i] <= upper[i]
    ]


def make_plan(spec: SweepSpec, lower: npt.ArrayLike, upper: npt.ArrayLike) -> Plan:
    """The poses of ``spec`` inside [lower, upper] (14,) [rad] (allowed_range())."""
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    base = np.asarray(spec.base, dtype=np.float64)
    outside = _outside(base, lower, upper)
    if outside:
        raise ValueError("base pose outside the allowed range: " + ", ".join(outside))
    centre: dict[int, FloatArray] = {}  # per joint: the pose its sweeps start from
    for joint in spec.joints:
        q = base.copy()
        for other, angle in spec.hold.get(joint, {}).items():
            for arm in spec.arms:
                q[_arm_index(arm, other)] = angle
        outside = _outside(q, lower, upper)
        if outside:
            raise ValueError(f"hold for J{joint} outside the allowed range: " + ", ".join(outside))
        centre[joint] = q
    low, high = base.copy(), base.copy()
    for arm in spec.arms:
        for joint in spec.joints:
            i = _arm_index(arm, joint)
            amp = spec.amplitude[joint - 1]
            low[i] = max(base[i] - amp, lower[i] + INSIDE_RAD)
            high[i] = min(base[i] + amp, upper[i] - INSIDE_RAD)
            span = np.degrees(high[i] - low[i])
            if span < MIN_RANGE_DEG:
                raise ValueError(
                    f"{arm} J{joint} would sweep only {span:.1f} deg "
                    f"([{np.degrees(low[i]):.1f}, {np.degrees(high[i]):.1f}]); "
                    f"at least {MIN_RANGE_DEG:.0f} needed: change its amplitude or the base"
                )
    poses = [base]
    steps = [Step(None, "base")]
    for joint in spec.joints:
        held = spec.hold.get(joint)
        start = centre[joint]
        if held:
            poses.append(start)
            steps.append(Step(None, "hold", joint, hold_text(held)))
        idx = [_arm_index(arm, joint) for arm in spec.arms]
        q_low, q_high = start.copy(), start.copy()
        q_low[idx], q_high[idx] = low[idx], high[idx]
        sequence = [("low", q_low)] + [("high", q_high), ("low", q_low)] * spec.cycles
        sequence.append(("base", start))
        for end, q in sequence:
            poses.append(q)
            steps.append(Step(joint, end))
        if held:
            poses.append(base)
            steps.append(Step(None, "base"))
    return Plan(spec=spec, poses=np.array(poses), steps=steps, low=low, high=high)


# ------------------------------------------------------------------- sweeps


@dataclass(frozen=True)
class Sweep:
    """Samples where one joint of an arm turned alone, in one direction."""

    arm: str
    joint: int  # 0-based
    direction: int  # +1 the joint angle rose, -1 it fell
    index: np.ndarray  # sample indices into the recording

    @property
    def name(self) -> str:
        return f"{self.arm} J{self.joint + 1} {'up' if self.direction > 0 else 'down'}"


def joint_velocity(t: npt.ArrayLike, q: npt.ArrayLike, window: float = VELOCITY_WINDOW_S):
    """(N, 7) joint velocity: central difference over ``window`` seconds."""
    t = np.asarray(t, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    lo = np.searchsorted(t, t - window / 2.0, side="left")
    hi = np.searchsorted(t, t + window / 2.0, side="right") - 1
    hi = np.maximum(hi, lo)
    dt = t[hi] - t[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        dq = (q[hi] - q[lo]) / dt[:, None]
    dq[dt <= 0.0] = np.nan
    return dq


def _runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """(label, start, stop) of every run of equal labels."""
    out = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((int(labels[start]), start, i))
            start = i
    return out


def find_sweeps(
    t: npt.ArrayLike,
    q: npt.ArrayLike,
    arm: str,
    *,
    min_speed: float = MIN_SWEEP_SPEED,
    other_ratio: float = OTHER_JOINT_RATIO,
    min_span: float = np.deg2rad(MIN_SWEEP_SPAN_DEG),
    min_duration: float = MIN_SWEEP_S,
    trim: float = TRIM_S,
) -> list[Sweep]:
    """Stretches of a recording where one joint of ``arm`` turned and the others did not."""
    t = np.asarray(t, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if len(t) < 3:
        return []
    dq = joint_velocity(t, q)
    speed = np.abs(dq)
    finite = np.all(np.isfinite(speed), axis=1) & np.all(np.isfinite(q), axis=1)
    speed = np.where(finite[:, None], speed, 0.0)
    joint = np.argmax(speed, axis=1)
    top = speed[np.arange(len(t)), joint]
    others = speed.copy()
    others[np.arange(len(t)), joint] = 0.0
    alone = finite & (top >= min_speed) & (others.max(axis=1) <= other_ratio * top)
    sign = np.sign(dq[np.arange(len(t)), joint])
    labels = np.where(alone, (joint + 1) * sign, 0).astype(int)
    # Close short interruptions inside a sweep.
    runs = _runs(labels)
    for k in range(1, len(runs) - 1):
        label, start, stop = runs[k]
        if (
            label == 0
            and runs[k - 1][0] != 0
            and runs[k - 1][0] == runs[k + 1][0]
            and t[stop - 1] - t[start] <= MERGE_GAP_S
        ):
            labels[start:stop] = runs[k - 1][0]
    sweeps = []
    for label, start, stop in _runs(labels):
        if label == 0:
            continue
        j = abs(label) - 1
        keep = (t[start:stop] >= t[start] + trim) & (t[start:stop] <= t[stop - 1] - trim)
        index = np.arange(start, stop)[keep]
        if len(index) < 3:
            continue
        span = float(np.ptp(q[index, j]))
        if t[index[-1]] - t[index[0]] < min_duration or span < min_span:
            continue
        sweeps.append(Sweep(arm=arm, joint=j, direction=int(np.sign(label)), index=index))
    return sweeps
