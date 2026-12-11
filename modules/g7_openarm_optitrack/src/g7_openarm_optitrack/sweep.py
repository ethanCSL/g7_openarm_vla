"""Single-joint sweeps: a plan for the lowlevel's `pose` moves, and what an
OptiTrack recording of them says about every joint's axis.

Plan (``make_plan``). The arms hold a base pose while one joint at a time goes
to the low end of its range, up to the high end, back down (``cycles`` times),
then back to the base. Every step is one lowlevel `pose` move, a straight
joint-space line at constant joint speed (pose_mode.py), and consecutive poses
differ in that one joint only: each move is a constant-speed sweep of a single
joint. Both arms sweep the same joint together; an arm left out holds the base.
A joint's range is the base +- its amplitude, clipped to the lowlevel's
allowed_range (g7_openarm_lowlevel.poses).

Analysis (``fit_axis``, ``compare_axis``). While joint j of an arm turns alone,
the arm's rigid body turns about joint j's axis line, whatever X, Y and the
other joints are (calibration.py names X and Y):

    M_i = X F(q_i) Y = X Rot(axis_j, phi_i) X^-1 M_ref       (base rigid body frame)

so a sweep shows, per joint and without any calibration:
- scale: d(phi)/d(q_j), how far the rigid body turns per degree the motor
  reports. 1.000 when the reported angle is the joint's (gear ratio, encoder);
  a joint zero offset does not change it.
- hysteresis: phi at the same reported angle going up minus going down
  (backlash or elasticity between the encoder and the link).
- line fit: how well one fixed axis and phi = scale * q_j + c explain the
  rigid body's motion (residual, mm and deg).
and, with X from a calibration, in base_link against the URDF
(TcpKinematics.screws at the same joint angles):
- axis error: angle between the measured and the model's joint axis. Near
  180 deg the joint turns the other way than the model (direction sign). Zero
  offsets of the joints before j tilt it, so the joint-offset fit should take
  most of it away; what stays is a model or assembly difference.
- line distance: distance between the measured and the model's axis line,
  next to the TCP.
"""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

from . import se3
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
SAME_CONFIG_DEG = 2.0  # sweeps of a joint with the other joints this close fit together
MIN_POINT_ANGLE_DEG = 5.0  # samples turned less than this do not locate the axis line

# Verdicts.
SCALE_TOLERANCE = 0.02  # |scale - 1|
HYSTERESIS_DEG = 0.5
SIGN_FLIP_DEG = 90.0
AXIS_ERROR_DEG = 2.0  # after the joint offsets
LINE_DISTANCE_MM = 10.0  # after the joint offsets


# --------------------------------------------------------------------- plan


@dataclass(frozen=True)
class SweepSpec:
    """What to sweep (joint_sweep.toml). Angles in radians, ARM_JOINT order."""

    base: FloatArray  # (14,) the pose the arms hold, L1..L7, R1..R7
    amplitude: FloatArray  # (7,) per joint: sweep the base +- this
    joints: tuple[int, ...] = tuple(range(1, JOINTS_PER_ARM + 1))  # 1-based, in order
    arms: tuple[str, ...] = ARMS
    cycles: int = 1  # low -> high -> low this many times per joint
    speed: float | None = None  # rad/s; None: the lowlevel's pose_max_speed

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

    def replace(self, **changes: Any) -> SweepSpec:
        values = {
            "base": self.base,
            "amplitude": self.amplitude,
            "joints": self.joints,
            "arms": self.arms,
            "cycles": self.cycles,
            "speed": self.speed,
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


@dataclass(frozen=True)
class Step:
    """How the arms get to one pose of the plan."""

    joint: int | None  # 1-based joint that moves; None: several (the move to the base)
    end: str  # "base", "low" or "high"

    def describe(self, arms: Sequence[str]) -> str:
        if self.joint is None:
            return "base pose"
        side = "+".join(a[0].upper() for a in arms)
        verb = {"low": "down to low", "high": "up to high", "base": "back to base"}[self.end]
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


def make_plan(spec: SweepSpec, lower: npt.ArrayLike, upper: npt.ArrayLike) -> Plan:
    """The poses of ``spec`` inside [lower, upper] (14,) [rad] (allowed_range())."""
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    base = np.asarray(spec.base, dtype=np.float64)
    outside = [
        f"{'LR'[i // JOINTS_PER_ARM]}{i % JOINTS_PER_ARM + 1} = {np.degrees(base[i]):.1f} deg "
        f"(allowed [{np.degrees(lower[i]):.1f}, {np.degrees(upper[i]):.1f}])"
        for i in range(2 * JOINTS_PER_ARM)
        if not lower[i] <= base[i] <= upper[i]
    ]
    if outside:
        raise ValueError("base pose outside the allowed range: " + ", ".join(outside))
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
        idx = [_arm_index(arm, joint) for arm in spec.arms]
        q_low, q_high = base.copy(), base.copy()
        q_low[idx], q_high[idx] = low[idx], high[idx]
        sequence = [("low", q_low)] + [("high", q_high), ("low", q_low)] * spec.cycles
        sequence.append(("base", base))
        for end, q in sequence:
            poses.append(q)
            steps.append(Step(joint, end))
    return Plan(spec=spec, poses=np.array(poses), steps=steps, low=low, high=high)


# ----------------------------------------------------------------- analysis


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


@dataclass
class SweepGroup:
    """All sweeps of one joint of an arm with the other joints in one configuration."""

    arm: str
    joint: int  # 0-based
    sweeps: list[Sweep]

    @property
    def index(self) -> np.ndarray:
        return np.concatenate([s.index for s in self.sweeps])

    @property
    def direction(self) -> np.ndarray:
        return np.concatenate([np.full(len(s.index), s.direction) for s in self.sweeps])


def group_sweeps(
    sweeps: Sequence[Sweep], q: dict[str, np.ndarray], tol: float = np.deg2rad(SAME_CONFIG_DEG)
) -> list[SweepGroup]:
    """Sweeps of the same joint fit together when the other joints sat within ``tol``."""
    groups: list[tuple[SweepGroup, np.ndarray]] = []
    for sweep in sweeps:
        others = np.delete(np.median(q[sweep.arm][sweep.index], axis=0), sweep.joint)
        for group, ref in groups:
            if (
                group.arm == sweep.arm
                and group.joint == sweep.joint
                and np.max(np.abs(others - ref)) <= tol
            ):
                group.sweeps.append(sweep)
                break
        else:
            groups.append((SweepGroup(sweep.arm, sweep.joint, [sweep]), others))
    return [g for g, _ in sorted(groups, key=lambda item: (item[0].arm, item[0].joint))]


@dataclass
class AxisFit:
    """One joint's axis line, seen by the arm's rigid body (base rigid body frame)."""

    arm: str
    joint: int  # 0-based
    samples: int
    sweeps: int
    q_low: float  # [rad] reported joint angle range covered
    q_high: float
    config: FloatArray  # (7,) median reported joint angles of the arm
    axis: FloatArray  # (3,) unit, turning positively with the reported angle
    point: FloatArray  # (3,) a point on the axis line
    scale: float  # d(phi) / d(q_joint)
    hysteresis: float  # [rad] phi going up minus going down at the same angle; NaN: one way
    phi_rms: float  # [rad] residual of phi = scale * q + c
    pos_rms: float  # [m] rigid body origin, measured vs one fixed axis
    rot_rms: float  # [rad]

    @property
    def name(self) -> str:
        return f"{self.arm} J{self.joint + 1}"


def _rotation_about_line(axis: FloatArray, point: FloatArray, angles: FloatArray) -> FloatArray:
    """(n, 4, 4) rotations by ``angles`` (n,) about one line (unit ``axis`` through ``point``)."""
    R = Rotation.from_rotvec(np.outer(angles, axis)).as_matrix()
    T = np.zeros((len(angles), 4, 4))
    T[:, :3, :3] = R
    T[:, :3, 3] = point - R @ point
    T[:, 3, 3] = 1.0
    return T


def fit_axis(
    marker: npt.ArrayLike,
    q_joint: npt.ArrayLike,
    direction: npt.ArrayLike,
) -> tuple[FloatArray, FloatArray, float, float, float, float, float]:
    """Axis line of a single-joint motion of rigid body poses ``marker`` (n, 4, 4).

    Returns (axis, point, scale, hysteresis, phi_rms, pos_rms, rot_rms); see AxisFit.
    """
    M = np.asarray(marker, dtype=np.float64)
    qj = np.asarray(q_joint, dtype=np.float64)
    way = np.asarray(direction)
    if len(M) < 3:
        raise ValueError("an axis needs at least 3 samples")
    ref = int(np.argmin(np.abs(qj - np.median(qj))))
    G = M @ se3.inv(M[ref])
    R, t = G[:, :3, :3], G[:, :3, 3]
    r = se3.rotation_vectors(R)
    axis = np.linalg.svd(r, full_matrices=False)[2][0]
    phi = r @ axis
    # phi = scale * (q - q_ref) + c, one c per direction (the hysteresis).
    ways = [w for w in (1, -1) if np.any(way == w)]
    A = np.column_stack([qj - qj[ref]] + [(way == w).astype(float) for w in ways])
    coef = np.linalg.lstsq(A, phi, rcond=None)[0]
    if coef[0] < 0.0:
        axis, phi, coef = -axis, -phi, -coef
    scale = float(coef[0])
    c = dict(zip(ways, coef[1:], strict=True))
    hysteresis = float(c[1] - c[-1]) if len(ways) == 2 else float("nan")
    phi_hat = A @ coef
    phi_rms = float(np.sqrt(np.mean((phi - phi_hat) ** 2)))
    # A point on the line: (I - R_i) p = t_i; the least-norm solution is the
    # point of the line nearest the frame's origin.
    turned = np.abs(phi) >= np.deg2rad(MIN_POINT_ANGLE_DEG)
    if turned.sum() < 2:
        turned = np.ones(len(M), dtype=bool)
    stack = (np.eye(3)[None] - R[turned]).reshape(-1, 3)
    point = np.linalg.lstsq(stack, t[turned].reshape(-1), rcond=1e-9)[0]
    point = point - (point @ axis) * axis
    # One fixed axis: how far the rigid body is from where it would be.
    model = _rotation_about_line(axis, point, phi_hat) @ M[ref]
    pos_rms = float(np.sqrt(np.mean(np.sum((model[:, :3, 3] - M[:, :3, 3]) ** 2, axis=1))))
    rel = np.einsum("nji,njk->nik", model[:, :3, :3], M[:, :3, :3])
    rot_rms = float(np.deg2rad(np.sqrt(np.mean(se3.angle_deg(rel) ** 2))))
    return axis, point, scale, hysteresis, phi_rms, pos_rms, rot_rms


def fit_group(group: SweepGroup, q: np.ndarray, marker: np.ndarray) -> AxisFit:
    """``q`` (N, 7) and ``marker`` (N, 4, 4) of the group's arm, whole recording."""
    index = group.index
    qj = q[index, group.joint]
    axis, point, scale, hysteresis, phi_rms, pos_rms, rot_rms = fit_axis(
        marker[index], qj, group.direction
    )
    config = np.median(q[index], axis=0)
    return AxisFit(
        arm=group.arm,
        joint=group.joint,
        samples=len(index),
        sweeps=len(group.sweeps),
        q_low=float(qj.min()),
        q_high=float(qj.max()),
        config=config,
        axis=axis,
        point=point,
        scale=scale,
        hysteresis=hysteresis,
        phi_rms=phi_rms,
        pos_rms=pos_rms,
        rot_rms=rot_rms,
    )


@dataclass
class AxisCheck:
    """A measured axis line against the model's, in base_link."""

    angle: float  # [rad] between the directions, 0..pi
    distance: float  # [m] between the lines, next to the TCP


def compare_axis(
    fit: AxisFit,
    base_link_in_base_marker: npt.ArrayLike,
    kin: Any,
    offsets: npt.ArrayLike | None = None,
) -> AxisCheck:
    """``fit`` against the model's axis of the same joint at q + ``offsets`` (7,) [rad].

    ``kin`` is a TcpKinematics; ``base_link_in_base_marker`` is the calibration's X.
    """
    X = np.asarray(base_link_in_base_marker, dtype=np.float64)
    a = X[:3, :3].T @ fit.axis
    p = (se3.inv(X) @ np.append(fit.point, 1.0))[:3]
    q = fit.config + (np.zeros(JOINTS_PER_ARM) if offsets is None else np.asarray(offsets))
    screws = kin.screws(fit.arm, q[None])
    a_m, p_m = screws.axis[0, fit.joint], screws.point[0, fit.joint]
    tcp = screws.fk[0, :3, 3]
    near = p_m + ((tcp - p_m) @ a_m) * a_m  # model line, next to the TCP
    d = near - p
    distance = float(np.linalg.norm(d - (d @ a) * a))
    angle = float(np.arccos(np.clip(a @ a_m, -1.0, 1.0)))
    return AxisCheck(angle=angle, distance=distance)


@dataclass
class JointResult:
    fit: AxisFit
    model: AxisCheck | None = None  # the URDF at the reported angles
    corrected: AxisCheck | None = None  # the URDF at the reported angles + fitted offsets
    notes: list[str] = field(default_factory=list)

    def judge(self) -> list[str]:
        f = self.fit
        notes = []
        if abs(f.scale - 1.0) > SCALE_TOLERANCE:
            notes.append(
                f"turns {f.scale:.3f} deg per reported deg ({100 * (f.scale - 1):+.1f}%): "
                "gear ratio or encoder scale"
            )
        if np.isfinite(f.hysteresis) and abs(np.degrees(f.hysteresis)) > HYSTERESIS_DEG:
            notes.append(f"{np.degrees(f.hysteresis):+.2f} deg between going up and down: backlash")
        check = self.corrected or self.model
        if check is not None:
            angle = np.degrees(check.angle)
            if angle > SIGN_FLIP_DEG:
                notes.append(
                    f"axis {angle:.0f} deg from the URDF's: turns the opposite way (direction sign)"
                )
            elif angle > AXIS_ERROR_DEG:
                after = " after the joint offsets" if self.corrected is not None else ""
                notes.append(f"axis tilted {angle:.1f} deg from the URDF's{after}")
            if check.distance * 1000.0 > LINE_DISTANCE_MM and angle <= SIGN_FLIP_DEG:
                notes.append(f"axis line {1000 * check.distance:.0f} mm from the URDF's")
        self.notes = notes
        return notes

    def to_dict(self) -> dict[str, Any]:
        f = self.fit

        def check(c: AxisCheck | None) -> dict[str, float] | None:
            if c is None:
                return None
            return {"axis_error_deg": np.degrees(c.angle), "line_distance_mm": 1000 * c.distance}

        return {
            "arm": f.arm,
            "joint": f.joint + 1,
            "samples": f.samples,
            "sweeps": f.sweeps,
            "range_deg": [np.degrees(f.q_low), np.degrees(f.q_high)],
            "config_deg": np.degrees(f.config).tolist(),
            "scale": f.scale,
            "hysteresis_deg": None if not np.isfinite(f.hysteresis) else np.degrees(f.hysteresis),
            "phi_rms_deg": np.degrees(f.phi_rms),
            "line_fit_rms_mm": 1000 * f.pos_rms,
            "line_fit_rms_deg": np.degrees(f.rot_rms),
            "urdf": check(self.model),
            "urdf_with_offsets": check(self.corrected),
            "notes": list(self.notes),
        }


def fit_recording(
    t: np.ndarray, q: dict[str, np.ndarray], marker: dict[str, np.ndarray]
) -> tuple[list[Sweep], list[AxisFit]]:
    """Every single-joint sweep of the arms in ``q`` and one axis fit per joint group."""
    sweeps: list[Sweep] = []
    for arm in q:
        sweeps += find_sweeps(t, q[arm], arm)
    fits = [fit_group(g, q[g.arm], marker[g.arm]) for g in group_sweeps(sweeps, q)]
    return sweeps, fits


def _pair(result: JointResult, attr: str, scale: float, fmt: str) -> str:
    """``attr`` of the URDF check and of the offset-corrected check, "a / b"."""
    values = [
        fmt.format(scale * getattr(c, attr)) if c is not None else "-"
        for c in (result.model, result.corrected)
    ]
    return " / ".join(values)


def report_lines(results: Sequence[JointResult]) -> list[str]:
    """A table per arm of the joint results."""
    lines = []
    for arm in ARMS:
        rows = [r for r in results if r.fit.arm == arm]
        if not rows:
            continue
        lines.append(f"{arm} arm")
        lines.append(
            "  joint  range [deg]        n  scale   hyst  fit [deg|mm]   "
            "axis err [deg] URDF/+off   line [mm] URDF/+off"
        )
        for r in rows:
            f = r.fit
            hyst = "  -  " if not np.isfinite(f.hysteresis) else f"{np.degrees(f.hysteresis):+5.2f}"
            lines.append(
                f"  J{f.joint + 1}    {np.degrees(f.q_low):7.1f}..{np.degrees(f.q_high):6.1f} "
                f"{f.samples:6d}  {f.scale:5.3f}  {hyst}  "
                f"{np.degrees(f.phi_rms):4.2f}|{1000 * f.pos_rms:4.1f}     "
                f"{_pair(r, 'angle', 180.0 / np.pi, '{:6.2f}'):>17}     "
                f"{_pair(r, 'distance', 1000.0, '{:5.1f}'):>13}"
            )
            for note in r.notes:
                lines.append(f"         ! {note}")
    return lines
