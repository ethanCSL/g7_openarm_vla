"""Checks on a list of dual-arm joint poses before the static calibration uses them.

Forward kinematics only (pinnzoo, as ``static`` uses); the self-collision part
lives in scripts/check_optitrack_poses.py. Poses are (N, 14) joint angles in
radians, left J1..J7 then right J1..J7.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from . import se3
from .calibration import CalibrationError, _hand_eye, solve
from .kinematics import ARMS, JOINTS_PER_ARM, TcpKinematics

# Rules from the calibration plan (optitrack_poses.toml header).
STEP_ROTATION_DEG = (20.0, 45.0)  # TCP orientation change between consecutive poses
MAX_OFFSET_M = 0.15  # TCP distance from its initial_pos position
MIN_STEP_JOINT_DEG = 8.0  # every arm moves a joint this much per step (static --auto: 5 deg)
MIN_AXIS_SPAN_DEG = 20.0  # rotation range covered about each TCP axis
AXES = ("pitch", "swing", "twist")  # initial_pos TCP frame x, y, z


@dataclass
class ArmReport:
    step_deg: np.ndarray  # (N-1,) TCP rotation between consecutive poses
    pair_min_deg: float  # smallest / largest TCP rotation between any two poses
    pair_max_deg: float
    offset_m: np.ndarray  # (N,) TCP distance from the initial_pos TCP
    rotation_deg: np.ndarray  # (N, 3) rotation vector from the initial_pos TCP, in its frame
    step_joint_deg: np.ndarray  # (N-1,) largest joint change between consecutive poses
    hand_eye: str = ""  # "" when calibration._hand_eye accepts the poses
    axis_singular: tuple[float, float, float] = (0.0, 0.0, 0.0)  # / sqrt(pairs), like _hand_eye
    pairs_used: int = 0

    @property
    def span_deg(self) -> np.ndarray:
        return self.rotation_deg.max(axis=0) - self.rotation_deg.min(axis=0)


@dataclass
class FitReport:
    ok: bool
    text: str


@dataclass
class PoseReport:
    arms: dict[str, ArmReport]
    fit: FitReport
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def arm_q(poses: npt.ArrayLike, arm: str) -> np.ndarray:
    q = np.asarray(poses, dtype=np.float64)
    k = ARMS.index(arm)
    return q[:, k * JOINTS_PER_ARM : (k + 1) * JOINTS_PER_ARM]


def _pair_axes(fk: np.ndarray) -> tuple[np.ndarray, int]:
    """Singular values of the pairwise rotation axes, scaled like calibration._hand_eye."""
    i, j = np.triu_indices(len(fk), k=1)
    alpha = se3.rotation_vectors(se3.inv(fk[i]) @ fk[j])
    angle = np.degrees(np.linalg.norm(alpha, axis=1))
    keep = (angle > 10.0) & (angle < 170.0)
    if keep.sum() < 2:
        return np.zeros(3), int(keep.sum())
    axes = alpha[keep] / np.linalg.norm(alpha[keep], axis=1, keepdims=True)
    singular = np.zeros(3)
    values = np.linalg.svd(axes, compute_uv=False)  # fewer than 3 with only 2 pairs
    singular[: len(values)] = values / np.sqrt(keep.sum())
    return singular, int(keep.sum())


def arm_report(kin: TcpKinematics, arm: str, q: np.ndarray, home: np.ndarray) -> ArmReport:
    fk = kin.tcp(arm, q)
    fk_home = kin.tcp(arm, home)
    step = se3.angle_deg(np.swapaxes(fk[:-1, :3, :3], -1, -2) @ fk[1:, :3, :3])
    i, j = np.triu_indices(len(fk), k=1)
    pairs = se3.angle_deg(np.swapaxes(fk[i, :3, :3], -1, -2) @ fk[j, :3, :3])
    rotation = np.degrees(se3.rotation_vectors(fk_home[:3, :3].T @ fk[:, :3, :3]))
    singular, used = _pair_axes(fk)
    report = ArmReport(
        step_deg=np.atleast_1d(step),
        pair_min_deg=float(pairs.min()) if len(pairs) else 0.0,
        pair_max_deg=float(pairs.max()) if len(pairs) else 0.0,
        offset_m=np.linalg.norm(fk[:, :3, 3] - fk_home[:3, 3], axis=1),
        rotation_deg=rotation,
        step_joint_deg=np.degrees(np.abs(np.diff(q, axis=0)).max(axis=1)),
        axis_singular=(float(singular[0]), float(singular[1]), float(singular[2])),
        pairs_used=used,
    )
    try:
        # Markers rigidly on the TCP: the hand-eye start sees the same rotations.
        _hand_eye(fk, fk)
    except CalibrationError as e:
        report.hand_eye = str(e)
    return report


def synthetic_fit(
    kin: TcpKinematics,
    poses: np.ndarray,
    arms: tuple[str, ...] = ARMS,
    noise_mm: float = 0.3,
    noise_deg: float = 0.1,
    seed: int = 0,
) -> FitReport:
    """Feed the FK poses through ``solve`` with made-up rigid-body placements and
    OptiTrack-sized noise; the fit must find the placements again."""
    rng = np.random.default_rng(seed)

    def transform(max_angle: float, max_offset: float) -> np.ndarray:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        return se3.from_rotvec(axis * max_angle, rng.uniform(-1, 1, 3) * max_offset)

    X = transform(np.deg2rad(120.0), 0.5)
    Y = {arm: transform(np.deg2rad(60.0), 0.08) for arm in arms}
    fk = {arm: kin.tcp(arm, arm_q(poses, arm)) for arm in arms}
    marker = {}
    for arm in arms:
        M = X @ fk[arm] @ Y[arm]
        for k in range(len(M)):
            M[k] = M[k] @ se3.from_rotvec(
                rng.normal(size=3) * np.deg2rad(noise_deg), rng.normal(size=3) * noise_mm / 1000
            )
        marker[arm] = M
    try:
        cal = solve(fk, marker)
    except CalibrationError as e:
        return FitReport(False, f"solve failed: {e}")
    worst_mm = worst_deg = 0.0
    for T_fit, T_true in [(cal.base_link_in_base_marker, X)] + [
        (cal.marker_in_tcp[arm], Y[arm]) for arm in arms
    ]:
        worst_mm = max(worst_mm, float(np.linalg.norm(T_fit[:3, 3] - T_true[:3, 3])) * 1000)
        worst_deg = max(worst_deg, float(se3.angle_deg(T_fit[:3, :3].T @ T_true[:3, :3])))
    ok = worst_mm < 2.0 and worst_deg < 0.5
    rms = ", ".join(f"{arm} rms {s.rms_mm:.2f} mm" for arm, s in cal.stats.items())
    return FitReport(
        ok,
        f"solve with {noise_mm} mm / {noise_deg} deg noise: placements recovered within "
        f"{worst_mm:.2f} mm / {worst_deg:.3f} deg ({rms})",
    )


def check_poses(
    kin: TcpKinematics, poses: npt.ArrayLike, home: npt.ArrayLike, count: tuple[int, int] = (20, 24)
) -> PoseReport:
    """FK rules of the calibration plan; ``home`` is general.initial_pos (14 joints)."""
    q = np.asarray(poses, dtype=np.float64)
    q_home = np.asarray(home, dtype=np.float64)
    problems = []
    if not count[0] <= len(q) <= count[1]:
        problems.append(f"{len(q)} poses, the plan asks for {count[0]}-{count[1]}")
    arms = {}
    for arm in ARMS:
        r = arm_report(kin, arm, arm_q(q, arm), arm_q(q_home[None], arm)[0])
        arms[arm] = r
        lo, hi = STEP_ROTATION_DEG
        for k, angle in enumerate(r.step_deg, start=1):
            if not lo <= angle <= hi:
                problems.append(
                    f"{arm}: pose {k} -> {k + 1} turns the TCP {angle:.1f} deg, "
                    f"not {lo:.0f}-{hi:.0f}"
                )
            if r.step_joint_deg[k - 1] < MIN_STEP_JOINT_DEG:
                problems.append(
                    f"{arm}: pose {k} -> {k + 1} moves no joint more than "
                    f"{r.step_joint_deg[k - 1]:.1f} deg (need {MIN_STEP_JOINT_DEG:.0f})"
                )
        for k, offset in enumerate(r.offset_m, start=1):
            if offset > MAX_OFFSET_M:
                problems.append(
                    f"{arm}: pose {k} TCP is {100 * offset:.1f} cm from initial_pos "
                    f"(max {100 * MAX_OFFSET_M:.0f})"
                )
        for name, span in zip(AXES, r.span_deg, strict=True):
            if span < MIN_AXIS_SPAN_DEG:
                problems.append(
                    f"{arm}: rotations about the {name} axis span only {span:.1f} deg "
                    f"(need {MIN_AXIS_SPAN_DEG:.0f})"
                )
        if r.hand_eye:
            problems.append(f"{arm}: calibration._hand_eye refuses the poses: {r.hand_eye}")
    fit = synthetic_fit(kin, q)
    if not fit.ok:
        problems.append(fit.text)
    return PoseReport(arms=arms, fit=fit, problems=problems)
