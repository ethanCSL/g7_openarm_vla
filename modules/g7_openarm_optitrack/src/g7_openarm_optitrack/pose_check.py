"""Checks on a list of dual-arm joint poses before the static calibration uses them.

Forward kinematics only (pinnzoo, as ``static`` uses); the self-collision part
lives in scripts/check_optitrack_poses.py. Poses are (N, 14) joint angles in
radians, left J1..J7 then right J1..J7. Two rule sets: NARROW for the
wrist-only list (optitrack_poses_narrow.toml), WIDE for the list that also
fits joint zero offsets (optitrack_poses.toml).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from . import se3
from .calibration import DEFAULT_OFFSET_JOINTS, CalibrationError, _hand_eye, solve
from .kinematics import ARMS, JOINTS_PER_ARM, TcpKinematics

AXES = ("pitch", "swing", "twist")  # initial_pos TCP frame x, y, z
RAISED_J2_DEG = 45.0  # "arms raised"


@dataclass(frozen=True)
class Rules:
    """What a pose list must satisfy (the TOML header states the same)."""

    name: str
    count: tuple[int, int]  # number of poses
    step_rotation_deg: tuple[float, float] | None  # TCP turn between consecutive poses
    min_pair_deg: float  # TCP turn between any two poses must exceed this
    max_offset_m: float | None  # TCP distance from its initial_pos position
    min_step_joint_deg: float  # every arm moves a joint this much per step (static --auto: 5)
    min_axis_span_deg: float  # rotation range covered about each initial_pos TCP axis
    min_joint_span_deg: tuple[float, ...] | None = None  # J1..J7 range covered, per arm
    min_raised: int = 0  # poses with J2 > RAISED_J2_DEG
    offsets: bool = False  # the synthetic fit also recovers joint offsets


# The wrist-only list (optitrack_poses_narrow.toml): X and Y only, near initial_pos.
NARROW = Rules(
    name="narrow",
    count=(20, 24),
    step_rotation_deg=(20.0, 45.0),
    min_pair_deg=0.0,
    max_offset_m=0.15,
    min_step_joint_deg=8.0,
    min_axis_span_deg=20.0,
)
# The wide list (optitrack_poses.toml), for joint offsets: every joint moves widely.
WIDE = Rules(
    name="wide",
    count=(25, 60),
    step_rotation_deg=None,
    min_pair_deg=10.0,
    max_offset_m=None,
    min_step_joint_deg=8.0,
    min_axis_span_deg=20.0,
    # J1, J2 0-65, J3 as far as the lowlevel allows ([-14.8, 44.6]), J4 -125..-35,
    # J5 +-60, J6 +-30, J7 +-60; calibration.MIN_JOINT_SPAN_DEG (30) at least.
    min_joint_span_deg=(40.0, 45.0, 30.0, 60.0, 80.0, 40.0, 80.0),
    min_raised=3,
    offsets=True,
)
# The check poses (optitrack_check_poses.toml) of `optitrack.py auto`: no fit of
# their own, only safe and varied.
CHECK = Rules(
    name="check",
    count=(8, 30),
    step_rotation_deg=None,
    min_pair_deg=10.0,
    max_offset_m=None,
    min_step_joint_deg=8.0,
    min_axis_span_deg=20.0,
)
RULES = {r.name: r for r in (NARROW, WIDE, CHECK)}

# Kept for scripts that import them: the narrow list's rules.
STEP_ROTATION_DEG = (20.0, 45.0)
MAX_OFFSET_M = 0.15
MIN_STEP_JOINT_DEG = 8.0
MIN_AXIS_SPAN_DEG = 20.0
# Synthetic offsets (deg, J1..J7) for the offset recovery check: the size of the
# offsets the dynamic recording of 2026-12-09 suggested.
SYNTHETIC_OFFSETS_DEG = {
    "left": (0.0, 2.0, -3.3, -6.8, 5.9, 2.2, 0.0),
    "right": (0.0, 1.7, -0.3, 1.7, 4.4, 3.8, 0.0),
}
OFFSET_RECOVERY_DEG = 0.3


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
    joint_min_deg: np.ndarray = field(default_factory=lambda: np.zeros(JOINTS_PER_ARM))
    joint_max_deg: np.ndarray = field(default_factory=lambda: np.zeros(JOINTS_PER_ARM))
    closest_pair: tuple[int, int] = (0, 0)  # 1-based poses of pair_min_deg

    @property
    def span_deg(self) -> np.ndarray:
        return self.rotation_deg.max(axis=0) - self.rotation_deg.min(axis=0)

    @property
    def joint_span_deg(self) -> np.ndarray:
        return self.joint_max_deg - self.joint_min_deg


@dataclass
class FitReport:
    ok: bool
    text: str


@dataclass
class PoseReport:
    arms: dict[str, ArmReport]
    fit: FitReport
    problems: list[str] = field(default_factory=list)
    offset_fit: FitReport | None = None  # WIDE rules only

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
    closest = int(np.argmin(pairs)) if len(pairs) else 0
    report = ArmReport(
        step_deg=np.atleast_1d(step),
        pair_min_deg=float(pairs.min()) if len(pairs) else 0.0,
        pair_max_deg=float(pairs.max()) if len(pairs) else 0.0,
        offset_m=np.linalg.norm(fk[:, :3, 3] - fk_home[:3, 3], axis=1),
        rotation_deg=rotation,
        step_joint_deg=np.degrees(np.abs(np.diff(q, axis=0)).max(axis=1)),
        axis_singular=(float(singular[0]), float(singular[1]), float(singular[2])),
        pairs_used=used,
        joint_min_deg=np.degrees(q.min(axis=0)),
        joint_max_deg=np.degrees(q.max(axis=0)),
        closest_pair=(int(i[closest]) + 1, int(j[closest]) + 1) if len(pairs) else (0, 0),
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


def synthetic_offset_fit(
    kin: TcpKinematics,
    poses: np.ndarray,
    noise_mm: float = 0.5,
    noise_deg: float = 0.2,
    seed: int = 0,
) -> FitReport:
    """Markers made from q + SYNTHETIC_OFFSETS_DEG with OptiTrack-sized noise;
    ``solve --joint-offsets`` on the recorded q must find the offsets again
    (within OFFSET_RECOVERY_DEG) without a coverage or conditioning warning."""
    rng = np.random.default_rng(seed)

    def transform(max_angle: float, max_offset: float) -> np.ndarray:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        return se3.from_rotvec(axis * max_angle, rng.uniform(-1, 1, 3) * max_offset)

    X = transform(np.deg2rad(120.0), 0.5)
    Y = {arm: transform(np.deg2rad(60.0), 0.08) for arm in ARMS}
    q = {arm: arm_q(poses, arm) for arm in ARMS}
    marker = {}
    for arm in ARMS:
        M = X @ kin.tcp(arm, q[arm] + np.radians(SYNTHETIC_OFFSETS_DEG[arm])) @ Y[arm]
        for k in range(len(M)):
            M[k] = M[k] @ se3.from_rotvec(
                rng.normal(size=3) * np.deg2rad(noise_deg), rng.normal(size=3) * noise_mm / 1000
            )
        marker[arm] = M
    screws = {arm: kin.screws(arm, q[arm]) for arm in ARMS}
    try:
        cal = solve(
            {a: s.fk for a, s in screws.items()}, marker, screws, DEFAULT_OFFSET_JOINTS, q=q
        )
    except CalibrationError as e:
        return FitReport(False, f"solve --joint-offsets failed: {e}")
    idx = [j - 1 for j in DEFAULT_OFFSET_JOINTS]
    worst = max(
        float(
            np.abs(
                np.degrees(cal.offsets(arm)[idx]) - np.array(SYNTHETIC_OFFSETS_DEG[arm])[idx]
            ).max()
        )
        for arm in ARMS
    )
    std = max(float(np.degrees(np.nanmax(cal.offset_std[arm]))) for arm in ARMS)
    warnings = cal.offset_fit.get("warnings", [])
    ok = worst < OFFSET_RECOVERY_DEG and not warnings
    text = (
        f"solve --joint-offsets with {noise_mm} mm / {noise_deg} deg noise: J2-J6 offsets "
        f"recovered within {worst:.3f} deg (need < {OFFSET_RECOVERY_DEG}); largest 1-sigma "
        f"{std:.3f} deg; offsets' condition number "
        f"{cal.offset_fit.get('offset_condition_number', float('nan')):.1f}"
    )
    if warnings:
        text += "; warnings: " + "; ".join(warnings)
    return FitReport(ok, text)


def check_poses(
    kin: TcpKinematics,
    poses: npt.ArrayLike,
    home: npt.ArrayLike,
    count: tuple[int, int] | None = None,
    rules: Rules = NARROW,
) -> PoseReport:
    """FK rules of the calibration plan; ``home`` is general.initial_pos (14 joints).

    ``rules``: NARROW (the wrist-only list) or WIDE (the list for joint offsets);
    ``count`` overrides its number of poses.
    """
    q = np.asarray(poses, dtype=np.float64)
    q_home = np.asarray(home, dtype=np.float64)
    count = count or rules.count
    problems = []
    if not count[0] <= len(q) <= count[1]:
        problems.append(f"{len(q)} poses, the plan asks for {count[0]}-{count[1]}")
    arms = {}
    for arm in ARMS:
        r = arm_report(kin, arm, arm_q(q, arm), arm_q(q_home[None], arm)[0])
        arms[arm] = r
        for k, angle in enumerate(r.step_deg, start=1):
            if rules.step_rotation_deg is not None:
                lo, hi = rules.step_rotation_deg
                if not lo <= angle <= hi:
                    problems.append(
                        f"{arm}: pose {k} -> {k + 1} turns the TCP {angle:.1f} deg, "
                        f"not {lo:.0f}-{hi:.0f}"
                    )
            if r.step_joint_deg[k - 1] < rules.min_step_joint_deg:
                problems.append(
                    f"{arm}: pose {k} -> {k + 1} moves no joint more than "
                    f"{r.step_joint_deg[k - 1]:.1f} deg (need {rules.min_step_joint_deg:.0f})"
                )
        if len(q) > 1 and r.pair_min_deg <= rules.min_pair_deg:
            a, b = r.closest_pair
            problems.append(
                f"{arm}: poses {a} and {b} turn the TCP only {r.pair_min_deg:.1f} deg apart "
                f"(need > {rules.min_pair_deg:.0f} between any two)"
            )
        if rules.max_offset_m is not None:
            for k, offset in enumerate(r.offset_m, start=1):
                if offset > rules.max_offset_m:
                    problems.append(
                        f"{arm}: pose {k} TCP is {100 * offset:.1f} cm from initial_pos "
                        f"(max {100 * rules.max_offset_m:.0f})"
                    )
        for name, span in zip(AXES, r.span_deg, strict=True):
            if span < rules.min_axis_span_deg:
                problems.append(
                    f"{arm}: rotations about the {name} axis span only {span:.1f} deg "
                    f"(need {rules.min_axis_span_deg:.0f})"
                )
        if rules.min_joint_span_deg is not None:
            for j, (span, need) in enumerate(
                zip(r.joint_span_deg, rules.min_joint_span_deg, strict=True), start=1
            ):
                if span < need:
                    problems.append(
                        f"{arm}: J{j} covers only {span:.1f} deg "
                        f"({r.joint_min_deg[j - 1]:.0f}..{r.joint_max_deg[j - 1]:.0f}; "
                        f"need {need:.0f})"
                    )
        if r.hand_eye:
            problems.append(f"{arm}: calibration._hand_eye refuses the poses: {r.hand_eye}")
    raised = int(np.sum(np.degrees(arm_q(q, "left")[:, 1]) > RAISED_J2_DEG))
    if raised < rules.min_raised:
        problems.append(
            f"{raised} poses with the arms raised (J2 > {RAISED_J2_DEG:.0f} deg), "
            f"need {rules.min_raised}"
        )
    fit = synthetic_fit(kin, q)
    if not fit.ok:
        problems.append(fit.text)
    offset_fit = synthetic_offset_fit(kin, q) if rules.offsets else None
    if offset_fit is not None and not offset_fit.ok:
        problems.append(offset_fit.text)
    return PoseReport(arms=arms, fit=fit, problems=problems, offset_fit=offset_fit)
