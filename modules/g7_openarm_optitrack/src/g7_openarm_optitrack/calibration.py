"""Where the OptiTrack rigid bodies sit on the robot, and optionally joint zero offsets.

A Motive rigid body's frame (its pivot) is wherever it was created, not on
the URDF link it is glued to. For every sample i and arm a:

    M_ai = X @ F_a(q_ai + d_a) @ Y_a

    M_ai  arm rigid body in the base rigid body's frame (OptiTrack)
    F_a   TCP in base_link: forward kinematics of the joint angles
    q_ai  recorded joint angles (what the motors report)
    d_a   joint zero offsets (7,) [rad]; 0 unless solved for (``offset_joints``)
    X     base_link in the base rigid body's frame   (unknown, fixed, ONE for both arms)
    Y_a   arm rigid body in the arm's TCP frame       (unknown, fixed, one per arm)

Offset convention (OFFSET_CONVENTION): the kinematics is evaluated at
q_measured + d. The true joint angle is the recorded angle plus d: with
d = +2 deg the joint really sits 2 deg further in its positive direction than
the motor reports, and adding d to the reported angle corrects it.

Which offsets X and Y leave visible:
- J7 never: it turns the TCP about an axis fixed in the TCP frame, exactly
  like a change of Y_a. Its offset is not solved for (0) and ends up in Y_a.
- J1 only as a left-right difference: both J1 axes lie on one line (along
  base_link y through both shoulders), so turning X about that line equals the
  same J1 offset on both arms. Not solved for by default; a fit of one arm
  alone (own X) cannot see J1 at all.
- J2-J6 (DEFAULT_OFFSET_JOINTS): identifiable when the poses vary enough. The
  fit reports a standard deviation and conditioning per offset and warns about
  joints that hardly moved in the samples.

``solve`` finds X and Y_a: a closed-form hand-eye start (A Y = Y B on pairs of
samples), then a robust least-squares fit of all of them together and, with
``offset_joints``, a second fit with the offsets free (from 0, within
+-MAX_OFFSET_DEG). What is left over is the forward-kinematics error plus
OptiTrack noise.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from . import se3
from .kinematics import JOINTS_PER_ARM, JointScrews

# Rotation residuals are scaled to metres: 0.1 m/rad weighs 1 deg like 1.7 mm.
ROT_WEIGHT_M_PER_RAD = 0.1
# Errors beyond this stop pulling the fit quadratically (soft-L1).
ROBUST_SCALE_M = 0.01
MIN_SAMPLES = 4
MIN_PAIR_ANGLE_DEG = 10.0
MAX_PAIR_PAIRS = 4000

# Joint zero offsets.
DEFAULT_OFFSET_JOINTS = (2, 3, 4, 5, 6)  # 1-based; see the module docstring for J1 and J7
MAX_OFFSET_DEG = 15.0  # bound of every offset
MIN_JOINT_SPAN_DEG = 30.0  # a joint that varies less in the samples gets a warning
MAX_OFFSET_STD_DEG = 0.5  # an offset less certain than this gets a warning
MAX_OFFSET_CONDITION = 30.0  # offsets' conditioning once X and Y are fitted (see _uncertainty)
# A sample is outside the calibrated range when a joint is this far outside the
# range the calibration samples covered.
RANGE_TOLERANCE_DEG = 1.0
OFFSET_CONVENTION = (
    "FK is evaluated at q_measured + joint_offsets: the true joint angle is the recorded "
    "(motor) angle plus the offset, so adding the offset to the reported angle corrects it. "
    "Degrees, J1..J7 per arm. Joints not in joint_offsets_estimated are 0: J7 cannot be told "
    "apart from the marker placement Y, and J1 (common to both arms) from the base X."
)


class CalibrationError(RuntimeError):
    pass


@dataclass
class ArmStats:
    n: int
    rms_mm: float
    mean_mm: float
    p95_mm: float
    max_mm: float
    bias_mm: list[float]  # mean (OptiTrack - FK) per base_link axis
    rms_deg: float
    max_deg: float

    def describe(self) -> str:
        bias = ", ".join(f"{a} {v:+.1f}" for a, v in zip("xyz", self.bias_mm, strict=True))
        return (
            f"{self.n} samples | position rms {self.rms_mm:.1f} mm, mean {self.mean_mm:.1f}, "
            f"p95 {self.p95_mm:.1f}, max {self.max_mm:.1f} | bias [{bias}] mm | "
            f"orientation rms {self.rms_deg:.2f} deg, max {self.max_deg:.2f}"
        )


@dataclass
class Calibration:
    base_link_in_base_marker: np.ndarray  # X (4, 4)
    marker_in_tcp: dict[str, np.ndarray]  # arm -> Y_a (4, 4)
    stats: dict[str, ArmStats] = field(default_factory=dict)
    alone: dict[str, ArmStats] = field(default_factory=dict)  # each arm fitted on its own
    sources: list[str] = field(default_factory=list)
    bodies: dict[str, str] = field(default_factory=dict)
    created: str = ""
    # arm -> (7,) [rad]; FK at q_measured + offset (OFFSET_CONVENTION). Missing: 0.
    joint_offsets: dict[str, np.ndarray] = field(default_factory=dict)
    offset_joints: tuple[int, ...] = ()  # 1-based joints solved for (any arm); () = none
    # arm -> the joints solved for that arm (an arm may have none); empty: offset_joints
    offset_joints_by_arm: dict[str, tuple[int, ...]] = field(default_factory=dict)
    offset_std: dict[str, np.ndarray] = field(default_factory=dict)  # arm -> (7,) [rad], NaN
    offset_fit: dict[str, Any] = field(default_factory=dict)  # conditioning, warnings
    joint_range: dict[str, np.ndarray] = field(default_factory=dict)  # arm -> (2, 7) min/max
    validation: dict[str, Any] = field(default_factory=dict)
    # optitrack.py auto: corrections, which arms keep offsets, the baseline file, poses
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def arms(self) -> tuple[str, ...]:
        return tuple(self.marker_in_tcp)

    def offsets(self, arm: str) -> np.ndarray:
        """(7,) joint zero offsets [rad] of an arm; zeros when none were fitted."""
        return np.array(self.joint_offsets.get(arm, np.zeros(JOINTS_PER_ARM)), dtype=np.float64)

    def model_q(self, arm: str, q: np.ndarray) -> np.ndarray:
        """Recorded joint angles -> the angles the kinematics is evaluated at (q + offsets)."""
        return np.asarray(q, dtype=np.float64) + self.offsets(arm)

    def outside_range(self, arm: str, q: np.ndarray) -> np.ndarray | None:
        """(N, 7): True where a joint is outside the range the fit's samples covered
        (by more than RANGE_TOLERANCE_DEG); None when the range is not known."""
        if arm not in self.joint_range:
            return None
        lo, hi = self.joint_range[arm]
        tol = np.radians(RANGE_TOLERANCE_DEG)
        q = np.atleast_2d(np.asarray(q, dtype=np.float64))
        return (q < lo - tol) | (q > hi + tol)

    def describe(self) -> list[str]:
        lines = [f"[{arm}] {s.describe()}" for arm, s in self.stats.items()]
        lines += self.offset_lines()
        if self.alone:
            alone = ", ".join(
                f"{arm} rms {s.rms_mm:.1f} mm / {s.rms_deg:.2f} deg"
                for arm, s in self.alone.items()
            )
            lines.append(f"each arm fitted alone: {alone}")
        return lines

    def joints_of(self, arm: str) -> tuple[int, ...]:
        """The joints whose offsets were solved for this arm."""
        if self.offset_joints_by_arm:
            return tuple(self.offset_joints_by_arm.get(arm, ()))
        return self.offset_joints

    def offset_lines(self) -> list[str]:
        if not self.offset_joints:
            return []
        lines = ["joint offsets [deg] (FK at q_measured + offset), +- 1 sigma from the Jacobian:"]
        for arm in self.arms:
            d = np.degrees(self.offsets(arm))
            s = np.degrees(self.offset_std.get(arm, np.full(JOINTS_PER_ARM, np.nan)))
            joints = self.joints_of(arm)
            parts = [f"J{j} {d[j - 1]:+6.2f} +-{s[j - 1]:.2f}" for j in joints]
            lines.append(f"  {arm:>5}: " + ("  ".join(parts) if parts else "none (not fitted)"))
        return lines

    def save(self, path: Path) -> None:
        def pose(T: np.ndarray) -> dict[str, list[float]]:
            p = se3.to_pose(T)
            return {
                "xyz_m": [round(float(v), 6) for v in p[:3]],
                "quat_wxyz": [round(float(v), 7) for v in p[3:]],
                "rpy_deg": [round(float(v), 3) for v in se3.rpy_deg(T)],
            }

        def degrees(values: np.ndarray, digits: int = 4) -> list[float | None]:
            return [
                None if not np.isfinite(v) else round(float(v), digits) for v in np.degrees(values)
            ]

        data = {
            "created": self.created or datetime.now().isoformat(timespec="seconds"),
            "sources": self.sources,
            "bodies": self.bodies,
            "base_link_in_base_marker": pose(self.base_link_in_base_marker),
            "marker_in_tcp": {arm: pose(T) for arm, T in self.marker_in_tcp.items()},
            "residual": {arm: vars(s) for arm, s in self.stats.items()},
            "residual_arm_alone": {arm: vars(s) for arm, s in self.alone.items()},
            "joint_offsets_deg": {arm: degrees(self.offsets(arm)) for arm in self.arms},
            "joint_offsets_convention": OFFSET_CONVENTION,
            "joint_offsets_estimated": list(self.offset_joints),
            "joint_offsets_estimated_by_arm": {
                arm: list(self.joints_of(arm)) for arm in self.arms
            },
            "joint_offsets_std_deg": {arm: degrees(s) for arm, s in self.offset_std.items()},
            "joint_offsets_fit": self.offset_fit,
            "joint_range_deg": {
                arm: {"min": degrees(r[0], 2), "max": degrees(r[1], 2)}
                for arm, r in self.joint_range.items()
            },
            "validation": self.validation,
            "auto": self.report,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> Calibration:
        """Also reads files written before joint offsets existed: offsets 0, range unknown."""
        data = json.loads(path.read_text())

        def matrix(entry: dict) -> np.ndarray:
            return se3.from_pose([*entry["xyz_m"], *entry["quat_wxyz"]])

        def radians(values: list) -> np.ndarray:
            return np.radians(np.array([np.nan if v is None else v for v in values], dtype=float))

        return cls(
            base_link_in_base_marker=matrix(data["base_link_in_base_marker"]),
            marker_in_tcp={arm: matrix(e) for arm, e in data["marker_in_tcp"].items()},
            stats={arm: ArmStats(**s) for arm, s in data.get("residual", {}).items()},
            alone={arm: ArmStats(**s) for arm, s in data.get("residual_arm_alone", {}).items()},
            sources=data.get("sources", []),
            bodies=data.get("bodies", {}),
            created=data.get("created", ""),
            joint_offsets={
                arm: np.nan_to_num(radians(v))
                for arm, v in data.get("joint_offsets_deg", {}).items()
            },
            offset_joints=tuple(data.get("joint_offsets_estimated", ())),
            offset_joints_by_arm={
                arm: tuple(v) for arm, v in data.get("joint_offsets_estimated_by_arm", {}).items()
            },
            offset_std={
                arm: radians(v) for arm, v in data.get("joint_offsets_std_deg", {}).items()
            },
            offset_fit=data.get("joint_offsets_fit", {}),
            joint_range={
                arm: np.stack([radians(r["min"]), radians(r["max"])])
                for arm, r in data.get("joint_range_deg", {}).items()
            },
            validation=data.get("validation", {}),
            report=data.get("auto", {}) or {},
        )

    def measured_tcp(self, arm: str, marker_in_base_marker: np.ndarray) -> np.ndarray:
        """OptiTrack's TCP pose in base_link: X^-1 @ M @ Y^-1."""
        return (
            se3.inv(self.base_link_in_base_marker)
            @ marker_in_base_marker
            @ se3.inv(self.marker_in_tcp[arm])
        )


@dataclass
class TcpErrors:
    measured: np.ndarray  # (N, 4, 4) OptiTrack TCP in base_link
    fk: np.ndarray  # (N, 4, 4) FK TCP in base_link
    pos: np.ndarray  # (N, 3) measured - fk [m], base_link axes
    rot_deg: np.ndarray  # (N,)

    @property
    def pos_mm(self) -> np.ndarray:
        return np.linalg.norm(self.pos, axis=1) * 1000.0

    def stats(self) -> ArmStats:
        mm = self.pos_mm
        return ArmStats(
            n=len(mm),
            rms_mm=float(np.sqrt(np.mean(mm**2))),
            mean_mm=float(mm.mean()),
            p95_mm=float(np.percentile(mm, 95)),
            max_mm=float(mm.max()),
            bias_mm=[float(v) for v in self.pos.mean(axis=0) * 1000.0],
            rms_deg=float(np.sqrt(np.mean(self.rot_deg**2))),
            max_deg=float(self.rot_deg.max()),
        )


def tcp_errors(cal: Calibration, arm: str, fk: np.ndarray, marker: np.ndarray) -> TcpErrors:
    """``fk`` must already include the calibration's joint offsets (``Calibration.model_q``)."""
    measured = cal.measured_tcp(arm, marker)
    rel = np.swapaxes(fk[..., :3, :3], -1, -2) @ measured[..., :3, :3]
    return TcpErrors(
        measured=measured,
        fk=fk,
        pos=measured[..., :3, 3] - fk[..., :3, 3],
        rot_deg=se3.angle_deg(rel),
    )


def orientation_spread_deg(fk: np.ndarray) -> float:
    """Largest angle between any TCP orientation and their mean."""
    if len(fk) == 0:
        return 0.0
    mean = se3.mean_pose(fk)
    rel = np.swapaxes(mean[:3, :3], 0, 1) @ fk[:, :3, :3]
    return float(se3.angle_deg(rel).max())


def _kabsch(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Rotation R minimising sum ||alpha_k - R @ beta_k||^2."""
    U, _, Vt = np.linalg.svd(beta.T @ alpha)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def _pairs(n: int, rng: np.random.Generator) -> np.ndarray:
    i, j = np.triu_indices(n, k=1)
    pairs = np.stack([i, j], axis=1)
    if len(pairs) > MAX_PAIR_PAIRS:
        pairs = pairs[rng.choice(len(pairs), MAX_PAIR_PAIRS, replace=False)]
    return pairs


def _hand_eye(fk: np.ndarray, marker: np.ndarray) -> np.ndarray:
    """Y from A Y = Y B, A = F_i^-1 F_j, B = M_i^-1 M_j (Park & Martin)."""
    pairs = _pairs(len(fk), np.random.default_rng(0))
    A = se3.inv(fk[pairs[:, 0]]) @ fk[pairs[:, 1]]
    B = se3.inv(marker[pairs[:, 0]]) @ marker[pairs[:, 1]]
    alpha = se3.rotation_vectors(A)
    beta = se3.rotation_vectors(B)
    angle_a = np.degrees(np.linalg.norm(alpha, axis=1))
    angle_b = np.degrees(np.linalg.norm(beta, axis=1))
    # A and B are the same rotation seen from two frames, so equal angles; a
    # mismatch is a glitch (occlusion, a bad sample) and is left out.
    keep = (
        (angle_a > MIN_PAIR_ANGLE_DEG)
        & (angle_a < 180.0 - MIN_PAIR_ANGLE_DEG)
        & (np.abs(angle_a - angle_b) < 5.0)
    )
    if keep.sum() < 2:
        raise CalibrationError(
            f"too little rotation between samples: capture poses whose TCP orientations "
            f"differ by more than {MIN_PAIR_ANGLE_DEG:.0f} deg"
        )
    alpha, beta, A, B = alpha[keep], beta[keep], A[keep], B[keep]
    axes = alpha / np.linalg.norm(alpha, axis=1, keepdims=True)
    if np.linalg.svd(axes, compute_uv=False)[1] < 0.2 * np.sqrt(len(axes)):
        raise CalibrationError(
            "all rotations are about nearly one axis: also turn the wrist about a second axis"
        )
    R = _kabsch(alpha, beta)
    C = (A[:, :3, :3] - np.eye(3)).reshape(-1, 3)
    d = (np.einsum("ij,kj->ki", R, B[:, :3, 3]) - A[:, :3, 3]).reshape(-1)
    t, *_ = np.linalg.lstsq(C, d, rcond=None)
    Y = np.eye(4)
    Y[:3, :3] = R
    Y[:3, 3] = t
    return Y


@dataclass
class _Problem:
    """The samples of one fit. With offsets, ``screws[arm].fk`` is the FK at q."""

    arms: tuple[str, ...]
    fk: dict[str, np.ndarray]
    marker: dict[str, np.ndarray]
    screws: dict[str, JointScrews] | None = None
    # 1-based joints whose offsets are free: the same for every arm, or per arm.
    offset_joints: tuple[int, ...] | dict[str, tuple[int, ...]] = ()

    def __post_init__(self) -> None:
        if isinstance(self.offset_joints, dict):
            joints = {a: tuple(sorted(set(self.offset_joints.get(a, ())))) for a in self.arms}
        else:
            joints = {a: tuple(sorted(set(self.offset_joints))) for a in self.arms}
        self.joints = joints
        self.slices: dict[str, slice] = {}
        start = self.n_pose_params
        for arm in self.arms:
            self.slices[arm] = slice(start, start + len(joints[arm]))
            start += len(joints[arm])
        self.n_offsets = start - self.n_pose_params

    @property
    def n_pose_params(self) -> int:
        return 6 + 6 * len(self.arms)

    @property
    def all_joints(self) -> tuple[int, ...]:
        return tuple(sorted({j for js in self.joints.values() for j in js}))

    def take(self, index: np.ndarray) -> _Problem:
        return _Problem(
            arms=self.arms,
            fk={arm: v[index] for arm, v in self.fk.items()},
            marker={arm: v[index] for arm, v in self.marker.items()},
            screws=None
            if self.screws is None
            else {a: s.take(index) for a, s in self.screws.items()},
            offset_joints=self.offset_joints,
        )

    def without_offsets(self) -> _Problem:
        return _Problem(self.arms, self.fk, self.marker, self.screws, ())

    def unpack(
        self, params: np.ndarray
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
        X = se3.from_rotvec(params[0:3], params[3:6])
        Y, D = {}, {}
        for k, arm in enumerate(self.arms):
            p = params[6 + 6 * k : 12 + 6 * k]
            Y[arm] = se3.from_rotvec(p[:3], p[3:])
            d = np.zeros(JOINTS_PER_ARM)
            d[[j - 1 for j in self.joints[arm]]] = params[self.slices[arm]]
            D[arm] = d
        return X, Y, D

    def tcp(self, arm: str, offsets: np.ndarray) -> np.ndarray:
        if not self.joints[arm]:
            return self.fk[arm]
        assert self.screws is not None
        return self.screws[arm].turned(offsets)

    def residuals(self, params: np.ndarray) -> np.ndarray:
        X, Y, D = self.unpack(params)
        X_inv = se3.inv(X)
        out = []
        for arm in self.arms:
            fk = self.tcp(arm, D[arm])
            measured = X_inv @ self.marker[arm] @ se3.inv(Y[arm])
            dp = measured[:, :3, 3] - fk[:, :3, 3]
            rel = np.swapaxes(fk[:, :3, :3], -1, -2) @ measured[:, :3, :3]
            dr = se3.rotation_vectors(rel) * ROT_WEIGHT_M_PER_RAD
            out.append(np.concatenate([dp, dr], axis=1).ravel())
        return np.concatenate(out)

    def calibration(self, params: np.ndarray) -> Calibration:
        X, Y, D = self.unpack(params)
        cal = Calibration(
            base_link_in_base_marker=X,
            marker_in_tcp=Y,
            created=datetime.now().isoformat(timespec="seconds"),
        )
        if self.n_offsets:
            cal.joint_offsets = D
            cal.offset_joints = self.all_joints
            cal.offset_joints_by_arm = dict(self.joints)
        cal.stats = {
            arm: tcp_errors(cal, arm, self.tcp(arm, D[arm]), self.marker[arm]).stats()
            for arm in self.arms
        }
        return cal


def _start(problem: _Problem) -> np.ndarray:
    """Hand-eye Y per arm and the mean X they imply; offsets 0."""
    arms, fk, marker = problem.arms, problem.fk, problem.marker
    Y0 = {arm: _hand_eye(fk[arm], marker[arm]) for arm in arms}
    X_each = np.concatenate(
        [marker[arm] @ se3.inv(Y0[arm]) @ se3.inv(fk[arm]) for arm in arms], axis=0
    )
    X0 = se3.mean_pose(X_each)
    return np.concatenate(
        [np.concatenate(se3.to_rotvec(X0))]
        + [np.concatenate(se3.to_rotvec(Y0[arm])) for arm in arms]
        + [np.zeros(problem.n_offsets)]
    )


def _least_squares(problem: _Problem, x0: np.ndarray) -> np.ndarray:
    n_off = problem.n_offsets
    bound = np.radians(MAX_OFFSET_DEG)
    lower = np.concatenate([np.full(problem.n_pose_params, -np.inf), np.full(n_off, -bound)])
    upper = -lower
    x0 = np.clip(x0, lower + 1e-9, upper - 1e-9)
    result = least_squares(
        problem.residuals,
        x0,
        loss="soft_l1",
        f_scale=ROBUST_SCALE_M,
        x_scale="jac",
        bounds=(lower, upper),
    )
    return result.x


def _fit_params(problem: _Problem, start: np.ndarray | None = None) -> np.ndarray:
    """Least-squares parameters; without ``start`` first fitted without offsets."""
    if start is not None:
        return _least_squares(problem, start)
    params = _least_squares(problem.without_offsets(), _start(problem.without_offsets()))
    if not problem.n_offsets:
        return params
    return _least_squares(problem, np.concatenate([params, np.zeros(problem.n_offsets)]))


def _uncertainty(
    problem: _Problem, params: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Standard deviation of every offset (arm -> problem.joints[arm]) [rad] and conditioning.

    Gauss-Newton covariance sigma^2 (J^T W J)^-1 of the robust fit (W: the soft-L1
    weights at the solution, sigma^2 from the weighted residual), with J by central
    differences. Samples are taken as independent; samples from one still stretch
    of a dynamic recording are not, so there it is a lower bound (see the jackknife
    spread of the validation folds).

    Conditioning, with every Jacobian column scaled to unit length:
    - condition_number: of the whole fit (X, Y and offsets)
    - offset_condition_number: of the offsets once X and Y are fitted (their Schur
      complement, scaled to unit diagonal); large when two offsets, or an offset
      and X or Y, move the markers alike
    - offset_signal_left: per offset, the share of its effect on the markers that
      X and Y cannot imitate (1: none of it, 0: all of it)
    """
    r0 = problem.residuals(params)
    m, n = len(r0), len(params)
    J = np.empty((m, n))
    h = 1e-6
    for k in range(n):
        e = np.zeros(n)
        e[k] = h
        J[:, k] = (problem.residuals(params + e) - problem.residuals(params - e)) / (2 * h)
    w = 1.0 / np.sqrt(1.0 + (r0 / ROBUST_SCALE_M) ** 2)
    Jw = J * np.sqrt(w)[:, None]
    info = Jw.T @ Jw
    sigma2 = float(np.sum(w * r0**2) / max(m - n, 1))
    cov = sigma2 * np.linalg.pinv(info)
    k0 = problem.n_pose_params
    std = np.sqrt(np.clip(np.diag(cov)[k0:], 0.0, None))

    norms = np.linalg.norm(Jw, axis=0)
    norms[norms == 0.0] = 1.0
    s = np.linalg.svd(Jw / norms, compute_uv=False)
    I_tt, I_td, I_dd = info[:k0, :k0], info[:k0, k0:], info[k0:, k0:]
    schur = I_dd - I_td.T @ np.linalg.pinv(I_tt) @ I_td
    d = np.sqrt(np.clip(np.diag(schur), 1e-300, None))
    eig = np.linalg.eigvalsh(schur / np.outer(d, d))
    left = np.sqrt(np.clip(np.diag(schur) / np.clip(np.diag(I_dd), 1e-300, None), 0.0, 1.0))
    k0 = problem.n_pose_params

    def of_arm(values: np.ndarray, arm: str) -> np.ndarray:
        sl = problem.slices[arm]
        return values[sl.start - k0 : sl.stop - k0]

    info_out = {
        "condition_number": round(float(s[0] / max(s[-1], 1e-300)), 1),
        "offset_condition_number": round(float(eig[-1] / max(eig[0], 1e-300)), 1),
        "residual_sigma_mm": round(float(np.sqrt(sigma2)) * 1000.0, 3),
        "samples_per_arm": len(next(iter(problem.fk.values()))),
        "offset_signal_left": {
            arm: {
                f"J{j}": round(float(v), 3)
                for j, v in zip(problem.joints[arm], of_arm(left, arm), strict=True)
            }
            for arm in problem.arms
        },
    }
    return {arm: of_arm(std, arm) for arm in problem.arms}, info_out


def joint_range(q: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """arm -> (2, 7) min / max of the joint angles a fit used."""
    return {arm: np.stack([v.min(axis=0), v.max(axis=0)]) for arm, v in q.items() if len(v)}


def coverage_warnings(q: dict[str, np.ndarray], joints: tuple[int, ...]) -> list[str]:
    out = []
    for arm, values in q.items():
        span = np.degrees(np.ptp(values, axis=0))
        for j in joints:
            if span[j - 1] < MIN_JOINT_SPAN_DEG:
                out.append(
                    f"{arm} J{j} varies only {span[j - 1]:.1f} deg in the samples "
                    f"(< {MIN_JOINT_SPAN_DEG:.0f}): its offset is poorly determined"
                )
    return out


def solve(
    fk: dict[str, np.ndarray],
    marker: dict[str, np.ndarray],
    screws: dict[str, JointScrews] | None = None,
    offset_joints: tuple[int, ...] | dict[str, tuple[int, ...]] = (),
    q: dict[str, np.ndarray] | None = None,
) -> Calibration:
    """Fit X and Y_a to FK TCP poses and OptiTrack marker poses, both (N, 4, 4) per arm.

    Both arms share X (one base), so an error in one arm's kinematics also
    tilts X and shows up in the other arm. With two arms each one is also fitted
    alone (``Calibration.alone``): an arm whose alone residual is near zero has
    clean kinematics, whatever its shared residual says.

    ``offset_joints`` (1-based, e.g. DEFAULT_OFFSET_JOINTS) also fits those joints'
    zero offsets per arm (FK at q + offset, OFFSET_CONVENTION); it needs
    ``screws`` (``TcpKinematics.screws`` of the same samples). A dict
    (arm -> joints) fits each arm's own joints, e.g. none for an arm whose
    offsets do not help. ``q`` (recorded joint angles) stores the calibrated
    joint range and checks the coverage.
    """
    arms = tuple(arm for arm in fk if len(fk[arm]) > 0)
    if not arms:
        raise CalibrationError("no samples")
    for arm in arms:
        if len(fk[arm]) < MIN_SAMPLES:
            raise CalibrationError(
                f"{arm}: {len(fk[arm])} samples, need at least {MIN_SAMPLES} (10+ is better)"
            )
    problem = _Problem(arms, fk, marker, screws, offset_joints)
    if problem.n_offsets:
        if screws is None:
            raise CalibrationError("joint offsets need the joint screws of the samples")
        if not all(1 <= j <= JOINTS_PER_ARM for j in problem.all_joints):
            raise CalibrationError(
                f"offset joints must be 1..{JOINTS_PER_ARM}: {problem.all_joints}"
            )
    params = _fit_params(problem)
    cal = problem.calibration(params)
    if problem.n_offsets:
        std, info = _uncertainty(problem, params)
        warnings = []
        if q is not None:
            for arm in arms:
                warnings += coverage_warnings({arm: q[arm]}, problem.joints[arm])
        bound = MAX_OFFSET_DEG - 0.05
        for arm in arms:
            full = np.full(JOINTS_PER_ARM, np.nan)
            full[[j - 1 for j in problem.joints[arm]]] = std[arm]
            cal.offset_std[arm] = full
            for i, j in enumerate(problem.joints[arm]):
                d, s = np.degrees(cal.joint_offsets[arm][j - 1]), np.degrees(std[arm][i])
                if abs(d) >= bound:
                    warnings.append(f"{arm} J{j} offset {d:+.1f} deg sits at the bound: not usable")
                if s > MAX_OFFSET_STD_DEG:
                    warnings.append(f"{arm} J{j} offset is uncertain: +-{s:.2f} deg (1 sigma)")
        condition = info["offset_condition_number"]
        if condition > MAX_OFFSET_CONDITION:
            warnings.append(
                f"offsets are ill-conditioned (condition number {condition:.0f} > "
                f"{MAX_OFFSET_CONDITION:.0f}): some offsets trade off against each other or "
                "against the marker placements; capture more varied poses"
            )
        info["warnings"] = warnings
        cal.offset_fit = info
    if q is not None:
        cal.joint_range = joint_range({arm: q[arm] for arm in arms})
    if len(arms) > 1:
        for arm in arms:
            cal.alone[arm] = _fit_alone(problem, arm)
    return cal


def _fit_alone(problem: _Problem, arm: str) -> ArmStats:
    alone = _Problem(
        (arm,),
        {arm: problem.fk[arm]},
        {arm: problem.marker[arm]},
        None if problem.screws is None else {arm: problem.screws[arm]},
        {arm: problem.joints[arm]},
    )
    return alone.calibration(_fit_params(alone)).stats[arm]


def _fold_errors(
    problem: _Problem, params: np.ndarray, test: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    cal = problem.calibration(params)  # stats on the training samples, not used
    held = problem.take(test)
    out = {}
    for arm in problem.arms:
        err = tcp_errors(cal, arm, held.tcp(arm, cal.offsets(arm)), held.marker[arm])
        out[arm] = (err.pos_mm, err.rot_deg)
    return out


def cross_validate(
    fk: dict[str, np.ndarray],
    marker: dict[str, np.ndarray],
    groups: np.ndarray,
    screws: dict[str, JointScrews] | None = None,
    offset_joints: tuple[int, ...] | dict[str, tuple[int, ...]] = (),
    max_groups_one_out: int = 40,
    folds: int = 10,
    without_offsets: bool = True,
) -> dict[str, Any]:
    """Errors on samples the fit did not see, with and without the joint offsets.

    ``groups`` (N,) labels samples that belong together (one static pose; one
    still stretch of a dynamic recording): a group is always held out whole.
    Up to ``max_groups_one_out`` groups: leave one group out; more: ``folds``
    folds of interleaved groups. Every fold starts from the fit on all samples.
    With offsets, the fold-to-fold spread of the offsets gives a jackknife
    standard deviation that, unlike the Jacobian one, does not assume
    independent samples. ``without_offsets=False`` skips the model without any
    offsets (when only the one with them is needed).
    """
    arms = tuple(arm for arm in fk if len(fk[arm]) > 0)
    groups = np.asarray(groups)
    labels = np.unique(groups)
    if len(labels) < 3:
        return {"scheme": f"not validated: {len(labels)} groups (need 3+)"}
    if len(labels) <= max_groups_one_out:
        held_out = [labels[k : k + 1] for k in range(len(labels))]
        scheme = f"leave one group out ({len(labels)} folds)"
    else:
        held_out = [labels[k::folds] for k in range(folds)]
        scheme = f"{folds} folds of interleaved groups ({len(labels)} groups)"
    models: dict[str, Any] = {"without_offsets": ()} if without_offsets else {}
    if _Problem(arms, fk, marker, screws, offset_joints).n_offsets:
        models["with_offsets"] = offset_joints
    out: dict[str, Any] = {"scheme": scheme, "groups": len(labels)}
    for name, joints in models.items():
        problem = _Problem(arms, fk, marker, screws, joints)
        full = _fit_params(problem)
        pos = {arm: [] for arm in arms}
        rot = {arm: [] for arm in arms}
        fold_offsets = []
        for fold in held_out:
            test = np.isin(groups, fold)
            if (~test).sum() < MIN_SAMPLES or not test.any():
                continue
            params = _least_squares(problem.take(~test), full)
            for arm, (p, r) in _fold_errors(problem, params, test).items():
                pos[arm].append(p)
                rot[arm].append(r)
            if problem.n_offsets:
                fold_offsets.append(params[problem.n_pose_params :])
        result = {}
        for arm in arms:
            p, r = np.concatenate(pos[arm]), np.concatenate(rot[arm])
            result[arm] = {
                "n": len(p),
                "rms_mm": round(float(np.sqrt(np.mean(p**2))), 2),
                "p95_mm": round(float(np.percentile(p, 95)), 2),
                "rms_deg": round(float(np.sqrt(np.mean(r**2))), 3),
            }
        if problem.n_offsets and len(fold_offsets) > 1:
            F = np.degrees(np.array(fold_offsets))
            g = len(F)
            jack = np.sqrt((g - 1) / g * np.sum((F - F.mean(axis=0)) ** 2, axis=0))
            k0 = problem.n_pose_params
            for arm in arms:
                sl = problem.slices[arm]
                if not problem.joints[arm]:
                    continue
                spread = jack[sl.start - k0 : sl.stop - k0]
                result[arm]["offset_jackknife_std_deg"] = {
                    f"J{j}": round(float(v), 3)
                    for j, v in zip(problem.joints[arm], spread, strict=True)
                }
        out[name] = result
    return out
