"""Where the OptiTrack rigid bodies sit on the robot.

A Motive rigid body's frame (its pivot) is wherever it was created, not on
the URDF link it is glued to. For every sample i and arm a:

    M_ai = X @ F_ai @ Y_a

    M_ai  arm rigid body in the base rigid body's frame (OptiTrack)
    F_ai  TCP in base_link (forward kinematics of the joint angles)
    X     base_link in the base rigid body's frame         (unknown, fixed)
    Y_a   arm rigid body in the arm's TCP frame             (unknown, fixed)

``solve`` finds X and Y_a: a closed-form hand-eye start (A Y = Y B on pairs of
samples), then a robust least-squares fit of all of them together. What is
left over is the forward-kinematics error plus OptiTrack noise.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import se3

# Rotation residuals are scaled to metres: 0.1 m/rad weighs 1 deg like 1.7 mm.
ROT_WEIGHT_M_PER_RAD = 0.1
# Errors beyond this stop pulling the fit quadratically (soft-L1).
ROBUST_SCALE_M = 0.01
MIN_SAMPLES = 4
MIN_PAIR_ANGLE_DEG = 10.0
MAX_PAIR_PAIRS = 4000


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

    @property
    def arms(self) -> tuple[str, ...]:
        return tuple(self.marker_in_tcp)

    def describe(self) -> list[str]:
        lines = [f"[{arm}] {s.describe()}" for arm, s in self.stats.items()]
        if self.alone:
            alone = ", ".join(
                f"{arm} rms {s.rms_mm:.1f} mm / {s.rms_deg:.2f} deg"
                for arm, s in self.alone.items()
            )
            lines.append(f"each arm fitted alone: {alone}")
        return lines

    def measured_tcp(self, arm: str, marker_in_base_marker: np.ndarray) -> np.ndarray:
        """OptiTrack's TCP pose in base_link: X^-1 @ M @ Y^-1."""
        return (
            se3.inv(self.base_link_in_base_marker)
            @ marker_in_base_marker
            @ se3.inv(self.marker_in_tcp[arm])
        )

    def save(self, path: Path) -> None:
        def pose(T: np.ndarray) -> dict[str, list[float]]:
            p = se3.to_pose(T)
            return {
                "xyz_m": [round(float(v), 6) for v in p[:3]],
                "quat_wxyz": [round(float(v), 7) for v in p[3:]],
                "rpy_deg": [round(float(v), 3) for v in se3.rpy_deg(T)],
            }

        data = {
            "created": self.created or datetime.now().isoformat(timespec="seconds"),
            "sources": self.sources,
            "bodies": self.bodies,
            "base_link_in_base_marker": pose(self.base_link_in_base_marker),
            "marker_in_tcp": {arm: pose(T) for arm, T in self.marker_in_tcp.items()},
            "residual": {arm: vars(s) for arm, s in self.stats.items()},
            "residual_arm_alone": {arm: vars(s) for arm, s in self.alone.items()},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> Calibration:
        data = json.loads(path.read_text())

        def matrix(entry: dict) -> np.ndarray:
            return se3.from_pose([*entry["xyz_m"], *entry["quat_wxyz"]])

        return cls(
            base_link_in_base_marker=matrix(data["base_link_in_base_marker"]),
            marker_in_tcp={arm: matrix(e) for arm, e in data["marker_in_tcp"].items()},
            stats={arm: ArmStats(**s) for arm, s in data.get("residual", {}).items()},
            alone={arm: ArmStats(**s) for arm, s in data.get("residual_arm_alone", {}).items()},
            sources=data.get("sources", []),
            bodies=data.get("bodies", {}),
            created=data.get("created", ""),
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


def _unpack(params: np.ndarray, arms: tuple[str, ...]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    X = se3.from_rotvec(params[0:3], params[3:6])
    Y = {}
    for k, arm in enumerate(arms):
        p = params[6 + 6 * k : 12 + 6 * k]
        Y[arm] = se3.from_rotvec(p[:3], p[3:])
    return X, Y


def _residuals(
    params: np.ndarray,
    arms: tuple[str, ...],
    fk: dict[str, np.ndarray],
    marker: dict[str, np.ndarray],
) -> np.ndarray:
    X, Y = _unpack(params, arms)
    X_inv = se3.inv(X)
    out = []
    for arm in arms:
        measured = X_inv @ marker[arm] @ se3.inv(Y[arm])
        dp = measured[:, :3, 3] - fk[arm][:, :3, 3]
        rel = np.swapaxes(fk[arm][:, :3, :3], -1, -2) @ measured[:, :3, :3]
        dr = se3.rotation_vectors(rel) * ROT_WEIGHT_M_PER_RAD
        out.append(np.concatenate([dp, dr], axis=1).ravel())
    return np.concatenate(out)


def solve(fk: dict[str, np.ndarray], marker: dict[str, np.ndarray]) -> Calibration:
    """Fit X and Y_a to FK TCP poses and OptiTrack marker poses, both (N, 4, 4) per arm.

    Both arms share X (one base), so an error in one arm's kinematics also
    tilts X and shows up in the other arm. With two arms each one is also fitted
    alone (``Calibration.alone``): an arm whose alone residual is near zero has
    clean kinematics, whatever its shared residual says.
    """
    arms = tuple(arm for arm in fk if len(fk[arm]) > 0)
    if not arms:
        raise CalibrationError("no samples")
    for arm in arms:
        if len(fk[arm]) < MIN_SAMPLES:
            raise CalibrationError(
                f"{arm}: {len(fk[arm])} samples, need at least {MIN_SAMPLES} (10+ is better)"
            )
    cal = _fit(fk, marker, arms)
    if len(arms) > 1:
        for arm in arms:
            cal.alone[arm] = _fit(fk, marker, (arm,)).stats[arm]
    return cal


def _fit(
    fk: dict[str, np.ndarray], marker: dict[str, np.ndarray], arms: tuple[str, ...]
) -> Calibration:
    Y0 = {arm: _hand_eye(fk[arm], marker[arm]) for arm in arms}
    X_each = np.concatenate(
        [marker[arm] @ se3.inv(Y0[arm]) @ se3.inv(fk[arm]) for arm in arms], axis=0
    )
    X0 = se3.mean_pose(X_each)

    x0 = np.concatenate(
        [np.concatenate(se3.to_rotvec(X0))]
        + [np.concatenate(se3.to_rotvec(Y0[arm])) for arm in arms]
    )
    result = least_squares(
        _residuals,
        x0,
        args=(arms, fk, marker),
        loss="soft_l1",
        f_scale=ROBUST_SCALE_M,
        x_scale="jac",
    )
    X, Y = _unpack(result.x, arms)
    cal = Calibration(
        base_link_in_base_marker=X,
        marker_in_tcp=Y,
        created=datetime.now().isoformat(timespec="seconds"),
    )
    cal.stats = {arm: tcp_errors(cal, arm, fk[arm], marker[arm]).stats() for arm in arms}
    return cal
