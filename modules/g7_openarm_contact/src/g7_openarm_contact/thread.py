"""Step 4: the bolt-axis frame C, and where the nut is in it.

C sits on the bolt axis at the bolt's end face, z pointing into the bolt, the
way the nut goes on. N is the same frame on the nut: on the nut's axis at its
leading face. With T_CN the pose of N in C:

    s      axial position of the nut's leading face past the bolt's end [mm]
    theta  rotation of the nut about the bolt axis, unwrapped [rad]
    x, y   sideways offset of the nut's axis [mm]
    tilt   direction of the nut's axis against the bolt's, two angles [deg]

A right-hand thread has s and theta grow together: ds = lead / (2 pi) dtheta.

``calibrate`` finds where both axes sit in the two rigid bodies from a recording
of the nut turned on the bolt by hand: relative to the bolt a nut on its thread
can only move along one helix, whatever the marker plates look like. The same
fit measures the lead, and the helix itself: with the nut and its markers left
as they are, s - lead / (2 pi) theta is the same number, modulo one pitch,
every time that nut is on that bolt (``phase``). The robot is not needed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from g7_openarm_optitrack import se3

from .config import CleanConfig, ThreadConfig
from .recording import RawRecording
from .smoothing import robust_sigma
from .sync import common_grid, resample_pose

FIT_SAMPLES = 1500
MIN_TURNS = 1.0
FLUSH_DEG = 3.0  # the nut counts as still in the flush pose until it has turned this far
POS_SIGMA_MM = 0.1
TILT_SIGMA_DEG = 0.1
LEAD_TOLERANCE = 0.05
TOUCH_PERCENTILES = (2.0, 98.0)


class ThreadCalibrationError(RuntimeError):
    pass


@dataclass
class NutPose:
    """Nut in the bolt-axis frame, per sample. NaN where either body is not tracked."""

    s: np.ndarray  # (N,) [mm]
    theta: np.ndarray  # (N,) [rad]
    lateral: np.ndarray  # (N, 2) [mm]
    tilt: np.ndarray  # (N, 2) [deg]

    @property
    def tilt_deg(self) -> np.ndarray:
        return np.linalg.norm(self.tilt, axis=1)


def axis_coordinates(T_CN: np.ndarray) -> NutPose:
    """Split poses (N, 4, 4) into motion along, about, across and off the z axis of C."""
    R = T_CN[:, :3, :3]
    axis = R[:, :, 2]
    sin = np.hypot(axis[:, 0], axis[:, 1])
    scale = np.degrees(np.arctan2(sin, axis[:, 2])) / np.maximum(sin, 1e-12)
    tilt = np.stack([-axis[:, 1] * scale, axis[:, 0] * scale], axis=1)
    # Swing-twist: the twist about z is what is left once the axes are lined up.
    theta = np.arctan2(R[:, 1, 0] - R[:, 0, 1], R[:, 0, 0] + R[:, 1, 1])
    ok = np.isfinite(theta)
    theta[ok] = np.unwrap(theta[ok])
    return NutPose(T_CN[:, 2, 3] * 1e3, theta, T_CN[:, :2, 3] * 1e3, tilt)


@dataclass
class ThreadCalibration:
    axis_in_bolt: np.ndarray  # A (4, 4): C in the bolt's rigid body
    nut_in_axis: np.ndarray  # B (4, 4): the nut's rigid body in N
    lead: float  # [mm], the configured one
    measured_lead: float
    measured_lead_std: float
    phase: float  # [mm] s - lead / (2 pi) theta on the thread, modulo the pitch
    phase_spread: float  # [mm] robust spread around the helix: play and OptiTrack noise
    turns: float
    touch: tuple[float, float] | None  # [mm] s of a nut resting on the thread start
    created: str = ""

    def nut_pose(self, T_bolt: np.ndarray, T_nut: np.ndarray, valid: np.ndarray) -> NutPose:
        T = se3.inv(self.axis_in_bolt) @ se3.inv(T_bolt) @ T_nut @ se3.inv(self.nut_in_axis)
        T[~valid] = np.nan
        return axis_coordinates(T)

    def helix_error(self, s: np.ndarray, theta: np.ndarray, pitch: float) -> np.ndarray:
        """Axial distance to the nearest thread the nut could be on [mm], within +- pitch / 2."""
        error = s - self.lead / (2 * np.pi) * theta - self.phase
        return (error + pitch / 2) % pitch - pitch / 2

    def describe(self) -> list[str]:
        lines = [
            f"lead {self.measured_lead:.3f} +- {self.measured_lead_std:.3f} mm over "
            f"{self.turns:.1f} turns (configured {self.lead:.3f} mm)",
            f"spread around the helix {self.phase_spread:.3f} mm (play and OptiTrack noise)",
        ]
        if self.touch:
            lines.append(
                f"nut resting on the thread start: s {self.touch[0]:.2f}..{self.touch[1]:.2f} mm"
            )
        else:
            lines.append("no touch recording: contact and engagement are told apart by motion only")
        if abs(self.measured_lead - self.lead) > LEAD_TOLERANCE * abs(self.lead):
            lines.append(
                "WARNING the measured lead is not the configured one: check thread.pitch and "
                "that the nut stayed on the thread"
            )
        return lines

    def save(self, path: str | Path) -> None:
        data = asdict(self)
        for key in ("axis_in_bolt", "nut_in_axis"):
            data[key] = [round(float(v), 9) for v in se3.to_pose(getattr(self, key))]
        data["created"] = self.created or datetime.now().isoformat(timespec="seconds")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> ThreadCalibration:
        data = json.loads(Path(path).read_text())
        for key in ("axis_in_bolt", "nut_in_axis"):
            data[key] = se3.from_pose(data[key])
        data["touch"] = tuple(data["touch"]) if data["touch"] else None
        return cls(**data)


def _frame(axis: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Right-handed frame at ``point`` with z along ``axis``; x near the body's own x axis."""
    z = axis / np.linalg.norm(axis)
    seed = np.eye(3)[0] if abs(z[0]) < 0.9 else np.eye(3)[1]
    x = seed - z * (seed @ z)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = point - z * (point @ z)  # the point of the axis nearest the body's origin
    return T


def _axis_line(motion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Direction of, and a point on, the one screw axis of the motions (N, 4, 4)."""
    rotvec = se3.rotation_vectors(motion)
    big = np.linalg.norm(rotvec, axis=1) > np.radians(20.0)
    if np.count_nonzero(big) < 10:
        raise ThreadCalibrationError("the nut hardly turns: turn it at least two full turns")
    unit = rotvec[big] / np.linalg.norm(rotvec[big], axis=1, keepdims=True)
    axis = np.linalg.eigh(unit.T @ unit)[1][:, -1]
    across = np.eye(3) - np.outer(axis, axis)
    lhs = (np.eye(3) - motion[big][:, :3, :3]).reshape(-1, 3)
    rhs = (motion[big][:, :3, 3] @ across).reshape(-1)
    return axis, np.linalg.lstsq(np.vstack([lhs, axis]), np.append(rhs, 0.0), rcond=None)[0]


def _tilted(T: np.ndarray, d: np.ndarray) -> np.ndarray:
    """T with its axis turned by d[:2] [rad] and moved sideways by d[2:] [m]."""
    return T @ se3.from_rotvec([d[0], d[1], 0.0], [d[2], d[3], 0.0])


def paired_poses(
    rec: RawRecording, clean: CleanConfig, hz: float, bodies: tuple[str, str] = ("bolt", "nut")
) -> tuple[np.ndarray, np.ndarray]:
    """Poses (N, 4, 4) of two bodies on a grid, only where both are tracked."""
    from .clean import valid_frames

    t = common_grid(rec, 0.0, hz)
    poses, valid = {}, np.ones(len(t), dtype=bool)
    for body in bodies:
        track = rec.mocap[body]
        poses[body], ok = resample_pose(track, valid_frames(track, clean), t, 0.0, clean.max_gap)
        valid &= ok
    return poses[bodies[0]][valid], poses[bodies[1]][valid]


def calibrate(
    threaded: RawRecording,
    thread: ThreadConfig,
    clean: CleanConfig,
    hz: float,
    touch: RawRecording | None = None,
) -> ThreadCalibration:
    """``threaded`` starts still with the nut's outer face flush with the bolt's end
    face, then the nut is turned on by hand. ``touch`` is the nut held on the bolt's
    end and turned backwards by hand, never catching."""
    bolt, nut = paired_poses(threaded, clean, hz)
    if len(bolt) < 50:
        raise ThreadCalibrationError("bolt and nut are hardly ever tracked together")
    M = se3.inv(bolt) @ nut  # nut body in bolt body = A Screw(theta) B
    a, pa = _axis_line(M @ se3.inv(M[0]))
    b, pb = _axis_line(se3.inv(M[0]) @ M)
    if (M[0][:3, :3] @ b) @ a < 0:
        b = -b
    A0, N0 = _frame(a, pa), _frame(b, pb)
    if np.mean((se3.inv(A0) @ M @ N0)[-20:, 2, 3]) < np.mean((se3.inv(A0) @ M @ N0)[:20, 2, 3]):
        A0, N0 = _frame(-a, pa), _frame(-b, pb)  # z the way the nut goes on

    pick = np.linspace(0, len(M) - 1, min(FIT_SAMPLES, len(M))).round().astype(int)

    def coordinates(params: np.ndarray, poses: np.ndarray) -> NutPose:
        A, N = _tilted(A0, params[:4]), _tilted(N0, params[4:8])
        return axis_coordinates(se3.inv(A) @ poses @ N)

    def residuals(params: np.ndarray) -> np.ndarray:
        c = coordinates(params, M[pick])
        off_helix = c.s - params[8] - params[9] * c.theta
        return np.concatenate(
            [
                c.lateral.ravel() / POS_SIGMA_MM,
                c.tilt.ravel() / TILT_SIGMA_DEG,
                off_helix / POS_SIGMA_MM,
            ]
        )

    start = np.zeros(10)
    c0 = coordinates(start, M[pick])
    start[9], start[8] = np.polyfit(c0.theta, c0.s, 1)
    scale = np.array([1e-3] * 2 + [1e-4] * 2 + [1e-3] * 2 + [1e-4] * 2 + [0.1, 0.01])
    fit = least_squares(residuals, start, loss="soft_l1", x_scale=scale)
    c = coordinates(fit.x, M)
    turns = float(np.ptp(c.theta) / (2 * np.pi))
    if turns < MIN_TURNS:
        raise ThreadCalibrationError(
            f"only {turns:.2f} turns: turn the nut at least two full turns"
        )

    moved = np.flatnonzero(np.abs(np.degrees(c.theta - np.median(c.theta[:10]))) > FLUSH_DEG)
    still = moved[0] if len(moved) else 0
    if still < 0.3 * hz:
        raise ThreadCalibrationError(
            "the recording must start with the nut still for a second, its outer face flush "
            "with the bolt's end face"
        )
    A, N = _tilted(A0, fit.x[:4]), _tilted(N0, fit.x[4:8])
    # Flush: the leading face is one nut height past the bolt's end.
    A = A @ se3.from_rotvec(np.zeros(3), [0, 0, (np.median(c.s[:still]) - thread.nut_height) / 1e3])
    s = c.s - np.median(c.s[:still]) + thread.nut_height
    off = s - thread.lead / (2 * np.pi) * c.theta
    wrapped = (
        np.angle(np.mean(np.exp(2j * np.pi * off / thread.pitch))) * thread.pitch / (2 * np.pi)
    )
    J = fit.jac
    var = 2 * fit.cost / max(len(fit.fun) - len(fit.x), 1)
    lead_std = float(np.sqrt(np.linalg.pinv(J.T @ J)[9, 9] * var) * 2 * np.pi)
    # OptiTrack drifts slowly: count seconds, not samples, as independent.
    left = c.s - fit.x[8] - fit.x[9] * c.theta
    n = int(hz)
    seconds = left[: len(left) // n * n].reshape(-1, n).mean(axis=1)
    lead_std *= max(1.0, float(np.std(seconds) / np.std(left) * np.sqrt(n)))
    cal = ThreadCalibration(
        axis_in_bolt=A,
        nut_in_axis=se3.inv(N),
        lead=thread.lead,
        measured_lead=float(fit.x[9] * 2 * np.pi),
        measured_lead_std=lead_std,
        phase=float(wrapped),
        phase_spread=0.0,
        turns=turns,
        touch=None,
    )
    cal.phase_spread = robust_sigma(cal.helix_error(s, c.theta, thread.pitch))
    if touch is not None:
        bolt, nut = paired_poses(touch, clean, hz)
        rest = cal.nut_pose(bolt, nut, np.ones(len(bolt), dtype=bool)).s
        low, high = np.percentile(rest, TOUCH_PERCENTILES)
        cal.touch = (float(low), float(high))
    return cal


def screw(s_mm: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Poses (N, 4, 4) on the axis of C: s along it, theta about it."""
    T = np.tile(np.eye(4), (len(theta), 1, 1))
    T[:, :3, :3] = Rotation.from_rotvec(np.outer(theta, [0.0, 0.0, 1.0])).as_matrix()
    T[:, 2, 3] = np.asarray(s_mm) / 1e3
    return T
