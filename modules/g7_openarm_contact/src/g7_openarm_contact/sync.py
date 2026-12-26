"""Step 1: the OptiTrack delay, and every stream on one time grid.

The robot's clock is the master: the model reads the robot's signals, so labels
move to them. ``delay`` is how much later OptiTrack stamps an instant than the
robot does, t_robot = t_optitrack - delay. It is found by comparing how the
grippers turn according to the joint angles and according to OptiTrack: the
rotation since the start, seen from the gripper, is the same vector in both up
to one constant rotation (where the rigid body sits on the gripper), so no
calibration is needed first. The robot's base must stand still meanwhile.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import Akima1DInterpolator
from scipy.optimize import minimize_scalar

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.kinematics import TcpKinematics

from .clean import _continuous, valid_frames
from .config import CleanConfig, SyncConfig
from .recording import ARM_SLICE, ARMS, BodyTrack, RawRecording, RobotStream

COARSE_STEP_S = 0.005
MIN_SPAN_S = 0.5


@dataclass(frozen=True)
class Delay:
    seconds: float
    std: float  # from how fast the grippers turned and the remaining misfit
    residual_deg: float
    arms: tuple[str, ...]

    def describe(self) -> str:
        return (
            f"OptiTrack delay {self.seconds * 1e3:+.1f} +- {self.std * 1e3:.2f} ms "
            f"({', '.join(self.arms)}; rotation misfit {self.residual_deg:.2f} deg rms)"
        )


def _turning(R: np.ndarray) -> np.ndarray:
    """(N, 3) rotation vectors [deg] since the first sample, seen from the body."""
    rotvec = se3.rotation_vectors(np.swapaxes(R[0], -1, -2) @ R)
    # Past half a turn the vector flips to the short way round: undo that.
    angle = np.linalg.norm(rotvec, axis=1, keepdims=True)
    axis = rotvec / np.maximum(angle, 1e-9)
    flip = np.cumsum(np.concatenate([[False], np.sum(rotvec[1:] * rotvec[:-1], 1) < -4.0])) % 2
    return np.degrees(np.where(flip[:, None] == 1, axis * (angle - 2 * np.pi), rotvec))


def pose_spline(track: BodyTrack, ok: np.ndarray) -> Akima1DInterpolator:
    pose = track.pose[ok]
    t, first = np.unique(track.t[ok], return_index=True)
    value = np.concatenate([pose[:, :3], _continuous(pose[:, 3:])], axis=1)[first]
    return Akima1DInterpolator(t, value)


def estimate_delay(
    rec: RawRecording, kin: TcpKinematics, clean: CleanConfig, cfg: SyncConfig
) -> Delay | None:
    """None when the recording has no robot stream or gripper body, or hardly any turning."""
    if rec.state is None:
        return None
    t = rec.state.t
    pairs, used = [], []
    for arm in ARMS:
        if arm not in rec.mocap:
            continue
        ok = valid_frames(rec.mocap[arm], clean)
        if np.count_nonzero(ok) < 10:
            continue
        spline = pose_spline(rec.mocap[arm], ok)
        inside = (t > spline.x[0] + cfg.max_lag) & (t < spline.x[-1] - cfg.max_lag)
        if np.count_nonzero(inside) < MIN_SPAN_S * cfg.hz:
            continue
        fk = _turning(kin.tcp(arm, rec.state.data["q"][inside][:, ARM_SLICE[arm]])[:, :3, :3])
        # Only samples near real frames: a spline across a dropout is a guess.
        gap = np.diff(spline.x)[np.clip(np.searchsorted(spline.x, t[inside]) - 1, 0, None)]
        pairs.append((t[inside], fk, spline, gap < clean.max_gap))
        used.append(arm)
    if not pairs:
        return None

    def misfit(delay: float) -> tuple[float, int]:
        total, count = 0.0, 0
        for times, fk, spline, near in pairs:
            seen = _turning(se3.from_pose(spline(times + delay))[:, :3, :3])[near]
            a, b = fk[near] - fk[near].mean(0), seen - seen.mean(0)
            U, _, Vt = np.linalg.svd(b.T @ a)
            D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
            total += float(np.sum((a - b @ (U @ D @ Vt)) ** 2))
            count += len(a)
        return total, count

    grid = np.arange(-cfg.max_lag, cfg.max_lag + 1e-9, COARSE_STEP_S)
    best = float(grid[np.argmin([misfit(d)[0] for d in grid])])
    fine = minimize_scalar(
        lambda d: misfit(d)[0],
        bounds=(best - COARSE_STEP_S, best + COARSE_STEP_S),
        method="bounded",
    )
    total, count = misfit(float(fine.x))
    variance = total / max(3 * count - 7, 1)
    speed2 = sum(float(np.nansum(np.gradient(fk, times, axis=0) ** 2)) for times, fk, _, _ in pairs)
    std = float(np.sqrt(variance / speed2)) if speed2 > 0 else float("inf")
    return Delay(float(fine.x), std, float(np.sqrt(total / count)), tuple(used))


# ------------------------------------------------------------ common grid


def resample_pose(
    track: BodyTrack, ok: np.ndarray, t: np.ndarray, delay: float, max_gap: float
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 4, 4) poses at robot times ``t`` and where they are backed by real frames."""
    out = np.tile(np.eye(4), (len(t), 1, 1))
    if np.count_nonzero(ok) < 3:
        return out, np.zeros(len(t), dtype=bool)
    spline = pose_spline(track, ok)
    at, x = t + delay, spline.x
    k = np.clip(np.searchsorted(x, at, side="right"), 1, len(x) - 1)
    valid = (at >= x[0]) & (at <= x[-1]) & (x[k] - x[k - 1] <= max_gap)
    out[valid] = se3.from_pose(spline(at[valid]))
    return out, valid


def resample_state(stream: RobotStream, t: np.ndarray, max_gap: float) -> dict[str, np.ndarray]:
    """Measured signals, straight lines between messages; NaN across a dropout."""
    return _resample(stream, t, max_gap, hold=False)


def resample_command(stream: RobotStream, t: np.ndarray, max_gap: float) -> dict[str, np.ndarray]:
    """Commands: a motor holds the last one it got, so do not interpolate."""
    return _resample(stream, t, max_gap, hold=True)


def command_age(stream: RobotStream, t: np.ndarray) -> np.ndarray:
    """(T,) seconds since the newest command. It says where in a sample the motors got it, which
    a replay in simulation needs: at 100 Hz the resampled commands are up to 10 ms late."""
    k = np.searchsorted(stream.t, t, side="right") - 1
    return np.where(k >= 0, t - stream.t[np.clip(k, 0, None)], np.nan)


def _resample(
    stream: RobotStream, t: np.ndarray, max_gap: float, hold: bool
) -> dict[str, np.ndarray]:
    x = stream.t
    k = np.clip(np.searchsorted(x, t, side="right"), 1, len(x) - 1)
    step = x[k] - x[k - 1]
    a = np.zeros(len(t)) if hold else np.clip((t - x[k - 1]) / np.maximum(step, 1e-9), 0.0, 1.0)
    # At or past the last message, that message is the newest one.
    a = np.where(t >= x[k], 1.0, a)
    outside = (t < x[0]) | (t > x[-1] + max_gap) | (step > max_gap)
    out = {}
    for name, value in stream.data.items():
        v = (1 - a)[:, None] * value[k - 1] + a[:, None] * value[k]
        v[outside] = np.nan
        out[name] = v
    return out


def common_grid(rec: RawRecording, delay: float, hz: float) -> np.ndarray:
    """Robot times every stream covers, at ``hz``, each as far as possible from the arrival of a
    command: otherwise a little jitter decides which of two commands a sample gets."""
    starts = [track.t[0] - delay for track in rec.mocap.values()]
    stops = [track.t[-1] - delay for track in rec.mocap.values()]
    for stream in (rec.state, rec.cmd):
        if stream is not None:
            starts.append(stream.t[0])
            stops.append(stream.t[-1])
    start, stop = max(starts), min(stops)
    if rec.cmd is not None and len(rec.cmd.t) > 1:
        phase = np.angle(np.mean(np.exp(2j * np.pi * hz * (rec.cmd.t - start)))) / (2 * np.pi)
        start += ((phase + 0.5) % 1.0) / hz
    if stop - start < 1.0 / hz:
        raise ValueError(f"{rec.trial}: the streams do not overlap in time")
    return start + np.arange(int((stop - start) * hz) + 1) / hz
