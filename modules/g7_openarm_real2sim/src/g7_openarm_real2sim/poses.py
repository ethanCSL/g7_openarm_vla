"""Rigid transforms as (..., 4, 4) matrices; poses on disk are x y z qw qx qy qz.

A copy of what this package needs from g7_openarm_optitrack.se3, because the simulation
runs in Isaac Sim's own Python, where the rest of the workspace is not installed.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

FloatArray = npt.NDArray[np.float64]


def from_pose(pose: npt.ArrayLike) -> FloatArray:
    p = np.asarray(pose, dtype=np.float64)
    T = np.zeros((*p.shape[:-1], 4, 4))
    quat = p[..., [4, 5, 6, 3]].reshape(-1, 4)
    T[..., :3, :3] = Rotation.from_quat(quat).as_matrix().reshape((*p.shape[:-1], 3, 3))
    T[..., :3, 3] = p[..., :3]
    T[..., 3, 3] = 1.0
    return T


def to_pose(T: npt.ArrayLike) -> FloatArray:
    M = np.asarray(T, dtype=np.float64)
    q = Rotation.from_matrix(M[..., :3, :3].reshape(-1, 3, 3)).as_quat()
    q = q[:, [3, 0, 1, 2]].reshape((*M.shape[:-2], 4))
    q = np.where(q[..., :1] < 0.0, -q, q)
    return np.concatenate([M[..., :3, 3], q], axis=-1)


def inv(T: npt.ArrayLike) -> FloatArray:
    M = np.asarray(T, dtype=np.float64)
    out = np.zeros_like(M)
    Rt = np.swapaxes(M[..., :3, :3], -1, -2)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, M[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def rotvec(T: npt.ArrayLike) -> FloatArray:
    """(..., 3) rotation vectors [rad]."""
    M = np.asarray(T, dtype=np.float64)[..., :3, :3]
    return Rotation.from_matrix(M.reshape(-1, 3, 3)).as_rotvec().reshape((*M.shape[:-2], 3))


def about_z(angle: npt.ArrayLike) -> FloatArray:
    a = np.asarray(angle, dtype=np.float64)
    T = np.zeros((*a.shape, 4, 4))
    T[..., 0, 0] = T[..., 1, 1] = np.cos(a)
    T[..., 1, 0], T[..., 0, 1] = np.sin(a), -np.sin(a)
    T[..., 2, 2] = T[..., 3, 3] = 1.0
    return T


def compose(R: npt.ArrayLike, p: npt.ArrayLike) -> FloatArray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R), np.asarray(p)
    return T


def mean(T: npt.ArrayLike) -> FloatArray:
    M = np.asarray(T, dtype=np.float64)
    return compose(Rotation.from_matrix(M[:, :3, :3]).mean().as_matrix(), M[:, :3, 3].mean(axis=0))


def frame(z: npt.ArrayLike, p: npt.ArrayLike) -> FloatArray:
    """Right-handed frame at ``p`` with its z axis along ``z``. x is the parent's x axis as far as
    that is across z, so flipping z of an axis-aligned frame is half a turn about x."""
    zz = np.asarray(z, dtype=np.float64)
    zz = zz / np.linalg.norm(zz)
    seed = np.eye(3)[0] if abs(zz[0]) < 0.9 else np.eye(3)[1]
    x = seed - zz * (seed @ zz)
    x /= np.linalg.norm(x)
    return compose(np.stack([x, np.cross(zz, x), zz], axis=1), p)


def mating(T: npt.ArrayLike) -> FloatArray:
    """(N, 6) coordinates of a part's mating frame in the other part's: depth s [mm], sideways
    x, y [mm], tilt x, y [deg], turn about z [deg], the last unwrapped along the first axis.

    The same split as g7_openarm_contact.thread.axis_coordinates, for any pair of parts."""
    M = np.asarray(T, dtype=np.float64)
    R, z = M[:, :3, :3], M[:, :3, 2]
    sin = np.hypot(z[:, 0], z[:, 1])
    scale = np.degrees(np.arctan2(sin, z[:, 2])) / np.maximum(sin, 1e-12)
    turn = np.arctan2(R[:, 1, 0] - R[:, 0, 1], R[:, 0, 0] + R[:, 1, 1])
    ok = np.isfinite(turn)
    turn[ok] = np.unwrap(turn[ok])
    p = M[:, :3, 3] * 1e3
    return np.stack(
        [p[:, 2], p[:, 0], p[:, 1], -z[:, 1] * scale, z[:, 0] * scale, np.degrees(turn)], axis=1
    )


def from_mating(c: npt.ArrayLike) -> FloatArray:
    """The transforms with the coordinates ``c`` (..., 6) of ``mating``."""
    x = np.asarray(c, dtype=np.float64)
    tilt = np.zeros((*x.shape[:-1], 3))
    tilt[..., :2] = np.radians(x[..., 3:5])
    T = np.zeros((*x.shape[:-1], 4, 4))
    turn = about_z(np.radians(x[..., 5]))[..., :3, :3]
    rows = Rotation.from_rotvec(tilt.reshape(-1, 3)).as_matrix().reshape((*x.shape[:-1], 3, 3))
    T[..., :3, :3] = rows @ turn
    T[..., :3, 3] = x[..., [1, 2, 0]] / 1e3
    T[..., 3, 3] = 1.0
    return T
