"""Rigid transforms as 4x4 matrices; poses on disk as (x, y, z, qw, qx, qy, qz).

Every function accepts a single transform (4, 4) or a batch (..., 4, 4).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

FloatArray = npt.NDArray[np.float64]


def _rotation(matrices: FloatArray) -> Rotation:
    return Rotation.from_matrix(matrices.reshape(-1, 3, 3))


def from_pose(pose: npt.ArrayLike) -> FloatArray:
    """(..., 7) position + wxyz quaternion -> (..., 4, 4)."""
    p = np.asarray(pose, dtype=np.float64)
    lead = p.shape[:-1]
    T = np.zeros((*lead, 4, 4))
    rot = Rotation.from_quat(p[..., 3:].reshape(-1, 4), scalar_first=True)
    T[..., :3, :3] = rot.as_matrix().reshape((*lead, 3, 3))
    T[..., :3, 3] = p[..., :3]
    T[..., 3, 3] = 1.0
    return T


def to_pose(T: npt.ArrayLike) -> FloatArray:
    """(..., 4, 4) -> (..., 7) position + wxyz quaternion with qw >= 0."""
    M = np.asarray(T, dtype=np.float64)
    lead = M.shape[:-2]
    q = _rotation(M[..., :3, :3]).as_quat(scalar_first=True).reshape((*lead, 4))
    q = np.where(q[..., :1] < 0.0, -q, q)
    return np.concatenate([M[..., :3, 3], q], axis=-1)


def from_rotvec(rotvec: npt.ArrayLike, translation: npt.ArrayLike) -> FloatArray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(np.asarray(rotvec, dtype=np.float64)).as_matrix()
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


def to_rotvec(T: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Single transform -> (rotation vector, translation)."""
    M = np.asarray(T, dtype=np.float64)
    return Rotation.from_matrix(M[:3, :3]).as_rotvec(), M[:3, 3].copy()


def inv(T: npt.ArrayLike) -> FloatArray:
    M = np.asarray(T, dtype=np.float64)
    out = np.zeros_like(M)
    Rt = np.swapaxes(M[..., :3, :3], -1, -2)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, M[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def rotation_vectors(R: npt.ArrayLike) -> FloatArray:
    """(..., 3, 3) rotation matrices (or 4x4 transforms) -> (..., 3) rotation vectors."""
    M = np.asarray(R, dtype=np.float64)[..., :3, :3]
    return _rotation(M).as_rotvec().reshape((*M.shape[:-2], 3))


def angle_deg(R: npt.ArrayLike) -> FloatArray:
    """Rotation angle of (..., 3, 3) matrices (or 4x4 transforms), in degrees."""
    return np.degrees(np.linalg.norm(rotation_vectors(R), axis=-1))


def mean_pose(T: npt.ArrayLike) -> FloatArray:
    """Average of a batch (N, 4, 4): mean position, chordal-L2 mean rotation."""
    M = np.asarray(T, dtype=np.float64)
    out = np.eye(4)
    out[:3, :3] = _rotation(M[:, :3, :3]).mean().as_matrix()
    out[:3, 3] = M[:, :3, 3].mean(axis=0)
    return out


def rpy_deg(T: npt.ArrayLike) -> FloatArray:
    """Fixed-axis roll, pitch, yaw (x, then y, then z) of a single transform, in degrees."""
    M = np.asarray(T, dtype=np.float64)
    return Rotation.from_matrix(M[:3, :3]).as_euler("xyz", degrees=True)
