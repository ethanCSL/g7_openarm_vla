"""What the numbers of ``observation.state`` and ``action`` are.

The converter writes them, the policy node builds and reads them, and GR00T's
``meta/modality.json`` names their parts, all from the two tables here.

Hand poses are the ``*_tcp`` frames in the robot's base frame, so they do not depend on where
the odometry started: position [m] and the first two rows of the rotation matrix, GR00T's
``XYZ_ROT6D``. Grippers are openness, 0 closed to 1 open. Nothing comes from OptiTrack: it is
not there when the policy runs.

An action is what was asked for, not what the arm did: the hand poses the WBC followed, and
the joint angles in rt/lowcmd for a policy that commands joints instead.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.kinematics import TcpKinematics

FloatArray = npt.NDArray[np.float64]

SIDES = ("left", "right")
CAMERAS = ("head", "left_wrist", "right_wrist")
JOINTS = {"left": slice(0, 7), "right": slice(7, 14)}  # of the recordings' 14
TASK_KEY = "human.task_description"

# Name -> width, in the order they are stored.
STATE = {
    "left_eef": 9,
    "right_eef": 9,
    "left_gripper": 1,
    "right_gripper": 1,
    "left_arm": 7,
    "right_arm": 7,
    "left_torque": 7,  # motor feedback [Nm]; the default policy does not look at it
    "right_torque": 7,
}
ACTION = {
    "left_eef": 9,
    "right_eef": 9,
    "left_gripper": 1,
    "right_gripper": 1,
    "left_arm": 7,
    "right_arm": 7,
}


def width(table: dict[str, int]) -> int:
    return sum(table.values())


def slices(table: dict[str, int]) -> dict[str, slice]:
    edges = np.cumsum([0, *table.values()]).tolist()
    return {name: slice(a, b) for name, a, b in zip(table, edges[:-1], edges[1:], strict=True)}


def names(table: dict[str, int]) -> list[str]:
    axes = ("x", "y", "z", "r00", "r01", "r02", "r10", "r11", "r12")
    out = []
    for name, size in table.items():
        parts = axes if size == 9 else [str(i + 1) for i in range(size)]
        out += [name] if size == 1 else [f"{name}.{part}" for part in parts]
    return out


def join(table: dict[str, int], parts: Mapping[str, npt.ArrayLike]) -> npt.NDArray[np.float32]:
    """The parts of N samples, each (N, width) or (N,), as one (N, total) array."""
    columns = [np.asarray(parts[name], dtype=np.float32) for name in table]
    return np.concatenate([c.reshape(len(c), -1) for c in columns], axis=1)


def modality(cameras: tuple[str, ...] = CAMERAS) -> dict[str, Any]:
    """GR00T's meta/modality.json."""

    def parts(table: dict[str, int]) -> dict[str, Any]:
        return {k: {"start": s.start, "end": s.stop} for k, s in slices(table).items()}

    return {
        "state": parts(STATE),
        "action": parts(ACTION),
        "video": {name: {"original_key": f"observation.images.{name}"} for name in cameras},
        "annotation": {TASK_KEY: {"original_key": "task_index"}},
    }


def resized(image: np.ndarray, height: int) -> np.ndarray:
    """The picture as the policy gets it, in training and on the robot; 0 leaves it as it is."""
    h, w = image.shape[:2]
    if height in (0, h):
        return image
    return cv2.resize(image, (round(w * height / h / 2) * 2, height), interpolation=cv2.INTER_AREA)


def to_9d(T: npt.ArrayLike) -> FloatArray:
    """(..., 4, 4) -> (..., 9): position and the first two rows of the rotation."""
    M = np.asarray(T, dtype=np.float64)
    return np.concatenate([M[..., :3, 3], M[..., 0, :3], M[..., 1, :3]], axis=-1)


def from_9d(values: npt.ArrayLike) -> FloatArray:
    """(..., 9) -> (..., 4, 4); the two rows need not be orthonormal, a network wrote them."""
    v = np.asarray(values, dtype=np.float64)
    a, b = v[..., 3:6], v[..., 6:9]
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    T = np.zeros((*v.shape[:-1], 4, 4))
    T[..., 0, :3], T[..., 1, :3], T[..., 2, :3] = a, b, np.cross(a, b)
    T[..., :3, 3] = v[..., :3]
    T[..., 3, 3] = 1.0
    return T


def state_parts(
    kinematics: TcpKinematics, q: FloatArray, tau: FloatArray, grip: FloatArray
) -> dict[str, FloatArray]:
    """rt/lowstate of N moments, (N, 14), (N, 14) and (N, 2), as the parts of the state."""
    parts: dict[str, FloatArray] = {}
    for i, side in enumerate(SIDES):
        parts[f"{side}_eef"] = to_9d(kinematics.tcp(side, q[:, JOINTS[side]]))
        parts[f"{side}_gripper"] = grip[:, i : i + 1]
        parts[f"{side}_arm"] = q[:, JOINTS[side]]
        parts[f"{side}_torque"] = tau[:, JOINTS[side]]
    return parts


def in_base(poses: npt.ArrayLike, base: npt.ArrayLike) -> FloatArray:
    """Poses (N, 7) in the odom frame, seen from the base at (N, 7) in it, as (N, 4, 4)."""
    return se3.inv(se3.from_pose(base)) @ se3.from_pose(poses)


def in_odom(T: npt.ArrayLike, base: npt.ArrayLike) -> FloatArray:
    """The other way: (N, 4, 4) in the base frame and one base pose (7,) -> (N, 7)."""
    return se3.to_pose(se3.from_pose(base) @ np.asarray(T, dtype=np.float64))
