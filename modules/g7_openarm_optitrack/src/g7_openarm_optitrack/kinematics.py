"""Arm TCP poses from joint angles (pinnzoo, the same model the WBC uses).

The floating base is held at the identity, so every pose is in the robot's
base_link frame and odometry drift never enters the comparison.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from g7_openarm_pinnzoo import PinnZooModel, kinematics, pinnzoo_dim_idx, pinnzoo_q_idx, zero_state
from g7_openarm_utils.layout import LEFT_ARM_JOINT, RIGHT_ARM_JOINT, Dim

from . import se3

ARMS = ("left", "right")
ARM_JOINTS = {"left": LEFT_ARM_JOINT, "right": RIGHT_ARM_JOINT}
TCP_BODY = {"left": "L_tcp", "right": "R_tcp"}
JOINTS_PER_ARM = 7


class TcpKinematics:
    def __init__(self) -> None:
        self._model = PinnZooModel()
        self._x0 = zero_state(self._model)
        self._x0[pinnzoo_dim_idx(Dim.QUAT_W)] = 1.0
        self._q_idx = {
            arm: np.array([pinnzoo_q_idx(joint) for joint in ARM_JOINTS[arm]]) for arm in ARMS
        }
        size = self._model.kinematics_body_size
        bodies = list(self._model.kinematics_bodies)
        self._slice = {}
        for arm in ARMS:
            start = bodies.index(TCP_BODY[arm]) * size
            self._slice[arm] = slice(start, start + 7)

    def tcp(self, arm: str, q: npt.ArrayLike) -> se3.FloatArray:
        """Joint angles (..., 7) of one arm -> TCP transforms (..., 4, 4) in base_link."""
        joints = np.asarray(q, dtype=np.float64)
        lead = joints.shape[:-1]
        flat = joints.reshape(-1, JOINTS_PER_ARM)
        poses = np.empty((flat.shape[0], 7))
        x = self._x0.copy()
        for i, row in enumerate(flat):
            x[self._q_idx[arm]] = row
            poses[i] = kinematics(self._model, x)[self._slice[arm]]
        return se3.from_pose(poses).reshape((*lead, 4, 4))
