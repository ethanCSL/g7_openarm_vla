"""Arm TCP poses from joint angles (pinnzoo, the same model the WBC uses).

The floating base is held at the identity, so every pose is in the robot's
base_link frame and odometry drift never enters the comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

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

    def screws(self, arm: str, q: npt.ArrayLike) -> JointScrews:
        """TCP poses and every joint's axis line at joint angles (N, 7), in base_link.

        Turning joint j alone by t moves the TCP by exp(t xi_j) on the left,
        exactly, for any t: ``tcp(q + t e_j) = rotation(axis_j, point_j, t) @ tcp(q)``.
        The axis line is read off one such turn, so it is the same model as ``tcp``.
        """
        joints = np.atleast_2d(np.asarray(q, dtype=np.float64))
        fk = self.tcp(arm, joints)
        n = len(joints)
        axis = np.empty((n, JOINTS_PER_ARM, 3))
        point = np.empty((n, JOINTS_PER_ARM, 3))
        for j in range(JOINTS_PER_ARM):
            turned = joints.copy()
            turned[:, j] += SCREW_PROBE_RAD
            G = self.tcp(arm, turned) @ se3.inv(fk)
            rotvec = se3.rotation_vectors(G)
            axis[:, j] = rotvec / np.linalg.norm(rotvec, axis=1, keepdims=True)
            # G = [R, (I - R) p]; p is any point on the axis: take the one nearest
            # the base_link origin (least-norm solution of the rank-2 system).
            A = np.eye(3) - G[:, :3, :3]
            point[:, j] = np.einsum("nij,nj->ni", np.linalg.pinv(A, rcond=1e-9), G[:, :3, 3])
        return JointScrews(fk=fk, axis=axis, point=point)


SCREW_PROBE_RAD = 0.1


@dataclass
class JointScrews:
    """Per sample: FK TCP (N, 4, 4) and the joint axis lines (N, 7, 3) in base_link."""

    fk: se3.FloatArray
    axis: se3.FloatArray  # unit directions, positive joint rotation by the right-hand rule
    point: se3.FloatArray  # a point on each axis

    def __len__(self) -> int:
        return len(self.fk)

    def take(self, index: npt.ArrayLike) -> JointScrews:
        return JointScrews(self.fk[index], self.axis[index], self.point[index])

    def turned(self, offsets: npt.ArrayLike) -> se3.FloatArray:
        """TCP poses with every joint turned by ``offsets`` (7,) [rad]: exactly
        ``tcp(q + offsets)``, without running the kinematics again.

        tcp(q + d) = exp(d_1 xi_1) ... exp(d_7 xi_7) tcp(q), with every xi_j the
        joint's axis line at q (not at the partly turned angles).
        """
        d = np.asarray(offsets, dtype=np.float64)
        out = self.fk
        for j in reversed(range(JOINTS_PER_ARM)):
            if d[j] != 0.0:
                out = rotation_about_lines(self.axis[:, j], self.point[:, j], d[j]) @ out
        return out


def rotation_about_lines(axis: np.ndarray, point: np.ndarray, angle: float) -> se3.FloatArray:
    """(N, 4, 4) rotations by ``angle`` about lines through ``point`` along unit ``axis``."""
    R = Rotation.from_rotvec(axis * angle).as_matrix()
    T = np.zeros((len(axis), 4, 4))
    T[:, :3, :3] = R
    T[:, :3, 3] = point - np.einsum("nij,nj->ni", R, point)
    T[:, 3, 3] = 1.0
    return T
