"""A Target that holds the hands where they were, relative to the base."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

from g7_openarm_idl import Target, array_to_point, array_to_pose
from g7_openarm_pinnzoo import PinnZooModel, build_lib_x, kinematics
from g7_openarm_utils.layout import Joint, KinBody, low_idx

if TYPE_CHECKING:
    from g7_openarm_idl import Odom
    from unitree_sdk2py.idl.default import HGLowState_

# Head look-at point, ahead of the head in the base frame [m].
LOOK_AHEAD = np.array([0.1, 0.0, 0.0])


def _base_pose(odom: "Odom") -> tuple[npt.NDArray[np.float64], Rotation]:
    q = odom.quaternion
    position = np.array([odom.position.x, odom.position.y, odom.position.z])
    return position, Rotation.from_quat([q.x, q.y, q.z, q.w])


class HoldTarget:
    """Latches both TCP poses and the grippers on the first call.

    The poses are stored in the base frame and returned in the world frame
    every call, so the arms stay put on the body while the base drives. A
    world-fixed target would make the arms reach out against the base motion.
    """

    def __init__(self, model: PinnZooModel, kin_slice: dict[KinBody, slice]):
        self.model = model
        self.kin_slice = kin_slice
        self._local: dict[KinBody, tuple[npt.NDArray[np.float64], Rotation]] | None = None
        self._grippers: tuple[float, float] | None = None
        self._look_at: npt.NDArray[np.float64] | None = None

    def _latch(self, lowstate: "HGLowState_", odom: "Odom") -> None:
        base_p, base_r = _base_pose(odom)
        kin = kinematics(self.model, build_lib_x(self.model, lowstate, odom))
        self._local = {}
        for body in (KinBody.L_TCP, KinBody.R_TCP):
            pose = kin[self.kin_slice[body]]  # [x, y, z, qw, qx, qy, qz]
            rotation = Rotation.from_quat([*pose[4:7], pose[3]])
            self._local[body] = (
                base_r.inv().apply(pose[:3] - base_p),
                base_r.inv() * rotation,
            )
        head = kin[self.kin_slice[KinBody.HEAD]][:3]
        self._look_at = base_r.inv().apply(head - base_p) + LOOK_AHEAD
        self._grippers = (
            float(lowstate.motor_state[low_idx(Joint.L8)].q),
            float(lowstate.motor_state[low_idx(Joint.R8)].q),
        )

    def target(self, lowstate: "HGLowState_", odom: "Odom") -> Target:
        if self._local is None:
            self._latch(lowstate, odom)
        assert self._local is not None and self._grippers is not None
        assert self._look_at is not None

        base_p, base_r = _base_pose(odom)
        poses = []
        for body in (KinBody.L_TCP, KinBody.R_TCP):
            local_p, local_r = self._local[body]
            x, y, z, w = (base_r * local_r).as_quat()
            poses.append(array_to_pose([*(base_p + base_r.apply(local_p)), w, x, y, z]))
        return Target(
            poses[0],
            poses[1],
            self._grippers[0],
            self._grippers[1],
            array_to_point(base_p + base_r.apply(self._look_at)),
        )
