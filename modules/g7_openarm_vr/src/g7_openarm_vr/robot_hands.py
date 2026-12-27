"""Where the robot's own joint angles put its hands, in the world the targets are in."""

from __future__ import annotations

import mujoco
import numpy as np
from unitree_sdk2py.idl.default import HGLowState_

from g7_openarm_config.config import Topics
from g7_openarm_idl import Odom
from g7_openarm_mujoco.mujoco_node import model_directory
from g7_openarm_utils import build_sub
from g7_openarm_utils.layout import ARM_JOINT, Joint, KinBody, low_idx

from .reference import Poses


class RobotHands:
    def __init__(self) -> None:
        with model_directory() as folder:
            self._model = mujoco.MjModel.from_xml_path((folder / "scene.xml").as_posix())
        self._data = mujoco.MjData(self._model)
        self._joints = []
        for i in range(self._model.njnt):
            name = self._model.joint(i).name
            if "floating_base" not in name and (joint := Joint.name_to_joint(name)) in ARM_JOINT:
                self._joints.append((int(self._model.jnt_qposadr[i]), low_idx(joint)))
        self._lowstate: HGLowState_ | None = None
        self._odom: Odom | None = None
        self._subs = (
            build_sub(Topics.lowstate, HGLowState_, self._on_lowstate),
            build_sub(Topics.odom, Odom, self._on_odom),
        )

    def _on_lowstate(self, msg: HGLowState_) -> None:
        self._lowstate = msg

    def _on_odom(self, msg: Odom) -> None:
        self._odom = msg

    def hands(self) -> Poses | None:
        lowstate, odom = self._lowstate, self._odom
        if lowstate is None or odom is None:
            return None
        p, q = odom.position, odom.quaternion
        self._data.qpos[:7] = p.x, p.y, p.z, q.w, q.x, q.y, q.z
        for address, motor in self._joints:
            self._data.qpos[address] = lowstate.motor_state[motor].q
        mujoco.mj_kinematics(self._model, self._data)
        left, right = (self._data.body(name) for name in (KinBody.L_TCP, KinBody.R_TCP))
        return np.r_[left.xpos, left.xquat], np.r_[right.xpos, right.xquat]
