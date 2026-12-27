"""The simulated robots behind the programs that run on the real one: G7OpenArmLQR of the WBC and
Controller of the lowlevel, called in turn with the messages they would get over DDS. A network
that was trained behind chain.py has to work here before it goes to the robot. Needs PinnZoo and
osqp, so the robot's computer or any other Linux one with the workspace installed."""

from __future__ import annotations

from typing import Any

import numpy as np
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_

from g7_openarm_idl import Odom_default, Target_default, WBCLowCmd_default
from g7_openarm_lowlevel.controller import Controller
from g7_openarm_utils.layout.control_layout import ARM_JOINT, low_idx
from g7_openarm_wbc.ik_solver import G7OpenArmLQR

from . import chain
from .node import to_pose_message
from .robots import Robots, Start


class RealStack(Robots):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.solvers = [G7OpenArmLQR() for _ in range(self.count)]
        self.controllers = [Controller() for _ in range(self.count)]
        self.arms = [low_idx(j) for j in ARM_JOINT]
        self.odom = Odom_default()
        self.odom.quaternion.w = 1.0

    def reset(self, i: int, start: Start) -> None:
        super().reset(i, start)
        self.controllers[i] = Controller()
        self.controllers[i].initialize(self._state(start.q, np.zeros(14)))

    def _state(self, q: np.ndarray, dq: np.ndarray) -> Any:
        low = unitree_hg_msg_dds__LowState_()
        for i, at in enumerate(self.arms):
            low.motor_state[at].q, low.motor_state[at].dq = float(q[i]), float(dq[i])
        return low

    def _control(
        self, target: np.ndarray, q: np.ndarray, dq: np.ndarray, live: np.ndarray
    ) -> chain.Command:
        out = chain.Command(*(x.copy() for x in self.command.rows()))
        for i in np.flatnonzero(live):
            low, goal, ask = self._state(q[i], dq[i]), Target_default(), WBCLowCmd_default()
            to_pose_message(goal.left_target, target[i, 0])
            to_pose_message(goal.right_target, target[i, 1])
            ask.dq_des = self.asked[i].tolist()
            base = np.zeros(3) if self.solvers[i].u_left_slice.start == 3 else None
            wanted = self.solvers[i].solve_once(low, self.odom, goal, base_velocity=base)
            self.asked[i] = wanted[3:17]
            motors = self.controllers[i].update(low, self.odom, ask).motor_cmd
            for k in ("q", "dq", "tau", "kp", "kd"):
                getattr(out, k)[i] = [getattr(motors[at], k) for at in self.arms]
        np.minimum(out.kp, chain.KP_MAX, out=out.kp)
        np.minimum(out.kd, chain.KD_MAX, out=out.kd)
        return out
