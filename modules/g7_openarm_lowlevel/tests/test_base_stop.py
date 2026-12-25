"""The planned base velocity when tracking stops or feedback is lost."""

import numpy as np
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_ as LowState

from g7_openarm_idl import Odom_default, WBCLowCmd_default
from g7_openarm_lowlevel.config import config
from g7_openarm_lowlevel.controller import Controller
from g7_openarm_utils.layout import low_idx
from g7_openarm_utils.layout.control_layout import Joint

WHEELS = (Joint.AMR_FLW, Joint.AMR_FRW, Joint.AMR_RLW, Joint.AMR_RRW)


def wheel_speed(controller, vx):
    cmd = WBCLowCmd_default()
    cmd.mobile = [vx, 0.0, 0.0]
    low = controller.update(LowState(), Odom_default(), cmd)
    return max(abs(low.motor_cmd[low_idx(j)].dq) for j in WHEELS)


def driving():
    controller = Controller()
    controller.initialize(LowState())
    speeds = [wheel_speed(controller, 0.3) for _ in range(int(3 * config.hz))]
    assert speeds[-1] > 5.0  # 0.3 m/s on 52 mm wheels
    return controller


def test_a_zero_command_ramps_the_base_to_rest():
    controller = driving()
    speeds = np.array([wheel_speed(controller, 0.0) for _ in range(int(2 * config.hz))])
    assert np.all(np.diff(speeds) <= 1e-9)
    assert speeds[-1] < 1e-3


def test_after_a_reset_the_base_starts_from_rest():
    controller = driving()
    controller.reset_base()
    assert wheel_speed(controller, 0.0) == 0.0
    assert wheel_speed(controller, 0.3) < 0.1
