from unittest.mock import Mock

import pytest
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmd
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_ as LowState

from g7_openarm_hardware import hardware_node as hw
from g7_openarm_utils.layout import Joint, low_idx


@pytest.mark.parametrize("side, joint", [("left", Joint.L8), ("right", Joint.R8)])
def test_holding_measured_openness_preserves_motor_position(side, joint, monkeypatch):
    monkeypatch.setattr(hw, f"{side.upper()}_ARM_ENABLED", True)
    monkeypatch.setattr(hw, "HEAD_ENABLED", False)
    closed = getattr(hw.config, side + "_gripper_close")
    span = getattr(hw.config, side + "_gripper_open") - closed
    iface = getattr(hw.config, side + "_arm_can")
    motors = [Mock() for _ in hw.bus_config[iface]["send_ids"]]
    for motor in motors:
        motor.get_position.return_value = 0.0
        motor.get_velocity.return_value = 0.0
        motor.get_torque.return_value = 0.0
    motors[7].get_position.return_value = closed + 0.37 * span
    motors[7].get_velocity.return_value = 0.25 * span
    device = Mock()
    device.get_motors.return_value = motors

    state, cmd = LowState(), LowCmd()
    getattr(hw, f"_read_{side}_arm")(device, state)
    measured = state.motor_state[low_idx(joint)]
    assert measured.q == pytest.approx(0.37)
    assert measured.dq == pytest.approx(0.25)
    cmd.motor_cmd[low_idx(joint)].q = measured.q
    getattr(hw, f"_write_{side}_arm")(device, cmd)
    slot, target = device.posforce_control_one.call_args.args
    assert slot == 7
    assert target.q == pytest.approx(motors[7].get_position())
