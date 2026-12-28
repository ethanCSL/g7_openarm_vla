import math

import pytest
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmd
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_ as LowState

from g7_openarm_hardware.command_guard import (
    LEFT_ARM_MIT_JOINTS,
    CommandWatchdog,
    LinkState,
    command_is_finite,
    hold_command,
    largest_joint_error,
)
from g7_openarm_utils.hardware_link import (
    CMD_TICK_SLOT,
    GROUPS_SLOT,
    TICK_MASK,
    check_hardware_groups,
    enabled_groups,
    stamp_command,
    tick_age,
)
from g7_openarm_utils.layout import Joint, low_idx

TIMEOUT = 0.05


def test_waits_until_a_close_command_arrives():
    dog = CommandWatchdog(TIMEOUT)
    assert dog.step(0.0, None, command_close=True) is LinkState.WAITING
    assert dog.step(1.0, 1.0, command_close=False) is LinkState.WAITING
    assert dog.step(1.01, 1.01, command_close=True) is LinkState.ACTIVE


def test_holds_when_commands_stop_and_resumes_only_when_close():
    dog = CommandWatchdog(TIMEOUT)
    dog.step(0.0, 0.0, command_close=True)
    assert dog.step(0.04, 0.0, command_close=False) is LinkState.ACTIVE
    assert dog.step(0.06, 0.0, command_close=True) is LinkState.HOLD
    # A fresh command far from the measured joints keeps holding.
    assert dog.step(1.0, 1.0, command_close=False) is LinkState.HOLD
    assert dog.step(1.01, 1.01, command_close=True) is LinkState.ACTIVE


def test_active_ignores_closeness():
    dog = CommandWatchdog(TIMEOUT)
    dog.step(0.0, 0.0, command_close=True)
    assert dog.step(0.01, 0.01, command_close=False) is LinkState.ACTIVE


def test_failing_bus_holds_and_resumes_only_through_the_closeness_check():
    dog = CommandWatchdog(TIMEOUT)
    dog.step(0.0, 0.0, command_close=True)
    # Fresh, close commands do not keep it active while a bus fails.
    assert dog.step(0.01, 0.01, command_close=True, motors_ok=False) is LinkState.HOLD
    assert dog.step(0.02, 0.02, command_close=True, motors_ok=False) is LinkState.HOLD
    # Buses back: the command from during the failure is stale, a far one is refused.
    assert dog.step(0.08, 0.02, command_close=True) is LinkState.HOLD
    assert dog.step(0.09, 0.09, command_close=False) is LinkState.HOLD
    assert dog.step(0.10, 0.10, command_close=True) is LinkState.ACTIVE


def test_failing_bus_keeps_waiting():
    dog = CommandWatchdog(TIMEOUT)
    assert dog.step(0.0, 0.0, command_close=True, motors_ok=False) is LinkState.WAITING


def test_hold_command_stops_wheels_and_mit_joints_only():
    last = LowCmd()
    wheel, steer, arm, gripper = Joint.AMR_FLW, Joint.AMR_FL, Joint.L1, Joint.L8
    targets = ((wheel, 0.0, 3.0), (steer, 0.4, 0.0), (arm, 0.2, 0.5), (gripper, 0.7, 0.1))
    for joint, q, dq in targets:
        last.motor_cmd[low_idx(joint)].q = q
        last.motor_cmd[low_idx(joint)].dq = dq
    last.motor_cmd[low_idx(arm)].tau = 1.5

    hold = hold_command(last, wheel_joints=(wheel,), mit_joints=(arm,))

    assert hold.motor_cmd[low_idx(wheel)].dq == 0.0
    assert hold.motor_cmd[low_idx(arm)].dq == 0.0
    assert hold.motor_cmd[low_idx(arm)].q == pytest.approx(0.2)
    assert hold.motor_cmd[low_idx(arm)].tau == pytest.approx(1.5)
    assert hold.motor_cmd[low_idx(steer)].q == pytest.approx(0.4)
    assert hold.motor_cmd[low_idx(gripper)].dq == pytest.approx(0.1)
    # The applied command is left untouched.
    assert last.motor_cmd[low_idx(wheel)].dq == pytest.approx(3.0)


def test_largest_joint_error_finds_the_worst_joint():
    cmd, state = LowCmd(), LowState()
    cmd.motor_cmd[low_idx(Joint.L3)].q = 0.5
    state.motor_state[low_idx(Joint.L3)].q = 0.1
    cmd.motor_cmd[low_idx(Joint.L5)].q = -0.05

    joint, error = largest_joint_error(cmd, state, LEFT_ARM_MIT_JOINTS)

    assert joint is Joint.L3
    assert error == pytest.approx(0.4)
    assert largest_joint_error(cmd, state, ()) == (None, 0.0)


def test_non_finite_commands_are_rejected_for_driven_joints_only():
    cmd = LowCmd()
    assert command_is_finite(cmd, LEFT_ARM_MIT_JOINTS)
    cmd.motor_cmd[low_idx(Joint.R1)].tau = math.nan
    assert command_is_finite(cmd, LEFT_ARM_MIT_JOINTS)
    cmd.motor_cmd[low_idx(Joint.L2)].kp = math.inf
    assert not command_is_finite(cmd, LEFT_ARM_MIT_JOINTS)


def test_command_echoes_the_source_tick():
    cmd, state = LowCmd(), LowState()
    state.tick = 1234
    stamp_command(cmd, state)
    assert cmd.reserve[CMD_TICK_SLOT] == 1234
    assert tick_age(1240, 1234) == 6
    assert tick_age(2, TICK_MASK) == 3  # across the wrap


def test_group_mismatch_is_refused():
    state = LowState()
    state.reserve[GROUPS_SLOT] = enabled_groups()
    check_hardware_groups(state)

    state.reserve[GROUPS_SLOT] = enabled_groups() ^ 0b1
    with pytest.raises(RuntimeError, match=r"general\.control_mode"):
        check_hardware_groups(state)
