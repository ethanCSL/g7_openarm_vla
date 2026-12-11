"""The console's pose commands through the lowlevel tick (deterministic clock, no DDS)."""

import re
from multiprocessing import Pipe

import numpy as np
import pytest

# Reuse the lowlevel rig of the command lifecycle tests.
from test_command_lifecycle import rig  # noqa: F401

from g7_openarm_lowlevel import lowlevel_node as ll


def step(node, clock, state, seconds=0.0):
    for _ in range(max(1, round(seconds / 0.01))):
        clock.now += 0.01
        node.lowstate_handle(state)
        node.control_loop()


def test_pose_moves_with_unchanged_grippers_and_hold_stops_it(rig):  # noqa: F811
    clock, controller, _, state = rig
    ui, operator = Pipe()
    with ui, operator:
        node = ll.LowLevelNode(operator=operator)
        grippers = (node.hold_cmd.left_gripper, node.hold_cmd.right_gripper)
        ui.send(("pose", "next"))
        node.control_loop()
        mode, reason, _, error, _ = ui.recv()
        assert (mode, error) == ("POSE", "")
        assert reason.startswith("moving to pose 1/")
        step(node, clock, state, 0.5)
        cmd = controller.update.call_args.args[-1]
        assert np.max(np.abs(cmd.dq_des)) > 0.0
        assert np.max(np.abs(cmd.dq_des)) <= ll.config.pose_max_speed + 1e-9
        assert (cmd.left_gripper, cmd.right_gripper) == grippers
        assert cmd.mobile == [0.0] * 3

        ui.send(("hold", None))
        node.control_loop()
        mode, reason, *_ = ui.recv()
        assert mode == "HOLD"
        assert re.fullmatch(r"stopped on the way to pose 1/\d+: operator hold", reason)
        step(node, clock, state)
        assert controller.update.call_args.args[-1].dq_des == [0.0] * 14


def test_lost_feedback_stops_a_pose_move(rig):  # noqa: F811
    clock, controller, pub, state = rig
    ui, operator = Pipe()
    with ui, operator:
        node = ll.LowLevelNode(operator=operator)
        ui.send(("pose", 3))
        node.control_loop()
        assert ui.recv()[0] == "POSE"
        step(node, clock, state, 0.2)
        count = pub.Write.call_count
        clock.now += ll.config.lowstate_timeout + 0.001
        node.control_loop()
        assert pub.Write.call_count == count  # no rt/lowcmd without feedback
        assert node.mode == "HOLD"
        assert re.fullmatch(r"stopped on the way to pose 3/\d+: feedback lost", node.reason)
        step(node, clock, state, 1.0)  # feedback is back: still holding
        assert node.mode == "HOLD"
        assert controller.update.call_args.args[-1].dq_des == [0.0] * 14


def test_a_blocked_joint_holds_and_re_anchors_the_reference(rig):  # noqa: F811
    clock, controller, _, state = rig
    ui, operator = Pipe()
    with ui, operator:
        node = ll.LowLevelNode(operator=operator)
        ui.send(("pose", "next"))
        node.control_loop()
        ui.recv()
        controller.reference_generator.q_ref = [np.deg2rad(10.0)] * 14  # measured stays at 0
        step(node, clock, state)
        assert node.mode == "HOLD" and "from its reference" in node.reason
        controller.initialize.assert_called_with(state)


@pytest.mark.parametrize(("argument", "error"), [(99, "there is no pose 99"), ("x", "not 'x'")])
def test_bad_pose_commands_leave_the_arms_held(rig, argument, error):  # noqa: F811
    ui, operator = Pipe()
    with ui, operator:
        node = ll.LowLevelNode(operator=operator)
        ui.send(("pose", argument))
        node.control_loop()
        mode, _, _, reply, _ = ui.recv()
        assert mode == "HOLD" and error in reply


def test_missing_pose_file_is_reported(rig, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(ll, "default_pose_file", lambda: tmp_path / "none.toml")
    ui, operator = Pipe()
    with ui, operator:
        node = ll.LowLevelNode(operator=operator)
        ui.send(("pose", 1))
        node.control_loop()
        mode, _, _, error, _ = ui.recv()
        assert mode == "HOLD" and error.startswith("cannot use")


def test_home_and_wbc_forget_the_reached_pose(rig):  # noqa: F811
    ui, operator = Pipe()
    with ui, operator:
        node = ll.LowLevelNode(operator=operator)
        ui.send(("pose", 2))
        node.control_loop()
        ui.recv()
        node.pose_stepper.reached = 2  # as if it had arrived
        ui.send(("start", 1))
        node.control_loop()
        ui.recv()
        assert node.pose_stepper.reached is None
