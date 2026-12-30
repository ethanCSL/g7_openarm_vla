"""Run the lowlevel control tick with a deterministic clock and no DDS/hardware."""

from multiprocessing import Pipe
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmd
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_ as LowState

from g7_openarm_idl import Odom_default, WBCLowCmd_default
from g7_openarm_idl.wbclowcmd import TrackingCommand
from g7_openarm_lowlevel import lowlevel_node as ll


@pytest.fixture
def rig(monkeypatch):
    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr(ll, "time", SimpleNamespace(monotonic=lambda: clock.now))
    state = LowState()
    publisher = Mock()
    controller = Mock()
    controller.update.return_value = LowCmd()
    controller.reference_generator.q_ref = [0.0] * 14

    def subscribe(topic, _, handler):
        if topic == "rt/lowstate":
            handler(state)
        if topic == "rt/odom":
            handler(Odom_default())

    monkeypatch.setattr(ll, "build_sub", subscribe)
    monkeypatch.setattr(ll, "build_pub", lambda *_: publisher)
    monkeypatch.setattr(ll, "build_thread", lambda *_: None)
    monkeypatch.setattr(ll, "Controller", lambda: controller)
    monkeypatch.setattr(ll, "TcpReachMonitor", Mock())
    monkeypatch.setattr(ll, "check_hardware_groups", lambda _: None)
    return clock, controller, publisher, state


def velocity():
    cmd = WBCLowCmd_default()
    cmd.dq_des = [0.1] * 14
    cmd.mobile = [0.2, 0.1, 0.0]
    cmd.head = [0.2, -0.1]
    cmd.left_gripper, cmd.right_gripper = 0.3, 0.6
    return cmd


@pytest.mark.parametrize("manual", [False, True])
def test_stalled_wbc_with_live_feedback(rig, manual):
    clock, controller, _, state = rig
    ui, operator = Pipe()
    with ui, operator:
        node = ll.LowLevelNode(initial=False, operator=operator if manual else None)
        cmd = velocity()
        if manual:
            ui.send(("start", 1))
            node.control_loop()
            assert ui.recv()[0] == "WAITING"
            node.tracking_handle(TrackingCommand(1, cmd))
        else:
            node.wbclowcmd_handle(cmd)
        node.control_loop()
        assert controller.update.call_args.args[-1] is cmd

        clock.now += ll.config.wbclowcmd_timeout + 0.001
        node.lowstate_handle(state)
        node.control_loop()
        hold = controller.update.call_args.args[-1]
        assert hold.dq_des == [0.0] * 14
        assert hold.mobile == [0.0] * 3
        assert (hold.head, hold.left_gripper, hold.right_gripper) == (cmd.head, 0.3, 0.6)

        if manual:
            clock.now += ll.config.wbclowcmd_give_up
            node.lowstate_handle(state)
            node.control_loop()
            assert node.mode == "HOLD" and node.reason == "WBC command timeout"
            node.tracking_handle(TrackingCommand(1, cmd))
            node.control_loop()
            assert controller.update.call_args.args[-1] is hold
            ui.send(("start", 2))
            node.control_loop()
            assert ui.recv()[0] == "WAITING"
            node.tracking_handle(TrackingCommand(1, cmd))
            node.control_loop()
            assert controller.update.call_args.args[-1] is hold
            node.tracking_handle(TrackingCommand(2, cmd))
        else:
            node.wbclowcmd_handle(cmd)
        node.control_loop()
        assert controller.update.call_args.args[-1] is cmd


def test_a_late_command_goes_on_by_itself(rig, capsys):
    clock, controller, _, state = rig
    ui, operator = Pipe()
    with ui, operator:
        node = ll.LowLevelNode(initial=False, operator=operator)
        ui.send(("start", 1))
        node.control_loop()
        ui.recv()
        cmd = velocity()
        node.tracking_handle(TrackingCommand(1, cmd))
        node.control_loop()

        def tick(seconds):
            clock.now += seconds
            node.lowstate_handle(state)
            node.control_loop()
            return controller.update.call_args.args[-1]

        # It stops as soon as before, and stays stopped until a command comes.
        for _ in range(3):
            stopped = tick(ll.config.wbclowcmd_timeout + 0.001)
            assert stopped.dq_des == [0.0] * 14 and stopped.mobile == [0.0] * 3
            assert (stopped.left_gripper, stopped.right_gripper) == (0.3, 0.6)
            assert node.mode == "TRACKING"
        # A command of another run does not count.
        node.tracking_handle(TrackingCommand(2, cmd))
        assert tick(0.01).dq_des == [0.0] * 14
        later = velocity()
        node.tracking_handle(TrackingCommand(1, later))
        assert tick(0.0) is later
        assert "no WBC command for 163 ms; going on (1 so far)" in capsys.readouterr().out
        assert tick(0.01) is later
        assert capsys.readouterr().out == ""

        # The person's hold wins over a command that comes back.
        tick(ll.config.wbclowcmd_timeout + 0.001)
        ui.send(("hold", None))
        tick(0.01)
        assert ui.recv()[0] == "HOLD"
        node.tracking_handle(TrackingCommand(1, velocity()))
        assert tick(0.01).dq_des == [0.0] * 14
        assert node.mode == "HOLD" and node.reason == "operator hold"


def test_feedback_loss_suspends_output_and_latches_hold(rig):
    clock, controller, pub, state = rig
    ui, operator = Pipe()
    with ui, operator:
        node = ll.LowLevelNode(operator=operator)
        ui.send(("start", 1))
        node.control_loop()
        assert ui.recv()[0] == "WAITING"
        cmd = velocity()
        node.tracking_handle(TrackingCommand(1, cmd))
        node.control_loop()
        count = pub.Write.call_count
        clock.now += ll.config.lowstate_timeout + 0.001
        node.control_loop()
        assert pub.Write.call_count == count
        node.lowstate_handle(state)
        node.tracking_handle(TrackingCommand(1, cmd))
        node.control_loop()
        assert node.mode == "HOLD" and node.reason == "feedback lost"
        assert controller.update.call_args.args[-1].mobile == [0.0] * 3
        # The hardware stopped the wheels meanwhile: no left-over planned base velocity.
        controller.reset_base.assert_called_once_with()
