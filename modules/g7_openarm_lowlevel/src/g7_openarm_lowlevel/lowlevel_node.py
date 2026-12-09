import threading
import time
from multiprocessing.connection import Connection

import numpy as np
from unitree_sdk2py.idl.default import (
    HGLowCmd_,
    HGLowState_,
)

from g7_openarm_config.config import Topics
from g7_openarm_config import general_config
from g7_openarm_idl import Odom, WBCLowCmd, WBCLowCmd_default
from g7_openarm_idl.wbclowcmd import TrackingCommand
from g7_openarm_utils.hardware_link import check_hardware_groups, stamp_command
from g7_openarm_utils.layout import ARM_JOINT, Joint, low_idx
from g7_openarm_utils.unitree import (
    ChannelFactoryInitialize,
    build_pub,
    build_sub,
    build_thread,
)

from .config import config
from .controller import Controller
from .initializer import InitialPoseSequencer, TcpReachMonitor


class LowLevelNode:
    def __init__(
        self, initial: bool = True, *, operator: Connection | None = None, prefix: str = ""
    ):
        self.lowstate_ready = threading.Event()

        self.lowstate: HGLowState_ | None = None
        self.lowstate_received_at = 0.0
        self.odom: Odom | None = None
        self.operator = operator
        self.mode = "HOLD" if operator else "AUTO"
        self.reason = "startup"
        self.generation = 0
        self.latest_wbc: tuple[int, float, WBCLowCmd] | None = None
        self.hold_cmd = WBCLowCmd_default()

        self.lowcmd_pub = build_pub(Topics.lowcmd, HGLowCmd_)
        self.lowstate_sub = build_sub(Topics.lowstate, HGLowState_, self.lowstate_handle)
        self.odom_sub = build_sub(Topics.odom, Odom, self.odom_handle)
        if operator is None:
            self.wbclowcmd_sub = build_sub(Topics.wbclowcmd, WBCLowCmd, self.wbclowcmd_handle)
        else:
            self.wbclowcmd_sub = build_sub(Topics.operator_wbc(prefix), TrackingCommand, self.tracking_handle)
            initial = False

        if not self.lowstate_ready.wait(timeout=40.0 if operator is not None else 5.0):
            raise RuntimeError("Timeout waiting for first lowstate message")
        assert self.lowstate is not None
        check_hardware_groups(self.lowstate)

        self.controller = Controller()
        self.controller.initialize(self.lowstate)

        # Until the arms reach general.initial_pos the lowlevel owns them and
        # ignores rt/wbclowcmd; afterwards it holds the pose until WBC speaks.
        start_q = self._arm_q(self.lowstate)
        # initial=False: skip the move and just hold the start-up pose until WBC speaks.
        self.sequencer = InitialPoseSequencer.plan(start_q, None if initial else start_q)
        self.reach_monitor = TcpReachMonitor(self.sequencer.goal)
        self.unlocked = not initial
        self.hold_cmd.head = [
            self.lowstate.motor_state[low_idx(Joint.HEAD_pitch)].q,
            self.lowstate.motor_state[low_idx(Joint.HEAD_yaw)].q,
        ]
        self.hold_cmd.left_gripper = self.lowstate.motor_state[low_idx(Joint.L8)].q
        self.hold_cmd.right_gripper = self.lowstate.motor_state[low_idx(Joint.R8)].q
        self.start_time: float | None = None
        self.last_warning = 0.0
        self.lowstate_stale = False
        if initial:
            print(
                "lowlevel: moving arms to initial_pos over "
                f"{self.sequencer.duration:.1f}s before accepting WBC commands",
                flush=True,
            )

        self.control_thread = build_thread(config.hz, self.control_loop)

    @staticmethod
    def _arm_q(lowstate: HGLowState_) -> np.ndarray:
        return np.array([lowstate.motor_state[low_idx(j)].q for j in ARM_JOINT], dtype=np.float64)

    @staticmethod
    def _arm_dq(lowstate: HGLowState_) -> np.ndarray:
        return np.array([lowstate.motor_state[low_idx(j)].dq for j in ARM_JOINT], dtype=np.float64)

    def lowstate_handle(self, msg: HGLowState_):
        self.lowstate_received_at = time.monotonic()
        self.lowstate = msg
        self.lowstate_ready.set()

    def odom_handle(self, msg: Odom):
        self.odom = msg

    def wbclowcmd_handle(self, msg: WBCLowCmd):
        self.latest_wbc = (0, time.monotonic(), msg)

    def tracking_handle(self, msg: TrackingCommand):
        if msg.generation == self.generation:
            self.latest_wbc = (msg.generation, time.monotonic(), msg.command)

    def _hold(self, reason):
        self.generation = 0
        self.mode = "HOLD"
        self.reason = reason
        self.unlocked = True

    def _operator_request(self, request, now, ready):
        command, argument = request
        if command == "hold":
            self._hold(argument or "operator hold")
        elif command == "status":
            pass
        elif not ready:
            return "waiting for fresh feedback"
        elif command == "start":
            if self.mode == "HOME":
                return "homing in progress; wait for HOLD or interrupt with hold"
            self.latest_wbc = None
            self.generation = argument
            self.mode = "WAITING"
            self.unlocked = True
        elif command == "home":
            self.generation = 0
            self.mode = "HOME"
            self.sequencer = InitialPoseSequencer.plan(self._arm_q(self.lowstate))
            self.reach_monitor = TcpReachMonitor(self.sequencer.goal)
            self.start_time = now
            self.unlocked = False
        else:
            return "unknown command"
        return ""

    def _command(self, now, t):
        if not self.unlocked:
            return self._own_command(t)
        sample = self.latest_wbc
        if (
            self.mode in ("AUTO", "WAITING", "TRACKING")
            and sample is not None
            and sample[0] == self.generation
            and now - sample[1] <= config.wbclowcmd_timeout
        ):
            if self.operator is not None:
                self.mode = "TRACKING"
            return sample[2]
        if self.mode == "TRACKING":
            self._hold("WBC command timeout")
        if self.mode == "AUTO" and sample is None:
            return self._own_command(t)
        return self.hold_cmd

    def _own_command(self, t: float) -> WBCLowCmd:
        """Lowlevel-owned command: arms follow the start-up path, rest holds still."""
        cmd = WBCLowCmd_default()
        q_ref = self.controller.reference_generator.q_ref
        cmd.dq_des = self.sequencer.dq_command(t, q_ref).tolist()
        cmd.head = list(self.hold_cmd.head)
        cmd.left_gripper = general_config.initial_gripper
        cmd.right_gripper = general_config.initial_gripper
        return cmd

    def control_loop(self):
        if self.lowcmd_pub is None:
            return
        lowstate, odom = self.lowstate, self.odom

        now = time.monotonic()

        # With the hardware on another computer rt/lowstate can stop. Stop sending
        # commands (the hardware then holds) and stop integrating the reference,
        # so the arms resume from where they were held.
        stale = now - self.lowstate_received_at > config.lowstate_timeout
        if stale != self.lowstate_stale:
            self.lowstate_stale = stale
            print(
                "lowlevel: rt/lowstate stopped, not sending rt/lowcmd"
                if stale
                else "lowlevel: rt/lowstate is back, sending rt/lowcmd",
                flush=True,
            )
        ready = not stale and lowstate is not None and odom is not None
        if self.operator is not None and not ready and self.mode != "HOLD":
            self._hold("feedback lost")
        replying = self.operator is not None and self.operator.poll()
        error = ""
        if replying:
            try:
                request = self.operator.recv()
            except EOFError:
                # Parent disappeared. Latch hold permanently.
                self._hold("console disconnected")
                self.operator.close()
                self.operator = None
                replying = False
            else:
                error = self._operator_request(request, now, ready)
        if ready:
            self._write_command(lowstate, odom, now)
        if replying:
            age = None if self.latest_wbc is None else max(0.0, now - self.latest_wbc[1])
            self.operator.send((self.mode, self.reason, age, error, ready))

    def _write_command(self, lowstate, odom, now):
        if self.start_time is None:
            self.start_time = now
        t = now - self.start_time

        if not self.unlocked:
            if t < self.sequencer.duration:
                self.reach_monitor.reset()
            else:
                pos_err, ang_err = self.reach_monitor.errors(lowstate, odom)
                if self.reach_monitor.settled(now, pos_err, ang_err):
                    self.unlocked = True
                    if self.mode == "HOME":
                        self._hold("default pose reached")
                    print(
                        f"lowlevel: initial_pos reached after {t:.1f}s "
                        f"(TCP err {100 * pos_err:.1f} cm / {np.degrees(ang_err):.1f} deg), "
                        f"mode={self.mode}",
                        flush=True,
                    )
                elif t > self.sequencer.duration + 5.0 and now - self.last_warning > 1.0:
                    self.last_warning = now
                    print(
                        f"lowlevel: TCP still {100 * pos_err:.1f} cm / "
                        f"{np.degrees(ang_err):.1f} deg from initial_pos, WBC stays locked",
                        flush=True,
                    )

        wbclowcmd = self._command(now, t)
        self.hold_cmd.head = list(wbclowcmd.head)
        self.hold_cmd.left_gripper = wbclowcmd.left_gripper
        self.hold_cmd.right_gripper = wbclowcmd.right_gripper

        lowcmd = self.controller.update(lowstate, odom, wbclowcmd)
        stamp_command(lowcmd, lowstate)
        self.lowcmd_pub.Write(lowcmd)


def main(initial: bool = True, *, operator: Connection | None = None, prefix: str = ""):
    ChannelFactoryInitialize(config.dds.domain_id, config.dds.interface)
    _node = LowLevelNode(initial=initial, operator=operator, prefix=prefix)  # keep the node alive
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
