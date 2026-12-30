import math
import threading
import time
from multiprocessing.connection import Connection
from pathlib import Path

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

from .config import MAX_POSE_SPEED, config
from .controller import Controller
from .initializer import InitialPoseSequencer, TcpReachMonitor, initial_arm_positions
from .pose_mode import PoseState, PoseStepper
from .poses import default_pose_file, load_poses


def pose_speed_or_default(pose_speed: float | None) -> float:
    """The `pose` move speed [rad/s]: ``pose_speed``, or lowlevel.pose_max_speed when None."""
    if pose_speed is None:
        return config.pose_max_speed
    if not (math.isfinite(pose_speed) and 0.0 < pose_speed <= MAX_POSE_SPEED):
        raise ValueError(f"pose speed must be in (0, {MAX_POSE_SPEED}] rad/s, got {pose_speed}")
    return float(pose_speed)


class LowLevelNode:
    def __init__(
        self,
        initial: bool = True,
        *,
        operator: Connection | None = None,
        prefix: str = "",
        pose_file: str | Path | None = None,
        pose_speed: float | None = None,
    ):
        # The `pose` commands' list and speed: optitrack_poses.toml next to
        # config.toml at lowlevel.pose_max_speed, unless a launcher (e.g.
        # scripts/joint_sweep.py) passes its own for this run.
        self.pose_file = Path(pose_file) if pose_file is not None else None
        self.pose_speed = pose_speed_or_default(pose_speed)
        self.lowstate_ready = threading.Event()

        self.lowstate: HGLowState_ | None = None
        self.lowstate_received_at = 0.0
        self.odom: Odom | None = None
        self.operator = operator
        self.mode = "HOLD" if operator else "AUTO"
        self.reason = "startup"
        self.generation = 0
        self.latest_wbc: tuple[int, float, WBCLowCmd] | None = None
        # Tracking, but stopped for want of a WBC command: when the last one came.
        self.late_since: float | None = None
        self.late_stops = 0
        self.hold_cmd = WBCLowCmd_default()
        # The console's `pose` commands (pose_mode.py); the pose file loads on first use.
        self.pose_stepper: PoseStepper | None = None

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
        if self.mode == "POSE" and self.pose_stepper is not None:
            self.pose_stepper.stop(reason)
            reason = self.pose_stepper.message or reason
            self._print_pose_events()
        self.generation = 0
        self.mode = "HOLD"
        self.reason = reason
        self.unlocked = True
        self.late_since = None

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
            self._forget_pose()
            self.latest_wbc = None
            self.generation = argument
            self.mode = "WAITING"
            self.unlocked = True
        elif command == "home":
            self._forget_pose()
            self.generation = 0
            self.mode = "HOME"
            self.sequencer = InitialPoseSequencer.plan(self._arm_q(self.lowstate))
            self.reach_monitor = TcpReachMonitor(self.sequencer.goal)
            self.start_time = now
            self.unlocked = False
        elif command == "pose":
            if self.mode == "HOME":
                return "homing in progress; wait for HOLD or interrupt with hold"
            return self._start_pose(argument)
        else:
            return "unknown command"
        return ""

    def _forget_pose(self):
        if self.pose_stepper is not None:
            self.pose_stepper.moved_elsewhere()
            self._print_pose_events()

    def _start_pose(self, target):
        if self.pose_stepper is None:
            path = self.pose_file or default_pose_file()
            try:
                poses = load_poses(path)
            except (OSError, ValueError) as exc:
                return f"cannot use {path}: {exc}"
            self.pose_stepper = PoseStepper(poses, initial_arm_positions(), self.pose_speed)
            print(
                f"lowlevel: {len(poses)} poses from {path}, {self.pose_speed} rad/s",
                flush=True,
            )
        if self.mode == "POSE":
            self._hold("new pose command")
        error = self.pose_stepper.go(target, self.controller.reference_generator.q_ref)
        self._print_pose_events()
        if error:
            return error
        self.generation = 0
        self.mode = "POSE"
        self.reason = self.pose_stepper.progress(time.monotonic())
        self.unlocked = True
        return ""

    def _pose_command(self, now):
        stepper = self.pose_stepper
        assert stepper is not None and self.lowstate is not None
        q_ref = self.controller.reference_generator.q_ref
        dq = stepper.command(now, q_ref, self._arm_q(self.lowstate))
        self._print_pose_events()
        if stepper.state is PoseState.HOLD:
            if stepper.blocked:
                # Re-anchor the reference on the measured joints, so the hold does
                # not keep pushing a blocked arm towards where it was meant to be.
                self.controller.initialize(self.lowstate)
            self._hold(stepper.message)
            return self.hold_cmd
        self.reason = stepper.progress(now)
        cmd = WBCLowCmd_default()
        cmd.dq_des = dq.tolist()
        cmd.head = list(self.hold_cmd.head)
        cmd.left_gripper = self.hold_cmd.left_gripper  # grippers stay as they are
        cmd.right_gripper = self.hold_cmd.right_gripper
        return cmd

    def _print_pose_events(self):
        while self.pose_stepper is not None and self.pose_stepper.events:
            print(f"lowlevel: {self.pose_stepper.events.popleft()}", flush=True)

    def _command(self, now, t):
        if not self.unlocked:
            return self._own_command(t)
        if self.mode == "POSE":
            return self._pose_command(now)
        sample = self.latest_wbc
        if (
            self.mode in ("AUTO", "WAITING", "TRACKING")
            and sample is not None
            and sample[0] == self.generation
            and now - sample[1] <= config.wbclowcmd_timeout
        ):
            if self.operator is not None:
                self.mode = "TRACKING"
            self._went_on(sample[1])
            return sample[2]
        if self.mode == "TRACKING":
            if sample is not None and now - sample[1] <= config.wbclowcmd_give_up:
                # Stopped just as on a hold; the next command of this run moves them again.
                self.late_since = self.late_since or sample[1]
                return self.hold_cmd
            self._hold("WBC command timeout")
        if self.mode == "AUTO" and sample is None:
            return self._own_command(t)
        return self.hold_cmd

    def _went_on(self, received_at: float):
        if self.late_since is None:
            return
        self.late_stops += 1
        print(
            f"lowlevel: stopped, no WBC command for {1000 * (received_at - self.late_since):.0f} ms; "
            f"going on ({self.late_stops} so far)",
            flush=True,
        )
        self.late_since = None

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
            if stale:
                # The hardware stops the wheels meanwhile: plan the base from rest again.
                self.controller.reset_base()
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


def main(
    initial: bool = True,
    *,
    operator: Connection | None = None,
    prefix: str = "",
    pose_file: str | None = None,
    pose_speed: float | None = None,
):
    pose_speed_or_default(pose_speed)  # refuse a bad speed before DDS starts
    ChannelFactoryInitialize(config.dds.domain_id, config.dds.interface)
    _node = LowLevelNode(  # keep the node alive
        initial=initial,
        operator=operator,
        prefix=prefix,
        pose_file=pose_file,
        pose_speed=pose_speed,
    )
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
