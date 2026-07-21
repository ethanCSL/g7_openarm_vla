from __future__ import annotations

import signal
import threading
import time
from typing import TYPE_CHECKING

import numpy as np
import openarm_can as oa
from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

if TYPE_CHECKING:
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import MotorCmd_


CONTROL_DT_S = 1.0 / 50.0
COMMAND_TIMEOUT_S = 0.1
WHEEL_OMEGA_DEADBAND_RAD_S = 0.4
STEERING_HOLD_VEL_RAD_S = 0.0
STEERING_MOVE_VEL_RAD_S = 1.5

# DDS actuator order used by the VLA simulation and low-level controller:
# FL steer/wheel, FR steer/wheel, RL steer/wheel, RR steer/wheel,
# L1..L7/L-gripper, R1..R7/R-gripper. The current real arms have seven
# motors each; gripper slots 15 and 23 remain reserved in DDS.
STEERING_CMD_IDX = (0, 2, 4, 6)
WHEEL_CMD_IDX = (1, 3, 5, 7)
LEFT_ARM_CMD_IDX = tuple(range(8, 15))
RIGHT_ARM_CMD_IDX = tuple(range(16, 23))

STEERING_SIGNS = np.array([1.0, -1.0, 1.0, -1.0])
WHEEL_SIGNS = np.array([-1.0, -1.0, -1.0, -1.0])
LEFT_ARM_SIGNS = np.array([-1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0])
RIGHT_ARM_SIGNS = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0])

SEND_IDS = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08]
RECV_IDS = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18]
BASE_MOTOR_TYPES = [
    oa.MotorType.DM8009,
    oa.MotorType.DM8009,
    oa.MotorType.DM8009,
    oa.MotorType.DM8009,
    oa.MotorType.DM6006,
    oa.MotorType.DM6006,
    oa.MotorType.DM6006,
    oa.MotorType.DM6006,
]
ARM_MOTOR_TYPES = [
    oa.MotorType.DM8009,
    oa.MotorType.DM8009,
    oa.MotorType.DM4340,
    oa.MotorType.DM4340,
    oa.MotorType.DM4310,
    oa.MotorType.DM4310,
    oa.MotorType.DM4310,
]
BASE_CONTROL_MODES = [oa.ControlMode.POS_VEL] * 4 + [oa.ControlMode.MIT] * 4
ARM_CONTROL_MODES = [oa.ControlMode.MIT] * 7


class HardwareNode:
    def __init__(self, arms_only: bool = False) -> None:
        self.low_cmd: LowCmd_ | None = None
        self.last_low_cmd_time: float | None = None
        self.low_state = unitree_hg_msg_dds__LowState_()

        self.low_state_publisher = ChannelPublisher("rt/lowstate", LowState_)
        self.low_state_publisher.Init()
        self.low_cmd_subscriber = ChannelSubscriber("rt/lowcmd", LowCmd_)
        self.low_cmd_subscriber.Init(self.low_cmd_handler, 10)

        self.base = None if arms_only else oa.OpenArm("can2", True)
        self.left_arm = oa.OpenArm("can1", True)
        self.right_arm = oa.OpenArm("can0", True)
        if self.base is None:
            self.controllers = (self.left_arm, self.right_arm)
        else:
            self.controllers = (self.base, self.left_arm, self.right_arm)

        try:
            if self.base is not None:
                self.base.init_arm_motors(
                    BASE_MOTOR_TYPES,
                    SEND_IDS,
                    RECV_IDS,
                    BASE_CONTROL_MODES,
                )
            self.left_arm.init_arm_motors(
                ARM_MOTOR_TYPES,
                SEND_IDS[:7],
                RECV_IDS[:7],
                ARM_CONTROL_MODES,
            )
            self.right_arm.init_arm_motors(
                ARM_MOTOR_TYPES,
                SEND_IDS[:7],
                RECV_IDS[:7],
                ARM_CONTROL_MODES,
            )

            expected_counts = [
                ("left arm", self.left_arm, len(LEFT_ARM_CMD_IDX)),
                ("right arm", self.right_arm, len(RIGHT_ARM_CMD_IDX)),
            ]
            if self.base is not None:
                expected_counts.append(("base", self.base, len(SEND_IDS)))
            for name, controller, expected_count in expected_counts:
                actual_count = len(controller.get_arm().get_motors())
                if actual_count != expected_count:
                    raise RuntimeError(
                        f"{name} initialized {actual_count} motors; "
                        f"expected {expected_count}"
                    )

            for controller in self.controllers:
                controller.enable_all()
            time.sleep(5 * 1e-3)
            for controller in self.controllers:
                controller.recv_all()
            time.sleep(5 * 1e-3)
            for controller in self.controllers:
                controller.set_callback_mode_all(oa.CallbackMode.STATE)

        except BaseException:
            self.disable_motors()
            raise

    def low_cmd_handler(self, msg: LowCmd_) -> None:
        self.low_cmd = msg
        self.last_low_cmd_time = time.monotonic()

    def command_is_fresh(self) -> bool:
        return (
            self.low_cmd is not None
            and self.last_low_cmd_time is not None
            and time.monotonic() - self.last_low_cmd_time <= COMMAND_TIMEOUT_S
        )

    def control_loop(self) -> None:
        if self.command_is_fresh():
            assert self.low_cmd is not None
            self.write_command(self.low_cmd.motor_cmd)
        else:
            self.write_safe_command()

        for controller in self.controllers:
            controller.refresh_all()
        time.sleep(5 * 1e-3)
        for controller in self.controllers:
            controller.recv_all()

        self.update_low_state()
        self.low_state_publisher.Write(self.low_state)

    def run(self, stop: threading.Event) -> None:
        next_cycle = time.monotonic()
        while not stop.is_set():
            self.control_loop()
            next_cycle += CONTROL_DT_S
            remaining = next_cycle - time.monotonic()
            if remaining > 0.0:
                stop.wait(remaining)
            else:
                next_cycle = time.monotonic()

    def write_command(self, motor_cmd: list[MotorCmd_]) -> None:
        if self.base is not None:
            base_motors = self.base.get_arm().get_motors()

            for physical_idx, cmd_idx in enumerate(STEERING_CMD_IDX):
                wheel_cmd = motor_cmd[WHEEL_CMD_IDX[physical_idx]]
                wheel_is_stopped = (
                    abs(float(wheel_cmd.dq)) < WHEEL_OMEGA_DEADBAND_RAD_S
                )
                if wheel_is_stopped:
                    target = float(base_motors[physical_idx].get_position())
                    velocity = STEERING_HOLD_VEL_RAD_S
                else:
                    target = (
                        float(motor_cmd[cmd_idx].q)
                        * STEERING_SIGNS[physical_idx]
                    )
                    velocity = STEERING_MOVE_VEL_RAD_S
                self.base.get_arm().posvel_control_one(
                    physical_idx,
                    oa.PosVelParam(q=target, dq=velocity),
                )

            for physical_idx, cmd_idx in enumerate(WHEEL_CMD_IDX):
                cmd = motor_cmd[cmd_idx]
                self.base.get_arm().mit_control_one(
                    physical_idx + 4,
                    oa.MITParam(
                        q=0.0,
                        dq=float(cmd.dq) * WHEEL_SIGNS[physical_idx],
                        kp=0.0,
                        kd=2.0,
                        tau=0.0,
                    ),
                )

        self.write_arm_command(
            self.left_arm,
            motor_cmd,
            LEFT_ARM_CMD_IDX,
            LEFT_ARM_SIGNS,
        )
        self.write_arm_command(
            self.right_arm,
            motor_cmd,
            RIGHT_ARM_CMD_IDX,
            RIGHT_ARM_SIGNS,
        )

    @staticmethod
    def write_arm_command(
        controller: oa.OpenArm,
        motor_cmd: list[MotorCmd_],
        command_indices: tuple[int, ...],
        signs: np.ndarray,
    ) -> None:
        for physical_idx, cmd_idx in enumerate(command_indices):
            cmd = motor_cmd[cmd_idx]
            sign = signs[physical_idx]
            controller.get_arm().mit_control_one(
                physical_idx,
                oa.MITParam(
                    q=float(cmd.q) * sign,
                    dq=float(cmd.dq) * sign,
                    kp=float(cmd.kp),
                    kd=float(cmd.kd),
                    tau=float(cmd.tau) * sign,
                ),
            )

    def write_safe_command(self) -> None:
        if self.base is not None:
            base_motors = self.base.get_arm().get_motors()
            for physical_idx in range(4):
                self.base.get_arm().posvel_control_one(
                    physical_idx,
                    oa.PosVelParam(
                        q=float(base_motors[physical_idx].get_position()),
                        dq=STEERING_HOLD_VEL_RAD_S,
                    ),
                )
                self.base.get_arm().mit_control_one(
                    physical_idx + 4,
                    oa.MITParam(q=0.0, dq=0.0, kp=0.0, kd=2.0, tau=0.0),
                )

        zero = oa.MITParam(q=0.0, dq=0.0, kp=0.0, kd=0.0, tau=0.0)
        for controller in (self.left_arm, self.right_arm):
            motor_count = len(controller.get_arm().get_motors())
            for physical_idx in range(motor_count):
                controller.get_arm().mit_control_one(physical_idx, zero)

    def update_low_state(self) -> None:
        if self.base is not None:
            self.copy_feedback(
                self.base,
                STEERING_CMD_IDX,
                STEERING_SIGNS,
                physical_offset=0,
            )
            self.copy_feedback(
                self.base,
                WHEEL_CMD_IDX,
                WHEEL_SIGNS,
                physical_offset=4,
            )
        self.copy_feedback(
            self.left_arm,
            LEFT_ARM_CMD_IDX,
            LEFT_ARM_SIGNS,
        )
        self.copy_feedback(
            self.right_arm,
            RIGHT_ARM_CMD_IDX,
            RIGHT_ARM_SIGNS,
        )

    def copy_feedback(
        self,
        controller: oa.OpenArm,
        state_indices: tuple[int, ...],
        signs: np.ndarray,
        physical_offset: int = 0,
    ) -> None:
        motors = controller.get_arm().get_motors()
        for local_idx, state_idx in enumerate(state_indices):
            motor = motors[physical_offset + local_idx]
            sign = signs[local_idx]
            state = self.low_state.motor_state[state_idx]
            state.q = float(motor.get_position()) * sign
            state.dq = float(motor.get_velocity()) * sign
            state.tau_est = float(motor.get_torque()) * sign

    def disable_motors(self) -> None:
        for controller in getattr(self, "controllers", ()):
            try:
                controller.disable_all()
                controller.recv_all()
            except Exception as error:
                print(f"Failed to disable a motor group: {error}")

    def close(self) -> None:
        self.disable_motors()


def main(arms_only: bool = False) -> None:
    ChannelFactoryInitialize(0, "lo")
    stop = threading.Event()

    def request_stop(_signum: int, _frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    node: HardwareNode | None = None
    try:
        node = HardwareNode(arms_only=arms_only)
        node.run(stop)
    finally:
        if node is not None:
            node.close()


if __name__ == "__main__":
    main()
