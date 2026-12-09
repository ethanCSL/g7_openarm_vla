"""Hardware interface: the Damiao CAN motors and the Xsens IMU on the robot computer.

Publishes rt/lowstate (motors and imu_state) and rt/imustate, and applies
rt/lowcmd. The controllers may run on this computer or on another one; see
g7_openarm_utils.hardware_link for the fields both sides agree on and the
module README for the two-computer setup.
"""

from __future__ import annotations

import signal
import threading
import time
from dataclasses import dataclass

import damiao_can as dc
from unitree_sdk2py.idl.default import (
    HGIMUState_,
    HGLowCmd_,
    HGLowState_,
)
from unitree_sdk2py.idl.default import (
    unitree_hg_msg_dds__LowState_ as HGLowState_default,
)

from g7_openarm_config.config import Topics
from g7_openarm_utils.hardware_link import (
    CMD_TICK_SLOT,
    GROUPS_SLOT,
    STATUS_CMD_ACTIVE,
    STATUS_CMD_HOLD,
    STATUS_IMU_OK,
    STATUS_MOTOR_LOST,
    STATUS_SLOT,
    TICK_MASK,
    describe_groups,
    enabled_groups,
    tick_age,
)
from g7_openarm_utils.layout.control_layout import (
    BASE_ENABLED,
    BASE_JOINT,
    HEAD_ENABLED,
    LEFT_ARM_ENABLED,
    LEFT_ARM_JOINT,
    RIGHT_ARM_ENABLED,
    RIGHT_ARM_JOINT,
    Joint,
    low_idx,
)
from g7_openarm_utils.layout.gripper import (
    motor_to_openness,
    openness_to_motor,
)
from g7_openarm_utils.unitree import (
    ChannelFactoryInitialize,
    build_pub,
    build_sub,
    build_thread,
)

from .command_guard import (
    LEFT_ARM_MIT_JOINTS,
    RIGHT_ARM_MIT_JOINTS,
    CommandWatchdog,
    LinkState,
    command_is_finite,
    hold_command,
    largest_joint_error,
)
from .config import config
from .imu import MAX_GAP as IMU_MAX_GAP
from .imu import XsensImu, open_checked_imu

GRIPPER_MOTOR_INDEX = 7  # Eighth motor on each arm bus; the ninth drives the head.
REPORT_INTERVAL = 5.0  # s between link statistics lines

bus_config = {
    config.base_can: {
       "motor_types": [
            dc.MotorType.DM8009, dc.MotorType.DM6006,
            dc.MotorType.DM8009, dc.MotorType.DM6006,
            dc.MotorType.DM8009, dc.MotorType.DM6006,
            dc.MotorType.DM8009, dc.MotorType.DM6006,
        ],
        "send_ids": config.base_ids,
        "recv_ids": [n + 16 for n in config.base_ids],
        "control_modes": [
            dc.ControlMode.POS_VEL, dc.ControlMode.VEL,
            dc.ControlMode.POS_VEL, dc.ControlMode.VEL,
            dc.ControlMode.POS_VEL, dc.ControlMode.VEL,
            dc.ControlMode.POS_VEL, dc.ControlMode.VEL
        ],
    },
    config.left_arm_can: {
        "motor_types": [
            dc.MotorType.DM8009, dc.MotorType.DM8009,
            dc.MotorType.DM4340, dc.MotorType.DM4340,
            dc.MotorType.DM4310, dc.MotorType.DM4310,
            dc.MotorType.DM4310, dc.MotorType.DM4310,
            dc.MotorType.DM4310,
        ],
        "send_ids": [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09],
        "recv_ids": [0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19],
        "control_modes": [
            dc.ControlMode.MIT, dc.ControlMode.MIT,
            dc.ControlMode.MIT, dc.ControlMode.MIT,
            dc.ControlMode.MIT, dc.ControlMode.MIT,
            dc.ControlMode.MIT, dc.ControlMode.POS_FORCE,
            dc.ControlMode.POS_FORCE,
        ],
        "offset": config.left_arm_offset,
    },
    config.right_arm_can: {
        "motor_types": [
            dc.MotorType.DM8009, dc.MotorType.DM8009,
            dc.MotorType.DM4340, dc.MotorType.DM4340,
            dc.MotorType.DM4310, dc.MotorType.DM4310,
            dc.MotorType.DM4310, dc.MotorType.DM4310,
            dc.MotorType.DM4310,
        ],
        "send_ids": [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09],
        "recv_ids": [0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19],
        "control_modes": [
            dc.ControlMode.MIT, dc.ControlMode.MIT,
            dc.ControlMode.MIT, dc.ControlMode.MIT,
            dc.ControlMode.MIT, dc.ControlMode.MIT,
            dc.ControlMode.MIT, dc.ControlMode.POS_FORCE,
            dc.ControlMode.POS_FORCE,
        ],
        "offset": config.right_arm_offset,
    },
}


def get_enable_interfaces() -> list[str]:
    result = []
    if BASE_ENABLED:
        result.append(config.base_can)
    if LEFT_ARM_ENABLED or HEAD_ENABLED:
        result.append(config.left_arm_can)
    if RIGHT_ARM_ENABLED or HEAD_ENABLED:
        result.append(config.right_arm_can)
    return result


def _read_base(device: dc.DamiaoCAN, lowstate: HGLowState_):
    dev_list = device.get_motors()
    assert len(dev_list) == 8

    low_list = [
        lowstate.motor_state[low_idx(joint)] for joint in BASE_JOINT
    ]

    for i, (dev, low) in enumerate(zip(dev_list, low_list)):
        low.q  = dev.get_position() * config.base_direction[i]
        low.dq = dev.get_velocity() * config.base_direction[i]
        low.tau_est = dev.get_torque() * config.base_direction[i]

def _read_left_arm(device: dc.DamiaoCAN, lowstate: HGLowState_):
    dev_list = device.get_motors()
    assert len(dev_list) == 9

    low_list = [
        lowstate.motor_state[low_idx(joint)] for joint in LEFT_ARM_JOINT
    ] + [ lowstate.motor_state[low_idx(Joint.L8)], lowstate.motor_state[low_idx(Joint.HEAD_pitch)] ]

    for i, (dev, low) in enumerate(zip(dev_list, low_list)):
        low.q  = dev.get_position() * config.left_arm_direction[i]
        low.dq = dev.get_velocity() * config.left_arm_direction[i]
        low.tau_est = dev.get_torque() * config.left_arm_direction[i]

    # print('left_gripper_raw:', lowstate.motor_state[low_idx(Joint.L8)].q)

    close_q = config.left_gripper_close
    open_q  = config.left_gripper_open

    gripper_low = lowstate.motor_state[low_idx(Joint.L8)]
    gripper_dev = dev_list[GRIPPER_MOTOR_INDEX]

    gripper_low.q  = motor_to_openness(gripper_dev.get_position(), close_q, open_q)
    gripper_low.dq = gripper_dev.get_velocity() / (open_q - close_q)

def _read_right_arm(device: dc.DamiaoCAN, lowstate: HGLowState_):
    dev_list = device.get_motors()
    assert len(dev_list) == 9

    low_list = [
        lowstate.motor_state[low_idx(joint)] for joint in RIGHT_ARM_JOINT
    ] + [ lowstate.motor_state[low_idx(Joint.R8)], lowstate.motor_state[low_idx(Joint.HEAD_yaw)] ]
    
    for i, (dev, low) in enumerate(zip(dev_list, low_list)):
        low.q  = dev.get_position() * config.right_arm_direction[i]
        low.dq = dev.get_velocity() * config.right_arm_direction[i]
        low.tau_est = dev.get_torque() * config.right_arm_direction[i]

    open_q  = config.right_gripper_open
    close_q = config.right_gripper_close

    gripper_low = lowstate.motor_state[low_idx(Joint.R8)]
    gripper_dev = dev_list[GRIPPER_MOTOR_INDEX]

    gripper_low.q  = motor_to_openness(gripper_dev.get_position(), close_q, open_q)
    gripper_low.dq = gripper_dev.get_velocity() / (open_q - close_q)

def _write_base(device: dc.DamiaoCAN, lowcmd: HGLowCmd_):
    dev_list = device.get_motors()
    assert len(dev_list) == 8

    low_list = [
        lowcmd.motor_cmd[low_idx(joint)] for joint in BASE_JOINT
    ]

    for i, (dev, low) in enumerate(zip(dev_list, low_list)):
        if dev.get_motor_type() == dc.MotorType.DM8009:
            device.posvel_control_one(i, dc.PosVelParam(q=low.q * config.base_direction[i], dq=20.0))
        elif dev.get_motor_type() == dc.MotorType.DM6006:
            device.vel_control_one(i, dc.VelParam(dq=low.dq * config.base_direction[i]))


def _write_left_arm(device: dc.DamiaoCAN, lowcmd: HGLowCmd_):
    low_list = [
        lowcmd.motor_cmd[low_idx(joint)] for joint in LEFT_ARM_JOINT
    ]

    if HEAD_ENABLED:
        low_pitch = lowcmd.motor_cmd[low_idx(Joint.HEAD_pitch)]
        device.posforce_control_one(8, dc.PosForceParam(
            q=low_pitch.q * config.left_arm_direction[8],
            dq=20.0,
            i=0.8,
        ))

    if not LEFT_ARM_ENABLED:
        return
    
    for i, low in enumerate(low_list):
        device.mit_control_one(i, dc.MITParam(
            kp=low.kp,
            kd=low.kd,
            q=low.q * config.left_arm_direction[i],
            dq=low.dq * config.left_arm_direction[i],
            tau=low.tau * config.left_arm_direction[i],
        ))

    open_q  = config.left_gripper_open
    close_q = config.left_gripper_close
    gripper_low = lowcmd.motor_cmd[low_idx(Joint.L8)]
    device.posforce_control_one(GRIPPER_MOTOR_INDEX, dc.PosForceParam(
        q=openness_to_motor(gripper_low.q, close_q, open_q),
        dq=20.0,
        i=0.5,
    ))


def _write_right_arm(device: dc.DamiaoCAN, lowcmd: HGLowCmd_):
    low_list = [
        lowcmd.motor_cmd[low_idx(joint)] for joint in RIGHT_ARM_JOINT
    ]

    if HEAD_ENABLED:
        low_yaw = lowcmd.motor_cmd[low_idx(Joint.HEAD_yaw)]
        device.posforce_control_one(8, dc.PosForceParam(
            q=low_yaw.q * config.right_arm_direction[8],
            dq=20.0,
            i=0.8,
        ))

    if not RIGHT_ARM_ENABLED:
        return

    for i, low in enumerate(low_list):
        device.mit_control_one(i, dc.MITParam(
            kp=low.kp,
            kd=low.kd,
            q=low.q * config.right_arm_direction[i],
            dq=low.dq * config.right_arm_direction[i],
            tau=low.tau * config.right_arm_direction[i],
        ))

    open_q  = config.right_gripper_open
    close_q = config.right_gripper_close
    gripper_low = lowcmd.motor_cmd[low_idx(Joint.R8)]
    device.posforce_control_one(GRIPPER_MOTOR_INDEX, dc.PosForceParam(
        q=openness_to_motor(gripper_low.q, close_q, open_q),
        dq=20.0,
        i=0.5
    ))

def driven_joints() -> tuple[Joint, ...]:
    """Joints whose commands this hardware sends to a motor."""
    joints: list[Joint] = []
    if BASE_ENABLED:
        joints.extend(BASE_JOINT)
    if LEFT_ARM_ENABLED:
        joints.extend((*LEFT_ARM_JOINT, Joint.L8))
    if RIGHT_ARM_ENABLED:
        joints.extend((*RIGHT_ARM_JOINT, Joint.R8))
    if HEAD_ENABLED:
        joints.extend((Joint.HEAD_pitch, Joint.HEAD_yaw))
    return tuple(joints)


def mit_arm_joints() -> tuple[Joint, ...]:
    """Arm joints driven in MIT mode, checked before rt/lowcmd may move them."""
    joints: tuple[Joint, ...] = ()
    if LEFT_ARM_ENABLED:
        joints += LEFT_ARM_MIT_JOINTS
    if RIGHT_ARM_ENABLED:
        joints += RIGHT_ARM_MIT_JOINTS
    return joints


@dataclass(slots=True)
class _LinkWindow:
    """Link statistics since the last report."""

    commands: int = 0
    invalid_commands: int = 0
    max_command_gap: float = 0.0
    max_command_age: int = 0  # hardware cycles between a command's source lowstate and use
    motor_misses: int = 0
    imu_stale_cycles: int = 0


class HardwareNode:
    def __init__(self) -> None:
        self.groups = enabled_groups()
        self.driven = driven_joints()
        self.mit_joints = mit_arm_joints()
        self.wheel_joints = (
            tuple(j for j in BASE_JOINT if Joint.is_wheel(j)) if BASE_ENABLED else ()
        )
        print(
            f"hardware: driving [{describe_groups(self.groups)}] at {config.hz:g} Hz, "
            f"DDS domain {config.dds.domain_id} on {config.dds.interface!r}",
            flush=True,
        )

        # The IMU is checked before any motor is enabled; without the base the
        # IMU is not needed and an identity orientation is published instead.
        self.imu: XsensImu | None = open_checked_imu(config.imu_hz) if BASE_ENABLED else None
        try:
            self._init_motors()
        except BaseException:
            if self.imu is not None:
                self.imu.close()
            raise

        self.watchdog = CommandWatchdog(config.cmd_timeout)
        # (command, time.monotonic() it arrived); replaced as a whole by the DDS thread.
        self._latest_cmd: tuple[HGLowCmd_, float] | None = None
        self._applied_cmd: HGLowCmd_ | None = None
        self._hold_cmd: HGLowCmd_ | None = None
        self._last_refusal_log = 0.0
        self._last_report = time.monotonic()
        self.window = _LinkWindow()
        self.tick = 0

        self.lowcmd_sub = build_sub(Topics.lowcmd, HGLowCmd_, self.lowcmd_handle)
        self.lowstate_pub = build_pub(Topics.lowstate, HGLowState_)
        self.imustate_pub = build_pub(Topics.imustate, HGIMUState_)

        self.control_thread = build_thread(config.hz, self.control_loop)

    def _init_motors(self) -> None:
        self.can_interfaces = get_enable_interfaces()
        for iface in self.can_interfaces:
            print(f"Initializing CAN interface {iface}...", flush=True)
            helper = dc.CANHelper(iface)
            helper.set_down()
            helper.set_bitrate(1_000_000, 5_000_000, config.can_fd)
            helper.set_up()

        self.group = dc.DamiaoCANGroup(self.can_interfaces, config.can_fd)
        for iface in self.can_interfaces:
            device = self.group.get_device(iface)
            device.init_motors(
                motor_types=bus_config[iface]["motor_types"],
                send_ids=bus_config[iface]["send_ids"],
                recv_ids=bus_config[iface]["recv_ids"],
                control_modes=bus_config[iface]["control_modes"],
                offset=bus_config[iface].get("offset"),
            )
            device.set_callback_mode_all(dc.CallbackMode.STATE)
            print(f"{iface}: expected responses = {device.expected_response_count()}", flush=True)

        self.group.enable_all()
        time.sleep(0.1)
        for _try in range(5):
            self.group.flush_rx()
            self.group.refresh_all()
            res = self.group.recv_all(1_000_000)
            if res.ok:
                break
            print("hardware not ok", flush=True)
            print(res, flush=True)
            time.sleep(0.2)
        else:
            raise RuntimeError("Initialize motor failed over 5 times...")

    def lowcmd_handle(self, msg: HGLowCmd_) -> None:
        now = time.monotonic()
        if not command_is_finite(msg, self.driven):
            self.window.invalid_commands += 1
            return

        previous = self._latest_cmd
        if previous is not None:
            self.window.max_command_gap = max(self.window.max_command_gap, now - previous[1])
        self.window.commands += 1
        self._latest_cmd = (msg, now)

    def control_loop(self) -> None:
        now = time.monotonic()
        self.tick = (self.tick + 1) & TICK_MASK

        self.group.flush_rx()
        self.group.refresh_all()
        result = self.group.recv_all(8_000)
        motor_lost = not result.ok
        if motor_lost:
            self.window.motor_misses += 1

        lowstate = HGLowState_default()
        if BASE_ENABLED:
            device = self.group.get_device(config.base_can)
            _read_base(device, lowstate)
        if LEFT_ARM_ENABLED or HEAD_ENABLED:
            left_device = self.group.get_device(config.left_arm_can)
            _read_left_arm(left_device, lowstate)
        if RIGHT_ARM_ENABLED or HEAD_ENABLED:
            right_device = self.group.get_device(config.right_arm_can)
            _read_right_arm(right_device, lowstate)

        imu_ok = self._fill_imu(lowstate, now)
        if not imu_ok:
            self.window.imu_stale_cycles += 1

        cmd = self._select_command(now, lowstate)

        status = 0
        if imu_ok:
            status |= STATUS_IMU_OK
        if self.watchdog.state is LinkState.ACTIVE:
            status |= STATUS_CMD_ACTIVE
        elif self.watchdog.state is LinkState.HOLD:
            status |= STATUS_CMD_HOLD
        if motor_lost:
            status |= STATUS_MOTOR_LOST

        lowstate.tick = self.tick
        lowstate.reserve[GROUPS_SLOT] = self.groups
        lowstate.reserve[STATUS_SLOT] = status

        if self.lowstate_pub is not None:
            self.lowstate_pub.Write(lowstate)
        if self.imustate_pub is not None:
            self.imustate_pub.Write(lowstate.imu_state)

        if cmd is not None:
            self._write(cmd)

        if now - self._last_report >= REPORT_INTERVAL:
            self._report(now, result)

    def _fill_imu(self, lowstate: HGLowState_, now: float) -> bool:
        imu_state = lowstate.imu_state
        if self.imu is None:
            imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
            return True

        sample = self.imu.latest()
        imu_state.quaternion = list(sample.quaternion)
        imu_state.gyroscope = list(sample.gyroscope)
        imu_state.accelerometer = list(sample.accelerometer)
        imu_state.rpy = list(sample.rpy)
        return sample.received_at > 0.0 and now - sample.received_at < IMU_MAX_GAP

    def _select_command(self, now: float, lowstate: HGLowState_) -> HGLowCmd_ | None:
        latest = self._latest_cmd
        cmd, received_at = latest if latest is not None else (None, None)

        command_close = False
        if cmd is not None and self.watchdog.state is not LinkState.ACTIVE:
            joint, error = largest_joint_error(cmd, lowstate, self.mit_joints)
            command_close = error <= config.resume_tolerance
            if not command_close and now - self._last_refusal_log >= 1.0:
                self._last_refusal_log = now
                print(
                    f"hardware: not applying rt/lowcmd, {joint} target is {error:.3f} rad from "
                    f"its measured position (limit {config.resume_tolerance} rad)",
                    flush=True,
                )

        previous = self.watchdog.state
        state = self.watchdog.step(now, received_at, command_close)
        if state is not previous:
            print(f"hardware: rt/lowcmd {previous.value} -> {state.value}", flush=True)

        if state is LinkState.ACTIVE:
            assert cmd is not None
            self._applied_cmd = cmd
            self._hold_cmd = None
            age = tick_age(self.tick, int(cmd.reserve[CMD_TICK_SLOT]))
            self.window.max_command_age = max(self.window.max_command_age, age)
            return cmd

        if state is LinkState.HOLD:
            return self._hold()

        return None

    def _hold(self) -> HGLowCmd_ | None:
        if self._hold_cmd is None and self._applied_cmd is not None:
            self._hold_cmd = hold_command(self._applied_cmd, self.wheel_joints, self.mit_joints)
        return self._hold_cmd

    def _write(self, cmd: HGLowCmd_) -> None:
        if BASE_ENABLED:
            device = self.group.get_device(config.base_can)
            _write_base(device, cmd)

        if LEFT_ARM_ENABLED or HEAD_ENABLED:
            device = self.group.get_device(config.left_arm_can)
            _write_left_arm(device, cmd)

        if RIGHT_ARM_ENABLED or HEAD_ENABLED:
            device = self.group.get_device(config.right_arm_can)
            _write_right_arm(device, cmd)

    def _report(self, now: float, result) -> None:
        window, self.window = self.window, _LinkWindow()
        elapsed = now - self._last_report
        self._last_report = now
        line = (
            f"hardware: rt/lowcmd {self.watchdog.state.value} "
            f"rate={window.commands / elapsed:.1f}Hz "
            f"max_gap={1000 * window.max_command_gap:.1f}ms "
            f"max_age={window.max_command_age}cycles "
            f"invalid={window.invalid_commands} "
            f"motor_misses={window.motor_misses} "
            f"imu_stale={window.imu_stale_cycles}"
        )
        if window.motor_misses:
            line += f" last_recv: {result}"
        print(line, flush=True)

    def shutdown(self) -> None:
        """Stop the loop, stop the wheels, and close the IMU.

        The motors stay enabled: disabling them would drop the arms. The arm
        joints keep holding their last target until the motors are powered off
        or the hardware interface starts again.
        """
        if self.control_thread is not None:
            self.control_thread.Wait(1.0)
        if self.lowcmd_sub is not None:
            self.lowcmd_sub.Close()

        hold = self._hold()
        if hold is not None:
            for _ in range(3):
                self.group.flush_rx()
                self._write(hold)
                self.group.recv_all(8_000)
            print(
                "hardware: motors left enabled holding the last target"
                + (" (wheels stopped)" if self.wheel_joints else ""),
                flush=True,
            )

        if self.imu is not None:
            self.imu.close()


def main() -> None:
    ChannelFactoryInitialize(config.dds.domain_id, config.dds.interface)

    stop = threading.Event()

    def request_stop(signum, frame) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    # The launch scripts ignore SIGINT in their children and stop them with SIGTERM.
    if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:
        signal.signal(signal.SIGINT, request_stop)

    node = HardwareNode()
    try:
        while not stop.wait(1.0):
            pass
    finally:
        node.shutdown()


if __name__ == "__main__":
    main()
