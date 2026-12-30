"""Hardware interface: the Damiao CAN motors and the Xsens IMU on the robot computer.

Publishes rt/lowstate (motors and imu_state) and rt/imustate, and applies
rt/lowcmd. The controllers may run on this computer or on another one; see
g7_openarm_utils.hardware_link for the fields both sides agree on and the
module README for the two-computer setup.
"""

from __future__ import annotations

import contextlib
import signal
import threading
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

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

from .can_bus import NO_REPLY, BusMonitor, describe_bus, failure_reason, interface_config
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
HEAD_MOTOR_INDEX = 8
HEAD_MOTOR_ID = 0x09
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


def head_motor_asked(head_enabled: bool, ignored_ids: Iterable[int]) -> bool:
    """Whether the head motor on each arm bus is asked for its state.

    recv_all() waits for every registered motor. A head motor that is not there keeps each
    cycle waiting until the timeout, 8 of its 10 ms, and the commands then leave right before
    the next cycle asks the motors again. So it is left out when the head is off and
    hardware.arm_ignore_missing_ids says that it may be missing.
    """
    return head_enabled or HEAD_MOTOR_ID not in ignored_ids


def without_head_motor(bus: dict[str, list]) -> dict[str, list]:
    """An arm bus of bus_config with its joints and gripper only."""
    return {key: values[:HEAD_MOTOR_INDEX] for key, values in bus.items()}


HEAD_MOTOR_ASKED = head_motor_asked(HEAD_ENABLED, config.arm_ignore_missing_ids)
if not HEAD_MOTOR_ASKED:
    for _iface in (config.left_arm_can, config.right_arm_can):
        bus_config[_iface] = without_head_motor(bus_config[_iface])


def _checked_ids(iface: str) -> list[int]:
    """Motors of a bus whose replies are checked (all but hardware.arm_ignore_missing_ids)."""
    ignored = (
        config.arm_ignore_missing_ids
        if iface in (config.left_arm_can, config.right_arm_can)
        else ()
    )
    return [send_id for send_id in bus_config[iface]["send_ids"] if send_id not in ignored]


def _bus_results(result: dc.DamiaoCANGroupRecvResult) -> dict[str, dc.DamiaoCANRecvResult]:
    buses = (result.get(index=index) for index in range(result.size()))
    return {bus.can_interface: bus for bus in buses}


def _bus_answered(bus: dc.DamiaoCANRecvResult) -> bool:
    """Every checked motor of the bus replied."""
    return not set(_checked_ids(bus.can_interface)) & set(bus.missing)


def _bus_silent(bus: dc.DamiaoCANRecvResult) -> bool:
    """No checked motor of the bus replied."""
    checked = set(_checked_ids(bus.can_interface))
    return bool(checked) and checked <= set(bus.missing)


def _missed_motors(result: dc.DamiaoCANGroupRecvResult) -> list[tuple[str, int]]:
    """(bus, send ID) of every checked motor that did not reply."""
    return [
        (iface, send_id)
        for iface, bus in _bus_results(result).items()
        for send_id in _checked_ids(iface)
        if send_id in bus.missing
    ]


def _motors_ok(result: dc.DamiaoCANGroupRecvResult) -> bool:
    """Whether every motor replied, apart from those in hardware.arm_ignore_missing_ids."""
    return all(_bus_answered(bus) for bus in _bus_results(result).values())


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
    assert len(dev_list) == len(bus_config[config.left_arm_can]["send_ids"])

    low_list = [
        lowstate.motor_state[low_idx(joint)] for joint in LEFT_ARM_JOINT
    ] + [ lowstate.motor_state[low_idx(Joint.L8)], lowstate.motor_state[low_idx(Joint.HEAD_pitch)] ]

    for i, (dev, low) in enumerate(zip(dev_list, low_list)):
        low.q  = dev.get_position() * config.left_arm_direction[i]
        low.dq = dev.get_velocity() * config.left_arm_direction[i]
        low.tau_est = dev.get_torque() * config.left_arm_direction[i]

    if not HEAD_MOTOR_ASKED:
        # What a head motor that never answers reads: its offset.
        head_low = lowstate.motor_state[low_idx(Joint.HEAD_pitch)]
        head_low.q = (
            config.left_arm_offset[HEAD_MOTOR_INDEX] * config.left_arm_direction[HEAD_MOTOR_INDEX]
        )

    # print('left_gripper_raw:', lowstate.motor_state[low_idx(Joint.L8)].q)

    close_q = config.left_gripper_close
    open_q  = config.left_gripper_open

    gripper_low = lowstate.motor_state[low_idx(Joint.L8)]
    gripper_dev = dev_list[GRIPPER_MOTOR_INDEX]

    gripper_low.q  = motor_to_openness(gripper_dev.get_position(), close_q, open_q)
    gripper_low.dq = gripper_dev.get_velocity() / (open_q - close_q)

def _read_right_arm(device: dc.DamiaoCAN, lowstate: HGLowState_):
    dev_list = device.get_motors()
    assert len(dev_list) == len(bus_config[config.right_arm_can]["send_ids"])

    low_list = [
        lowstate.motor_state[low_idx(joint)] for joint in RIGHT_ARM_JOINT
    ] + [ lowstate.motor_state[low_idx(Joint.R8)], lowstate.motor_state[low_idx(Joint.HEAD_yaw)] ]
    
    for i, (dev, low) in enumerate(zip(dev_list, low_list)):
        low.q  = dev.get_position() * config.right_arm_direction[i]
        low.dq = dev.get_velocity() * config.right_arm_direction[i]
        low.tau_est = dev.get_torque() * config.right_arm_direction[i]

    if not HEAD_MOTOR_ASKED:
        # What a head motor that never answers reads: its offset.
        head_low = lowstate.motor_state[low_idx(Joint.HEAD_yaw)]
        head_low.q = (
            config.right_arm_offset[HEAD_MOTOR_INDEX] * config.right_arm_direction[HEAD_MOTOR_INDEX]
        )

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


_WRITERS = {
    config.base_can: _write_base,
    config.left_arm_can: _write_left_arm,
    config.right_arm_can: _write_right_arm,
}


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
    missed_motors: Counter[tuple[str, int]] = field(default_factory=Counter)  # (bus, send ID)
    polls: int = 0
    poll_time: float = 0.0  # s spent asking the motors and waiting for their replies
    max_poll_time: float = 0.0
    imu_stale_cycles: int = 0
    withheld_cycles: int = 0  # cycles without rt/lowstate because a CAN bus failed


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

        self._init_loop_state()

        self.lowcmd_sub = build_sub(Topics.lowcmd, HGLowCmd_, self.lowcmd_handle)
        self.lowstate_pub = build_pub(Topics.lowstate, HGLowState_)
        self.imustate_pub = build_pub(Topics.imustate, HGIMUState_)

        self.control_thread = build_thread(config.hz, self.control_loop)

    def _init_loop_state(self) -> None:
        self.watchdog = CommandWatchdog(config.cmd_timeout)
        # (command, time.monotonic() it arrived); replaced as a whole by the DDS thread.
        self._latest_cmd: tuple[HGLowCmd_, float] | None = None
        self._applied_cmd: HGLowCmd_ | None = None
        self._hold_cmd: HGLowCmd_ | None = None
        self._last_refusal_log = 0.0
        self._last_report = time.monotonic()
        self._last_recv: dc.DamiaoCANGroupRecvResult | None = None
        self.window = _LinkWindow()
        self.tick = 0
        self.buses = BusMonitor(self.can_interfaces)

    def _init_motors(self) -> None:
        self.can_interfaces = get_enable_interfaces()
        # Same bit timing as CANHelper.set_bitrate; with restart-ms the kernel
        # restarts a bus-off controller by itself.
        can_setup = interface_config(fd=config.can_fd, restart_ms=config.can_restart_ms)
        for iface in self.can_interfaces:
            print(f"Initializing CAN interface {iface}...", flush=True)
            dc.CANHelper(iface).configure(can_setup)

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
        if not HEAD_MOTOR_ASKED:
            print(
                f"hardware: the head motors [0x{HEAD_MOTOR_ID:02X}] are not asked for their state: "
                "general.head_enabled = false and hardware.arm_ignore_missing_ids has them",
                flush=True,
            )
        ignored = [
            send_id
            for send_id in config.arm_ignore_missing_ids
            if HEAD_MOTOR_ASKED or send_id != HEAD_MOTOR_ID
        ]
        if ignored:
            ids = ", ".join(f"0x{send_id:02X}" for send_id in ignored)
            print(f"hardware: missing feedback from arm motors [{ids}] is ignored", flush=True)

        self.group.enable_all()
        time.sleep(0.1)
        for _try in range(5):
            self.group.flush_rx()
            self.group.refresh_all()
            res = self.group.recv_all(1_000_000)
            if _motors_ok(res):
                break
            print("hardware not ok", flush=True)
            print(res, flush=True)
            time.sleep(0.2)
        else:
            raise RuntimeError("Initialize motor failed over 5 times...")

        for iface in self.can_interfaces:
            print(f"hardware: {iface}: {describe_bus(iface)}", flush=True)

    def lowcmd_handle(self, msg: HGLowCmd_) -> None:
        self._receive(msg, time.monotonic())

    def _receive(self, msg: HGLowCmd_, now: float) -> None:
        if not command_is_finite(msg, self.driven):
            self.window.invalid_commands += 1
            return

        previous = self._latest_cmd
        if previous is not None:
            self.window.max_command_gap = max(self.window.max_command_gap, now - previous[1])
        self.window.commands += 1
        self._latest_cmd = (msg, now)

    def control_loop(self) -> None:
        self._cycle(time.monotonic())

    def _cycle(self, now: float) -> None:
        """One hardware cycle.

        While any CAN bus is failing, its motor state is stale: rt/lowstate and
        rt/imustate are not published, an applied rt/lowcmd turns into the hold
        command, and no rt/lowcmd is applied. Once every bus takes frames again
        and its motors answer, publishing resumes and rt/lowcmd is applied only
        after the usual check that it is close to the measured joints.
        """
        self.tick = (self.tick + 1) & TICK_MASK

        asked_at = time.monotonic()
        result, errors = self._poll_motors()
        poll_time = time.monotonic() - asked_at
        self.window.polls += 1
        self.window.poll_time += poll_time
        self.window.max_poll_time = max(self.window.max_poll_time, poll_time)
        replies = _bus_results(result) if result is not None else {}
        for iface in self.can_interfaces:
            bus = replies.get(iface)
            if iface in errors:
                self.buses.failed(now, iface, errors[iface])
            elif bus is not None and _bus_silent(bus):
                self.buses.failed(now, iface, NO_REPLY)
            elif bus is not None and _bus_answered(bus):
                self.buses.answered(now, iface)
        buses_ok = not self.buses.failing

        motor_lost = result is None or not _motors_ok(result)
        if motor_lost:
            self.window.motor_misses += 1
        if result is not None:
            self._last_recv = result
            self.window.missed_motors.update(_missed_motors(result))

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

        cmd = self._select_command(now, lowstate, buses_ok)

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

        if buses_ok:
            if self.lowstate_pub is not None:
                self.lowstate_pub.Write(lowstate)
            if self.imustate_pub is not None:
                self.imustate_pub.Write(lowstate.imu_state)
        else:
            self.window.withheld_cycles += 1

        if cmd is not None:
            # A bus that could not be written this cycle is skipped.
            for iface, reason in self._write(cmd, skip=errors).items():
                self.buses.failed(now, iface, reason)

        self.buses.report(now)
        if now - self._last_report >= REPORT_INTERVAL:
            self._report(now)

    def _poll_motors(
        self,
    ) -> tuple[dc.DamiaoCANGroupRecvResult | None, dict[str, str]]:
        """Ask every motor for its state.

        Returns the replies (None if receiving failed) and the buses whose socket
        raised this cycle, with the reason.
        """
        errors: dict[str, str] = {}
        for iface in self.can_interfaces:
            device = self.group.get_device(iface)
            try:
                device.flush_rx()
                device.refresh_all()
            except dc.CANSocketException as exc:
                errors[iface] = failure_reason(exc)

        try:
            result = self.group.recv_all(8_000)
        except dc.CANSocketException as exc:
            # The group does not say which bus it was reading: count them all.
            reason = f"receive: {failure_reason(exc)}"
            for iface in self.can_interfaces:
                errors.setdefault(iface, reason)
            return None, errors
        return result, errors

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

    def _select_command(
        self, now: float, lowstate: HGLowState_, buses_ok: bool = True
    ) -> HGLowCmd_ | None:
        latest = self._latest_cmd
        cmd, received_at = latest if latest is not None else (None, None)

        command_close = False
        # The closeness check needs a fresh lowstate, which a failing bus cannot give.
        if buses_ok and cmd is not None and self.watchdog.state is not LinkState.ACTIVE:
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
        state = self.watchdog.step(now, received_at, command_close, motors_ok=buses_ok)
        if state is not previous:
            why = "" if buses_ok else f" (CAN {', '.join(self.buses.failing)} failing)"
            print(f"hardware: rt/lowcmd {previous.value} -> {state.value}{why}", flush=True)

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

    def _write(self, cmd: HGLowCmd_, skip: Iterable[str] = ()) -> dict[str, str]:
        """Send cmd on every bus but skip; returns the buses whose writes failed, with why."""
        failures: dict[str, str] = {}
        for iface in self.can_interfaces:
            if iface in skip:
                continue
            try:
                _WRITERS[iface](self.group.get_device(iface), cmd)
            except dc.CANSocketException as exc:
                failures[iface] = failure_reason(exc)
        return failures

    def _report(self, now: float) -> None:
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
            f"imu_stale={window.imu_stale_cycles} "
            f"lowstate_withheld={window.withheld_cycles}cycles "
            f"poll={1000 * window.poll_time / max(window.polls, 1):.1f}ms "
            f"max_poll={1000 * window.max_poll_time:.1f}ms"
        )
        if window.missed_motors:
            missed = (
                f"{iface} 0x{send_id:02X} x{count}"
                for (iface, send_id), count in sorted(window.missed_motors.items())
            )
            line += f" missed: {', '.join(missed)};"
        if window.motor_misses and self._last_recv is not None:
            line += f" last_recv: {self._last_recv}"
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
            failures: dict[str, str] = {}
            for _ in range(3):
                for iface in self.can_interfaces:
                    with contextlib.suppress(dc.CANSocketException):
                        self.group.get_device(iface).flush_rx()
                failures = self._write(hold)
                with contextlib.suppress(dc.CANSocketException):
                    self.group.recv_all(8_000)
            print(
                "hardware: motors left enabled holding the last target"
                + (" (wheels stopped)" if self.wheel_joints else ""),
                flush=True,
            )
            for iface, reason in failures.items():
                print(
                    f"hardware: could not send the hold command on {iface} ({reason}); "
                    "its motors keep executing the last command they received",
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
