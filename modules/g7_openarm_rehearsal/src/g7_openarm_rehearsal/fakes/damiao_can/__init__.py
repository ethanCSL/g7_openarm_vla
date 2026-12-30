"""Stands in for the motor library: the same calls, answered by a simulated robot.

scripts/real_robot.py and the hardware interface run unchanged on it: directions, offsets of
config.toml, gripper end points, watchdog and all. Nothing of the real library is loaded.
"""

from __future__ import annotations

import enum
import json
import sys
from dataclasses import dataclass, field

import numpy as np

from g7_openarm_config import dds_config
from g7_openarm_hardware.config import config as hardware
from g7_openarm_rehearsal.lab import ARMS, LOWEST_DOMAIN, Faults, lab_folder, load
from g7_openarm_rehearsal.wheels import WHEELS

if dds_config.domain_id < LOWEST_DOMAIN:
    raise SystemExit(
        f"refused: a pretended robot on DDS domain {dds_config.domain_id} could be taken for the "
        "real one. Run this in the folder that `rehearsal.py setup` made."
    )

MotorType = enum.Enum("MotorType", "DM8009 DM6006 DM4340 DM4310")
ControlMode = enum.Enum("ControlMode", "MIT POS_VEL VEL POS_FORCE")
CallbackMode = enum.Enum("CallbackMode", "STATE PARAM IGNORE")
TORQUE_NOISE = 0.05  # Nm
SILENT_MOTOR = 0x04  # on the first bus, while the fault "motor" is on


@dataclass
class MITParam:
    kp: float
    kd: float
    q: float
    dq: float
    tau: float


@dataclass
class PosVelParam:
    q: float
    dq: float


@dataclass
class VelParam:
    dq: float


@dataclass
class PosForceParam:
    q: float
    dq: float
    i: float


class CANSocketException(RuntimeError):
    """Raised by the real library when a frame cannot be written; never here."""


@dataclass
class CANInterfaceConfig:
    bitrate: int = 0
    dbitrate: int = 0
    fd_enabled: bool = False
    sample_point: float = 0.0
    dsample_point: float = 0.0
    dsjw: int = 0
    restart_ms: int = 0
    bring_up: bool = False


class CANHelper:
    def __init__(self, interface: str) -> None:
        self.interface = interface

    def set_down(self) -> None: ...

    def set_bitrate(self, bitrate: int, dbitrate: int, fd: bool) -> None: ...

    def set_up(self) -> None: ...

    def configure(self, config: CANInterfaceConfig) -> None: ...


@dataclass
class Motor:
    kind: MotorType
    offset: float
    q: float = 0.0
    dq: float = 0.0
    torque: float = 0.0

    def get_motor_type(self) -> MotorType:
        return self.kind

    def get_position(self) -> float:
        return self.q

    def get_velocity(self) -> float:
        return self.dq

    def get_torque(self) -> float:
        return self.torque


@dataclass
class DamiaoCANRecvResult:
    """What came back on one bus: `missing` are the send IDs that did not answer."""

    can_interface: str
    missing: list[int] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing


@dataclass
class DamiaoCANGroupRecvResult:
    buses: list[DamiaoCANRecvResult]

    @property
    def ok(self) -> bool:
        return all(bus.ok for bus in self.buses)

    def size(self) -> int:
        return len(self.buses)

    def get(self, index: int) -> DamiaoCANRecvResult:
        return self.buses[index]


class DamiaoCAN:
    """One bus. The arms' true zero is this file's secret: lab.toml's error at the first start,
    kept in zeros.json, so that a corrected offset in config.toml really corrects it."""

    def __init__(self, robot: _Robot, interface: str) -> None:
        self._robot, self._motors = robot, []
        buses = {hardware.left_arm_can: 0, hardware.right_arm_can: 1}
        self.arm, self.base = buses.get(interface), interface == hardware.base_can

    def init_motors(self, motor_types, send_ids, recv_ids, control_modes, offset=None) -> None:
        offsets = offset or [0.0] * len(motor_types)
        self._motors = [Motor(k, float(o)) for k, o in zip(motor_types, offsets, strict=True)]
        if self.arm is None:
            return
        self._direction = np.array(
            [hardware.left_arm_direction, hardware.right_arm_direction][self.arm][:7], float
        )
        self._offset = np.array(offsets[:7], float)
        self._true_offset = self._robot.true_offset(self.arm, self._offset, self._direction)

    def set_callback_mode_all(self, mode: CallbackMode) -> None: ...

    def expected_response_count(self) -> int:
        return len(self._motors)

    def get_motors(self) -> list[Motor]:
        return self._motors

    def flush_rx(self) -> None: ...

    def refresh_all(self) -> None:
        with self._robot.world.lock:
            self.read()

    def read(self) -> None:
        if self.base:
            with WHEELS.lock:
                now = np.stack([WHEELS.steer, WHEELS.roll], axis=1).ravel()
            for motor, way, value in zip(self._motors, hardware.base_direction, now, strict=True):
                if motor.kind is MotorType.DM8009:  # steers; the other one rolls
                    motor.q = way * value
                else:
                    motor.dq = way * value
        if self.arm is None:
            return
        world, rng = self._robot.world, self._robot.rng
        part = slice(7 * self.arm, 7 * self.arm + 7)
        raw = self._direction * world.q[part] - self._true_offset
        dq, torque = self._direction * world.dq[part], self._direction * world.torque[part]
        for i, motor in enumerate(self._motors[:7]):
            motor.q = raw[i] + self._offset[i] + rng.normal(0.0, 0.0002)
            motor.dq = dq[i] + rng.normal(0.0, 0.003)
            motor.torque = torque[i] + rng.normal(0.0, TORQUE_NOISE)
        open_q, close_q = self._ends()
        now, rate = world.openness()
        self._motors[7].q = close_q + now[self.arm] * (open_q - close_q)
        self._motors[7].dq = rate[self.arm] * (open_q - close_q)

    def _ends(self) -> tuple[float, float]:
        if self.arm == 0:
            return hardware.left_gripper_open, hardware.left_gripper_close
        return hardware.right_gripper_open, hardware.right_gripper_close

    def mit_control_one(self, i: int, p: MITParam) -> None:
        world, k, way = self._robot.world, 7 * self.arm + i, self._direction[i]
        world.kp[k], world.kd[k] = np.clip(p.kp, 0, 500), np.clip(p.kd, 0, 5)
        world.q_des[k] = way * (p.q - self._offset[i] + self._true_offset[i])
        world.dq_des[k], world.tau_ff[k] = way * p.dq, way * p.tau

    def posforce_control_one(self, i: int, p: PosForceParam) -> None:
        if i == 7:
            open_q, close_q = self._ends()
            self._robot.world.opening[self.arm] = (p.q - close_q) / (open_q - close_q)

    def posvel_control_one(self, i: int, p: PosVelParam) -> None:
        if self.base:
            WHEELS.steer_goal[i // 2] = hardware.base_direction[i] * p.q

    def vel_control_one(self, i: int, p: VelParam) -> None:
        if self.base:
            WHEELS.roll_goal[i // 2] = hardware.base_direction[i] * p.dq


class _Robot:
    def __init__(self) -> None:
        from g7_openarm_rehearsal.world import Running, World

        self.lab, self.faults = load(), Faults()
        self.world = World(self.lab)
        self.rng = np.random.default_rng(self.lab.seed + 1)
        self.running = Running(self.world, self.faults)

    def true_offset(self, arm: int, offset: np.ndarray, direction: np.ndarray) -> np.ndarray:
        path = lab_folder() / "zeros.json"
        zeros = json.loads(path.read_text()) if path.exists() else {}
        if ARMS[arm] not in zeros:
            # true angle = reported + error, and angle = direction * (motor + offset)
            zeros[ARMS[arm]] = (offset + direction * self.lab.zero_error[ARMS[arm]]).tolist()
            path.write_text(json.dumps(zeros))
        return np.array(zeros[ARMS[arm]])


def _pull_cable(faults: Faults) -> None:
    """While the fault "robot" is on, nothing reaches the hardware interface or leaves it."""
    from unitree_sdk2py.core.channel import ChannelPublisher

    node = sys.modules["g7_openarm_hardware.hardware_node"].HardwareNode
    take, send = node.lowcmd_handle, ChannelPublisher.Write
    node.lowcmd_handle = lambda self, msg: None if faults.on("robot") else take(self, msg)
    ChannelPublisher.Write = lambda self, *args, **kwargs: (
        True if faults.on("robot") else send(self, *args, **kwargs)
    )


class DamiaoCANGroup:
    def __init__(self, can_interfaces, enable_fd: bool = False) -> None:
        print("PRETENDED ROBOT: no motor is connected, this is a rehearsal", flush=True)
        self._robot = _Robot()
        _pull_cable(self._robot.faults)
        self._devices = {name: DamiaoCAN(self._robot, name) for name in can_interfaces}

    def get_device(self, name: str) -> DamiaoCAN:
        return self._devices[name]

    def enable_all(self) -> None: ...

    def flush_rx(self) -> None: ...

    def refresh_all(self) -> None:
        with self._robot.world.lock:
            for device in self._devices.values():
                device.read()

    def recv_all(self, timeout_us: int = 500) -> DamiaoCANGroupRecvResult:
        silent = [SILENT_MOTOR] if self._robot.faults.on("motor") else []
        first = next(iter(self._devices))
        return DamiaoCANGroupRecvResult(
            [DamiaoCANRecvResult(n, silent if n == first else []) for n in self._devices]
        )
