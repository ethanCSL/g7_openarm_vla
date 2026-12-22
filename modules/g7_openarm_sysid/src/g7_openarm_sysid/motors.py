import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import damiao_can as dc

from g7_openarm_hardware.config import HardwareConfig
from g7_openarm_utils.layout.gripper import motor_to_openness, openness_to_motor

TYPES = [dc.MotorType.DM8009] * 2 + [dc.MotorType.DM4340] * 2 + [dc.MotorType.DM4310] * 4
GRIPPER_RANGE_MARGIN = 0.03
CLOSE_TOLERANCE = 0.06  # motor radians
CLOSE_SPEED = 20.0  # motor rad/s
CURRENT_FRACTION = 1.0


def receive(bus: dc.DamiaoCAN) -> None:
    result = bus.recv_all(50_000)
    if not result.ok:
        raise TimeoutError(f"Missing CAN feedback: {result.missing}")


@dataclass(frozen=True)
class JointState:
    q: float
    dq: float
    tau: float


class Arm:
    def __init__(self, side: str, config: HardwareConfig, calibration_id: int):
        if side not in ("left", "right"):
            raise ValueError(side)
        if not 1 <= calibration_id <= 7:
            raise ValueError(calibration_id)
        self.prefix = side[0].upper()
        self.calibration_id = calibration_id
        modes = [dc.ControlMode.POS_VEL] * 7
        modes[calibration_id - 1] = dc.ControlMode.VEL
        self.modes = (*modes, dc.ControlMode.POS_FORCE)
        self.interface = getattr(config, f"{side}_arm_can")
        self.fd = config.can_fd
        self.interval = config.interval
        self.signs = tuple(getattr(config, f"{side}_arm_direction")[:7])
        self.open_q = getattr(config, f"{side}_gripper_open")
        self.close_q = getattr(config, f"{side}_gripper_close")
        if not all(map(math.isfinite, (self.open_q, self.close_q, self.interval))) or (
            abs(self.open_q - self.close_q) <= GRIPPER_RANGE_MARGIN
        ):
            raise ValueError("Invalid gripper endpoints or control interval")
        self.target = float(openness_to_motor(0.0, self.close_q, self.open_q))

    def _bus(self, ids: list[int]) -> dc.DamiaoCAN:
        bus = dc.DamiaoCAN(self.interface, self.fd)
        # No offsets or reversal. Supplying control_modes here writes registers.
        bus.init_motors(
            send_ids=ids, recv_ids=[i + 16 for i in ids], motor_types=[TYPES[i - 1] for i in ids]
        )
        bus.set_callback_mode_all(dc.CallbackMode.STATE)
        return bus

    def feedback_bus(self) -> dc.DamiaoCAN:
        return self._bus(list(range(1, 9)))

    def read(self) -> tuple[list[JointState], float]:
        bus = self.feedback_bus()
        bus.flush_rx()
        bus.refresh_all()
        receive(bus)
        motors = bus.get_motors()
        states = [
            JointState(sign * m.get_position(), sign * m.get_velocity(), sign * m.get_torque())
            for sign, m in zip(self.signs, motors[:7], strict=True)
        ]
        return states, motors[7].get_position()

    def openness(self, motor_q: float) -> float:
        return float(motor_to_openness(motor_q, self.close_q, self.open_q))

    def read_speed_gains(self) -> dict[str, list[float]]:
        """Read native velocity-loop parameters without changing control modes."""
        bus = self._bus(list(range(1, 8)))
        bus.set_callback_mode_all(dc.CallbackMode.PARAM)
        gains = {}
        for register in (dc.MotorVariable.KP_ASR, dc.MotorVariable.KI_ASR):
            bus.flush_rx()
            bus.query_param_all(register.value)
            receive(bus)
            values = [bus.get_motor(i).get_param(register.value) for i in range(7)]
            for i, value in enumerate(values, 1):
                if not math.isfinite(value) or value < 0:
                    raise RuntimeError(f"J{i}: invalid or missing {register.name}")
            gains[register.name] = values
        return gains

    def configure_arm(self) -> dc.DamiaoCAN:
        """Set modes on disabled J1-J7 only. No enable or motion commands."""
        bus = self._bus(list(range(1, 8)))
        for index, mode in enumerate(self.modes[:7]):
            bus.set_control_mode_one(index, mode)
        return bus

    def write_velocity(self, bus: dc.DamiaoCAN, dq: float) -> None:
        """Signed URDF velocity for the calibration axis only."""
        if not math.isfinite(dq):
            raise ValueError("Invalid velocity")
        index = self.calibration_id - 1
        bus.vel_control_one(index, dc.VelParam(dq=self.signs[index] * dq))

    def write_position(self, bus: dc.DamiaoCAN, joint_id: int, q: float, speed: float) -> None:
        """Fixed joint target with an unsigned speed limit."""
        if not 1 <= joint_id <= 7 or joint_id == self.calibration_id:
            raise ValueError("Expected a fixed joint")
        if not math.isfinite(q) or not 0 < speed < math.inf:
            raise ValueError("Invalid position or speed limit")
        index = joint_id - 1
        bus.posvel_control_one(index, dc.PosVelParam(q=self.signs[index] * q, dq=speed))

    def hold_gripper(self, bus: dc.DamiaoCAN) -> None:
        bus.posforce_control_one(
            0, dc.PosForceParam(q=self.target, dq=CLOSE_SPEED, i=CURRENT_FRACTION)
        )

    @contextmanager
    def closed_gripper(self) -> Iterator[dc.DamiaoCAN]:
        """Keep ID 8 enabled until the entire arm session exits."""
        # enable_all/disable_all must only address ID 8, never the arm or head.
        bus = self._bus([8])
        bus.flush_rx()
        bus.refresh_all()
        receive(bus)
        initial = bus.get_motor(0).get_position()
        low, high = sorted((self.open_q, self.close_q))
        if not low - GRIPPER_RANGE_MARGIN <= initial <= high + GRIPPER_RANGE_MARGIN:
            raise ValueError(f"Gripper outside calibrated range: {initial} rad")

        bus.set_callback_mode_all(dc.CallbackMode.PARAM)
        bus.set_control_mode_one(0, dc.ControlMode.POS_FORCE)
        time.sleep(0.02)
        bus.flush_rx()
        rid = dc.MotorVariable.CTRL_MODE.value
        bus.query_param_one(0, rid)
        receive(bus)
        if bus.get_motor(0).get_param(rid) != dc.ControlMode.POS_FORCE.value:
            raise RuntimeError("Gripper POS_FORCE mode not confirmed")
        bus.set_callback_mode_all(dc.CallbackMode.STATE)
        try:
            bus.enable_all()
            receive(bus)
            start = time.monotonic()
            deadline = start + abs(initial - self.target) / CLOSE_SPEED + 2
            best, last_progress = abs(initial - self.target), start
            while time.monotonic() < deadline:
                bus.flush_rx()
                self.hold_gripper(bus)
                receive(bus)
                q = bus.get_motor(0).get_position()
                error = abs(q - self.target)
                if not low - GRIPPER_RANGE_MARGIN <= q <= high + GRIPPER_RANGE_MARGIN:
                    raise RuntimeError("Gripper outside calibrated range")
                if error <= CLOSE_TOLERANCE:
                    yield bus
                    return
                if error < best - 0.01:
                    best, last_progress = error, time.monotonic()
                if time.monotonic() - last_progress > 0.5:
                    raise TimeoutError("Gripper stopped approaching closed position")
                time.sleep(self.interval)
            raise TimeoutError("Gripper did not reach closed position")
        finally:
            bus.disable_all()
