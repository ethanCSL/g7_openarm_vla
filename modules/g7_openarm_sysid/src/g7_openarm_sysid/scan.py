"""Single-interface CAN bursts and complete eight-motor feedback frames."""

import csv
import math
import time
from pathlib import Path

import damiao_can as dc

from .motors import CLOSE_TOLERANCE, Arm

CAN_TIMEOUT_US = 10_000
SPEED = 0.10
SCAN_SPEED_LIMIT = 0.40
FIXED_SPEED_LIMIT = 0.30  # rad/s during scanning only
ACCEL = 0.30
CYCLES = 3
TURN_MARGIN = 0.010
HEADER = ["timestamp", *(f"J{i}_{key}" for i in range(1, 9) for key in ("q", "dq", "tau"))]


class Sweep:
    def __init__(self, start: float, end: float):
        self.low, self.high = sorted((start, end))
        if self.high - self.low <= 2 * TURN_MARGIN:
            raise ValueError("Scan range too narrow")
        self.targets = [start] + [end, start] * CYCLES
        self.velocity = 0.0
        self.elapsed = 0.0
        self.idle = 0.0
        self.best = math.inf

    def step(self, q: float, dq: float, dt: float) -> float:
        if not self.low <= q <= self.high or not abs(dq) <= SCAN_SPEED_LIMIT:
            raise RuntimeError(f"Scan limit exceeded: {q:.5f} rad, {dq:.5f} rad/s")
        delta = self.targets[0] - q
        remaining = abs(delta)
        self.elapsed += dt
        self.idle += dt
        if remaining < self.best - 0.002:
            self.best = remaining
            self.idle = 0.0
        if self.idle > 1.5 or self.elapsed > 2 * (self.high - self.low) / SPEED + 3:
            raise TimeoutError("Scan stalled or leg timed out")
        if remaining <= TURN_MARGIN:
            self.velocity = 0.0
            if abs(dq) < 0.04:
                self.targets.pop(0)
                self.elapsed = self.idle = 0.0
                self.best = math.inf
            return 0.0
        # Slow before the boundary, leaving room for feedback latency.
        limit = min(SPEED, math.sqrt(2 * ACCEL * (remaining - TURN_MARGIN)), remaining / (2 * dt))
        self.velocity = math.copysign(min(abs(self.velocity) + ACCEL * dt, limit), delta)
        return self.velocity


def exchange(
    arm: Arm,
    bus: dc.DamiaoCAN,
    feedback: dc.DamiaoCAN,
    gripper_bus: dc.DamiaoCAN,
    pose: tuple[float, ...],
    velocity: float,
    hold_speed: float,
) -> tuple[tuple[float, ...], int]:
    # Separate enable groups, one receiver for the entire eight-ID burst.
    bus.flush_rx()
    gripper_bus.flush_rx()
    feedback.flush_rx()
    sent = time.monotonic_ns()
    arm.write_velocity(bus, velocity)
    for i, q in enumerate(pose, 1):
        if i != arm.calibration_id:
            arm.write_position(bus, i, q, hold_speed)
    arm.hold_gripper(gripper_bus)
    remaining = CAN_TIMEOUT_US - (time.monotonic_ns() - sent) // 1000
    if remaining <= 0:
        raise TimeoutError("CAN transmit overrun")
    result = feedback.recv_all(remaining)
    stamp = time.monotonic_ns()
    if not result.ok or result.received != 8:
        raise TimeoutError(f"Incomplete scan frame, missing IDs {result.missing}")
    if stamp - sent > CAN_TIMEOUT_US * 1000:
        raise TimeoutError("CAN feedback overrun")
    values = [stamp / 1e9]
    for motor, sign in zip(feedback.get_motors(), (*arm.signs, 1.0), strict=True):
        values.extend(
            (sign * motor.get_position(), sign * motor.get_velocity(), sign * motor.get_torque())
        )
    if not all(map(math.isfinite, values)):
        raise RuntimeError("Nonfinite motor feedback")
    return tuple(values), stamp - sent


def run_scan(
    arm: Arm,
    bus: dc.DamiaoCAN,
    feedback: dc.DamiaoCAN,
    gripper_bus: dc.DamiaoCAN,
    pose: tuple[float, ...],
    sweep: Sweep,
    path: Path,
    hold_speed: float,
    tolerance: float,
) -> None:
    previous = None
    duration = 0.0
    axis = arm.calibration_id - 1
    speed = 0.0
    count = total_ns = worst_ns = 0
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        while sweep.targets:
            frame, elapsed_ns = exchange(arm, bus, feedback, gripper_bus, pose, speed, hold_speed)
            # The first frame has no predecessor. Use its measured burst time.
            dt = elapsed_ns / 1e9 if previous is None else frame[0] - previous
            if not 0 < dt <= 2 * CAN_TIMEOUT_US / 1e6:
                raise TimeoutError(f"Invalid scan frame interval: {dt:.6f} s")
            previous = frame[0]
            duration += dt
            count += 1
            total_ns += elapsed_ns
            worst_ns = max(worst_ns, elapsed_ns)
            writer.writerow(frame)
            if abs(frame[22] - arm.target) > CLOSE_TOLERANCE:
                raise RuntimeError("J8 no longer closed")
            for i, target in enumerate(pose):
                if i != axis and (
                    abs(frame[1 + 3 * i] - target) > tolerance
                    or abs(frame[2 + 3 * i]) > FIXED_SPEED_LIMIT
                ):
                    raise RuntimeError(f"J{i + 1} left fixed pose")
            speed = sweep.step(frame[1 + 3 * axis], frame[2 + 3 * axis], dt)
        arm.write_velocity(bus, 0.0)
    print(
        f"{count} frames at {count / duration:.1f} Hz. CAN burst to all replies: "
        f"mean {total_ns / count / 1e6:.3f} ms, "
        f"max {worst_ns / 1e6:.3f} ms."
    )
