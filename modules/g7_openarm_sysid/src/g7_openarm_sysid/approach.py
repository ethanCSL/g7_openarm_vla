"""Direct, synchronized motion to the selected scan start."""

import math
import time
from dataclasses import dataclass
from pathlib import Path

import damiao_can as dc

from .limits import check_initial
from .motors import CLOSE_TOLERANCE, Arm, receive
from .scan import Sweep, run_scan

MAX_SPEED = 0.2
MAX_ACCEL = 0.4
START_TOL = 0.02
TRACK_TOL = 0.10
END_TOL = 0.03
ENTRY_SPEED = 0.05


@dataclass(frozen=True)
class Approach:
    initial: tuple[float, ...]
    target: tuple[float, ...]
    duration: float

    @classmethod
    def plan(cls, initial: tuple[float, ...], target: tuple[float, ...]) -> "Approach":
        if (
            len(initial) != 7
            or len(target) != 7
            or not all(map(math.isfinite, (*initial, *target)))
        ):
            raise ValueError("Expected seven finite joint angles")
        distance = max(abs(b - a) for a, b in zip(initial, target, strict=True))
        # Peak derivatives of 10u^3 - 15u^4 + 6u^5 on the unit interval.
        duration = max(
            1.0, 1.875 * distance / MAX_SPEED, math.sqrt(10 / math.sqrt(3) * distance / MAX_ACCEL)
        )
        return cls(initial, target, duration)

    def sample(self, elapsed: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
        u = min(1.0, max(0.0, elapsed / self.duration))
        s = u**3 * (10 + u * (-15 + 6 * u))
        rate = 30 * u**2 * (1 - u) ** 2 / self.duration
        delta = tuple(b - a for a, b in zip(self.initial, self.target, strict=True))
        return (
            tuple(a + s * d for a, d in zip(self.initial, delta, strict=True)),
            tuple(rate * d for d in delta),
        )


def verify_modes(bus: dc.DamiaoCAN, arm: Arm) -> None:
    time.sleep(0.02)
    bus.set_callback_mode_all(dc.CallbackMode.PARAM)
    rid = dc.MotorVariable.CTRL_MODE.value
    bus.flush_rx()
    bus.query_param_all(rid)
    receive(bus)
    for i, mode in enumerate(arm.modes[:7]):
        if bus.get_motor(i).get_param(rid) != mode.value:
            raise RuntimeError(f"J{i + 1}: {mode.name} not confirmed")
    bus.set_callback_mode_all(dc.CallbackMode.STATE)


def check_pose(
    bus: dc.DamiaoCAN, arm: Arm, expected: tuple[float, ...], tolerance: float, speed_limit: float
) -> list[float]:
    errors = []
    for i, (m, sign, q) in enumerate(zip(bus.get_motors(), arm.signs, expected, strict=True), 1):
        position = m.get_position() * sign
        if i == arm.calibration_id:
            if not math.isfinite(position) or not abs(m.get_velocity()) <= speed_limit:
                raise RuntimeError(f"J{i} invalid VEL feedback or excessive speed")
            continue
        error = position - q
        if not (abs(error) <= tolerance and abs(m.get_velocity()) <= speed_limit):
            raise RuntimeError(
                f"J{i} tracking check failed: error {error:+.4f} rad, "
                f"speed {m.get_velocity() * sign:+.4f} rad/s"
            )
        errors.append(error)
    return errors


def move_to_start(
    arm: Arm,
    plan: Approach,
    bounds: tuple[float, float],
    *,
    gripper_bus: dc.DamiaoCAN,
    scan_path: Path | None = None,
    decreasing: bool = False,
) -> None:
    """Monitor feedback without replanning. Hold the endpoint until interrupted."""
    dt = arm.interval
    if not 0 < dt <= 0.05:
        raise ValueError("Approach requires a control rate of at least 20 Hz")
    feedback = arm.feedback_bus() if scan_path is not None else None
    sweep = Sweep(*(bounds[::-1] if decreasing else bounds))
    bus = arm.configure_arm()
    verify_modes(bus, arm)
    bus.flush_rx()
    bus.refresh_all()
    receive(bus)
    positions = tuple(
        m.get_position() * s for m, s in zip(bus.get_motors(), arm.signs, strict=True)
    )
    check_initial(arm.prefix, positions)
    check_pose(bus, arm, plan.initial, START_TOL, 0.05)
    axis = arm.calibration_id - 1
    low, high = bounds
    position = positions[axis]
    direction = 1 if position < low else -1 if position > high else 0
    distance = max(low - position, position - high, 0.0)
    entry_deadline = 2.0 + distance / ENTRY_SPEED
    entered = direction == 0
    stationary_since = 0.0
    best, progress = distance, 0.0
    try:
        bus.enable_all()
        receive(bus)
        check_pose(bus, arm, plan.initial, START_TOL, 0.05)
        start = time.monotonic()
        tick = 0
        holding = False
        while True:
            deadline = start + tick * dt
            time.sleep(max(0.0, deadline - time.monotonic()))
            if time.monotonic() - deadline > dt:
                raise TimeoutError("Missed approach control deadline")
            elapsed = tick * dt
            q, _ = plan.sample(elapsed)
            position = bus.get_motor(axis).get_position() * arm.signs[axis]
            if not math.isfinite(position):
                raise RuntimeError("Invalid calibration axis position")
            if low <= position <= high:
                if not entered:
                    entered = True
                    stationary_since = elapsed
            elif entered or (position < low) != (direction > 0):
                raise RuntimeError("Calibration axis left scan range")
            else:
                remaining = max(low - position, position - high)
                if remaining < best - 0.005:
                    best, progress = remaining, elapsed
                if elapsed > entry_deadline or elapsed - progress > 1.0:
                    raise TimeoutError("Calibration axis failed to enter scan range")
            velocity = 0.0 if entered else direction * min(ENTRY_SPEED, MAX_ACCEL * elapsed)
            bus.flush_rx()
            gripper_bus.flush_rx()
            for i, target in enumerate(q, 1):
                if i == arm.calibration_id:
                    arm.write_velocity(bus, velocity)
                else:
                    arm.write_position(bus, i, target, MAX_SPEED)
            arm.hold_gripper(gripper_bus)
            receive(bus)
            receive(gripper_bus)
            if not abs(gripper_bus.get_motor(0).get_position() - arm.target) <= CLOSE_TOLERANCE:
                raise RuntimeError("J8 no longer closed")
            settled = entered and elapsed >= max(plan.duration, stationary_since) + 0.5
            errors = check_pose(
                bus, arm, q, END_TOL if settled else TRACK_TOL, 0.05 if settled else 0.4
            )
            if settled and not low <= bus.get_motor(axis).get_position() * arm.signs[axis] <= high:
                raise RuntimeError("Calibration axis left scan range")
            if settled and not holding:
                print("READY. Fixed joint errors (rad):", " ".join(f"{e:+.4f}" for e in errors))
                if feedback is not None and scan_path is not None:
                    run_scan(
                        arm,
                        bus,
                        feedback,
                        gripper_bus,
                        plan.target,
                        sweep,
                        scan_path,
                        MAX_SPEED,
                        END_TOL,
                    )
                    print(f"Scan complete: {scan_path}")
                    bus.flush_rx()
                    bus.refresh_all()
                    receive(bus)
                    start = time.monotonic() - elapsed
                print("Holding. Support the arm before Ctrl+C to disable J1-J8.")
                holding = True
            tick += 1
    finally:
        try:
            arm.write_velocity(bus, 0.0)
        finally:
            bus.disable_all()
