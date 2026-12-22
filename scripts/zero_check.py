"""Check calibrated arm zero on hardware. Run with the g7-openarm-sysid package."""

import argparse
import csv
import datetime
import statistics
from pathlib import Path
import math
import signal
import sys
import time
from contextlib import ExitStack

import damiao_can as dc

from g7_openarm_hardware.config import config
from g7_openarm_sysid.limits import joint_limits
from g7_openarm_sysid.motors import (
    CLOSE_SPEED, CLOSE_TOLERANCE, CURRENT_FRACTION, GRIPPER_RANGE_MARGIN, TYPES, receive,
)

ZERO = (0.0,) * 7
HOLD_SECONDS = 60.0
RECORD_SECONDS = 5.0
MAX_SPEED = 1.0  # rad/s


class ZeroArm:
    def __init__(self, side, skip_left_j1=False):
        self.side = side
        self.ids = list(range(2 if side == "left" and skip_left_j1 else 1, 9))
        self.sign = getattr(config, f"{side}_arm_direction")[:7]
        self.offset = getattr(config, f"{side}_arm_offset")[:7]
        self.closed = getattr(config, f"{side}_gripper_close")
        opened = getattr(config, f"{side}_gripper_open")
        if not all(math.isfinite(x) for x in (*self.offset, opened, self.closed)) or not all(
            d in (-1, 1) for d in self.sign
        ) or abs(opened - self.closed) <= GRIPPER_RANGE_MARGIN:
            raise ValueError(f"{side}: invalid calibration")
        self.bounds = sorted((opened, self.closed))
        self.bus = dc.DamiaoCAN(getattr(config, f"{side}_arm_can"), config.can_fd)
        # Raw motor coordinates. Apply the offset exactly once in read/write.
        self.bus.init_motors(send_ids=self.ids, recv_ids=[j + 16 for j in self.ids], motor_types=[TYPES[j-1] for j in self.ids])
        self.bus.set_callback_mode_all(dc.CallbackMode.STATE)
        self.refresh()
        self.initial, speed, self.best_gap = self.state()
        for j, (q, (lo, hi)) in enumerate(zip(self.initial, joint_limits(side[0].upper()), strict=True), 1):
            # A relaxed elbow can start beyond nominal zero. Only travel toward zero.
            if j in self.ids and not lo <= q <= (math.radians(30) if j == 4 else hi):
                raise ValueError(f"{side} J{j}: start outside limits ({q:.4f} rad)")
        print(side, "calibrated start (rad)", *(f"{q:+.4f}" for q in self.initial))

    def refresh(self):
        self.bus.flush_rx()
        self.bus.refresh_all()
        receive(self.bus)

    def state(self):
        motors = self.bus.get_motors()
        by_id = dict(zip(self.ids, motors, strict=True))
        q = tuple(self.sign[j-1] * (by_id[j].get_position() + self.offset[j-1])
                  if j in by_id else float("nan") for j in range(1, 8))
        speeds = [abs(by_id[j].get_velocity()) for j in self.ids if j != 8]
        grip = by_id[8].get_position()
        lo, hi = self.bounds
        if not all(math.isfinite(q[j-1]) for j in self.ids if j != 8) and all(map(math.isfinite, speeds)) or not (
            lo - GRIPPER_RANGE_MARGIN <= grip <= hi + GRIPPER_RANGE_MARGIN
        ):
            raise RuntimeError(f"{self.side}: invalid feedback or gripper outside range")
        return q, max(speeds), abs(grip - self.closed)

    def prepare(self):
        bus = self.bus
        modes = [dc.ControlMode.POS_FORCE if j == 8 else dc.ControlMode.POS_VEL for j in self.ids]
        for i, mode in enumerate(modes):
            bus.set_control_mode_one(i, mode)
        time.sleep(0.02)
        bus.set_callback_mode_all(dc.CallbackMode.PARAM)
        rid = dc.MotorVariable.CTRL_MODE.value
        bus.flush_rx()
        bus.query_param_all(rid)
        receive(bus)
        for i, mode in enumerate(modes):
            if bus.get_motor(i).get_param(rid) != mode.value:
                raise RuntimeError(f"{self.side} J{self.ids[i]}: mode not confirmed")
        bus.set_callback_mode_all(dc.CallbackMode.STATE)
        self.refresh()
        self.state()

    def send(self, target):
        self.bus.flush_rx()
        for i, j in enumerate(self.ids):
            if j == 8:
                self.bus.posforce_control_one(i, dc.PosForceParam(q=self.closed, dq=CLOSE_SPEED, i=CURRENT_FRACTION))
            else:
                self.bus.posvel_control_one(i, dc.PosVelParam(q=self.sign[j-1]*target[j-1]-self.offset[j-1], dq=MAX_SPEED))

    def disable(self):
        # A second interrupt must not skip cleanup of the other arm.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        self.bus.disable_all()
        print(self.side, "disable commands sent for", self.ids)


def run(arms):
    for arm in arms:
        arm.prepare()
    samples = []
    with ExitStack() as cleanup:
        for arm in arms:
            cleanup.callback(arm.disable)
            arm.bus.flush_rx()
            arm.bus.enable_all()
            receive(arm.bus)
            arm.state()
        tick = start = time.monotonic()
        progress = {a: start for a in arms}
        moving = holding = None
        while True:
            time.sleep(max(0, tick - time.monotonic()))
            now = time.monotonic()
            if now - tick > config.interval:
                raise TimeoutError("Missed control deadline")
            tick += config.interval
            targets = [a.initial if moving is None else ZERO for a in arms]
            for arm, target in zip(arms, targets):
                arm.send(target)
            closed = True
            positions = {}
            for arm, target in zip(arms, targets):
                receive(arm.bus)
                q, speed, gap = arm.state()
                positions[arm.side] = q
                if moving is None and gap > CLOSE_TOLERANCE:
                    if gap < arm.best_gap - 0.01:
                        arm.best_gap = gap
                        progress[arm] = now
                    elif now - progress[arm] > 0.5:
                        raise TimeoutError(f"{arm.side}: gripper stopped closing")
                closed &= gap <= CLOSE_TOLERANCE
            if moving is None:
                if closed:
                    moving = now
                elif now - start > 2.5:
                    raise TimeoutError("Gripper did not close")
                continue
            if not closed:
                raise RuntimeError("Gripper left closed position")
            if holding is None:
                holding = now
                print("Zero targets commanded. Holding for 60 seconds.", flush=True)
                for arm in arms:
                    print(arm.side, "measured positions (rad)", *(f"{v:+.4f}" for v in arm.state()[0]))
            else:
                elapsed = now - holding
                if HOLD_SECONDS - RECORD_SECONDS <= elapsed <= HOLD_SECONDS:
                    for side, q in positions.items():
                        samples.append((elapsed, side, *q))
                if elapsed >= HOLD_SECONDS:
                    break
    if not samples:
        raise RuntimeError("No final samples recorded")
    directory = Path("logs/zero_check")
    directory.mkdir(parents=True, exist_ok=True)
    filename = directory / (datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + ".csv")
    with filename.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["elapsed_s", "side", *[f"J{i}_q_rad" for i in range(1, 8)]])
        writer.writerows(samples)
    print(f"Saved {len(samples)} samples to {filename}", flush=True)
    for side in positions:
        rows = [row[2:] for row in samples if row[1] == side]
        for j, values in enumerate(zip(*rows, strict=True), 1):
            print(f"{side} J{j}: mean={statistics.fmean(values):+.6f} rad "
                  f"min={min(values):+.6f} max={max(values):+.6f}", flush=True)


def interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=("left", "right", "both"))
    parser.add_argument("--skip-left-j1", action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupt)
    try:
        arms = [ZeroArm(s, args.skip_left_j1) for s in (("left", "right") if args.side == "both" else (args.side,))]
        print("Clear jaws and paths. Grippers close at full current limit. Support arms before disable.")
        if input("Type START to move to calibrated zero and hold for 60 seconds > ").strip() == "START":
            run(arms)
    except (KeyboardInterrupt, EOFError):
        sys.exit(130)
    except Exception as exc:
        sys.exit(f"Zero check failed: {exc}")


if __name__ == "__main__":
    main()
