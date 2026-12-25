import argparse
import json
import time
from pathlib import Path

from g7_openarm_hardware.config import config as hardware

from .approach import Approach, move_to_start
from .limits import check_initial, joint_limits
from .motors import Arm
from .scan import CYCLES, SPEED


def main() -> None:
    parser = argparse.ArgumentParser(description="Move to a single joint scan start.")
    parser.add_argument("side", choices=("left", "right"))
    parser.add_argument("id", type=int, choices=range(1, 8))
    parser.add_argument(
        "--pose",
        choices=("zero", "extremum"),
        default="zero",
        help="J6/J7 only: put the gravity-torque extremum instead of its zero crossing mid-range",
    )
    args = parser.parse_args()
    if args.pose != "zero" and args.id not in (6, 7):
        parser.error("--pose is only available for joint 6 and 7")

    arm = Arm(args.side, hardware, args.id)
    prefix = args.side[0].upper()
    joint = f"{prefix}_{args.id}_joint"
    path = Path(__file__).with_name(f"{args.side}_arm_scan.json")
    if not path.exists():  # Editable workspace install
        path = path.parents[2] / path.name
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
        (scan,) = [
            s for s in config["scans"] if s["joint"] == joint and s.get("pose", "zero") == args.pose
        ]
        start, end = scan["lower"], scan["upper"]
        if scan.get("direction") == "decreasing":
            start, end = end, start
        fixed = scan.get("fixed_positions", {})
        pose = ", ".join(
            f"J{i}={fixed.get(f'{prefix}_{i}_joint', 0.0):.6f}" for i in range(1, 8) if i != args.id
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot load {joint} ({args.pose}) from {path}: {exc}")

    print(f"[{arm.interface}] {joint} ({args.pose})  {start:+.6f} -> {end:+.6f} rad (URDF)")
    try:
        states, gripper = arm.read()
        initial = tuple(state.q for state in states)
        check_initial(prefix, initial)
        bounds = (scan["lower"], scan["upper"])
        target = tuple(
            initial[i - 1] if i == args.id else fixed.get(f"{prefix}_{i}_joint", 0.0)
            for i in range(1, 8)
        )
        for i, (lo, hi) in enumerate(joint_limits(prefix), 1):
            a, b = bounds if i == args.id else (target[i - 1], target[i - 1])
            if not lo <= a <= b <= hi or (i == args.id and a == b):
                raise ValueError(f"J{i} scan configuration outside URDF limits")
        plan = Approach.plan(initial, target)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Startup failed: {exc}") from exc
    print("Initial (rad):", " ".join(f"{q:+.4f}" for q in plan.initial))
    print(
        "Target  (rad):",
        " ".join("VEL" if i == args.id else f"{q:+.4f}" for i, q in enumerate(plan.target, 1)),
    )
    goal = "J4 to -25 deg, others to zero" if args.id == 4 else "J1-J7 to zero"
    print(
        f"START closes ID 8 ({gripper:.3f} -> {arm.target:.3f} rad, full current limit), "
        f"positions fixed joints over {plan.duration:.2f}s, "
        f"then scans {CYCLES} round trips at up to {SPEED} rad/s and returns {goal}."
    )
    print("Clear the path and jaws. Support the arm before START. J1-J8 disable automatically after return or on abort.")
    while True:
        try:
            command = input("CHECK / START / QUIT > ").strip().upper()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if command == "QUIT":
            return
        if command not in ("CHECK", "START"):
            print("Enter CHECK, START or QUIT.")
            continue
        try:
            if command == "START":
                folder = Path("logs/sysid")
                folder.mkdir(parents=True, exist_ok=True)
                stem = joint if args.pose == "zero" else f"{joint}_{args.pose}"
                path = folder / f"{stem}_{time.time_ns()}.csv"
                print(f"Recording to {path}")
                current, _ = arm.read()
                check_initial(prefix, tuple(state.q for state in current))
                with arm.closed_gripper() as gripper_bus:
                    print("J8 closed and holding. Starting approach.")
                    move_to_start(
                        arm,
                        plan,
                        bounds,
                        gripper_bus=gripper_bus,
                        scan_path=path,
                        decreasing=start > end,
                    )
                print("Disable commands sent to J1-J8. Exiting.")
                return
            print("Planned modes:", " ".join(f"J{i}={m.name}" for i, m in enumerate(arm.modes, 1)))
            print(f"Planned fixed joints (rad): {pose}")
            states, q = arm.read()
            print("Direction only, no offsets. q (rad), dq (rad/s), torque (Nm)")
            for i, state in enumerate(states, 1):
                print(f"J{i}  {state.q:+.5f}  {state.dq:+.5f}  {state.tau:+.5f}")
            print(f"ID 8: {q:.4f} motor rad, openness {arm.openness(q):.3f}")
        except KeyboardInterrupt:
            raise SystemExit("Interrupted") from None
        except (OSError, ValueError, RuntimeError) as exc:
            raise SystemExit(f"CAN operation failed: {exc}") from exc
