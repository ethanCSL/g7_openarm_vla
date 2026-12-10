"""Check optitrack_poses.toml before the arms go there (no robot, no DDS needed).

    uv run scripts/check_optitrack_poses.py [poses.toml]

- every joint inside the lowlevel's allowed range (the lowlevel refuses the
  file otherwise), and its distance to the joint limit
- MuJoCo self-collision clearance at every pose and along the straight
  joint-space path between any two of them and initial_pos (the lowlevel moves
  in straight joint-space lines, and digits + Enter can jump between any two)
- FK: TCP rotation between consecutive poses, between any two, about which axes,
  TCP distance from initial_pos, and whether calibration.solve fits these poses

Exits with 1 when a rule is broken.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

from g7_openarm_lowlevel.initializer import initial_arm_positions
from g7_openarm_lowlevel.poses import default_pose_file, load_poses
from g7_openarm_lowlevel.reference_generator import POS_MAX, POS_MIN
from g7_openarm_mujoco.self_collision import REQUIRED, Clearance, SelfCollision
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_optitrack.pose_check import (
    AXES,
    MAX_OFFSET_M,
    MIN_AXIS_SPAN_DEG,
    MIN_STEP_JOINT_DEG,
    STEP_ROTATION_DEG,
    check_poses,
)

JOINTS = [f"{side}{j}" for side in "LR" for j in range(1, 8)]


def _worst(clearances: dict[str, Clearance], into: dict[str, Clearance]) -> None:
    for group, c in clearances.items():
        if group not in into or c.distance < into[group].distance:
            into[group] = c


def _clearance_text(c: Clearance) -> str:
    return f"{100 * c.distance:5.1f} cm ({c.bodies[0]} - {c.bodies[1]})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("poses", nargs="?", type=Path, help="pose file (default: next to config)")
    args = parser.parse_args(argv)
    path = args.poses or default_pose_file()
    problems: list[str] = []
    try:
        poses = load_poses(path)
    except (OSError, ValueError) as e:
        print(f"cannot use {path}: {e}")
        return 1
    home = initial_arm_positions()
    n = len(poses)
    print(f"{path}: {n} poses\n")

    # Joint limits.
    to_limit = np.degrees(np.minimum(poses - POS_MIN, POS_MAX - poses))
    print("distance of each joint to its limit [deg] (limits the lowlevel enforces)")
    print("  #  " + " ".join(f"{name:>6}" for name in JOINTS))
    for k, row in enumerate(to_limit, start=1):
        print(f"{k:3d}  " + " ".join(f"{v:6.1f}" for v in row))
    print("min  " + " ".join(f"{v:6.1f}" for v in to_limit.min(axis=0)))
    limits = ", ".join(
        f"J{j + 1} [{np.degrees(POS_MIN[j]):.0f}, {np.degrees(POS_MAX[j]):.0f}]" for j in range(7)
    )
    print(f"  limits: {limits}\n")

    # Self-collision.
    sc = SelfCollision()
    per_pose = [sc.clearances(q) for q in poses]
    print("self-collision clearance at each pose (smallest per group)")
    groups = list(REQUIRED)
    print("  #  " + "  ".join(f"{g:>17}" for g in groups))
    for k, clearances in enumerate(per_pose, start=1):
        print(f"{k:3d}  " + "  ".join(f"{100 * clearances[g].distance:14.1f} cm" for g in groups))
        for g in groups:
            if not clearances[g].ok:
                problems.append(f"pose {k}: {g} {_clearance_text(clearances[g])}")
    print("need " + "  ".join(f"{100 * REQUIRED[g]:14.1f} cm" for g in groups))
    nodes = [("initial_pos", home)] + [(str(k), q) for k, q in enumerate(poses, start=1)]
    paths: dict[str, Clearance] = {}
    worst_path: dict[str, str] = {}
    for (name_a, qa), (name_b, qb) in itertools.combinations(nodes, 2):
        for group, c in sc.path_clearances(qa, qb).items():
            if group not in paths or c.distance < paths[group].distance:
                paths[group] = c
                worst_path[group] = f"{name_a} -> {name_b}"
    print(f"\nalong all {len(nodes) * (len(nodes) - 1) // 2} straight paths between them:")
    for g in groups:
        c = paths[g]
        flag = "" if c.ok else f"  < {100 * c.required:.0f} cm"
        print(f"  {g:>17}: {_clearance_text(paths[g])} on {worst_path[g]}{flag}")
        if not c.ok:
            problems.append(f"path {worst_path[g]}: {g} {_clearance_text(c)}")

    # Forward kinematics.
    report = check_poses(TcpKinematics(), poses, home)
    lo, hi = STEP_ROTATION_DEG
    print(
        f"\nTCP per pose (rotation from the previous pose, need {lo:.0f}-{hi:.0f} deg; "
        f"largest joint change, need >= {MIN_STEP_JOINT_DEG:.0f} deg; "
        f"distance from initial_pos, max {100 * MAX_OFFSET_M:.0f} cm;\n"
        f"rotation from initial_pos about its pitch / swing / twist axes)"
    )
    print("  #   left: step  joint  offset  pitch swing twist |  right: step  joint  offset")
    left, right = report.arms["left"], report.arms["right"]
    for k in range(n):

        def step(r, k=k):
            if k == 0:
                return "    -       -"
            return f"{r.step_deg[k - 1]:5.1f}  {r.step_joint_deg[k - 1]:5.1f}"

        rot = left.rotation_deg[k]
        print(
            f"{k + 1:3d}        {step(left)}  {100 * left.offset_m[k]:4.1f} cm"
            f"  {rot[0]:+5.0f} {rot[1]:+5.0f} {rot[2]:+5.0f} |"
            f"        {step(right)}  {100 * right.offset_m[k]:4.1f} cm"
        )
    for arm, r in report.arms.items():
        span = ", ".join(
            f"{name} {r.rotation_deg[:, i].min():+.0f}..{r.rotation_deg[:, i].max():+.0f}"
            for i, name in enumerate(AXES)
        )
        print(
            f"{arm}: consecutive {r.step_deg.min():.1f}-{r.step_deg.max():.1f} deg; "
            f"any two poses {r.pair_min_deg:.1f}-{r.pair_max_deg:.1f} deg; "
            f"rotation from initial_pos {span} (each needs a span >= {MIN_AXIS_SPAN_DEG:.0f}); "
            f"offset <= {100 * r.offset_m.max():.1f} cm"
        )
        s = r.axis_singular
        verdict = "accepted" if not r.hand_eye else f"REFUSED: {r.hand_eye}"
        print(
            f"  calibration._hand_eye: {verdict}; {r.pairs_used} pose pairs turn 10-170 deg, "
            f"axis singular values {s[0]:.2f} / {s[1]:.2f} / {s[2]:.2f} (one-axis guard: "
            "second >= 0.20)"
        )
    print(report.fit.text)
    problems += report.problems

    print()
    if problems:
        print(f"FAIL ({len(problems)}):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
