"""Check optitrack_poses.toml before the arms go there (no robot, no DDS needed).

    uv run scripts/check_optitrack_poses.py [poses.toml] [--rules wide|narrow|check]

- every joint inside the lowlevel's allowed range (the lowlevel refuses the
  file otherwise) and at least LIMIT_MARGIN_DEG from its joint limit; the range
  each joint covers
- MuJoCo self-collision clearance at every pose and along the straight
  joint-space path between any two of them and initial_pos (the lowlevel moves
  in straight joint-space lines, and digits + Enter can jump between any two)
- the table is not in the model: poses whose hands go lower, or further forward
  near table height, than the narrow list's are listed for a look in sim / by eye
- FK: TCP rotation between consecutive poses and between any two, about which
  axes, TCP distance from initial_pos, the range each joint covers, and whether
  calibration.solve fits these poses (with --rules wide: also the joint offsets)

Rules: `wide` (optitrack_poses.toml, for solve --joint-offsets), `narrow`
(optitrack_poses_narrow.toml, the wrist-only list) or `check`
(optitrack_check_poses.toml, the check run of optitrack.py auto); by default
from the file name (*_narrow.toml, *_check_poses.toml, else `wide`). Exits with
1 when a rule is broken.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import mujoco
import numpy as np

from g7_openarm_lowlevel.initializer import initial_arm_positions
from g7_openarm_lowlevel.poses import LIMIT_MARGIN_DEG, default_pose_file, load_poses
from g7_openarm_lowlevel.reference_generator import POS_MAX, POS_MIN
from g7_openarm_mujoco.self_collision import REQUIRED, Clearance, SelfCollision
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_optitrack.pose_check import AXES, RAISED_J2_DEG, RULES, check_poses

JOINTS = [f"{side}{j}" for side in "LR" for j in range(1, 8)]
MIRROR = np.array([1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0])  # right = MIRROR * left
HAND_BODIES = ("link4", "link5", "link6", "link7", "tcp", "link8_L", "link8_R")
NARROW_FILE = "optitrack_poses_narrow.toml"
# Table proxy: hands lower than the narrow list's lowest by more than this, or
# further forward by more than TABLE_FORWARD_M below initial_pos TCP height +
# TABLE_HEIGHT_BAND_M, are listed for a look.
TABLE_LOWER_M = 0.02
TABLE_FORWARD_M = 0.05
TABLE_HEIGHT_BAND_M = 0.05


def _clearance_text(c: Clearance) -> str:
    return f"{100 * c.distance:5.1f} cm ({c.bodies[0]} - {c.bodies[1]})"


class Hands:
    """World corners of the hand and forearm collision boxes (MuJoCo)."""

    def __init__(self, sc: SelfCollision) -> None:
        self.sc = sc
        m = sc.model
        self.geoms = [
            g
            for g in range(m.ngeom)
            if (m.geom_contype[g] or m.geom_conaffinity[g])
            and m.body(m.geom_bodyid[g]).name[2:] in HAND_BODIES
        ]
        self.signs = np.array(list(itertools.product((-1, 1), repeat=3)), dtype=float)

    def corners(self, q: np.ndarray) -> np.ndarray:
        m, d = self.sc.model, self.sc.data
        d.qpos[:] = m.qpos0
        d.qpos[self.sc._arm_qpos] = q
        d.qpos[self.sc._finger_qpos] = self.sc.finger_opening
        mujoco.mj_kinematics(m, d)
        out = []
        for g in self.geoms:
            local = m.geom_aabb[g, :3] + self.signs * m.geom_aabb[g, 3:]
            out.append(d.geom_xpos[g] + local @ d.geom_xmat[g].reshape(3, 3).T)
        return np.concatenate(out)

    def tcp_z(self, q: np.ndarray) -> float:
        m, d = self.sc.model, self.sc.data
        d.qpos[:] = m.qpos0
        d.qpos[self.sc._arm_qpos] = q
        mujoco.mj_kinematics(m, d)
        return float(min(d.xpos[m.body(f"{s}_tcp").id][2] for s in "LR"))


def lowest_and_forward(hands: Hands, q: np.ndarray, band_z: float) -> tuple[float, float]:
    """Lowest hand point and the most forward one below ``band_z`` (world, m)."""
    c = hands.corners(q)
    low = c[c[:, 2] < band_z]
    return float(c[:, 2].min()), float(low[:, 0].max()) if len(low) else -np.inf


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("poses", nargs="?", type=Path, help="pose file (default: next to config)")
    parser.add_argument("--rules", choices=sorted(RULES), help="default: from the file name")
    args = parser.parse_args(argv)
    path = args.poses or default_pose_file()
    default = "narrow" if path.stem.endswith("_narrow") else "wide"
    if path.stem.endswith("_check_poses"):
        default = "check"
    rules = RULES[args.rules or default]
    problems: list[str] = []
    try:
        poses = load_poses(path)
    except (OSError, ValueError) as e:
        print(f"cannot use {path}: {e}")
        return 1
    home = initial_arm_positions()
    n = len(poses)
    print(f"{path}: {n} poses, rules: {rules.name}\n")

    # Joint limits and ranges.
    deg = np.degrees(poses)
    to_limit = np.degrees(np.minimum(poses - POS_MIN, POS_MAX - poses))
    print("distance of each joint to its limit [deg] (limits the lowlevel enforces)")
    print("  #  " + " ".join(f"{name:>6}" for name in JOINTS))
    for k, row in enumerate(to_limit, start=1):
        print(f"{k:3d}  " + " ".join(f"{v:6.1f}" for v in row))
    print("min  " + " ".join(f"{v:6.1f}" for v in to_limit.min(axis=0)))
    print("from " + " ".join(f"{v:6.1f}" for v in deg.min(axis=0)))
    print("to   " + " ".join(f"{v:6.1f}" for v in deg.max(axis=0)))
    limits = ", ".join(
        f"J{j + 1} [{np.degrees(POS_MIN[j]):.0f}, {np.degrees(POS_MAX[j]):.0f}]" for j in range(7)
    )
    print(f"  limits: {limits}")
    worst = np.unravel_index(np.argmin(to_limit), to_limit.shape)
    if to_limit.min() < LIMIT_MARGIN_DEG - 1e-6:
        problems.append(
            f"pose {worst[0] + 1}: {JOINTS[worst[1]]} is {to_limit.min():.1f} deg from its limit "
            f"(need {LIMIT_MARGIN_DEG:.0f})"
        )
    mirrored = np.abs(deg[:, 7:] - MIRROR * deg[:, :7]) < 0.05
    off_mirror = [f"J{j + 1}" for j in range(7) if not mirrored[:, j].all()]
    print(
        "  right = mirror of left (J1 J2 J4 J7 equal, J3 J5 J6 negated)"
        + (f", except {' '.join(off_mirror)} in some poses" if off_mirror else " in every pose")
        + "\n"
    )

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

    # The table is not in the model.
    hands = Hands(sc)
    look: list[str] = []
    narrow = path.parent / NARROW_FILE
    if narrow.exists() and narrow.resolve() != path.resolve():
        band_z = hands.tcp_z(home) + TABLE_HEIGHT_BAND_M
        ref = [lowest_and_forward(hands, q, band_z) for q in load_poses(narrow)]
        ref_low = min(r[0] for r in ref)
        ref_x = max(r[1] for r in ref)
        print(
            f"\ntable (not in the model): {NARROW_FILE} keeps the hands above "
            f"{ref_low:.3f} m and, below {band_z:.2f} m, behind x = {ref_x:.3f} m (world)"
        )
        for k, q in enumerate(poses, start=1):
            low, x = lowest_and_forward(hands, q, band_z)
            why = []
            if low < ref_low - TABLE_LOWER_M:
                why.append(f"a hand down to {low:.3f} m")
            if x > ref_x + TABLE_FORWARD_M:
                why.append(
                    f"a hand {100 * (x - ref_x):.0f} cm further forward below {band_z:.2f} m"
                )
            if why:
                look.append(f"pose {k}: " + ", ".join(why))
        if look:
            print("  look in sim / by eye that these clear the table:")
            for line in look:
                print(f"    {line}")
        else:
            print("  no pose goes lower or further forward near table height than the narrow list")
    else:
        print("\ntable (not in the model): no narrow list to compare with; check every pose by eye")

    # Forward kinematics.
    report = check_poses(TcpKinematics(), poses, home, rules=rules)
    step_rule = (
        f"need {rules.step_rotation_deg[0]:.0f}-{rules.step_rotation_deg[1]:.0f} deg"
        if rules.step_rotation_deg
        else "no rule"
    )
    offset_rule = (
        f"max {100 * rules.max_offset_m:.0f} cm" if rules.max_offset_m is not None else "no rule"
    )
    print(
        f"\nTCP per pose (rotation from the previous pose, {step_rule}; "
        f"largest joint change, need >= {rules.min_step_joint_deg:.0f} deg; "
        f"distance from initial_pos, {offset_rule};\n"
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
        raised = "  raised" if deg[k, 1] > RAISED_J2_DEG else ""
        print(
            f"{k + 1:3d}        {step(left)}  {100 * left.offset_m[k]:4.1f} cm"
            f"  {rot[0]:+5.0f} {rot[1]:+5.0f} {rot[2]:+5.0f} |"
            f"        {step(right)}  {100 * right.offset_m[k]:4.1f} cm{raised}"
        )
    for arm, r in report.arms.items():
        span = ", ".join(
            f"{name} {r.rotation_deg[:, i].min():+.0f}..{r.rotation_deg[:, i].max():+.0f}"
            for i, name in enumerate(AXES)
        )
        a, b = r.closest_pair
        print(
            f"{arm}: consecutive {r.step_deg.min():.1f}-{r.step_deg.max():.1f} deg; "
            f"any two poses {r.pair_min_deg:.1f}-{r.pair_max_deg:.1f} deg (closest: {a} and {b}, "
            f"need > {rules.min_pair_deg:.0f}); rotation from initial_pos {span} "
            f"(each needs a span >= {rules.min_axis_span_deg:.0f}); "
            f"offset <= {100 * r.offset_m.max():.1f} cm"
        )
        need = rules.min_joint_span_deg or (0.0,) * 7
        cover = ", ".join(
            f"J{j + 1} {r.joint_min_deg[j]:.0f}..{r.joint_max_deg[j]:.0f} "
            f"({r.joint_span_deg[j]:.0f}" + (f"/{need[j]:.0f}" if need[j] else "") + ")"
            for j in range(7)
        )
        print(f"  joints cover [deg] (span/need): {cover}")
        s = r.axis_singular
        verdict = "accepted" if not r.hand_eye else f"REFUSED: {r.hand_eye}"
        print(
            f"  calibration._hand_eye: {verdict}; {r.pairs_used} pose pairs turn 10-170 deg, "
            f"axis singular values {s[0]:.2f} / {s[1]:.2f} / {s[2]:.2f} (one-axis guard: "
            "second >= 0.20)"
        )
    raised_count = int((deg[:, 1] > RAISED_J2_DEG).sum())
    print(
        f"arms raised (J2 > {RAISED_J2_DEG:.0f} deg) in {raised_count} poses "
        f"(need {rules.min_raised})"
    )
    print(report.fit.text)
    if report.offset_fit is not None:
        print(report.offset_fit.text)
    problems += report.problems

    print()
    if look:
        print(f"LOOK ({len(look)}): the table is not in the model, see above")
    if problems:
        print(f"FAIL ({len(problems)}):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
