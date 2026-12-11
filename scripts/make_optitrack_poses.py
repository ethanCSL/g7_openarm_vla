"""Generate a wide OptiTrack calibration pose list (no robot, no DDS needed).

    uv run scripts/make_optitrack_poses.py                 # optitrack_poses.toml (50 poses)
    uv run scripts/make_optitrack_poses.py --kind check    # optitrack_check_poses.toml (16)

``--kind check`` makes the poses of `optitrack.py auto`'s check run: spread as
far apart as the rules allow (no variance criterion) and more than MIN_PAIR_DEG
from every calibration pose (--avoid), so the check sees poses the fit did not.

What it does, all offline:
1. draws random dual-arm poses in DESIGN_LO..DESIGN_HI (inside the lowlevel's
   allowed_range); the right arm mirrors the left (J1, J2, J4, J7 equal, J5, J6
   negated) except J3, which each arm takes on its own: the lowlevel allows J3
   only in [-24.8, 54.6] deg on both arms, so a mirrored J3 could cover only +-24.8
2. keeps the poses with generous MuJoCo self-collision clearance (POSE_CLEARANCE),
   the TCP in front of the chest, and (the model has no table) no hand lower than
   the narrow list's lowest hand or, near table height, further forward than its
   hands went (TABLE_*)
3. picks COUNT poses: first one near each end of every joint range and some with
   the arms raised (J2 > 45 deg), then greedily the ones that most reduce the
   predicted variance of the joint offsets (calibration.solve --joint-offsets,
   0.5 mm / 0.2 deg OptiTrack noise); every new pose must turn both TCPs more
   than MIN_PAIR_DEG from every pose already picked, and the straight joint-space
   path to every picked pose and to initial_pos must keep PATH_CLEARANCE
4. orders them so consecutive poses are close (largest joint change), from initial_pos
5. writes the TOML; check it with scripts/check_optitrack_poses.py

The result depends only on --seed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Same directory: the checker's hand geometry, so both judge the table alike.
from check_optitrack_poses import TABLE_HEIGHT_BAND_M, Hands, lowest_and_forward

from g7_openarm_lowlevel.initializer import initial_arm_positions
from g7_openarm_lowlevel.poses import allowed_range, load_poses, range_errors
from g7_openarm_mujoco.self_collision import SelfCollision
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.calibration import DEFAULT_OFFSET_JOINTS, ROT_WEIGHT_M_PER_RAD, _Problem
from g7_openarm_optitrack.kinematics import TcpKinematics

# Design box of the left arm [deg], J1..J7 (right J3 uses the same J3 range).
# Widened 2026-12 to about 5 deg inside the lowlevel's limits (poses.allowed_range).
DESIGN_LO = np.array([-70.0, -4.0, -24.0, -134.0, -84.0, -39.0, -84.0])
DESIGN_HI = np.array([120.0, 125.0, 54.0, -11.0, 84.0, 39.0, 84.0])
MIRROR = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0])  # J3 is replaced per arm
RAISED_J2_DEG = 45.0
MIN_RAISED, MAX_RAISED = 8, 18  # poses with the arms raised
# Greedy fill: among the candidates whose predicted offset variance is within this
# share of the best one, take the one farthest (in joint space) from the poses
# already picked, so the list does not pile up at the extremes the variance favours.
NEAR_BEST = 0.03
# (column, value [deg]) seeded besides the range ends: columns 0..6 left J1..J7.
INTERIOR_TARGETS = [
    (3, -100.0), (3, -70.0), (3, -40.0), (0, -25.0), (0, 20.0), (0, 60.0),
    (1, 30.0), (1, 90.0), (4, 0.0), (6, 0.0),
]
MIN_PAIR_DEG = 12.0  # TCP rotation between any two poses (the rule is > 10)
MIN_STEP_JOINT_DEG = 8.0
# Clearances [m] by pair group: generous at the poses (marker trees and cables are
# not in the model); along the paths the checker's REQUIRED (initial_pos itself has
# only 5.1 cm forearm-chest), with 2 cm more between the two arms.
POSE_CLEARANCE = {
    "left-right arm": 0.10,
    "forearm/hand-body": 0.08,
    "upper arm-body": 0.02,
    "arm-itself": 0.04,
}
PATH_CLEARANCE = {
    "left-right arm": 0.07,
    "forearm/hand-body": 0.05,
    "upper arm-body": 0.01,
    "arm-itself": 0.025,
}
# The table is not in the model: no hand lower than the narrow list's lowest hand
# minus TABLE_LOWER_M, and, below initial_pos TCP height + TABLE_HEIGHT_BAND_M, no
# hand further forward than the narrow list's by more than TABLE_FORWARD_M (the
# checker lists poses beyond its own, slightly larger, margins for a look).
TABLE_LOWER_M = 0.02
TABLE_FORWARD_M = 0.03
MIN_TCP_X_M = 0.12  # TCP this far in front of the chest (base_link x)
NOISE_MM, NOISE_DEG = 0.5, 0.2


def dual(left: np.ndarray, right_j3: np.ndarray) -> np.ndarray:
    """(N, 7) left [deg], (N,) right J3 [deg] -> (N, 14) [deg] L1..L7, R1..R7."""
    right = left * MIRROR
    right[:, 2] = right_j3
    return np.concatenate([left, right], axis=1)


class Scene:
    def __init__(self) -> None:
        self.sc = SelfCollision()
        self.hands = Hands(self.sc)

    def clear(self, q_rad: np.ndarray, need: dict[str, float]) -> bool:
        return all(c.distance >= need[g] for g, c in self.sc.clearances(q_rad).items())

    def path_clear(self, a: np.ndarray, b: np.ndarray) -> bool:
        return all(
            c.distance >= PATH_CLEARANCE[g] for g, c in self.sc.path_clearances(a, b).items()
        )


def information_rows(kin: TcpKinematics, poses_deg: np.ndarray, X, Y) -> np.ndarray:
    """(N, 12, P): per pose, the noise-weighted Jacobian of both arms' residuals
    with respect to X, Y_left, Y_right and the J2-J6 offsets of both arms."""
    arms = ("left", "right")
    q = {arm: np.radians(poses_deg[:, 7 * k : 7 * k + 7]) for k, arm in enumerate(arms)}
    screws = {arm: kin.screws(arm, q[arm]) for arm in arms}
    fk = {arm: screws[arm].fk for arm in arms}
    params0 = np.concatenate(
        [np.concatenate(se3.to_rotvec(X))]
        + [np.concatenate(se3.to_rotvec(Y[arm])) for arm in arms]
        + [np.zeros(2 * len(DEFAULT_OFFSET_JOINTS))]
    )
    problem = _Problem(arms, fk, {}, screws, DEFAULT_OFFSET_JOINTS)
    Xp, Yp, _ = problem.unpack(params0)
    problem.marker = {arm: Xp @ fk[arm] @ Yp[arm] for arm in arms}  # exact data
    n, p = len(poses_deg), len(params0)
    J = np.empty((2 * n * 6, p))
    h = 1e-6
    for k in range(p):
        e = np.zeros(p)
        e[k] = h
        J[:, k] = (problem.residuals(params0 + e) - problem.residuals(params0 - e)) / (2 * h)
    # Rows: arm-major, then sample, then (dp xyz, dr xyz) with dr scaled by ROT_WEIGHT.
    scale = np.tile(
        np.r_[
            np.full(3, NOISE_MM / 1000.0), np.full(3, np.radians(NOISE_DEG) * ROT_WEIGHT_M_PER_RAD)
        ],
        2 * n,
    )
    J /= scale[:, None]
    J = J.reshape(2, n, 6, p).transpose(1, 0, 2, 3).reshape(n, 12, p)
    return J


def offset_variance(info: np.ndarray, n_pose: int) -> np.ndarray:
    cov = np.linalg.inv(info + 1e-9 * np.eye(len(info)))
    return np.diag(cov)[n_pose:]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kind", choices=("calibration", "check"), default="calibration")
    parser.add_argument("--out", type=Path, help="default: optitrack_poses.toml / _check_poses")
    parser.add_argument("--count", type=int, help="default: 50 calibration, 16 check poses")
    parser.add_argument(
        "--avoid",
        type=Path,
        help="check: stay more than MIN_PAIR_DEG from these poses (default: optitrack_poses.toml)",
    )
    parser.add_argument("--candidates", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--narrow",
        type=Path,
        default=Path("optitrack_poses_narrow.toml"),
        help="the old list: its lowest hand is the floor for the new one",
    )
    parser.add_argument(
        "--calib",
        type=Path,
        default=Path("logs/optitrack/calibration.json"),
        help="read only: X and Y for the predicted offset variances",
    )
    args = parser.parse_args(argv)
    check = args.kind == "check"
    args.out = args.out or Path("optitrack_check_poses.toml" if check else "optitrack_poses.toml")
    args.count = args.count or (16 if check else 50)
    if check and args.avoid is None:
        args.avoid = Path("optitrack_poses.toml")
    if check and args.seed == 1:
        args.seed = 2
    rng = np.random.default_rng(args.seed)
    kin = TcpKinematics()
    scene = Scene()
    home = initial_arm_positions()
    lo, hi = np.degrees(allowed_range()[0][:7]), np.degrees(allowed_range()[1][:7])
    assert np.all(lo <= DESIGN_LO) and np.all(hi >= DESIGN_HI), (
        "design box outside the lowlevel range"
    )

    band_z = scene.hands.tcp_z(home) + TABLE_HEIGHT_BAND_M
    ref = [lowest_and_forward(scene.hands, q, band_z) for q in load_poses(args.narrow)]
    floor_z = min(r[0] for r in ref) - TABLE_LOWER_M
    front_x = max(r[1] for r in ref) + TABLE_FORWARD_M
    print(
        f"{args.narrow}: hands kept above {floor_z:.3f} m and, below {band_z:.2f} m, "
        f"behind x = {front_x:.3f} m (world)"
    )

    def table_ok(q_rad: np.ndarray) -> bool:
        low, x = lowest_and_forward(scene.hands, q_rad, band_z)
        return low >= floor_z and x <= front_x

    from g7_openarm_optitrack.calibration import Calibration

    if args.calib.exists():
        cal = Calibration.load(args.calib)
        X, Y = cal.base_link_in_base_marker, cal.marker_in_tcp
    else:
        X, Y = np.eye(4), {"left": np.eye(4), "right": np.eye(4)}

    # 1-2. Candidates.
    left = rng.uniform(DESIGN_LO, DESIGN_HI, (args.candidates, 7))
    right_j3 = rng.uniform(DESIGN_LO[2], DESIGN_HI[2], args.candidates)
    cand = dual(left, right_j3)
    keep = []
    tcp = {
        arm: kin.tcp(arm, np.radians(cand[:, 7 * k : 7 * k + 7]))
        for k, arm in enumerate(("left", "right"))
    }
    in_front = (tcp["left"][:, 0, 3] >= MIN_TCP_X_M) & (tcp["right"][:, 0, 3] >= MIN_TCP_X_M)
    for i in np.where(in_front)[0]:
        q = np.radians(cand[i])
        if scene.clear(q, POSE_CLEARANCE) and table_ok(q):
            keep.append(i)
    cand = cand[keep]
    tcp = {arm: T[keep] for arm, T in tcp.items()}
    print(f"{len(cand)} of {args.candidates} random poses pass clearance, height and reach")

    # 3. Selection.
    J = information_rows(kin, cand, X, Y)
    n_pose = 18
    info_of = np.einsum("nrp,nrq->npq", J, J)

    avoid_R = {"left": np.zeros((0, 3, 3)), "right": np.zeros((0, 3, 3))}
    if args.avoid is not None:
        avoid = np.degrees(load_poses(args.avoid))
        avoid_R = {
            arm: kin.tcp(arm, np.radians(avoid[:, 7 * k : 7 * k + 7]))[:, :3, :3]
            for k, arm in enumerate(("left", "right"))
        }
        print(f"{args.avoid}: {len(avoid)} poses to stay away from")

    def rotation_ok(i: int, chosen: list[int]) -> bool:
        for arm in ("left", "right"):
            R = np.concatenate([tcp[arm][chosen, :3, :3], avoid_R[arm]])
            angle = se3.angle_deg(np.swapaxes(R, -1, -2) @ tcp[arm][i, :3, :3])
            if np.any(angle < MIN_PAIR_DEG):
                return False
        return True

    def paths_ok(i: int, chosen: list[int]) -> bool:
        q = np.radians(cand[i])
        others = [home] + [np.radians(cand[c]) for c in chosen]
        return all(scene.path_clear(q, o) for o in others)

    chosen: list[int] = []

    def raised_full(i: int) -> bool:
        raised_now = sum(cand[c, 1] > RAISED_J2_DEG for c in chosen)
        return cand[i, 1] > RAISED_J2_DEG and raised_now >= MAX_RAISED

    def try_add(order: np.ndarray) -> bool:
        for i in order:
            i = int(i)
            if i in chosen or raised_full(i) or not rotation_ok(i, chosen):
                continue
            if not paths_ok(i, chosen):
                continue
            chosen.append(i)
            return True
        return False

    # Both ends of every joint range (left J1..J7, right J3) and a few interior
    # values the variance alone would leave empty; then raised arms.
    targets = [
        (col, end) for col in [*range(7), 9] for end in (DESIGN_LO[col % 7], DESIGN_HI[col % 7])
    ]
    if check:  # a few range ends only; the spread fill does the rest
        targets = targets[::3]
    else:
        targets += INTERIOR_TARGETS
    for col, value in targets:
        near = np.where(np.abs(cand[:, col] - value) < 6.0)[0]
        # Among the poses near this value, the most informative first.
        gain = np.trace(info_of[near][:, n_pose:, n_pose:], axis1=1, axis2=2)
        if not try_add(near[np.argsort(-gain)]):
            print(f"no pose found near {'LR'[col // 7]}{col % 7 + 1} = {value:.0f}")
    raised = np.where(cand[:, 1] > RAISED_J2_DEG + 3.0)[0]
    min_raised = max(2, args.count // 5) if check else MIN_RAISED
    while sum(cand[c, 1] > RAISED_J2_DEG for c in chosen) < min_raised:
        if not try_add(rng.permutation(raised)):
            break
    print(f"{len(chosen)} poses after the range ends and raised arms")

    span = DESIGN_HI - DESIGN_LO
    scaled = np.c_[cand[:, :7] / span, cand[:, 9:10] / span[2]]
    # Check poses: farthest point first (max-min distance in joint space).
    while check and len(chosen) < args.count:
        gap = np.min(np.abs(scaled[:, None, :] - scaled[chosen][None, :, :]).max(axis=2), axis=1)
        gap[chosen] = -1.0
        if not try_add(np.argsort(-gap)[:2000]):
            print("no further pose fits the rules")
            break

    # Greedy A-optimal fill.
    while len(chosen) < args.count:
        info = info_of[chosen].sum(axis=0)
        base = offset_variance(info, n_pose).sum()
        cov = np.linalg.inv(info[None] + info_of + 1e-9 * np.eye(len(info)))
        scores = np.trace(cov[:, n_pose:, n_pose:], axis1=1, axis2=2)
        scores[chosen] = np.inf
        good = np.where(scores <= scores.min() * (1.0 + NEAR_BEST))[0]
        spread = np.min(
            np.abs(scaled[good][:, None, :] - scaled[chosen][None, :, :]).max(axis=2), axis=1
        )
        order = np.r_[good[np.argsort(-spread)], np.argsort(scores)[:400]]
        if not try_add(order):
            print("no further pose fits the rules")
            break
        after = np.degrees(np.sqrt(offset_variance(info_of[chosen].sum(axis=0), n_pose)))
        print(
            f"  {len(chosen):2d} poses: summed offset variance {np.degrees(np.sqrt(base)):.3f} -> "
            f"{np.sqrt(np.sum(after**2)):.3f} deg (rss); largest offset std {after.max():.3f} deg"
        )

    poses = cand[chosen]
    # 4. Order: nearest neighbour from initial_pos, then 2-opt, cost = largest joint change.
    home_deg = np.degrees(home)
    nodes = np.vstack([home_deg, poses])

    def cost(a: int, b: int) -> float:
        return float(np.abs(nodes[a] - nodes[b]).max())

    n = len(nodes)
    route = [0]
    rest = set(range(1, n))
    while rest:
        nxt = min(rest, key=lambda b: cost(route[-1], b))
        route.append(nxt)
        rest.remove(nxt)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b = route[i - 1], route[i]
                c = route[j]
                d = route[j + 1] if j + 1 < n else None
                before = cost(a, b) + (cost(c, d) if d is not None else 0.0)
                after = cost(a, c) + (cost(b, d) if d is not None else 0.0)
                if after < before - 1e-9:
                    route[i : j + 1] = route[i : j + 1][::-1]
                    improved = True
    poses = nodes[route[1:]]
    poses = np.round(poses, 1)
    errors = range_errors(np.radians(poses))
    if errors:
        print("\n".join(errors))
        return 1
    steps = [cost_rows(a, b) for a, b in zip(np.vstack([home_deg, poses])[:-1], poses, strict=True)]
    print(
        f"order: largest joint change per step {min(steps):.0f}-{max(steps):.0f} deg, "
        f"total {sum(steps):.0f} deg"
    )

    write_toml(args.out, poses, args.seed, args.kind)
    print(f"wrote {args.out} ({len(poses)} poses)")
    return 0


def cost_rows(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max())


def write_toml(path: Path, poses: np.ndarray, seed: int, kind: str = "calibration") -> None:
    if kind == "check":
        what = [
            "# Dual-arm joint poses for the CHECK run of `optitrack.py auto` and",
            "# `optitrack.py dynamic --drive`: none of them is in optitrack_poses.toml, so",
            "# the check shows the calibration's error on poses the fit did not see. Made by",
            f"# scripts/make_optitrack_poses.py --kind check --seed {seed}; hand edits are",
            "# fine, then check.",
        ]
    else:
        what = [
            "# Dual-arm joint poses for the OptiTrack calibration (`optitrack.py auto`, or the",
            "# console's pose N / pose next / pose prev; see the optitrack README).",
            "# The WIDE list, for fitting joint zero offsets; the earlier wrist-only list is",
            "# optitrack_poses_narrow.toml. Made by",
            f"# scripts/make_optitrack_poses.py --seed {seed}; hand edits are fine, then check.",
        ]
    lines = [
        *what,
        "# Joint angles in degrees, J1..J7, in the convention of general.initial_pos.",
        "#",
        "# Rules (the lowlevel refuses a file that breaks the first one):",
        "#   - every joint inside g7_openarm_lowlevel/poses.py allowed_range: 5 deg or more",
        "#     inside the lowlevel's limits, J4 within [-135, -10], J6 within +-39.7 deg",
        "#   - right = mirror of left (J1, J2, J4, J7 equal; J5, J6 negated), EXCEPT J3:",
        "#     the lowlevel limits J3 to [-29.8, 59.6] on both arms (allowed [-24.8, 54.6]),",
        "#     so each arm takes its own J3 to cover that range",
        "#   - any two poses turn each TCP by more than 10 deg, about several axes;",
        "#     consecutive poses move some joint by 8 deg or more (static --auto needs > 5)",
        "#   - MuJoCo self-collision clearance at every pose and on the straight path",
        "#     between any two poses and initial_pos; no hand lower than the narrow",
        "#     list's lowest hand (the model has no table: confirm in sim / by eye)",
        "#   - the list covers J1, J2 (several poses above 45 deg), J3, J4, J5, J6, J7 widely",
        "# Check after any edit: uv run scripts/check_optitrack_poses.py",
        "",
    ]
    for k, row in enumerate(poses, start=1):
        left, right = row[:7], row[7:]
        tag = " arms raised" if left[1] > RAISED_J2_DEG else ""
        lines.append(f"[[pose]] # {k}:{tag}")
        lines.append("left  = [ " + ", ".join(f"{v:7.1f}" for v in left) + " ]")
        lines.append("right = [ " + ", ".join(f"{v:7.1f}" for v in right) + " ]")
        lines.append("")
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
