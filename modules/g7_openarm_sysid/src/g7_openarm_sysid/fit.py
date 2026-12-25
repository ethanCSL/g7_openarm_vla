"""Estimate J1-J7 zero offsets by matching gravity-torque features to the MJCF."""

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from g7_openarm_config import find_config_path
from g7_openarm_hardware.config import config as hardware

BIN = 0.01
EDGE = 0.05
LEG_SPEED = 0.05
LEG_SMOOTH = 41
LEG_MIN_SAMPLES = 200
ROUND_TRIPS = 3
EXTREMUM = {2, 4}
POSE_JOINTS = {6, 7}
MODEL_POINTS = 61
TOLERANCE = 1e-7
MAX_ITERATIONS = 200
TRIP_SPREAD_LIMIT = 0.003
C_SENSITIVITY_LIMIT = 0.01
NAME = re.compile(r"([LR])_([1-7])_joint(?:_(extremum))?_(\d+)\.csv")


def feature(a: float, b: float, extremum: bool, near: float) -> float:
    """Extremum or zero crossing of a*sin(q) + b*cos(q) on the branch nearest `near`."""
    base = math.atan2(a, b) if extremum else math.atan2(-b, a)
    return base + math.pi * round((near - base) / math.pi)


def legs(t: np.ndarray, q: np.ndarray) -> list[tuple[int, int]]:
    # Quantized dq feedback is too coarse for segmentation; differentiate q instead.
    v = np.convolve(np.gradient(q, t), np.ones(LEG_SMOOTH) / LEG_SMOOTH, "same")
    sign = np.where(v > LEG_SPEED, 1, np.where(v < -LEG_SPEED, -1, 0))
    out, current, start = [], 0, 0
    for i, s in enumerate(sign):
        if s and s != current:
            if current:
                out.append((start, i))
            current, start = s, i
    if current:
        out.append((start, len(sign)))
    return [(a, b) for a, b in out if b - a > LEG_MIN_SAMPLES]


@dataclass(frozen=True)
class Scan:
    path: Path
    joint: int
    extremum: bool
    features: np.ndarray
    features_no_c: np.ndarray
    fixed: np.ndarray
    span: tuple[float, float]

    @classmethod
    def load(cls, path: Path) -> "Scan":
        match = NAME.fullmatch(path.name)
        joint = int(match.group(2))
        extremum = joint in EXTREMUM or match.group(3) == "extremum"
        data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        t, positions, torques = data[:, 0], data[:, 1:22:3], data[:, 3:22:3]
        q, tau = positions[:, joint - 1], torques[:, joint - 1]
        segments = legs(t, q)
        if len(segments) % 2:  # Drop the move to the first end unless the scan started there.
            segments = segments[1:]
        if len(segments) != 2 * ROUND_TRIPS:
            raise ValueError(f"{path.name}: {len(segments)} legs, expected {2 * ROUND_TRIPS}")
        low = max(min(q[a:b].min() for a, b in segments), q.min()) + EDGE
        high = min(max(q[a:b].max() for a, b in segments), q.max()) - EDGE
        edges = np.arange(low, high, BIN)
        centers = (edges[:-1] + edges[1:]) / 2

        def binned(a: int, b: int) -> np.ndarray:
            index = np.digitize(q[a:b], edges) - 1
            values = tau[a:b]
            return np.array(
                [np.median(values[index == i]) if np.any(index == i) else np.nan for i in range(len(centers))]
            )

        with_c, without_c, fixed = [], [], []
        for (a1, b1), (a2, b2) in zip(segments[::2], segments[1::2], strict=True):
            # Averaging opposite directions cancels friction that flips with velocity.
            even = (binned(a1, b1) + binned(a2, b2)) / 2
            ok = np.isfinite(even)
            x, y = centers[ok], even[ok]
            basis = np.c_[np.sin(x), np.cos(x), np.ones_like(x)]
            p, *_ = np.linalg.lstsq(basis, y, rcond=None)
            p0, *_ = np.linalg.lstsq(basis[:, :2], y, rcond=None)
            with_c.append(feature(p[0], p[1], extremum, float(np.median(x))))
            without_c.append(feature(p0[0], p0[1], extremum, float(np.median(x))))
            fixed.append(np.median(positions[a1:b2], axis=0))
        return cls(path, joint, extremum, np.array(with_c), np.array(without_c), np.median(fixed, axis=0), (low, high))


class GravityModel:
    def __init__(self, side: str):
        root = find_config_path().parent
        self.model = mujoco.MjModel.from_xml_path(
            str(root / "modules/g7_openarm_mujoco/src/g7_openarm_mujoco/model/g7_openarm.xml")
        )
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint(f"{side[0].upper()}_{i}_joint") for i in range(1, 8)]
        self.qpos = np.array([self.model.jnt_qposadr[j.id] for j in joints])
        self.dof = np.array([self.model.jnt_dofadr[j.id] for j in joints])

    def torque(self, joint: int, poses: np.ndarray, tilt: tuple[float, float]) -> np.ndarray:
        roll, pitch = (math.radians(a) for a in tilt)
        quat = np.zeros(4)
        mujoco.mju_mulQuat(
            quat,
            np.array([math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]),
            np.array([math.cos(roll / 2), math.sin(roll / 2), 0.0, 0.0]),
        )
        d, result, out = self.data, np.zeros(self.model.nv), np.empty(len(poses))
        d.qpos[:] = self.model.qpos0
        d.qpos[3:7] = quat
        d.qvel[:] = 0.0
        for i, pose in enumerate(poses):
            d.qpos[self.qpos] = pose
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            mujoco.mj_rne(self.model, d, 0, result)
            out[i] = result[self.dof[joint - 1]]
        return out

    def feature(self, scan: Scan, delta: np.ndarray, tilt: tuple[float, float], near: float) -> float:
        q = np.linspace(*scan.span, MODEL_POINTS) + delta[scan.joint - 1]
        poses = np.tile(scan.fixed + delta, (len(q), 1))
        poses[:, scan.joint - 1] = q
        tau = self.torque(scan.joint, poses, tilt)
        # One revolute joint under gravity gives a pure sinusoid without a constant term.
        (a, b), *_ = np.linalg.lstsq(np.c_[np.sin(q), np.cos(q)], tau, rcond=None)
        return feature(a, b, scan.extremum, near)


def solve(model: GravityModel, scans: dict[int, Scan], tilts: dict[int, tuple[float, float]]) -> tuple[np.ndarray, int]:
    measured = {j: float(s.features.mean()) for j, s in scans.items()}
    delta = np.zeros(7)
    for iteration in range(1, MAX_ITERATIONS + 1):
        previous = delta.copy()
        # Fixed joints carry the other offsets, so update one axis at a time until nothing moves.
        for j, scan in scans.items():
            delta[j - 1] = model.feature(scan, delta, tilts[j], measured[j] + delta[j - 1]) - measured[j]
        if np.abs(delta - previous).max() < TOLERANCE:
            return delta, iteration
    raise RuntimeError(f"Offsets did not converge in {MAX_ITERATIONS} iterations")


def implied_delta(model: GravityModel, scan: Scan, delta: np.ndarray, tilt: tuple[float, float]) -> float:
    """Offset of the scanned joint implied by this scan alone, other offsets held."""
    trial, measured = delta.copy(), float(scan.features.mean())
    for _ in range(MAX_ITERATIONS):
        previous = trial[scan.joint - 1]
        trial[scan.joint - 1] = model.feature(scan, trial, tilt, measured + previous) - measured
        if abs(trial[scan.joint - 1] - previous) < TOLERANCE:
            return float(trial[scan.joint - 1])
    raise RuntimeError(f"{scan.path.name}: check did not converge")


def newest_scans(folder: Path, prefix: str) -> dict[tuple[int, str], list[Path]]:
    found: dict[tuple[int, str], list[tuple[int, Path]]] = {}
    for path in folder.glob(f"{prefix}_*_joint_*.csv"):
        if match := NAME.fullmatch(path.name):
            key = (int(match.group(2)), match.group(3) or "zero")
            found.setdefault(key, []).append((int(match.group(4)), path))
    return {key: [p for _, p in sorted(paths, reverse=True)] for key, paths in found.items()}


def first_complete(paths: list[Path]) -> Scan | None:
    for path in paths:
        try:
            return Scan.load(path)
        except ValueError as exc:
            print(f"skip {exc}")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate J1-J7 offsets from sysid CSV files.")
    parser.add_argument("side", choices=("left", "right"))
    parser.add_argument("--logs", type=Path, default=Path("logs/sysid"))
    parser.add_argument("--file", type=Path, action="append", default=[], help="force a CSV for its joint")
    parser.add_argument(
        "--pose",
        choices=("zero", "extremum"),
        default="zero",
        help="extremum: solve J6/J7 from their extremum scans and keep zero-pose scans as checks",
    )
    parser.add_argument(
        "--tilt", type=float, nargs=2, default=(0.0, 0.0), metavar=("ROLL", "PITCH"),
        help="base tilt in degrees: roll about body +X, pitch about body +Y",
    )
    parser.add_argument(
        "--joint-tilt", type=float, nargs=3, action="append", default=[], metavar=("ID", "ROLL", "PITCH"),
        help="base tilt for one joint's recording",
    )
    args = parser.parse_args()
    prefix = args.side[0].upper()

    candidates = newest_scans(args.logs, prefix)
    for path in args.file:
        match = NAME.fullmatch(path.name)
        if not match or match.group(1) != prefix:
            parser.error(f"{path} is not a {args.side} sysid CSV")
        if match.group(3) and int(match.group(2)) not in POSE_JOINTS:
            parser.error(f"{path}: extremum scans exist only for joint 6 and 7")
        candidates[(int(match.group(2)), match.group(3) or "zero")] = [path]
    scans: dict[int, Scan] = {}
    checks: dict[int, Scan] = {}
    for j in range(1, 8):
        zero = first_complete(candidates.get((j, "zero"), []))
        extremum = None
        if args.pose == "extremum" and j in POSE_JOINTS:
            extremum = first_complete(candidates.get((j, "extremum"), []))
            if extremum is None:
                print(f"J{j}: no complete extremum scan, using the zero pose")
        if extremum is not None:
            scans[j] = extremum
            if zero is not None:
                checks[j] = zero
        elif zero is not None:
            scans[j] = zero
        else:
            raise SystemExit(f"No complete {prefix}_{j}_joint scan in {args.logs}")

    tilts = {j: tuple(args.tilt) for j in range(1, 8)}
    for j, roll, pitch in args.joint_tilt:
        tilts[int(j)] = (roll, pitch)

    delta, iterations = solve(GravityModel(args.side), scans, tilts)
    direction = np.array(getattr(hardware, f"{args.side}_arm_direction")[:7])
    current = list(getattr(hardware, f"{args.side}_arm_offset"))
    offset = direction * delta

    print(f"Converged in {iterations} iterations. Feature and delta in URDF rad.")
    print("joint file                                           feature   trip_std  C_effect  delta     offset    old")
    for j, scan in scans.items():
        spread = scan.features.std()
        effect = scan.features.mean() - scan.features_no_c.mean()
        flag = " ?" if spread > TRIP_SPREAD_LIMIT or abs(effect) > C_SENSITIVITY_LIMIT else ""
        print(
            f"J{j}    {scan.path.name:48s} {scan.features.mean():+.5f}  {spread:.5f}   {effect:+.5f}  "
            f"{delta[j - 1]:+.5f}  {offset[j - 1]:+.6f}  {current[j - 1]:+.6f}{flag}"
        )
    if checks:
        model = GravityModel(args.side)
        print("\ncheck: zero-pose scans evaluated with the solved offsets of the other joints")
        print("joint file                                           delta_check  minus_delta")
        for j, scan in checks.items():
            implied = implied_delta(model, scan, delta, tilts[j])
            print(f"J{j}    {scan.path.name:48s} {implied:+.5f}     {implied - delta[j - 1]:+.5f}")
    values = ", ".join(f"{v:.6f}" for v in [*offset, *current[7:]])
    print(f"\n{args.side}_arm_offset = [ {values} ]")
