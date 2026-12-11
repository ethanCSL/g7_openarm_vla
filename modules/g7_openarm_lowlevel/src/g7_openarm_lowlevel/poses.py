"""Joint poses the lowlevel steps through on the console's ``pose`` commands.

Made for the OptiTrack static calibration (``optitrack_poses.toml`` next to
config.toml), but any list of dual-arm joint poses works. The file holds one
``[[pose]]`` table per pose, joint angles in degrees in the model's joint
convention (the one ``general.initial_pos`` uses)::

    [[pose]]
    left  = [ -20.0, 10.0, 0.0, -110.0, 15.0, 0.0, -45.0 ]  # J1..J7
    right = [ -20.0, 10.0, 0.0, -110.0, -15.0, 0.0, -45.0 ]

Every joint must stay inside ``allowed_range()``: LIMIT_MARGIN_DEG inside the
joint limits the lowlevel enforces, with the elbow (J4) and the wrist (J6)
kept a little further from the ends where the motors have dropped off the CAN
bus before (2026-12: widened from 15 deg / J4 [-125, -30] / J6 +-30 so the
automatic OptiTrack calibration covers more of the workspace). A file with
any joint outside is refused as a whole. The range is a
box, so the straight joint-space path between two accepted poses stays inside
it too.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .reference_generator import POS_MAX, POS_MIN

FloatArray = npt.NDArray[np.float64]

POSE_FILE = "optitrack_poses.toml"
JOINTS_PER_ARM = 7
LIMIT_MARGIN_DEG = 5.0
J4_RANGE_DEG = (-135.0, -10.0)  # elbow
J6_MAX_DEG = 40.0  # wrist (the 5 deg margin already keeps it within +-39.7)


def allowed_range() -> tuple[FloatArray, FloatArray]:
    """(lower, upper) [rad] per arm joint, in ARM_JOINT order (L1..L7, R1..R7)."""
    margin = np.deg2rad(LIMIT_MARGIN_DEG)
    lower = np.asarray(POS_MIN, dtype=np.float64) + margin
    upper = np.asarray(POS_MAX, dtype=np.float64) - margin
    for arm in range(2):
        j4, j6 = arm * JOINTS_PER_ARM + 3, arm * JOINTS_PER_ARM + 5
        lower[j4] = max(lower[j4], np.deg2rad(J4_RANGE_DEG[0]))
        upper[j4] = min(upper[j4], np.deg2rad(J4_RANGE_DEG[1]))
        lower[j6] = max(lower[j6], -np.deg2rad(J6_MAX_DEG))
        upper[j6] = min(upper[j6], np.deg2rad(J6_MAX_DEG))
    return lower, upper


def range_errors(poses: npt.ArrayLike) -> list[str]:
    """One line per joint of a pose (numbered from 1) outside ``allowed_range()``."""
    q = np.atleast_2d(np.asarray(poses, dtype=np.float64))
    lower, upper = allowed_range()
    errors = []
    for k, row in enumerate(q, start=1):
        for j, value in enumerate(row):
            if not np.isfinite(value) or not lower[j] <= value <= upper[j]:
                side = "LR"[j // JOINTS_PER_ARM]
                errors.append(
                    f"pose {k}: {side}{j % JOINTS_PER_ARM + 1} = {np.degrees(value):.1f} deg "
                    f"is outside [{np.degrees(lower[j]):.1f}, {np.degrees(upper[j]):.1f}]"
                )
    return errors


def parse_poses(data: dict) -> FloatArray:
    """``[[pose]]`` tables (degrees) -> (N, 14) radians in ARM_JOINT order."""
    entries = data.get("pose")
    if not isinstance(entries, list) or not entries:
        raise ValueError("no [[pose]] tables")
    rows = []
    for k, entry in enumerate(entries, start=1):
        row = []
        for arm in ("left", "right"):
            values = entry.get(arm) if isinstance(entry, dict) else None
            if (
                not isinstance(values, list)
                or len(values) != JOINTS_PER_ARM
                or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in values)
            ):
                raise ValueError(f"pose {k}: '{arm}' must be {JOINTS_PER_ARM} numbers (degrees)")
            row.extend(float(v) for v in values)
        rows.append(row)
    poses = np.deg2rad(np.array(rows, dtype=np.float64))
    errors = range_errors(poses)
    if errors:
        raise ValueError("joints outside the allowed range:\n  " + "\n  ".join(errors))
    return poses


def load_poses(path: str | Path) -> FloatArray:
    path = Path(path)
    with path.open("rb") as file:
        data = tomllib.load(file)
    try:
        return parse_poses(data)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def default_pose_file() -> Path:
    """``optitrack_poses.toml`` next to the config.toml in use."""
    from g7_openarm_config.loader import find_config_path

    return find_config_path().parent / POSE_FILE
