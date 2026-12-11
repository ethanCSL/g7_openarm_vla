"""Recorded samples: arm joint angles plus the raw OptiTrack world poses.

Only raw data is stored, so a recording can be re-evaluated later with a new
calibration or a new kinematic model. One CSV row per sample:

    t, left_q1..left_q7, right_q1..right_q7,
    base_{x,y,z,qw,qx,qy,qz}, left_{...}, right_{...}

``t`` is wall-clock time [s]. Positions are metres in the OptiTrack frame.
A disabled arm's columns are NaN.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import se3
from .kinematics import ARMS, JOINTS_PER_ARM

LOG_DIR = Path("logs") / "optitrack"
DEFAULT_CALIBRATION = LOG_DIR / "calibration.json"
ROLES = ("base", *ARMS)
POSE_FIELDS = ("x", "y", "z", "qw", "qx", "qy", "qz")
COLUMNS = (
    ["t"]
    + [f"{arm}_q{i + 1}" for arm in ARMS for i in range(JOINTS_PER_ARM)]
    + [f"{role}_{field}" for role in ROLES for field in POSE_FIELDS]
)


@dataclass(frozen=True)
class Sample:
    t: float
    q: dict[str, np.ndarray]  # arm -> (7,) joint angles [rad]
    mocap: dict[str, np.ndarray]  # role -> (7,) OptiTrack world pose

    def to_row(self) -> list[float]:
        row = [self.t]
        for arm in ARMS:
            row.extend(self.q.get(arm, np.full(JOINTS_PER_ARM, np.nan)))
        for role in ROLES:
            row.extend(self.mocap.get(role, np.full(7, np.nan)))
        return row


def new_path(kind: str, directory: Path = LOG_DIR) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{timestamp}-{kind}.csv"


class CsvLog:
    """Line-buffered CSV, so every finished row survives a crash or Ctrl+C."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = path.open("w", buffering=1, newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)
        self.rows = 0

    def write(self, sample: Sample) -> None:
        self._writer.writerow(f"{v:.9f}" for v in sample.to_row())
        self.rows += 1

    def rewrite(self, samples: list[Sample]) -> None:
        self._file.seek(0)
        self._file.truncate()
        self._writer.writerow(COLUMNS)
        self.rows = 0
        for sample in samples:
            self.write(sample)

    def close(self) -> None:
        self._file.close()


@dataclass
class Recording:
    path: Path
    t: np.ndarray  # (N,)
    q: dict[str, np.ndarray]  # arm -> (N, 7)
    mocap: dict[str, np.ndarray]  # role -> (N, 7)

    @property
    def kind(self) -> str:
        return "static" if self.path.stem.endswith("static") else "dynamic"

    def __len__(self) -> int:
        return len(self.t)

    def arms(self) -> tuple[str, ...]:
        """Arms with joint angles and OptiTrack poses in every row."""
        base_ok = np.all(np.isfinite(self.mocap["base"]))
        return tuple(
            arm
            for arm in ARMS
            if base_ok and np.all(np.isfinite(self.q[arm])) and np.all(np.isfinite(self.mocap[arm]))
        )

    def marker_in_base_marker(self, arm: str) -> np.ndarray:
        """(N, 4, 4) pose of the arm's rigid body in the base rigid body's frame."""
        return se3.inv(se3.from_pose(self.mocap["base"])) @ se3.from_pose(self.mocap[arm])

    def take(self, index: np.ndarray) -> Recording:
        return Recording(
            path=self.path,
            t=self.t[index],
            q={arm: v[index] for arm, v in self.q.items()},
            mocap={role: v[index] for role, v in self.mocap.items()},
        )


def load(path: Path) -> Recording:
    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != COLUMNS:
            raise SystemExit(f"{path} is not an OptiTrack recording (unexpected header)")
        data = np.array([[float(v) for v in row] for row in reader if row], dtype=np.float64)
    if data.size == 0:
        raise SystemExit(f"{path} has no samples")
    col = {name: i for i, name in enumerate(COLUMNS)}
    q = {arm: data[:, [col[f"{arm}_q{i + 1}"] for i in range(JOINTS_PER_ARM)]] for arm in ARMS}
    mocap = {role: data[:, [col[f"{role}_{f}"] for f in POSE_FIELDS]] for role in ROLES}
    return Recording(path=path, t=data[:, 0], q=q, mocap=mocap)


def latest(kind: str | None = None) -> Path:
    pattern = f"*-{kind}.csv" if kind else "*.csv"
    paths = sorted(LOG_DIR.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not paths:
        raise SystemExit(f"no recordings matching {LOG_DIR / pattern}")
    return paths[-1]
