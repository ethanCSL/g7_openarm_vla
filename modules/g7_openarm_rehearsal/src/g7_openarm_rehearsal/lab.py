"""What the pretended lab is made of: lab.toml, and the switches that break something.

Every pretended device reads the same lab.toml. What is broken right now is in faults.json,
which they look at a few times a second, so a fault can come and go while the programs run.
"""

from __future__ import annotations

import json
import os
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.kinematics import TcpKinematics

LAB_ENV = "G7_REHEARSAL"  # the folder with lab.toml; set by its env.sh
LAB_FILE, FAULTS_FILE = "lab.toml", "faults.json"
LOWEST_DOMAIN = 50  # the robot is on 0 and OptiTrack on 23: pretended devices stay away
ARMS = ("left", "right")

# Joint angles [deg] near which the parts meet. The whole-body controller gets there from the
# default pose in a few seconds; many other places drive a wrist into its limit on the way, and
# then the hand turns only a few degrees a second.
MEETING = {
    "left": np.radians([34.0, 7.0, -5.0, -74.0, -79.0, -20.0, -75.0]),
    "right": np.radians([-16.0, 21.0, -13.0, -115.0, -4.0, -6.0, 0.0]),
}

# What can be broken, and what it means.
FAULTS = {
    "untracked": "a rigid body Motive does not see (name it): its last pose, over and over",
    "unlisted": "a rigid body the driver does not publish (name it)",
    "moved": "a rigid body whose markers were knocked and stay where they are now (name it)",
    "camera": "a D435i that is unplugged (its serial number)",
    "quest": "the Quest stops sending",
    "robot": "Thor stops sending, as if the cable were pulled",
    "motor": "one motor on the CAN bus does not answer",
    "imu": "the base's IMU is not plugged in",
    "jam": "the parts jam on the way in",
    "weight": "no fault: a weight hangs on a gripper (left or right, kg)",
}

# Kinds of parts: how they go together, how deep [mm], and how far the moving part's face is
# ahead of the right TCP. The fingertips reach 59 mm past the TCP: a part held any deeper
# lets the right fingers run into the left hand before the parts meet.
TASKS = {
    "bolt": {"kind": "helix", "moving": "nut", "fixed": "bolt", "depth": 30.0, "ahead": 45.0},
    "peg": {"kind": "free", "moving": "peg", "fixed": "hole", "depth": 20.0, "ahead": 85.0},
    "connector": {
        "kind": "keyed",
        "moving": "plug",
        "fixed": "socket",
        "depth": 8.0,
        "ahead": 72.0,
    },
}
LEFT_AHEAD = 0.045  # m, from the left TCP to the part it holds, across its fingers
FACE = 0.07  # m, from the middle of the left hand to the face of the part it holds


CAMERA_PORTS = ("4-1", "2-1", "2-3")  # USB, of the head and the wrists


@dataclass(frozen=True)
class Lab:
    folder: Path
    seed: int
    zero_error: dict[str, np.ndarray]  # (7,) true minus reported joint angle [rad] at first
    base_tilt: tuple[float, float]  # roll, pitch [deg]
    task: str
    held_by: str  # what holds the fixed part: "left" or "fixture"
    mocap_hz: float
    latency: float  # s, of OptiTrack's stamps
    noise_mm: float
    noise_deg: float
    cameras: tuple[str, ...]  # serial numbers

    @property
    def kind(self) -> dict:
        return TASKS[self.task]


def lab_folder() -> Path:
    folder = os.environ.get(LAB_ENV)
    if not folder:
        raise SystemExit(f"{LAB_ENV} is not set: this belongs to scripts/rehearsal.py")
    return Path(folder)


def load(folder: Path | None = None) -> Lab:
    folder = folder or lab_folder()
    data = tomllib.loads((folder / LAB_FILE).read_text())
    robot, parts, mocap = data["robot"], data["parts"], data["mocap"]
    if parts["task"] not in TASKS or parts["held_by"] not in ("left", "fixture"):
        raise ValueError(f"{folder / LAB_FILE}: [parts] cannot be {parts}")
    return Lab(
        folder=folder,
        seed=int(data["seed"]),
        zero_error={arm: np.radians(robot[f"{arm}_zero_error"]) for arm in ARMS},
        base_tilt=tuple(robot["base_tilt"]),
        task=parts["task"],
        held_by=parts["held_by"],
        mocap_hz=float(mocap["hz"]),
        latency=float(mocap["latency"]),
        noise_mm=float(mocap["noise_mm"]),
        noise_deg=float(mocap["noise_deg"]),
        cameras=tuple(data["cameras"]["serials"]),
    )


class Faults:
    """faults.json, read again when it is older than a fifth of a second."""

    def __init__(self, folder: Path | None = None) -> None:
        self._path = (folder or lab_folder()) / FAULTS_FILE
        self._data: dict[str, list[str]] = {}
        self._read = 0.0

    def of(self, kind: str) -> list[str]:
        if time.monotonic() - self._read > 0.2:
            self._read = time.monotonic()
            try:
                self._data = json.loads(self._path.read_text())
            except (OSError, ValueError):
                self._data = {}
        return self._data.get(kind, [])

    def on(self, kind: str) -> bool:
        return bool(self.of(kind))


def set_faults(folder: Path, faults: dict[str, list[str]]) -> None:
    if wrong := set(faults) - set(FAULTS):
        raise ValueError(f"no such fault: {', '.join(sorted(wrong))}")
    path = folder / FAULTS_FILE
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(faults))
    partial.replace(path)


def read_faults(folder: Path) -> dict[str, list[str]]:
    try:
        return json.loads((folder / FAULTS_FILE).read_text())
    except (OSError, ValueError):
        return {}


@dataclass(frozen=True)
class Places:
    """Where the parts sit in what holds them, and the hands when the parts just touch.

    Mating frames as in g7_openarm_contact: the origin on the face that touches first, z the
    way the moving part goes in.
    """

    moving_in_right: np.ndarray
    fixed_in_left: np.ndarray
    fixed_in_base: np.ndarray  # at the meeting point; where a fixture holds it
    left: np.ndarray  # TCP in base_link at the meeting point
    right: np.ndarray


def places(lab: Lab, kin: TcpKinematics | None = None) -> Places:
    """The parts meet at MEETING, the left hand straight across the fixed part's end."""
    kin = kin or TcpKinematics()
    right = kin.tcp("right", MEETING["right"][None])[0]
    left = kin.tcp("left", MEETING["left"][None])[0]
    moving_in_right = np.eye(4)
    moving_in_right[2, 3] = lab.kind["ahead"] / 1e3
    fixed = right @ moving_in_right
    # The fingers open along x, so the part lies along y.
    y = np.sign(fixed[:3, 2] @ left[:3, 1]) * fixed[:3, 2]
    z = left[:3, 2] - y * (y @ left[:3, 2])
    z /= np.linalg.norm(z)
    left[:3, :3] = np.stack([np.cross(y, z), y, z], axis=1)
    left[:3, 3] = fixed[:3, 3] + FACE * fixed[:3, 2] - LEFT_AHEAD * z
    return Places(
        moving_in_right=moving_in_right,
        fixed_in_left=se3.inv(left) @ fixed,
        fixed_in_base=fixed,
        left=left,
        right=right,
    )
