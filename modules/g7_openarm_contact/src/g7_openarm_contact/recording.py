"""Raw recording of one trial: every stream at its own rate, on its own time stamps.

One .npz per trial, metres, radians and Nm. Nothing is resampled, filtered or
converted, so a recording can be processed again with another calibration.

    meta                      JSON: trial, session, batch, notes, ...
    mocap_<body>_t            (N,) stamps [s] of the OptiTrack poses of one rigid body
    mocap_<body>_pose         (N, 7) x y z qw qx qy qz in the OptiTrack world
    mocap_<body>_error        (N,) mean marker error [m]; optional
    state_t                   (M,) arrival time of every rt/lowstate [s]
    state_q, _dq, _tau        (M, 14) L1..L7, R1..R7 (tau: motor feedback)
    state_grip, _grip_dq, _grip_tau   (M, 2) left, right; openness (0 closed .. 1 open)
    cmd_t                     (K,) arrival time of every rt/lowcmd [s]
    cmd_q, _dq, _tau, _kp, _kd        (K, 14) the MIT command
    cmd_grip                  (K, 2) commanded openness
    extra_*                   what the recorder kept besides (recorder.py), not used here

The bodies are ``base``, ``left``, ``right`` (as in g7_openarm_optitrack),
``bolt`` and ``nut``. The recording a thread calibration is made from
(thread.py) needs only ``bolt`` and ``nut`` and no robot streams.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

BODIES = ("base", "left", "right", "bolt", "nut")
ARMS = ("left", "right")
JOINT_NAMES = tuple(f"{side}{j}" for side in "LR" for j in range(1, 8))
ARM_SLICE = {"left": slice(0, 7), "right": slice(7, 14)}
STATE_FIELDS = {"q": 14, "dq": 14, "tau": 14, "grip": 2, "grip_dq": 2, "grip_tau": 2}
CMD_FIELDS = {"q": 14, "dq": 14, "tau": 14, "kp": 14, "kd": 14, "grip": 2}


@dataclass
class BodyTrack:
    t: FloatArray  # (N,)
    pose: FloatArray  # (N, 7)
    error: FloatArray | None = None  # (N,) [m]


@dataclass
class RobotStream:
    t: FloatArray  # (N,)
    data: dict[str, FloatArray]  # STATE_FIELDS or CMD_FIELDS


@dataclass
class RawRecording:
    meta: dict[str, Any]
    mocap: dict[str, BodyTrack]
    state: RobotStream | None = None
    cmd: RobotStream | None = None
    truth: dict[str, FloatArray] = field(default_factory=dict)  # synthetic recordings only
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def trial(self) -> str:
        return str(self.meta["trial"])

    def save(self, path: str | Path) -> None:
        arrays: dict[str, np.ndarray] = {"meta": np.array(json.dumps(self.meta))}
        for body, track in self.mocap.items():
            arrays[f"mocap_{body}_t"] = track.t
            arrays[f"mocap_{body}_pose"] = track.pose
            if track.error is not None:
                arrays[f"mocap_{body}_error"] = track.error
        for name, stream in (("state", self.state), ("cmd", self.cmd)):
            if stream is not None:
                arrays[f"{name}_t"] = stream.t
                arrays.update({f"{name}_{k}": v for k, v in stream.data.items()})
        arrays.update({f"truth_{k}": v for k, v in self.truth.items()})
        arrays.update({f"extra_{k}": v for k, v in self.extra.items()})
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written under another name first: a file with the final name is always complete.
        partial = path.with_name(f".{path.stem}.partial.npz")
        np.savez_compressed(partial, **arrays)
        partial.replace(path)


def _checked(path: Path, name: str, t: np.ndarray, value: np.ndarray, width: int) -> np.ndarray:
    if value.shape != (len(t), width):
        raise ValueError(f"{path}: {name} has shape {value.shape}, expected {(len(t), width)}")
    return value


def _ordered(path: Path, name: str, t: np.ndarray) -> np.ndarray:
    if t.ndim != 1 or len(t) < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) < 0):
        raise ValueError(f"{path}: {name} must be at least two finite, ascending time stamps")
    return t


def load_meta(path: str | Path) -> dict[str, Any]:
    """Only what a recording says about itself."""
    with np.load(path, allow_pickle=False) as f:
        if "meta" not in f.files:
            raise ValueError(f"{path}: not a contact recording (no meta)")
        return json.loads(str(f["meta"]))


def load(
    path: str | Path, every_body: bool = False, parts: dict[str, str] | None = None
) -> RawRecording:
    """``every_body``: all rigid bodies in the file, whatever they are, for a recording of any
    task. Otherwise the ones of BODIES, of which the bolt and the nut must be there. ``parts``:
    what else those two may be called, {"bolt": "hole", "nut": "peg"}; that name goes first, as
    a recording of the console holds everything Motive saw."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    if "meta" not in data:
        raise ValueError(f"{path}: not a contact recording (no meta)")
    meta = json.loads(str(data["meta"]))
    meta.setdefault("trial", path.stem)
    mocap = {}
    bodies: tuple[str, ...] = BODIES
    if every_body:
        bodies = tuple(k[6:-2] for k in data if k.startswith("mocap_") and k.endswith("_t"))
    called = {} if every_body or parts is None else parts
    for body in bodies:
        name = called.get(body, body)
        name = name if f"mocap_{name}_t" in data else body
        if f"mocap_{name}_t" in data:
            t = _ordered(path, f"mocap_{name}_t", data[f"mocap_{name}_t"])
            pose = _checked(path, f"mocap_{name}_pose", t, data[f"mocap_{name}_pose"], 7)
            mocap[body] = BodyTrack(t, pose, data.get(f"mocap_{name}_error"))
    if not every_body and not {"bolt", "nut"} <= set(mocap):
        lost = [called.get(body, body) for body in ("bolt", "nut") if body not in mocap]
        raise ValueError(f"{path}: the rigid bodies {' and '.join(lost)} are missing")

    def stream(name: str, widths: dict[str, int]) -> RobotStream | None:
        if f"{name}_t" not in data:
            return None
        t = _ordered(path, f"{name}_t", data[f"{name}_t"])
        return RobotStream(
            t,
            {
                k: _checked(path, f"{name}_{k}", t, data[f"{name}_{k}"], width)
                for k, width in widths.items()
            },
        )

    def rest(prefix: str) -> dict[str, np.ndarray]:
        return {k.removeprefix(prefix): v for k, v in data.items() if k.startswith(prefix)}

    return RawRecording(
        meta,
        mocap,
        stream("state", STATE_FIELDS),
        stream("cmd", CMD_FIELDS),
        rest("truth_"),
        rest("extra_"),
    )
