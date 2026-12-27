"""Trials as the training wants them, wherever they come from: the distillation's simulation, the
rollouts of a policy in another simulator, or recordings of the robot.

One .npz per trial, T samples at 100 Hz:

    q dq tau q_cmd dq_cmd tau_cmd kp kd     (T, 14)
    grip grip_cmd                           (T, 2)
    axis_truth                              (4, 4) or (T, 4, 4) in the holder, see window.py
    in_hand_truth                           (T, 4, 4)
    truth_pose                              (T, 6) NaN where nobody knows
    truth_load                              (T, 6) NaN for recordings; the array may be missing
    mode, slip                              (T,), (T, 2) labels.py; -1 unknown; may be missing
    mated                                   (T,) bool; may be missing when ``mode`` is there
    info                                    JSON: task, holder, kind, source, ...

``axis`` and ``in_hand``, the frames as a policy knew them, may be there as well. The training
does not take them: it makes up its own errors around the true ones.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import labels
from .window import HAND_SIGNALS, JOINT_SIGNALS

SIGNALS = (*JOINT_SIGNALS, *HAND_SIGNALS)


@dataclass
class Rollout:
    signals: dict[str, np.ndarray]  # SIGNALS
    axis: np.ndarray  # (4, 4) the true one, in the holder
    in_hand: np.ndarray  # (T, 4, 4) likewise
    pose: np.ndarray  # (T, 6) turn unwrapped
    load: np.ndarray  # (T, 6)
    mode: np.ndarray  # (T,)
    slip: np.ndarray  # (T, 2)
    info: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.pose)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {k: v.astype(np.float32) for k, v in self.signals.items()}
        np.savez(
            path,
            **arrays,
            axis_truth=self.axis,
            in_hand_truth=self.in_hand.astype(np.float32),
            truth_pose=self.pose.astype(np.float32),
            truth_load=self.load.astype(np.float32),
            mode=self.mode.astype(np.int8),
            slip=self.slip.astype(np.int8),
            info=np.array(json.dumps(self.info)),
        )

    @classmethod
    def load_file(cls, path: str | Path, limits: labels.Limits | None = None) -> Rollout:
        limits = limits or labels.Limits()
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        if missing := [k for k in (*SIGNALS, "in_hand_truth", "truth_pose") if k not in data]:
            raise ValueError(f"{path}: no {', '.join(missing)}")
        info = json.loads(str(data["info"])) if "info" in data else {}
        axis, hz = data["axis_truth"], float(info.get("hz", 100.0))
        if axis.ndim == 3:
            if np.abs(axis - axis[:1]).max() > 1e-4:
                raise ValueError(f"{path}: axis_truth moves; it has to be in what holds the part")
            axis = axis[0]
        pose, n = data["truth_pose"].astype(np.float64), len(data["q"])
        load = data.get("truth_load", np.full((n, 6), np.nan)).astype(np.float64)
        in_hand = data["in_hand_truth"].astype(np.float64)
        mode, slip = data.get("mode"), data.get("slip")
        if mode is None:
            if "mated" not in data or not np.all(np.isfinite(load)):
                raise ValueError(f"{path}: needs mode, or mated and truth_load to work it out")
            kind = info.get("kind", "free")
            mode = labels.modes(pose, load, data["mated"].astype(bool), hz, kind, limits)
        if slip is None:
            closed = data["grip_cmd"][:, int(info.get("moving", 1))] < 0.5
            slip = labels.slips(way_in_hand(in_hand), closed, hz, limits)
        signals = {k: data[k].astype(np.float64) for k in SIGNALS}
        return cls(signals, axis, in_hand, pose, load, mode, slip, info)


def way_in_hand(in_hand: np.ndarray) -> np.ndarray:
    """(T, 6) s, x, y [mm], tilt x, y, turn [deg] of a part since the first sample, in its own
    axes then. For small turns within the hand."""
    first = in_hand[0]
    R = np.einsum("ji,njk->nik", first[:3, :3], in_hand[:, :3, :3])
    p = (in_hand[:, :3, 3] - first[:3, 3]) @ first[:3, :3] * 1e3
    w = 0.5 * np.column_stack(
        [R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]]
    )
    turn = np.arctan2(R[:, 1, 0] - R[:, 0, 1], R[:, 0, 0] + R[:, 1, 1])
    ok = np.isfinite(turn)
    turn[ok] = np.unwrap(turn[ok])
    return np.column_stack(
        [p[:, 2], p[:, 0], p[:, 1], np.degrees(np.column_stack([w[:, :2], turn]))]
    )


def load_folder(paths: Iterable[str | Path]) -> list[Rollout]:
    """Every .npz in some folders, or files."""
    files: list[Path] = []
    for p in map(Path, paths):
        files += sorted(p.glob("*.npz")) if p.is_dir() else [p]
    if not files:
        raise ValueError("no rollouts")
    return [Rollout.load_file(f) for f in files]
