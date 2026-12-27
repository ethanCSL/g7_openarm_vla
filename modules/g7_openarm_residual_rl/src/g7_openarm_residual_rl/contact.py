"""What M_theta (g7_openarm_dynamics) makes of the last half second, as more numbers for the
network. The same code in training and on the robot.

Only what has a meaning goes in, not the model's own features: another M_theta then says the same
things in the same places, and a correction trained with one still works with the next.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .settings import Setup

DOUBT = 2.0  # up to here the model is believed, from twice that on not at all
WIDTH = 4 + 2 + 6 + 6 + 1  # mode, slip, pose beyond kinematics, its scatter, doubt
SCALE = np.array([5.0, 3.0, 3.0, 2.0, 2.0, 10.0])  # mm, deg
JOINTS = ("q", "dq", "tau", "q_cmd", "dq_cmd", "tau_cmd", "kp", "kd")
HANDS = ("grip", "grip_cmd")


class Contact:
    """Keeps the last samples of ``count`` robots, 100 a second, and asks the model about them."""

    def __init__(self, setup: Setup, model: Any, count: int = 1) -> None:
        if model.holder != setup.holder:
            raise ValueError(f"M_theta was trained with the part held by the {model.holder}")
        if model.hz != 100.0:
            raise ValueError(f"M_theta runs at {model.hz} Hz, not 100")
        self.model, self.count = model, count
        h = model.history
        self.past = {k: np.zeros((count, h, 14), dtype=np.float32) for k in JOINTS}
        self.past |= {k: np.zeros((count, h, 2), dtype=np.float32) for k in HANDS}
        self.fresh = np.ones(count, dtype=bool)
        self.doubt = np.ones(count)

    @classmethod
    def load(cls, setup: Setup, count: int, folders: Any) -> Contact | None:
        """None if the setup does without."""
        if not setup.network.contact:
            return None
        from g7_openarm_dynamics import ContactModel

        from .settings import find

        path: Path = find(setup.network.contact, folders)
        return cls(setup, ContactModel.load(path, device="cpu"), count)

    def reset(self, i: int) -> None:
        self.fresh[i] = True

    def add(self, **now: np.ndarray) -> None:
        """One control tick: (N, 14) of JOINTS and (N, 2) of HANDS."""
        for k, past in self.past.items():
            past[:, :-1] = past[:, 1:]
            past[:, -1] = now[k]
            past[self.fresh] = np.asarray(now[k], dtype=np.float32)[self.fresh, None]
        self.fresh[:] = False

    def read(self, axis: np.ndarray, in_hand: np.ndarray, measured: np.ndarray) -> np.ndarray:
        """(N, WIDTH). ``axis``: (N, 4, 4) nominal, in the base or in the other hand; ``in_hand``:
        nominal grasp; ``measured``: (N, 6) by kinematics, what the model's pose is taken off."""
        from g7_openarm_dynamics import Window

        grasp = np.broadcast_to(in_hand, (self.count, 4, 4)).astype(np.float32)
        said = self.model.read(Window(**self.past, axis=axis.astype(np.float32), in_hand=grasp))
        beyond = said.pose - measured
        beyond[:, 5] = (beyond[:, 5] + 180.0) % 360.0 - 180.0
        self.doubt = np.asarray(said.doubt, dtype=np.float64)
        # What it says far from anything it was trained on counts for nothing.
        trust = np.clip(2.0 - self.doubt / DOUBT, 0.0, 1.0)[:, None]
        rows = [
            trust * said.mode,
            trust * said.slip,
            trust * np.clip(beyond / SCALE, -2.0, 2.0),
            trust * np.clip(said.pose_sd / SCALE, 0.0, 2.0),
            np.clip(self.doubt[:, None] / DOUBT, 0.0, 2.0),
        ]
        return np.nan_to_num(np.concatenate(rows, axis=1)).astype(np.float32)


def width_of(setup: Setup) -> int:
    """Of everything the network sees."""
    from .observe import NOW, THEN

    more = WIDTH if setup.network.contact else 0
    return NOW + THEN * len(setup.network.history) + more
