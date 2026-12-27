"""The frozen policy that the correction sits on.

Whatever publishes hand targets can be it: a fine-tuned VLA on the robot (robot.py listens to its
topic), or this script in training, for as long as there is no fine-tuned VLA. The correction
sees nothing but targets, never what is behind them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from g7_openarm_real2sim import poses
from g7_openarm_real2sim.programme import Move, coordinates

from .settings import Setup


class BasePolicy(Protocol):
    def targets(
        self, measured: np.ndarray, shut: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """(N, 6) where it wants the moving part, in the mating coordinates of the axis it
        believes in, and (N,) whether the hand is to be closed. ``measured``: where the part is,
        by the same belief; ``shut``: (N,) whether the hand is closed now."""
        ...


class ScriptedBase:
    """Plays the setup's moves, and like a policy that looks before it plans on, waits where the
    part does not follow. A part that is ahead of it, because a correction pushed it in already,
    is no reason to wait. An open hand closes once it is back and in line. Its aim is off by
    what Errors draws, constant and wandering."""

    WAIT = np.array([5.0, np.inf, np.inf, np.inf, np.inf, 25.0])  # mm, deg behind
    HOLD = np.array([np.inf, 4.0, 4.0, np.inf, np.inf, 8.0])  # ... at which an open hand may close

    def __init__(self, setup: Setup, count: int, rng: np.random.Generator, hz: float) -> None:
        self.setup, self.rng, self.hz = setup, rng, hz
        self.path: list[np.ndarray] = [np.zeros((1, 6))] * count
        self.closed: list[np.ndarray] = [np.ones(1, dtype=bool)] * count
        self.at = np.zeros(count)
        self.wander = np.zeros((count, 6))
        self.push = np.zeros((count, 6))

    def reset(self, i: int, start: Sequence[float]) -> None:
        moves = [Move(**{k: self._drawn(v) for k, v in move.items()}) for move in self.setup.moves]
        self.path[i], self.closed[i] = coordinates(start, moves, self.hz)
        self.at[i], self.wander[i] = 0.0, 0.0

    def _drawn(self, value: Any) -> Any:
        return self.rng.uniform(*value) if isinstance(value, list) else value

    def targets(
        self, measured: np.ndarray, shut: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        e = self.setup.errors
        n = len(self.path)
        keep = np.exp(-dt / e.drift_time)
        scale = np.array([0.5, 1.0, 1.0, 0.3, 0.3, 0.0]) * e.drift
        self.wander = keep * self.wander + np.sqrt(1 - keep**2) * scale * self.rng.normal(
            size=(n, 6)
        )
        out, closed = np.empty((n, 6)), np.empty(n, dtype=bool)
        for i in range(n):
            k = min(int(self.at[i]), len(self.path[i]) - 1)
            out[i], closed[i] = self.path[i][k], self.closed[i][k]
            behind = np.abs(out[i] - measured[i])
            if behind[0] > self.WAIT[0]:
                # Ahead, not behind, if the moves up to the next opening still pass by there.
                opens = np.flatnonzero(~self.closed[i][k:])
                later = self.path[i][k : k + opens[0] if len(opens) else None, 0]
                behind[0] = np.min(np.abs(later - measured[i, 0]), initial=np.inf)
            behind[5] = abs((behind[5] + 180.0) % 360.0 - 180.0)
            if closed[i] and not shut[i] and np.any(behind > self.HOLD):
                closed[i] = False  # taking hold now would turn the part back, or slide along it
                continue
            if closed[i] and np.any(behind > self.WAIT):
                continue
            if shut[i] and not closed[i]:
                continue  # turning back now would undo it
            self.at[i] += dt * self.hz
        return out + self.wander, closed

    def done(self) -> np.ndarray:
        return np.array([a >= len(p) for a, p in zip(self.at, self.path, strict=True)])


def disc(rng: np.random.Generator, radius: float) -> np.ndarray:
    """(2,) uniform on a disc."""
    r, a = radius * np.sqrt(rng.uniform()), rng.uniform(0.0, 2 * np.pi)
    return np.array([r * np.cos(a), r * np.sin(a)])


def off(rng: np.random.Generator, size: tuple[float, float]) -> np.ndarray:
    """A small random transform: normal, mm and deg, all directions."""
    c = np.r_[rng.normal(size=3) * size[0], rng.normal(size=3) * size[1]]
    return poses.from_mating(c)
