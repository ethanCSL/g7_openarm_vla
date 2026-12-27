"""Contact effects for a rehearsal that no parameter of a task file can describe.

A made-up robot that differs from the simulation only in the parameters' values says nothing
about residual.py: the identification alone would explain it. These are put into the made-up
robot only, never into the simulation that has to explain it:

drag    rubbing that is there however little the parts press on each other: dirt, a damaged or
        a self-locking thread, a press fit. ``friction`` parameters only scale with the load.
spot    the same at one place: a burr, a dent.
slow    more of both the slower it goes (Stribeck), where Coulomb friction is always the same.
snap    a latch at ``at``: holds back before it and pulls in behind it, however it moves.

They act about the axis for a helix and along it for everything else.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Unmodelled:
    drag: float = 0.0  # [N m] or [N]
    full: float = 4.0  # [mm] past the first touch from which on all of it is there
    spot: float = 0.0  # [N m] or [N]
    at: float = 0.0  # [deg] of turn (helix) or [mm] of depth
    width: float = 25.0  # [deg] or [mm]
    slow: float = 0.0  # share that comes on top at rest
    below: float = 10.0  # [deg/s] or [mm/s] at which a third of that is left
    snap: float = 0.0  # [N m] or [N] at most, ``width`` before and behind ``at``

    @classmethod
    def parse(cls, texts: Sequence[str]) -> Unmodelled:
        """["drag=0.1", ...], as on the command line."""
        known, values = {f.name for f in fields(cls)}, {}
        for text in texts:
            name, _, value = text.partition("=")
            if name not in known:
                raise ValueError(f"no such effect: {name!r}, there are {sorted(known)}")
            values[name] = float(value)
        return cls(**values)

    def rubbing(self, kind: str, past: Any, depth: Any, turn: Any, speed: Any) -> Any:
        """How much holds a moving pair back [N m] or [N]. ``past``: mm deeper than the first
        touch, ``turn`` in deg, ``speed`` in deg/s (helix) or mm/s."""
        away = self._away(kind, depth, turn)
        size = self.drag + self.spot * np.exp(-0.5 * away**2)
        size = size * (1.0 + self.slow * np.exp(-np.abs(speed) / self.below))
        return self._there(past) * size

    def pushing(self, kind: str, past: Any, depth: Any, turn: Any) -> Any:
        """What pushes the moving part on [N m] or [N], or back where it is negative."""
        away = self._away(kind, depth, turn)
        return self._there(past) * self.snap * away * np.exp(0.5 - 0.5 * away**2)

    def _away(self, kind: str, depth: Any, turn: Any) -> Any:
        """Widths behind ``at``."""
        if kind == "helix":
            return ((np.asarray(turn) - self.at + 180.0) % 360.0 - 180.0) / self.width
        return (np.asarray(depth) - self.at) / self.width

    def _there(self, past: Any) -> Any:
        return np.clip(np.asarray(past) / self.full, 0.0, 1.0)
