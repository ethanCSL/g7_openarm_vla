"""What a person does with the two parts in their own hands, seen by the pretended OptiTrack.

The recordings that calibrate a pair of parts need no robot: the nut turned on by hand, a peg
pushed in and pulled out again. `rehearsal.py hand threaded` plays one of them once.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from g7_openarm_contact import config
from g7_openarm_contact.thread import screw
from g7_openarm_optitrack import se3

from .lab import Lab

HAND_FILE = "hand.json"
WAIT_S = 1.5  # still at the beginning, as asked for
SECONDS = {"threaded": 14.0, "inserted": 15.0, "touch": 9.0}
BENCH = se3.from_rotvec([0.3, -0.5, 0.2], [0.45, 0.10, 0.25])  # the standing part, on a table
TURNS = 4.0


def begin(folder: Path, what: str) -> float:
    """Play ``what`` from now on. Returns how long it takes."""
    path = folder / HAND_FILE
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps({"play": what, "begun": time.time()}))
    partial.replace(path)
    return SECONDS[what]


class ByHand:
    def __init__(self, lab: Lab, phase: float) -> None:
        """``phase``: rad, at which the thread starts meet (world.Mating)."""
        self._lab, self._phase = lab, phase
        self._thread = config.load(lab.folder / "controller" / "contact_data.toml").thread
        self._read, self._told = 0.0, {}

    def parts(self, now: float) -> dict[str, np.ndarray]:
        """Mating frames in base_link while something is played, else nothing."""
        if time.monotonic() - self._read > 0.2:
            self._read = time.monotonic()
            try:
                self._told = json.loads((self._lab.folder / HAND_FILE).read_text())
            except (OSError, ValueError):
                self._told = {}
        what, t = self._told.get("play"), now - self._told.get("begun", -np.inf)
        if what not in SECONDS or not 0.0 <= t < SECONDS[what] + 5.0:
            return {}
        kind = self._lab.kind
        s, turn, off = getattr(self, f"_{what}")(t, float(np.clip((t - WAIT_S) / 11.0, 0, 1)))
        moving = BENCH @ screw(np.array([s]), np.array([turn]))[0]
        moving[:3, 3] += BENCH[:3, 0] * off / 1e3
        return {kind["fixed"]: BENCH, kind["moving"]: moving}

    def _threaded(self, t: float, x: float) -> tuple[float, float, float]:
        s = self._thread.nut_height + self._thread.lead * TURNS * x
        return s, self._phase + 2 * np.pi * s / self._thread.lead, 0.0

    def _inserted(self, t: float, x: float) -> tuple[float, float, float]:
        depth, free = self._lab.kind["depth"], self._lab.kind["kind"] == "free"
        turn = 1.2 * np.sin(2 * np.pi * 3 * x) if free else 0.0
        return depth * (1 - 0.9 * np.sin(4 * np.pi * x) ** 2), turn, 0.0

    def _touch(self, t: float, x: float) -> tuple[float, float, float]:
        if self._lab.kind["kind"] == "helix":
            return 0.0, self._phase + 1.0 - 2 * np.pi * 2.5 * min(max(t - 0.5, 0) / 7.0, 1.0), 0.0
        return 0.0, 0.1 * np.sin(t), 6.0 + 3.0 * np.sin(2.0 * t)
