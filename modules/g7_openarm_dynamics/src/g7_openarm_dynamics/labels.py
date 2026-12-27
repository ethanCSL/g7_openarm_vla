"""What the contact is at every sample, for any coupling, from what a simulation knows.

    apart      nothing touches
    touching   the parts press on each other and are not mated: on the rim, on the thread's start
    mated      in each other, and free to go on or not asked to
    stuck      in each other and held up: a force above ``Limits`` along the way they should go,
               and they do not

Recordings of the robot have no such force. For a thread g7_openarm_contact labels them, by how
far the hand is behind its command; recorded.py does the same for other parts.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .window import MODES, SLIPS

APART, TOUCHING, MATED, STUCK = range(len(MODES))
UNKNOWN = -1


@dataclass(frozen=True)
class Limits:
    touch_force: float = 0.3  # N, less is no contact
    touch_torque: float = 0.02  # N m
    stuck_force: float = 3.0  # N along the axis, for parts that go straight in
    stuck_torque: float = 0.15  # N m about it, for a thread
    still: float = 1.0  # mm/s
    still_turn: float = 3.0  # deg/s
    slides: float = 1.0  # mm/s of a part in the hand
    turns: float = 3.0  # deg/s
    around: float = 0.05  # s before and after a sample over which speeds are taken


def speed(x: np.ndarray, hz: float, around: float) -> np.ndarray:
    """(T, ...) slope over ``around`` seconds to either side, less at the ends."""
    k, n = max(round(around * hz), 1), len(x)
    a, b = np.clip(np.arange(n) - k, 0, n - 1), np.clip(np.arange(n) + k, 0, n - 1)
    return (x[b] - x[a]) * hz / (b - a).reshape(-1, *[1] * (x.ndim - 1))


def steady(on: np.ndarray, samples: int) -> np.ndarray:
    """Without the pieces of ``on`` shorter than ``samples``, then without such gaps."""
    out = on.copy()
    for value in (True, False):
        edges = np.flatnonzero(np.diff(np.r_[not value, out, not value].astype(int)))
        for a, b in pairwise(edges):
            if a < len(out) and out[a] == value and b - a < samples and a > 0 and b < len(out):
                out[a:b] = not value
    return out


def modes(
    pose: np.ndarray, load: np.ndarray, mated: np.ndarray, hz: float, kind: str, limits: Limits
) -> np.ndarray:
    """(T,) MODES from the coordinates (T, 6), the load (T, 6) and whether the parts are mated."""
    pressed = np.linalg.norm(load[:, :3], axis=1) > limits.touch_force
    pressed |= np.linalg.norm(load[:, 3:], axis=1) > limits.touch_torque
    pressed = steady(pressed, 3)
    v = speed(pose, hz, limits.around)
    if kind == "helix":
        held = (np.abs(load[:, 5]) > limits.stuck_torque) & (np.abs(v[:, 5]) < limits.still_turn)
    else:
        held = (np.abs(load[:, 0]) > limits.stuck_force) & (np.abs(v[:, 0]) < limits.still)
    held = steady(held & mated, round(limits.around * hz))
    out = np.where(pressed, TOUCHING, APART)
    out[mated] = MATED
    out[held] = STUCK
    return out.astype(np.int8)


def slips(in_hand: np.ndarray, closed: np.ndarray, hz: float, limits: Limits) -> np.ndarray:
    """(T, 2) whether the part turns, slides in a closed hand. ``in_hand``: (T, 6) its way in the
    hand along its own axes [mm], [deg]."""
    v = np.abs(speed(in_hand, hz, limits.around))
    out = np.column_stack([v[:, 5] > limits.turns, v[:, 0] > limits.slides])
    assert out.shape[1] == len(SLIPS)
    return (out & closed[:, None]).astype(np.int8)
