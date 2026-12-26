"""Hand motions written down in the mating coordinates of the task, turned into joint angles.

A programme is a list of moves: where the part in the moving hand is to be against the fixed one,
and whether the hand is closed. Commands past what is in the way press against it, as on the
robot, whose arms are springs. The same programme can be played in the simulation (rehearsal.py)
and gives the references for recordings on the robot.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import poses
from .kinematics import ArmKinematics

SMOOTH = np.array([0.0, 0.0, 0.0, 10.0, -15.0, 6.0])  # minimum-jerk step


@dataclass(frozen=True)
class Move:
    """To these mating coordinates in ``seconds``; what is None stays as commanded before."""

    seconds: float
    s: float | None = None  # mm
    turn: float | None = None  # deg
    x: float | None = None
    y: float | None = None
    tilt_x: float | None = None
    tilt_y: float | None = None
    closed: bool = True
    # A wiggle on top that starts and ends at zero: amplitude (mm along s, deg of turn), Hz.
    wiggle_s: float = 0.0
    wiggle_turn: float = 0.0
    hz: float = 0.0


ORDER = ("s", "x", "y", "tilt_x", "tilt_y", "turn")


@dataclass
class Programme:
    hz: float
    q: np.ndarray  # (T, 7) of the moving arm
    dq: np.ndarray
    ddq: np.ndarray
    closed: np.ndarray  # (T,) bool
    coords: np.ndarray  # (T, 6) commanded mating coordinates
    free: np.ndarray  # (T,) bool, nothing can touch yet: the parts are still apart


def coordinates(
    start: Sequence[float], moves: Sequence[Move], hz: float
) -> tuple[np.ndarray, np.ndarray]:
    """(T, 6) commanded mating coordinates and (T,) whether the hand is closed."""
    now, rows, closed = np.array(start, dtype=np.float64), [], []
    for move in moves:
        n = max(round(move.seconds * hz), 1)
        x = np.arange(1, n + 1) / n
        goal = np.array(
            [now[i] if (v := getattr(move, name)) is None else v for i, name in enumerate(ORDER)]
        )
        part = now + np.outer(np.polynomial.polynomial.polyval(x, SMOOTH), goal - now)
        if move.hz > 0:
            wave = np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * move.hz * x * move.seconds)
            part[:, 0] += move.wiggle_s * wave
            part[:, 5] += move.wiggle_turn * wave
        rows.append(part)
        closed.append(np.full(n, move.closed))
        now = goal
    return np.concatenate(rows), np.concatenate(closed)


def plan(
    kin: ArmKinematics,
    hole: np.ndarray,
    in_hand: np.ndarray,
    q_near: np.ndarray,
    start: Sequence[float],
    moves: Sequence[Move],
    hz: float,
    shake: float = 0.0,
    limits: tuple[np.ndarray, np.ndarray] | None = None,
    apart: float = -0.5,
) -> Programme:
    """``hole``: the fixed mating frame in the base; ``in_hand``: the moving one in the TCP as it
    is to be grasped, at turn 0. ``shake``: seconds at the start in which the wrist waves to and
    fro, which is what the OptiTrack delay is measured from. ``apart``: s [mm] up to which the
    parts cannot touch."""
    coords, closed = coordinates(start, moves, hz)
    lead = round(shake * hz)
    q, now = np.empty((len(coords), 7)), np.array(q_near, dtype=np.float64)
    rest = np.where(np.arange(7) == 4, np.nan, q_near)  # J5 is free: it turns the part
    out = poses.inv(in_hand)
    first = coords[0].copy()
    for turn in np.linspace(0.0, first[5], max(int(abs(first[5]) / 5.0), 1) + 1):
        first[5] = turn  # there in small steps, or the arm ends up in another posture
        now = kin.ik(hole @ poses.from_mating(first) @ out, now, rounds=60, rest=rest)
    for i, c in enumerate(coords):
        now = kin.ik(hole @ poses.from_mating(c) @ out, now, rounds=4, rest=rest)
        q[i] = now
    if lead:
        t = np.arange(lead) / hz
        swing = np.sin(np.pi * t / shake) ** 2 * np.sin(2 * np.pi * 1.2 * t)
        wave = q[0] + np.outer(swing, [0.0, 0.1, 0.0, 0.1, 0.0, 0.2, 0.35])
        away = np.sin(np.pi * t / shake) ** 2 * (1 - np.cos(2 * np.pi * 1.2 * t))
        wave[:, 4] -= np.copysign(0.25, q[0, 4]) * away  # J5 may be near its limit
        q = np.concatenate([wave, q])
        closed = np.concatenate([np.full(lead, closed[0]), closed])
        coords = np.concatenate([np.repeat(coords[:1], lead, 0), coords])
    if limits is not None and (np.any(q < limits[0]) or np.any(q > limits[1])):
        worst = np.maximum(limits[0] - q.min(0), q.max(0) - limits[1])
        raise ValueError(
            f"joint {int(np.argmax(worst)) + 1} is {np.degrees(worst.max()):.1f} deg over its limit"
        )
    dq = np.gradient(q, 1.0 / hz, axis=0)
    free = np.maximum.accumulate(coords[:, 0]) < apart
    return Programme(hz, q, dq, np.gradient(dq, 1.0 / hz, axis=0), closed, coords, free)
