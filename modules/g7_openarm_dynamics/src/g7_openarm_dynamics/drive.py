"""How the arm of the distillation's simulation is told to move.

The motions are the task file's own and random ones around the place where the parts meet, with a
correction on top like the one a residual policy adds. They reach the motors in one of two ways,
because what a contact feels like depends on it:

    joints   the hand's path becomes joint angles, which are the commands: a spring against what
             is in the way
    body     the whole-body controller steers the measured hand to the path and the lowlevel
             integrates what it asks for, so against an obstacle the push grows with time, up to
             where the lowlevel holds back (reference_generator.py)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from g7_openarm_real2sim import poses
from g7_openarm_real2sim.kinematics import ArmKinematics
from g7_openarm_real2sim.programme import Move, coordinates
from g7_openarm_real2sim.rehearsal import JOINT_MAX, JOINT_MIN, SCRIPTS
from g7_openarm_real2sim.task import Task

# ik_solver.py: weights against joint speed, for the position and the orientation part.
AGAINST_POS = np.array([0.03, 0.03, 0.05, 0.03, 0.30, 0.50, 0.80])
AGAINST_ORI = np.array([0.80, 0.50, 0.30, 0.40, 0.05, 0.03, 0.03])
# reference_generator.py
JERK = np.array([100.0, 100.0, 150.0, 150.0, 300.0, 300.0, 300.0])
ACCEL = np.array([10.0, 10.0, 15.0, 15.0, 30.0, 30.0, 30.0])
SPEED = np.array([6.0, 5.0, 2.5, 2.5, 7.0, 4.5, 7.0])
FILTER = 25.0  # rad/s
TURNS = 88.0  # deg to either side that J5 can turn a nut


@dataclass(frozen=True)
class Correction:
    """What a policy may add to the path: s, x, y, tilt x, tilt y, turn."""

    size: tuple[float, ...] = (6.0, 6.0, 6.0, 4.0, 4.0, 25.0)  # mm, deg
    rate: tuple[float, ...] = (25.0, 25.0, 25.0, 15.0, 15.0, 60.0)  # mm/s, deg/s
    every: float = 0.02  # s
    without: float = 0.15  # share of the trials that have none

    def draw(self, rng: np.random.Generator, ticks: int, hz: float) -> np.ndarray:
        """(T, 6): new goals at random times, gone to at a random part of the full rate."""
        out = np.zeros((ticks, 6))
        if rng.random() < self.without:
            return out
        size, rate = np.array(self.size), np.array(self.rate)
        size = size * rng.uniform(0.1, 1.0) * rng.uniform(0.2, 1.0, 6)
        step = max(round(self.every * hz), 1)
        # Not in the first moments: a trial begins with the parts where they were put.
        now, goal, until, speed = np.zeros(6), np.zeros(6), round(0.2 * hz), rate
        for k in range(0, ticks, step):
            if k >= until:
                goal = rng.uniform(-size, size) * (rng.random(6) < 0.6)
                speed = rate * rng.uniform(0.1, 1.0)
                until = k + round(rng.uniform(0.06, 0.8) * hz)
            now = now + np.clip(goal - now, -speed * self.every, speed * self.every)
            out[k : k + step] = now
        return out


def approach(
    rng: np.random.Generator, start: Sequence[float], turns: float
) -> tuple[Move, list[float]]:
    """The hand brings its part to ``start`` from somewhere else, as fast as it does through free
    air: the first move, and where it begins."""
    far, round_ = rng.uniform(20.0, 150.0), rng.uniform(0.0, 2.0 * np.pi)
    way = np.array([-rng.uniform(0.0, 60.0), far * np.cos(round_), far * np.sin(round_)])
    begin = np.array(start, dtype=float)
    begin[:3] += way
    begin[3:5] += rng.normal(0.0, 6.0, 2)
    begin[5] += rng.normal(0.0, turns)
    seconds = 1.875 * float(np.linalg.norm(way)) / rng.uniform(80.0, 700.0)  # from the peak speed
    names = ("s", "x", "y", "tilt_x", "tilt_y", "turn")
    goal: dict[str, Any] = {name: float(v) for name, v in zip(names, start, strict=True)}
    return Move(float(np.clip(seconds, 0.25, 2.5)), **goal), begin.tolist()


def straight(rng: np.random.Generator, seconds: float) -> list[Move]:
    """Random motions for parts that go straight into each other."""
    # The rest in front of the hole is what the slow correction of the lowlevel needs to take out
    # the joints' friction, see rehearsal.Host.
    out = [Move(rng.uniform(0.4, 0.8), s=rng.uniform(-2.0, -0.7)), Move(rng.uniform(0.3, 1.2))]
    side = rng.uniform(0.2, 1.5)
    while sum(m.seconds for m in out) < seconds:
        kind = rng.choice(["in", "out", "push", "side", "wave", "twist", "rest"], p=PLAY)
        t = rng.uniform(0.25, 1.6)
        across: dict[str, Any] = {k: float(rng.normal(0.0, side)) for k in ("x", "y")}
        tilted: dict[str, Any] = {
            k: float(rng.normal(0.0, 0.7 * side)) for k in ("tilt_x", "tilt_y")
        }
        if kind == "in":
            out.append(Move(t, s=rng.uniform(2.0, 14.0), **across, **tilted))
        elif kind == "out":
            out.append(Move(t, s=rng.uniform(-3.0, 3.0)))
        elif kind == "push":
            out.append(Move(0.3 * t, s=rng.uniform(6.0, 20.0)))
        elif kind == "side":
            out.append(Move(0.5 * t, **across, **tilted))
        elif kind == "wave":
            out.append(
                Move(
                    t,
                    wiggle_s=rng.uniform(0.0, 3.0),
                    wiggle_turn=rng.uniform(0.0, 12.0),
                    hz=rng.uniform(1.0, 4.0),
                )
            )
        elif kind == "twist":
            out.append(Move(0.6 * t, turn=rng.uniform(-25.0, 25.0)))
        else:
            out.append(Move(0.4 * t))
    return out


PLAY = [0.27, 0.12, 0.12, 0.17, 0.12, 0.08, 0.12]


def turning(
    rng: np.random.Generator, seconds: float, lead: float, start: Sequence[float]
) -> list[Move]:
    """Random motions for a nut and a bolt: on, back, stopped, pressed and pulled, let go and taken
    again. ``start``: the coordinates it begins at, in front of the thread or on it."""
    out: list[Move] = []
    per_deg, s, turn = lead / 360.0, start[0], start[5]
    if s < 0:
        script = SCRIPTS["probe" if rng.random() < 0.5 else "assembly"](rng)
        for move in script:  # up to where it is on, and then something else
            out.append(move)
            s = move.s if move.s is not None else s
            turn = move.turn if move.turn is not None else turn
            if turn > 0 and rng.random() < 0.4:
                break
    depth = s
    while sum(m.seconds for m in out) < seconds:
        kind = rng.choice(list(TURNS_OF), p=list(TURNS_OF.values()))
        t = rng.uniform(0.3, 1.4)
        if kind == "turn":
            goal = rng.uniform(-80.0, 85.0)
            depth, turn = depth + per_deg * (goal - turn), goal
            out.append(
                Move(max(t, abs(goal - turn) / 140.0), s=depth + rng.normal(0.0, 2.0), turn=goal)
            )
        elif kind == "press":
            out.append(Move(0.5 * t, s=depth + rng.uniform(-8.0, 8.0)))
        elif kind == "side":
            some: dict[str, Any] = {
                k: float(rng.normal(0.0, 1.0)) for k in ("x", "y", "tilt_x", "tilt_y")
            }
            out.append(Move(0.5 * t, **some))
        elif kind == "wave":
            wave: dict[str, Any] = {
                "wiggle_s": rng.uniform(0, 2.0),
                "wiggle_turn": rng.uniform(0, 14.0),
            }
            out.append(Move(t, **wave, hz=rng.uniform(1.0, 3.5)))
        elif kind == "again":  # the nut stays, the hand goes round it and takes hold once more
            turn = float(np.clip(turn - 60.0 * rng.integers(-2, 3), -80.0, 80.0))
            out += [
                Move(0.35, s=depth, closed=False),
                Move(rng.uniform(0.6, 1.2), turn=turn, closed=False),
                Move(rng.uniform(0.3, 0.5)),
            ]
        else:
            out.append(Move(0.4 * t))
    return out


TURNS_OF = {"turn": 0.38, "press": 0.17, "side": 0.13, "wave": 0.13, "again": 0.1, "rest": 0.09}


def script(
    task: Task, rng: np.random.Generator, seconds: float, approached: float = 0.0
) -> tuple[list[Move], list[float]]:
    """The moves of one trial and the coordinates they begin at. ``approached``: share of those with
    the parts apart that begin further away."""
    moves, start = _script(task, rng, seconds)
    if start[0] < 0 and rng.random() < approached:
        turns = 3.0 if task.coupling.kind == "helix" else 8.0
        first, start = approach(rng, start, turns)
        moves = [first, Move(rng.uniform(0.1, 0.5)), *moves]
    return moves, start


def _script(task: Task, rng: np.random.Generator, seconds: float) -> tuple[list[Move], list[float]]:
    start = list(task.start)
    names = list(task.motions) or list(SCRIPTS)
    if rng.random() < 0.25:
        name = names[rng.integers(len(names))]
        if name not in task.motions:
            return SCRIPTS[name](rng), start
        return [Move(**_drawn(move, rng)) for move in task.motions[name]], start
    if task.coupling.kind == "helix":
        c = task.coupling
        if rng.random() < 0.5:  # on the thread already
            start[5] = rng.uniform(-75.0, 75.0)
            start[0] = c.phase + c.lead / 360.0 * start[5] + c.pitch * int(rng.integers(2, 7))
        return turning(rng, seconds, c.lead, start), start
    start[0] = rng.uniform(-6.0, -1.0)
    return straight(rng, seconds), start


@dataclass(frozen=True)
class Holder:
    """Where the other hand usually holds the fixed part."""

    kin: ArmKinematics
    q: np.ndarray  # (7,) with the moving arm at the working posture
    fixed_in_hand: np.ndarray  # (4, 4) that goes with it
    wander: Correction = Correction(
        size=(4.0, 4.0, 4.0, 2.0, 2.0, 2.0), rate=(15.0, 15.0, 15.0, 8.0, 8.0, 8.0), without=0.6
    )

    def draw(
        self, hole: np.ndarray, rng: np.random.Generator, ticks: int, hz: float
    ) -> Holding | None:
        """Holding the fixed part at ``hole`` [base]; None if this arm cannot."""
        off = [rng.normal(0.0, 3.0), 0, 0, *rng.normal(0.0, 1.5, 2), rng.normal(0.0, 4.0)]
        held = self.fixed_in_hand @ poses.from_mating(off)
        goal = hole @ poses.inv(held)
        try:
            q = self.kin.ik(goal, self.q, rounds=60, rest=self.q)
        except ValueError:
            return None
        if np.any(q < JOINT_MIN + 0.03) or np.any(q > JOINT_MAX - 0.03):
            return None
        about = poses.inv(held)
        way = self.wander.draw(rng, ticks, hz)
        goals = hole @ np.stack([poses.from_mating(w) for w in way]) @ about
        return Holding(q, held, goals, bool(rng.random() < 0.6))


@dataclass
class Path:
    """Where the moving part is to be, tick by tick, and the angles for the way ``joints``."""

    hz: float
    coords: np.ndarray  # (T, 6)
    closed: np.ndarray  # (T,)
    apart: np.ndarray  # (T,) nothing can touch yet
    way: str
    hole: np.ndarray  # (4, 4) the fixed mating frame in the base
    in_hand: np.ndarray  # (4, 4) the moving one in the TCP as the hand believes it to be
    q: np.ndarray  # (T, 7) angles that go through it
    rest: np.ndarray  # (7,) posture to stay near
    other: Holding | None = None  # the other arm, when its hand has the fixed part


@dataclass
class Holding:
    """The arm that holds the fixed part, for one trial."""

    q: np.ndarray  # (7,) angles it begins at
    fixed_in_hand: np.ndarray  # (4, 4)
    goal: np.ndarray  # (T, 4, 4) of its TCP
    followed: bool  # the moving hand goes by where this hand is measured to be, not by the plan


def draw(
    task: Task,
    kin: ArmKinematics,
    rng: np.random.Generator,
    work: np.ndarray,
    seconds: float,
    correction: Correction,
    ways: Mapping[str, float],
    spread: float = 0.2,
    hz: float = 100.0,
    holder: Holder | None = None,
    approached: float = 0.0,
) -> Path:
    """One trial. ``work``: arm angles near which it happens, ``spread`` [rad] around them."""
    way = str(rng.choice(sorted(ways), p=[ways[k] for k in sorted(ways)]))
    wide = np.full(7, spread)
    if task.coupling.kind == "helix":  # turning a nut takes all that J5 has
        wide[4] = 0.0
        correction = replace(correction, size=(*correction.size[:5], 0.0))
    for _ in range(20):
        near = np.clip(work + rng.uniform(-wide, wide), JOINT_MIN + 0.1, JOINT_MAX - 0.1)
        in_hand = poses.from_mating([task.held_at + rng.uniform(-8.0, 8.0), 0, 0, 0, 0, 0])
        hole = kin.fk(near) @ in_hand
        moves, start = script(task, rng, seconds, approached)
        coords, closed = coordinates(start, moves, hz)
        apart = np.maximum.accumulate(coords[:, 0]) < -0.5
        coords = coords + correction.draw(rng, len(coords), hz)
        if task.coupling.kind == "helix":
            coords[:, 5] = np.clip(coords[:, 5], -TURNS, TURNS)
        if way == "joints":  # nothing in between smooths the steps of the correction
            coords = _smooth(coords, round(0.08 * hz))
        try:  # the way ``body`` finds its own angles, only its limits are looked at here
            q, rest = _angles(kin, hole, in_hand, near, coords, 2 if way == "joints" else 20)
        except ValueError:
            continue
        other = None if holder is None else holder.draw(hole, rng, len(coords), hz)
        if holder is None or other is not None:
            return Path(hz, coords, closed, apart, way, hole, in_hand, q, rest, other)
    raise ValueError("no motion around this posture stays within the joints' limits")


def _smooth(x: np.ndarray, samples: int) -> np.ndarray:
    window = np.hanning(samples + 2)[1:-1]
    window /= window.sum()
    wide = np.concatenate([np.repeat(x[:1], samples, 0), x, np.repeat(x[-1:], samples, 0)])
    out = np.stack([np.convolve(c, window, "same") for c in wide.T], axis=1)
    return out[samples:-samples]


def _angles(
    kin: ArmKinematics,
    hole: np.ndarray,
    in_hand: np.ndarray,
    near: np.ndarray,
    coords: np.ndarray,
    every: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Joint angles for every tick, worked out at each ``every``th and in line between."""
    rest = np.where(np.arange(7) == 4, np.nan, near)  # J5 is free: it turns the part
    out, now, found = poses.inv(in_hand), near.copy(), []
    first = coords[0].copy()
    for turn in np.linspace(0.0, first[5], max(int(abs(first[5]) / 5.0), 1) + 1):
        first[5] = turn
        now = kin.ik(hole @ poses.from_mating(first) @ out, now, rounds=40, rest=rest)
    at = np.unique(np.r_[np.arange(0, len(coords), every), len(coords) - 1])
    before = coords[0]
    for i in at:
        step = np.abs(coords[i] - before)
        rounds = 2 + every // 5 + int(step[5]) + int(step[:3].max() / 4.0)
        now = kin.ik(hole @ poses.from_mating(coords[i]) @ out, now, rounds=rounds, rest=rest)
        before = coords[i]
        if np.any(now < JOINT_MIN) or np.any(now > JOINT_MAX):
            raise ValueError("beyond the joints' limits")
        found.append(now)
    ticks = np.arange(len(coords))
    q = np.stack([np.interp(ticks, at, c) for c in np.array(found).T], axis=1)
    return q, near


class Body:
    """The whole-body controller and the reference generator for one arm, while the QP of either
    has nothing to say: far from joint limits and within the motors' torque."""

    def __init__(self, kin: ArmKinematics, q: np.ndarray, hz: float) -> None:
        self.kin, self.dt = kin, 1.0 / hz
        self.q, self.dq, self.ddq = q.copy(), np.zeros(7), np.zeros(7)

    def ask(self, q: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """(7,) joint speeds that bring the measured hand to ``goal`` (4, 4)."""
        T, axes, points = self.kin._walk(q[None])
        at = T[0, :3, 3]
        J = np.column_stack(
            [np.r_[np.cross(a[0], at - p[0]), a[0]] for a, p in zip(axes, points, strict=True)]
        )
        off = _within(goal[:3, 3] - at, 0.08)
        turn = poses.rotvec(goal[:3, :3] @ T[0, :3, :3].T)
        angle = np.linalg.norm(turn)
        half = _within(turn * (np.sin(angle / 2) / angle if angle > 1e-9 else 0.5), 0.1)
        Jp, Jw = J[:3], J[3:]
        PP = Jp.T @ Jp
        A = 2.0 * PP + np.diag(AGAINST_POS + 1e-4)
        B = 0.1 * Jw.T @ Jw + np.diag(AGAINST_ORI + 1e-4) + 4000.0 * PP
        return np.linalg.solve(A, 20.0 * Jp.T @ off) + np.linalg.solve(B, 2.0 * Jw.T @ half)

    def step(self, q: np.ndarray, wanted: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The references q, dq, ddq for the motors' springs, one tick on."""
        error = self.q - q
        back = np.clip((np.abs(error) - 0.05) / 0.10, 0.0, 1.0)
        goal = np.clip((1.0 - back) * wanted - 2.0 * back * error, -SPEED, SPEED)
        jerk = np.clip(FILTER**2 * (goal - self.dq) - 2.0 * FILTER * self.ddq, -JERK, JERK)
        ddq = np.clip(self.ddq + jerk * self.dt, -ACCEL, ACCEL)
        dq = np.clip(self.dq + 0.5 * (self.ddq + ddq) * self.dt, -SPEED, SPEED)
        self.q = np.clip(self.q + 0.5 * (self.dq + dq) * self.dt, JOINT_MIN, JOINT_MAX)
        self.dq, self.ddq = dq, ddq
        return self.q, self.dq, self.ddq


def _within(x: np.ndarray, limit: float) -> np.ndarray:
    size = float(np.linalg.norm(x))
    return x if size <= limit else x * (limit / size)


def _drawn(move: Mapping[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """A move of a task file, a number where it gives a range."""
    return {k: rng.uniform(*v) if isinstance(v, list) else v for k, v in move.items()}
