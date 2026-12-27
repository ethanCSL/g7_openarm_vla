"""Stage 2 by way of the simulation: read off the robot's runs where the parts really are and how
the policy misses there. The taught axis is moved and what the policy misses by every time is taken
off its targets, which costs nothing. With the rest of its misses in [errors] stage 1 can go on for
a while in the simulation that was corrected.

    robot's runs -- aims_of --> axis, miss and spread of the policy -- go_on --> actor, if better

The robot's minutes are spent on a handful of numbers, not on what a network has to learn. What
is wrong with the contact itself is real2sim's matter: its results go into [parameters].
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from g7_openarm_real2sim import poses

from .env import Draw, Session, reach_of
from .finetune import Episode
from .observe import NOW
from .settings import Setup

SCALE = np.array([10.0, 5.0, 5.0, 4.0, 4.0])  # of the measured pose in observe.py
PUSHED = np.array([0.4, 0.4, 0.3, 0.3])  # mm, deg: a part that is in still leans to one side
AIMED = np.array([0.2, 0.2, 0.2, 0.2])  # mm, deg: no better than this from any number of runs
JUDGED = 300  # episodes that decide between the old network and the new one
ENOUGH = 3  # successful runs from which on they say where the fixed part really is
AXES = ("y mm", "z mm", "a deg", "b deg")


@dataclass
class Aims:
    """All (4,): y, z in mm, a, b in deg, in the coordinates of the taught axis."""

    runs: int
    aim: np.ndarray  # where the policy wants the part to go in, mean over the runs
    spread: np.ndarray  # standard deviation from run to run
    holes: int  # runs that ended with the parts together
    hole: np.ndarray  # how far the taught axis is off
    unsure: np.ndarray  # and how sure that is, as a standard deviation
    miss: np.ndarray  # by how much the policy misses the real hole on average

    def lines(self) -> list[str]:
        out = [f"{self.runs} runs, {self.holes} of them successful"]
        for k, name in enumerate(AXES):
            out.append(
                f"  {name:6s} policy aims {self.aim[k]:+5.1f} +- {self.spread[k]:4.1f}   hole at "
                f"{self.hole[k]:+5.1f} +- {self.unsure[k]:4.1f}   so it misses by "
                f"{self.miss[k]:+5.1f}"
            )
        return out


def _measured(seen: np.ndarray) -> np.ndarray:
    return np.asarray(seen[:, NOW : NOW + 5] * SCALE)


def _seen_from(moved: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """(T, 5) coordinates in an axis, in the axis that it was moved from."""
    whole = poses.from_mating(np.c_[coords, np.zeros(len(coords))])
    return np.asarray(poses.mating(moved @ whole)[:, :5])


def aims_of(
    setup: Setup,
    episodes: Sequence[Episode],
    moves: Sequence[np.ndarray] | None = None,
    misses: Sequence[np.ndarray] | None = None,
    times: int = 1,
) -> Aims:
    """Only what the robot itself measures is used, no OptiTrack. ``moves``: (4, 4) for every
    episode, by how much its axis was not the one that the answer is to be in; ``misses``: (6,)
    what was taken off the policy's targets then; ``times``: of how many teachings the axis is
    the mean."""
    lead = 2.0 * np.array(setup.guard.lead)[:5]
    aims, holes = [], []
    for k, e in enumerate(episodes):
        part = _measured(e.seen)
        policy = part + e.seen[:, 6:11] * lead  # observe.py's lead, clipped at three leads
        if misses is not None:
            policy = policy + misses[k][:5]
        if moves is not None:
            part, policy = (_seen_from(moves[k], x) for x in (part, policy))
        before = (part[:, 0] > setup.guard.near) & (part[:, 0] < 1.0)
        rows = np.flatnonzero(before)[:50]  # the first second: nothing has pushed it yet
        if len(rows) >= 5:
            aims.append(np.median(policy[rows, 1:], axis=0))
        if e.outcome == "success":
            holes.append(np.median(part[-10:, 1:], axis=0))
    if len(aims) < 2:
        raise ValueError("at least two runs have to come near the fixed part")
    aim, spread = np.mean(aims, axis=0), np.std(aims, axis=0, ddof=1)
    # The axis was taught to within ``taught``, the policy misses the hole by about ``policy``:
    # aim = hole + miss, and the successful runs saw the hole itself. Together the likeliest.
    taught = np.repeat(np.array(setup.errors.axis), 2) / np.sqrt(times)
    e = np.array(setup.errors.policy)
    # A disc of radius r has r / 2 as standard deviation, a range of +- m has m / sqrt(3).
    policy_sd = np.maximum(np.r_[e[1:3] / 2.0, e[3:5] / np.sqrt(3.0)], 1e-3)
    from_aim = 1.0 / (spread**2 / len(aims) + AIMED**2)
    from_hole, seen_at = np.zeros(4), np.zeros(4)
    if len(holes) >= ENOUGH:
        from_hole = 1.0 / (np.var(holes, axis=0, ddof=1) / len(holes) + PUSHED**2)
        seen_at = np.mean(holes, axis=0)
    hole, miss, unsure = np.zeros(4), np.zeros(4), np.zeros(4)
    for k in range(4):
        sure = np.full((2, 2), from_aim[k])
        sure += np.diag([1.0 / taught[k] ** 2 + from_hole[k], 1.0 / policy_sd[k] ** 2])
        about = np.array([from_hole[k] * seen_at[k] + from_aim[k] * aim[k], from_aim[k] * aim[k]])
        hole[k], miss[k] = np.linalg.solve(sure, about)
        unsure[k] = np.sqrt(np.linalg.inv(sure)[0, 0])
    return Aims(len(aims), aim, spread, len(holes), hole, unsure, miss)


def by_itself(setup: Setup, count: int = 400) -> np.ndarray:
    """(4,) variance that the aims have without anything being wrong with the policy: the part
    sits in the hand a little differently every time, and the policy's targets wander."""
    e = replace(setup.errors, policy=(0.0,) * 6, bias=(0.0,) * 6, axis=(0.0, 0.0))
    held = poses.from_mating([setup.task.held_at, 0, 0, 0, 0, 0])
    grasps = np.stack([Draw.of(replace(setup, errors=e), k).grasp for k in range(count)])
    aims = poses.mating(poses.inv(held @ grasps) @ held)[:, 1:5]
    wander = e.drift * np.array([1.0, 1.0, 0.3, 0.3])
    return np.asarray(np.var(aims, axis=0) + 0.5 * wander**2)


def known_then(log: Path, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """From ``axis`` to the one that a log of node.py was written with, and what was taken off the
    policy's targets then."""
    with np.load(log) as data:
        about = json.loads(str(data["about"]))
    then = poses.from_pose(np.array(about["axis_pose"]))
    return np.asarray(poses.inv(axis) @ then), np.array(about["miss"])


def errors_of(setup: Setup, aims: Aims) -> dict[str, Any]:
    """[errors] once the axis was moved by ``aims.hole`` and ``aims.miss`` is taken off. Few runs
    show too little of the spread, so it is taken one standard error larger, and never wider than
    stage 1 had it.

    What was measured is where the policy aims in the axis, not where it misses the hole: an error
    left in the axis is in both. Hence ``tied``. Otherwise the network takes the policy and the
    axis for two witnesses that agree, and is sure of the wrong place. The doubt about the axis
    stays stage 1's: with a smaller one the network minds what is left of the error too much."""
    few = 1.0 + np.sqrt(2.0 / (aims.runs - 1))
    var = aims.spread**2 * few - by_itself(setup)
    # y and z are one disc, a and b one range: together they are known better.
    beside, tilt = (np.sqrt(max(float(np.mean(v)), 0.0)) for v in (var[:2], var[2:]))
    most, least = np.array(setup.errors.policy), (0.5, 0.2)
    r = float(np.clip(2.0 * beside, least[0], most[1]))
    m = float(np.clip(np.sqrt(3.0) * tilt, least[1], most[3]))
    return {"policy": [0.0, *(round(x, 2) for x in (r, r, m, m)), 0.0], "tied": True}


def miss_of(aims: Aims) -> np.ndarray:
    """(6,) for Observer.miss, in the coordinates of the axis that ``better_axis`` gives."""
    return np.r_[0.0, aims.miss, 0.0]


def better_axis(axis: np.ndarray, aims: Aims) -> np.ndarray:
    """The taught axis moved to where the hole most likely is."""
    return np.asarray(axis @ poses.from_mating(np.r_[0.0, aims.hole, 0.0]))


def go_on(
    setup: Setup,
    errors: dict[str, Any],
    start: Path,
    out: Path,
    folders: Sequence[Path],
    steps: int = 1_000_000,
    seed: int = 0,
    say: Callable[[str], None] = print,
) -> Path:
    """Stage 1 from ``start`` on, in the simulation with the policy's errors as they were seen.
    ``start`` again, unless the new network is clearly better there. Going on for its own sake
    does harm: it changes what the network does without making it do more."""
    from . import ppo

    seen: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in errors.items()}
    known = replace(
        setup,
        errors=replace(setup.errors, **seen),
        # Smaller steps than from nothing: most of it is right already.
        training=replace(setup.training, steps=steps, rate=setup.training.rate * 2.0 / 3.0),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "errors.json").write_text(json.dumps(errors, indent=1), encoding="utf-8")
    new = ppo.train(known, out, folders, seed, start=start)
    before, after, p = compared(known, start, new, folders, JUDGED, 80_000 + seed)
    say(f"in the corrected simulation {before:.0%} before, {after:.0%} after, p = {p:.2g}")
    if after > before and p < 0.05:
        return new
    say("that is not clearly better: the old network stays")
    return start


def compared(
    setup: Setup, old: Path, new: Path, folders: Sequence[Path], runs: int, seed: int
) -> tuple[float, float, float]:
    """Success of both networks in the same episodes, and McNemar's p."""
    from .evaluate import paired
    from .fleet import Fleet
    from .network import load

    fleet = Fleet(setup, setup.training.workers, 8, folders, seed=seed)
    draws = reach_of(setup, folders).draws(runs, seed)
    solved = [
        [bool(r["success"]) for r in fleet.play(draws, load(path)[0].brain(setup.size > 0))]
        for path in (old, new)
    ]
    fleet.close()
    return float(np.mean(solved[0])), float(np.mean(solved[1])), paired(*solved)


def pretend(
    setup: Setup,
    robot: Setup,
    start: Path,
    folders: Sequence[Path],
    out: Path,
    rounds: Sequence[float] = (5.0, 15.0),
    steps: int = 1_000_000,
    between: float = 15.0,
    judged: int = 64,
    workers: int = 3,
    seed: int = 0,
    say: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """This way of stage 2 on a simulated robot, counted like finetune.pretend. ``rounds``: robot
    minutes after which the axis is moved, the policy's miss is taken off its targets, and with
    ``steps`` the simulation is corrected and stage 1 goes on."""
    from .fleet import Fleet
    from .network import load

    hidden = replace(robot, shape=replace(robot.shape, dt=setup.training.dt))
    session = Session.of(reach_of(hidden, folders), seed)
    taught = session.axis
    rows: list[dict[str, Any]] = []
    out.mkdir(parents=True, exist_ok=True)
    runs: list[Episode] = []
    moves: list[np.ndarray] = []  # how the axis was moved before each of the runs
    misses: list[np.ndarray] = []  # and what was taken off the policy's targets
    clock, net, moved, began = 0.0, start, np.eye(4), time.time()

    def judge(what: str) -> None:
        fleet = Fleet(hidden, workers, 8, folders, seed=seed)
        reports = fleet.play(session.draws(judged, 40_000), load(net)[0].brain(setup.size > 0))
        fleet.close()
        rows.append(
            {
                "minutes": round(clock / 60, 1),
                "episodes": len(runs),
                "what": what,
                "success": float(np.mean([r["success"] for r in reports])),
                "mated": float(np.mean([r["mated"] for r in reports])),
                "peak": float(np.median([r["peak"][0] for r in reports])),
                "computing": round((time.time() - began) / 60, 1),
            }
        )
        say(json.dumps(rows[-1]))
        (out / "adapt.json").write_text(json.dumps(rows))

    judge("stage 1")
    for k, until in enumerate(rounds):
        fleet = Fleet(hidden, workers, 8, folders, seed=seed)
        brain = load(net)[0].brain(setup.size > 0)
        brain.noise = 0.0 * brain.noise  # nothing here needs exploration
        most = int((until * 60 - clock) / between) + 1
        draws = session.draws(max(most, 1), 600_000 + 10_000 * seed + 1000 * k)
        while clock < until * 60 and draws:
            episode = fleet.rollouts([draws.pop(0)], brain)[0]
            runs.append(episode)
            moves.append(moved)
            misses.append(session.miss)
            clock += len(episode.action) / setup.correction.hz + between
        fleet.close()
        aims = aims_of(setup, runs, moves, misses)
        errors = errors_of(setup, aims)
        say("\n".join([*aims.lines(), json.dumps(errors)]))
        moved = better_axis(np.eye(4), aims)
        session.axis, session.miss = taught @ moved, miss_of(aims)
        judge("axis moved, miss taken off")
        if steps:
            net = go_on(setup, errors, net, out / f"round{k + 1}", folders, steps, seed)
            judge("trained on")
    return rows
