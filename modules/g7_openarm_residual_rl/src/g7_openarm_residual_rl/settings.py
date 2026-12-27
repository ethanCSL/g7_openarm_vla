"""A setup file (residual_rl/*.toml): one assembly task, how much the correction may do, what is
drawn for every training episode, and how the network is trained. README.md goes through it.

Six numbers in a row are always s, x, y [mm], tilt_x, tilt_y, turn [deg]: the mating coordinates
of real2sim, along and across the axis of the fixed part. Loads in the same order are N and N m.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from g7_openarm_real2sim import task as task_file
from g7_openarm_real2sim.mujoco_sim import Shape, shape_from
from g7_openarm_real2sim.task import Task

AXES = ("s", "x", "y", "tilt_x", "tilt_y", "turn")
HOLDERS = ("fixture", "hand")
Six = tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class Correction:
    """What the network may add to the frozen policy's target. 0 switches an axis off."""

    size: Six = (6.0, 6.0, 6.0, 4.0, 4.0, 25.0)  # mm, deg at most
    rate: Six = (15.0, 15.0, 15.0, 8.0, 8.0, 60.0)  # mm/s, deg/s at most
    hz: float = 50.0


@dataclass(frozen=True)
class Guard:
    """Limits on the final target, policy and correction together. The same code runs in training
    and on the robot, so the network learns to work inside them."""

    near: float = -4.0  # mm of depth from which on all of this applies
    lead: Six = (4.0, 5.0, 5.0, 4.0, 4.0, 20.0)  # target ahead of the measured hand at most
    budget: Six = (25.0, 20.0, 20.0, 2.0, 2.0, 1.5)  # N, N m the hand may push with
    free: float = 0.4  # share of the budget that makes no difference yet
    retreat: float = 0.5  # share of the lead it goes back with when far over the budget
    unload: float = 0.5  # s at most that the hand stays closed to get rid of its push first
    light: float = 0.15  # share of the budget with which it may let go
    open: float = 3.0  # times the lead while the hand is open and holds nothing
    stop: float = 2.5  # times the budget: hold still and say so
    late: float = 0.1  # s without a new target of the policy, or robot state: hold still
    lag: float = 0.04  # s, low-pass of the load estimate


@dataclass(frozen=True)
class Errors:
    """What is wrong with the frozen policy's targets and with what the robot believes. Uniform
    up to the number for ``policy``, normal with it as standard deviation for the rest."""

    policy: Six = (0.0, 4.0, 4.0, 1.5, 1.5, 0.0)  # constant over an episode; x and y: a disc
    bias: Six = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # the same in every episode, on top of ``policy``
    tied: bool = False  # both of them are counted from the nominal axis, not from the real one
    drift: float = 0.5  # mm, slow wandering of the policy's targets
    drift_time: float = 1.0  # s
    axis: tuple[float, float] = (1.0, 0.5)  # mm, deg: nominal axis against the real one
    grasp: tuple[float, float] = (0.7, 1.0)  # mm, deg: part in the hand, where pads let it be
    place: tuple[float, float] = (15.0, 2.0)  # mm, deg: where the fixed part stands


@dataclass(frozen=True)
class Goal:
    depth: float = 22.0  # mm (coupling without a thread) that counts as assembled
    turns: float = 0.0  # turns on the thread that count as assembled
    hold: float = 0.2  # s
    seconds: float = 9.0  # an episode at most
    break_load: float = 80.0  # N between the parts that end an episode as failed
    slip: tuple[float, float] = (10.0, 20.0)  # mm, deg in the hand that count as lost
    # A part that is let go of before it is on the thread falls off with this probability.
    drop: float = 0.85


@dataclass(frozen=True)
class Network:
    hidden: tuple[int, ...] = (256, 256)
    history: tuple[int, ...] = (0, 2, 5, 10, 20)  # steps of the correction ago
    # Exploration, of the rate. With 0.5 the offset wanders by mm and jams what went in before.
    log_std: float = -1.2
    contact: str = ""  # file of an M_theta whose reading the network sees too; "": without


@dataclass(frozen=True)
class Training:
    steps: int = 4_000_000  # of the correction, all robots together
    workers: int = 8
    robots: int = 8  # per worker
    dt: float = 0.002  # s, time step of the simulation; evaluation uses the task's own
    rollout: int = 64
    epochs: int = 5
    batches: int = 8
    rate: float = 3e-4
    gamma: float = 0.99
    trace: float = 0.95
    clip: float = 0.2
    entropy: float = 0.002
    grow: float = 0.3  # share of the training over which the errors grow to their full size
    progress: float = 10.0  # rewards: for getting all the way to the goal, in new bests
    success: float = 5.0
    failure: float = -5.0
    second: float = -0.4  # for every second
    centre: float = 2.0  # for coming in line, gone again when leaving it
    overload: float = -2.0  # a second at twice the budget
    effort: float = -0.2  # a second at full action
    # A second with the budget's worth of side load on a thread that holds. -1.5 did not help.
    strain: float = 0.0


@dataclass(frozen=True)
class Setup:
    name: str
    task: Task
    shape: Shape
    holder: str
    correction: Correction
    guard: Guard
    errors: Errors
    goal: Goal
    network: Network
    training: Training
    parameters: dict[str, tuple[float, float]]  # of the task file: drawn between, on its scale
    moves: list[dict[str, Any]]  # the scripted stand-in for the policy, real2sim's Move
    start: Six
    uneven: float  # log standard deviation of every joint's friction
    spin: tuple[float, float]  # deg the fixed part is turned about its axis, drawn between
    # (7,) joints of both arms with the parts in front of each other; the axis follows from them.
    pose: dict[str, tuple[float, ...]] = field(default_factory=dict)
    # real2sim's Unmodelled: contact effects of a pretended robot that the training must not know.
    beyond: dict[str, float] = field(default_factory=dict)

    @property
    def helix(self) -> bool:
        return self.task.coupling.kind == "helix"

    @property
    def size(self) -> np.ndarray:
        return np.array(self.correction.size)


def _section(cls: type, name: str, data: Mapping[str, Any]) -> Any:
    known = {f.name for f in fields(cls)}
    given = data.get(name, {})
    if wrong := sorted(set(given) - known):
        raise ValueError(f"[{name}]: unknown keys {wrong}")
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in given.items()}
    for k, v in values.items():
        default = getattr(cls, k, None)
        if isinstance(default, tuple) and name in ("correction", "guard") and len(v) != 6:
            raise ValueError(f"[{name}] {k}: six numbers, {', '.join(AXES)}")
    return cls(**values)


def load(path: str | Path, **changes: Any) -> Setup:
    """``changes``: section -> {key: value} on top of the file, as the command line gives them."""
    path = Path(path)
    with path.open("rb") as f:
        data = tomllib.load(f)
    if shared := data.pop("include", None):
        with (path.parent / shared).open("rb") as f:
            base = tomllib.load(f)
        data = {
            k: {**base.get(k, {}), **v} if isinstance(v, dict) else v
            for k, v in {**base, **data}.items()
        }
    for section, values in changes.items():
        data[section] = {**data.get(section, {}), **values}
    task = task_file.load(path.parent / data["task"])
    holder = data.get("holder", "fixture")
    if holder not in HOLDERS:
        raise ValueError(f"holder must be one of {HOLDERS}, got {holder!r}")
    known = {p.name for p in task.space.all}
    parameters = {p.name: (p.initial, p.initial) for p in task.space.all}
    for name, between in data.get("parameters", {}).items():
        if name not in known:
            raise ValueError(f"[parameters] {name}: the task file has {sorted(known)}")
        parameters[name] = (float(between[0]), float(between[1]))
    setup = Setup(
        name=data.get("name", path.stem),
        task=task,
        shape=shape_from({**task.mujoco, **data.get("shape", {})}),
        holder=holder,
        correction=_section(Correction, "correction", data),
        guard=_section(Guard, "guard", data),
        errors=_section(Errors, "errors", data),
        goal=_section(Goal, "goal", data),
        network=_section(Network, "network", data),
        training=_section(Training, "training", data),
        parameters=parameters,
        moves=list(data["moves"]),
        start=tuple(data.get("start", task.start)),  # type: ignore[arg-type]
        uneven=float(data.get("uneven", 0.2)),
        spin=tuple(data.get("spin", (0.0, 0.0))),  # type: ignore[arg-type]
        pose={k: tuple(v) for k, v in data.get("pose", {}).items()},
        beyond=dict(data.get("beyond", {})),
    )
    if setup.helix != (setup.goal.turns > 0):
        raise ValueError("[goal]: turns for a thread, depth for everything else")
    return setup


def find(name: str, folders: Sequence[Path]) -> Path:
    for folder in folders:
        if (path := Path(folder).expanduser() / name).exists():
            return path
    raise FileNotFoundError(f"{name} is in none of {[str(f) for f in folders]}")
