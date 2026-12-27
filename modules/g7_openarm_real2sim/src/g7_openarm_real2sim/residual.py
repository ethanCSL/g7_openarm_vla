r"""A small network that adds the contact force the simulation leaves out.

It sits inside the simulator, not behind it: at every control tick it looks at how the two parts
are to each other, how they move and how hard the arm leans on them, and answers with a wrench
between them. The simulator applies it to the moving part and its opposite to the fixed one, at
the same point, so nothing is pushed from outside.

    push  = gate(gap) * limit * tanh(network(senses))
    brake = gate(gap) * brake_limit * max(tanh(network(senses)), 0)

A push is a force like any other. A brake is how much dry friction there is more than the
simulation has, along the mating axis or about it, and only the size is the network's: which way
it acts, and that it holds with no more than it takes, is left to the simulator's solver. It has
to be: a push that is to act like friction must turn around with a motion that it stops itself,
which at 100 Hz makes a part of a few grams rattle and pushes one that is at rest.

The limits bound every channel. ``gate`` is 1 while the parts can touch and exactly 0 from
``near`` in front of that on, so whatever the network says, parts that are apart move as without
it. Nothing here knows about threads or pegs: the senses are mating coordinates (poses.mating),
the depth at which the parts meet comes from ``[residual]`` of the task file.

The senses and the wrench are along the axes of a contact frame: z the mating axis of the fixed
part, x and y fixed in the robot's base. They do not turn with the fixed part, whose turn about
the axis is an accident of how it was clamped; gravity and the arm do not turn with it either.

All arithmetic works on numpy arrays (mujoco_sim.py, one replay) and on torch tensors
(isaac/world.py, all of them) alike: ``xp`` is the one or the other module.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

CHANNELS = ("s", "x", "y", "tilt_x", "tilt_y", "turn")  # forces [N], then torques [N m]
FORCES = 3  # so many of CHANNELS are forces
AXES = (2, 0, 1, 0, 1, 2)  # of the contact frame that they are along
BRAKES = ("s", "turn")  # along the fixed mating axis [N], about it [N m]
FAR = 5.0  # senses are cut off at so many of their own units


@dataclass(frozen=True)
class ResidualSettings:
    """``[residual]`` of a task file."""

    channels: tuple[str, ...] = ()  # to push along
    limit: tuple[float, ...] = ()  # [N] of s, x, y and [N m] of the others, never exceeded
    brakes: tuple[str, ...] = ()
    brake_limit: tuple[float, ...] = ()
    touch: float = 0.0  # [mm] depth from which on the parts can touch
    near: float = 0.5  # [mm] in front of that the residual fades in
    beside: float = 3.0  # [mm] off the axis up to which they are in front of each other at all
    hidden: tuple[int, ...] = (32, 32)

    def __post_init__(self) -> None:
        for name, some, known, limit in (
            ("channels", self.channels, CHANNELS, self.limit),
            ("brakes", self.brakes, BRAKES, self.brake_limit),
        ):
            if any(c not in known for c in some) or len(set(some)) != len(some):
                raise ValueError(f"residual.{name} {some}: must be of {known}, each of them once")
            if len(limit) != len(some) or any(x <= 0 for x in limit):
                raise ValueError(f"residual: a limit above zero for each of {name} {some}")
        if not self.names:
            raise ValueError("residual: neither channels nor brakes, nothing to learn")
        if self.near <= 0 or self.beside <= 0 or not self.hidden:
            raise ValueError("residual: near and beside must be above zero, hidden not empty")

    @property
    def names(self) -> tuple[str, ...]:
        """What the network answers with, in order."""
        return (*self.channels, *(f"brake {b}" for b in self.brakes))

    @property
    def bounds(self) -> np.ndarray:
        """The largest size of each of ``names``."""
        return np.array([*self.limit, *self.brake_limit], dtype=np.float64)


def gate(xp: Any, depth: Any, sideways: Any, what: ResidualSettings) -> Any:
    """1 where the parts can touch, 0 from ``near`` [mm] on, smooth in between."""
    ahead = xp.clip(what.touch - depth, 0.0, None)
    aside = xp.clip(sideways - what.beside, 0.0, None)
    x = xp.clip(xp.sqrt(ahead**2 + aside**2) / what.near, 0.0, 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


# ---------------------------------------------------------------- the network


@dataclass
class Net:
    """tanh layers and a linear one; (inputs, outputs) matrices, applied from the right."""

    layers: list[tuple[Any, Any]]

    @classmethod
    def blank(cls, inputs: int, hidden: Sequence[int], outputs: int, seed: int = 0) -> Net:
        """Orthogonal hidden layers and an output that is zero: no residual at all."""
        rng, layers = np.random.default_rng(seed), []
        for a, b in zip([inputs, *hidden[:-1]], hidden, strict=True):
            u, _, v = np.linalg.svd(rng.normal(size=(a, b)), full_matrices=False)
            layers.append((np.sqrt(2.0) * u @ v, np.zeros(b)))
        return cls([*layers, (np.zeros((hidden[-1], outputs)), np.zeros(outputs))])

    def __call__(self, xp: Any, x: Any) -> Any:
        for w, b in self.layers[:-1]:
            x = xp.tanh(x @ w + b)
        w, b = self.layers[-1]
        return x @ w + b

    def mapped(self, f: Any) -> Net:
        return Net([(f(w), f(b)) for w, b in self.layers])


@dataclass
class Residual:
    """A trained network and what it needs to be used: the settings, the kind of coupling."""

    settings: ResidualSettings
    kind: str  # Coupling.kind
    net: Net
    about: dict[str, Any] = field(default_factory=dict)  # task, simulator, parameters, trials

    @classmethod
    def blank(cls, settings: ResidualSettings, kind: str, seed: int = 0) -> Residual:
        size = len(sense_names(kind))
        return cls(settings, kind, Net.blank(size, settings.hidden, len(settings.names), seed))

    def save(self, path: str | Path) -> None:
        arrays: dict[str, Any] = {}
        for i, (w, b) in enumerate(self.net.layers):
            arrays[f"w{i}"], arrays[f"b{i}"] = np.asarray(w), np.asarray(b)
        head = {"settings": asdict(self.settings), "kind": self.kind, "about": self.about}
        head["senses"] = sense_names(self.kind)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, head=np.array(json.dumps(head)), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> Residual:
        with np.load(path, allow_pickle=False) as f:
            head = json.loads(str(f["head"]))
            count = sum(k.startswith("w") for k in f.files)
            layers = [(f[f"w{i}"], f[f"b{i}"]) for i in range(count)]
        if head["senses"] != sense_names(head["kind"]):
            raise ValueError(f"{path}: made by another version, its senses are not the ones here")
        return cls(settings_from(head["settings"]), head["kind"], Net(layers), head["about"])


@dataclass
class Probe:
    """What the training adds to the network's output to see what a force does: (N, S, C), one
    for every ``ticks`` control ticks. A force has to stay for a while to move the parts."""

    extra: np.ndarray
    ticks: int

    def pick(self, index: np.ndarray) -> Probe:
        return Probe(self.extra[index], self.ticks)


# ---------------------------------------------------------------- in the simulator


def sense_names(kind: str) -> list[str]:
    turns = [] if kind == "free" else ["sin turn", "cos turn"]
    return [
        "depth",
        "x",
        "y",
        "tilt x",
        "tilt y",
        *turns,
        *(f"rate {c}" for c in CHANNELS),
        "way s",
        "way turn",
        *(f"pull {c}" for c in CHANNELS),
        "slip s",
        "slip turn",
    ]


UNIT = np.array([10.0, 0.2, 0.2, 0.5, 0.5])  # mm, deg: one unit of each sense
RATE = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 30.0])  # mm/s, deg/s
WAY = np.array([1.0, 3.0])  # mm/s and deg/s from which on it is moving one way
PULL = np.array([3.0, 3.0, 3.0, 2.0, 2.0, 3.0])  # mm, deg
SLIP = np.array([0.5, 1.0])


def _stack(xp: Any, columns: Sequence[Any]) -> Any:
    return xp.stack(columns, -1)


def contact_frame(xp: Any, fixed: Any) -> Any:
    """(N, 3, 3) z along the fixed mating axis; x is the base's x axis (its y axis where that is
    nearly along z) as far as it is across z."""
    z = fixed[:, :3, 2]
    use_y = xp.abs(z[:, 0]) >= 0.9
    zero, one = xp.zeros_like(z[:, 0]), xp.ones_like(z[:, 0])
    seed = _stack(xp, [xp.where(use_y, zero, one), xp.where(use_y, one, zero), zero])
    x = seed - z * (seed * z).sum(-1)[:, None]
    x = x / xp.sqrt((x * x).sum(-1))[:, None]
    return _stack(xp, [x, _cross(xp, z, x), z])


def _cross(xp: Any, a: Any, b: Any) -> Any:
    return _stack(
        xp,
        [
            a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
        ],
    )


def coordinates(xp: Any, moving: Any, fixed: Any, frame: Any) -> Any:
    """(N, 6) CHANNELS in mm and deg of the mating frames ``moving`` and ``fixed`` (N, 4, 4);
    sideways and tilt along the axes of the contact frame."""
    off = xp.einsum("nji,nj->ni", frame, moving[:, :3, 3] - fixed[:, :3, 3]) * 1e3
    axis = xp.einsum("nji,nj->ni", frame, moving[:, :3, 2])
    R = xp.einsum("nji,njk->nik", fixed[:, :3, :3], moving[:, :3, :3])
    turn = xp.arctan2(R[:, 1, 0] - R[:, 0, 1], R[:, 0, 0] + R[:, 1, 1])
    deg = 180.0 / np.pi
    tilt = [-axis[:, 1] * deg, axis[:, 0] * deg]
    return _stack(xp, [off[:, 2], off[:, 0], off[:, 1], *tilt, turn * deg])


@dataclass
class Answer:
    """For N replays, until the next control tick."""

    force: Any  # (N, 3) [N] on the moving part, base axes; the fixed part gets the opposite
    torque: Any  # (N, 3) [N m], likewise
    point: Any  # (N, 3) [m] where the force acts, on both parts
    brake: Any  # (N, 2) [N], [N m]: BRAKES, dry friction between the parts


class Acting:
    """The residual at work in N replays. Call it once per control tick."""

    def __init__(
        self,
        residual: Residual,
        xp: Any,
        lever: Any,
        hz: float,
        probe: Probe | None = None,
        convert: Any = np.asarray,
    ) -> None:
        """``lever``: Batch.lever; ``convert``: numpy array -> array of ``xp``."""
        self.xp, self.what, self.kind, self.hz = xp, residual.settings, residual.kind, hz
        self.net = residual.net.mapped(convert)
        self.lever = convert(lever)
        self.units = [convert(u) for u in (UNIT, RATE, WAY, PULL, SLIP)]
        self.bounds = convert(self.what.bounds)
        self.extra = None if probe is None else convert(probe.extra)
        self.hold = 1 if probe is None else probe.ticks
        self.columns = [CHANNELS.index(c) for c in self.what.channels]
        self.brakes = [BRAKES.index(b) for b in self.what.brakes]
        self.tick = 0
        self.log: list[tuple[Any, ...]] = []
        self.before: Any = None
        self.start: Any = None

    def senses(self, c: Any, frame: Any, q: Any, goal: Any) -> Any:
        """``c``: coordinates; ``q``, ``goal``: (N, 14) where the arms are and are told to be."""
        xp = self.xp
        unit, rate, way, pull, slip = self.units

        def by_hand(dq: Any) -> Any:
            """What turning the joints by dq does to the moving part, held still in the hand:
            (N, 6) CHANNELS in mm and deg."""
            v = xp.einsum("nij,nj->ni", self.lever, dq)
            p = xp.einsum("nji,nj->ni", frame, v[:, :3]) * 1e3
            r = xp.einsum("nji,nj->ni", frame, v[:, 3:]) * (180.0 / np.pi)
            return _stack(xp, [p[:, 2], p[:, 0], p[:, 1], r[:, 0], r[:, 1], r[:, 2]])

        if self.start is None:
            self.start, self.before = (c, q), c
        went = c - self.before
        turned = went[:, 5] - 360.0 * xp.round(went[:, 5] / 360.0)
        speed = xp.concatenate([went[:, :5], turned[:, None]], -1) * self.hz
        # Of the way since the start, what the hand did not do itself.
        moved, hand = c - self.start[0], by_hand(q - self.start[1])
        around = moved[:, 5] - hand[:, 5]
        around = around - 360.0 * xp.round(around / 360.0)
        slid = _stack(xp, [moved[:, 0] - hand[:, 0], around])
        self.before = c
        at = xp.concatenate([c[:, :1] - self.what.touch, c[:, 1:5]], -1) / unit
        angle = c[:, 5] * (np.pi / 180.0)
        turns = [] if self.kind == "free" else [_stack(xp, [xp.sin(angle), xp.cos(angle)])]
        moving_on = _stack(xp, [speed[:, 0], speed[:, 5]])
        all_of_them = xp.concatenate(
            [
                at,
                *turns,
                speed / rate,
                xp.tanh(moving_on / way),
                by_hand(goal - q) / pull,
                slid / slip,
            ],
            -1,
        )
        return xp.clip(all_of_them, -FAR, FAR)

    def __call__(self, moving: Any, fixed: Any, q: Any, goal: Any) -> Answer:
        xp = self.xp
        frame = contact_frame(xp, fixed)
        c = coordinates(xp, moving, fixed, frame)
        x = self.senses(c, frame, q, goal)
        out = self.net(xp, x)
        if self.extra is not None:
            out = out + self.extra[:, min(self.tick // self.hold, self.extra.shape[1] - 1)]
        open_ = gate(xp, c[:, 0], xp.sqrt(c[:, 1] ** 2 + c[:, 2] ** 2), self.what)
        n = len(self.columns)
        size = xp.tanh(out)
        size = xp.concatenate([size[:, :n], xp.clip(size[:, n:], 0.0, None)], -1)
        wrench = self.bounds * size * open_[:, None]
        self.log.append((x, out, open_, wrench, c))
        self.tick += 1
        force, torque = xp.zeros_like(c[:, :3]), xp.zeros_like(c[:, :3])
        for i, k in enumerate(self.columns):
            along = frame[:, :, AXES[k]] * wrench[:, i, None]
            if k < FORCES:
                force = force + along
            else:
                torque = torque + along
        brake = xp.zeros_like(c[:, :2])
        for i, k in enumerate(self.brakes):
            brake[:, k] = wrench[:, n + i]
        return Answer(force, torque, moving[:, :3, 3], brake)


@dataclass
class Trace:
    """What the residual saw and did, one row per control tick; tick k acts from sample k of the
    Motion to sample k + 1."""

    senses: np.ndarray  # (N, T, O)
    said: np.ndarray  # (N, T, C) by the network, before the bound; a probe included
    gate: np.ndarray  # (N, T)
    wrench: np.ndarray  # (N, T, C) [N], [N m]: ResidualSettings.names, brakes without a sign
    coords: np.ndarray  # (N, T, 6) [mm], [deg]

    @classmethod
    def of(cls, acting: Acting, count: int, back: Any = np.asarray) -> Trace:
        """``back``: an array of the acting's kind -> a numpy one."""
        columns = zip(*acting.log, strict=True)
        return cls(*(back(acting.xp.stack(x, 1))[:count] for x in columns))

    @classmethod
    def joined(cls, parts: Sequence[Trace]) -> Trace:
        names = ("senses", "said", "gate", "wrench", "coords")
        return cls(*(np.concatenate([getattr(p, n) for p in parts]) for n in names))


def settings_from(data: Mapping[str, Any]) -> ResidualSettings:
    known = set(ResidualSettings.__dataclass_fields__)
    if wrong := sorted(set(data) - known):
        raise ValueError(f"[residual]: unknown keys {wrong}")
    what: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
    return ResidualSettings(**what)
