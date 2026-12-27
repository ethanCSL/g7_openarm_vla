"""A task file (real2sim/*.toml): the parts, how they mate, what is compared, what is searched.

Everything that belongs to one assembly task is in that file. The nut on its bolt, a peg in a
hole and a keyed connector differ in their part models, in ``[coupling]`` and in the parameter
list, and in nothing else.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from . import poses
from .params import Parameter, ParameterSpace
from .residual import ResidualSettings, settings_from

HANDS = ("left", "right")
COUPLINGS = ("helix", "keyed", "free")
CHANNELS = ("s", "x", "y", "tilt_x", "tilt_y", "turn")  # poses.mating, mm and deg
SOURCES = ("mating", "grasp", "joints")


@dataclass(frozen=True)
class Part:
    """A part model. Its mating frame has z along the way the moving part goes: out of the
    moving part's leading face, and into the fixed part."""

    usd: str  # below the asset folder
    mating_point: tuple[float, float, float] = (0.0, 0.0, 0.0)  # [m] in the model's frame
    mating_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    fold: int = 0  # flats the pads can close on, evenly around the mating axis; 0: round
    flat_angle: float = 0.0  # [deg] from the mating frame's x axis to the normal of a flat
    finger_at: float = 0.0  # [m] finger joint position at which the pads touch the part
    # [m] how far the model's mating point is ahead of the recorded frame's origin, along the
    # axis. The calibration of the marked frames only fixes where the two parts are against each
    # other, not where the frames sit along the real parts: measure it once per marker mounting.
    # Of the moving part; a recording that has "mark_offset_mm" in its info goes first.
    mark_offset: float = 0.0

    @property
    def mating_frame(self) -> np.ndarray:
        return poses.frame(self.mating_axis, self.mating_point)


@dataclass(frozen=True)
class Coupling:
    """How turn and depth go together once the parts are mated.

    helix   a thread: s - lead / 360 turn is the same number, modulo the pitch
    keyed   the parts fit in one orientation only, turn = 0 of both mating frames
    free    turning does not matter (a round peg)
    """

    kind: str
    lead: float = 0.0  # [mm] per turn
    pitch: float = 0.0  # [mm]
    phase: float = 0.0  # [mm] s - lead / 360 turn of the part models when mated
    mated_modes: tuple[int, ...] = ()  # contact modes of the recording that mean "mated"
    mated_depth: float = 0.0  # [mm] without contact modes: deeper than this is mated

    def __post_init__(self) -> None:
        if self.kind not in COUPLINGS:
            raise ValueError(f"coupling.kind must be one of {COUPLINGS}, got {self.kind!r}")
        if self.kind == "helix" and (self.lead == 0 or self.pitch <= 0):
            raise ValueError("coupling: a helix needs its lead and pitch")

    def on_helix(self, turn: float, near: float) -> float:
        """[mm] Where the thread is at ``turn`` deg; of its pitches the one nearest to ``near``."""
        depth = self.phase + self.lead * turn / 360.0
        return depth + self.pitch * round((near - depth) / self.pitch)


@dataclass(frozen=True)
class Robot:
    package: str  # folder with g7_robot.py, below the asset folder
    urdf: str
    hands: dict[str, str]  # hand -> URDF link of its TCP
    pads: dict[str, tuple[str, ...]]  # hand -> bodies whose surface touches the part
    fingers: dict[str, tuple[str, ...]]  # hand -> finger joints
    stroke: float  # [m] finger travel from closed (0) to open (1)
    closing_axis: tuple[float, float, float]  # in the TCP frame, the way the pads close
    kp_max: float  # what the motors' command format can carry
    kd_max: float


@dataclass(frozen=True)
class WindowSettings:
    hz: float
    length: float  # [s] compared, after the burn-in
    burn_in: float  # [s] the simulation gets to settle into contact
    stride: float  # [s]
    min_tracked: float  # share of a window in which both parts must be seen
    average: float  # [s] around the start over which the grasp is averaged


@dataclass(frozen=True)
class Residual:
    """One group of the loss. Noise is white from sample to sample; bias stays for a window."""

    source: str
    channels: tuple[Any, ...]  # names of CHANNELS, or joint numbers 1..7 of the moving hand
    noise: float  # [mm] or [deg]
    bias: float
    weight: float = 1.0
    apart: float = 1.0  # factor on both while the parts are apart: nothing guides the hand then

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"residual source must be one of {SOURCES}, got {self.source!r}")
        known = range(1, 8) if self.source == "joints" else CHANNELS
        if not self.channels or any(c not in known for c in self.channels):
            raise ValueError(f"residual channels {self.channels}: must be of {tuple(known)}")
        if self.noise <= 0 or self.bias < 0 or self.weight < 0 or self.apart <= 0:
            raise ValueError("a residual needs noise, apart > 0 and bias, weight >= 0")

    @property
    def columns(self) -> list[int]:
        if self.source == "joints":
            return [c - 1 for c in self.channels]
        return [CHANNELS.index(c) for c in self.channels]


@dataclass(frozen=True)
class SimSettings:
    dt: float = 0.002
    pad_damping: float = 0.0  # [N s/m] per contact point, with a pad stiffness
    solver_iterations: int = 64
    # m between the robots. They do not touch each other. All in one place is right: far from the
    # origin PhysX's single precision is some micrometres, and the same replay ends differently.
    spacing: float = 0.0
    friction_excess: float = 0.0  # what the thread simulation adds to a friction coefficient
    excess_on: tuple[str, ...] = ()  # friction parameters it adds to


@dataclass(frozen=True)
class Task:
    name: str
    moving: str
    fixed: str
    moving_hand: str
    parts: dict[str, Part]
    coupling: Coupling
    robot: Robot
    windows: WindowSettings
    residuals: dict[str, Residual]
    space: ParameterSpace
    sim: SimSettings = field(default_factory=SimSettings)
    fields: dict[str, str] = field(default_factory=dict)  # our name -> name in the recording
    mujoco: dict[str, Any] = field(default_factory=dict)  # mujoco_sim.Shape
    residual: ResidualSettings | None = None  # the network of residual.py, learned afterwards
    # Motions to rehearse, name -> programme.Move values; [low, high] is drawn for every trial.
    motions: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    start: tuple[float, ...] = (-5.0, 0.0, 0.0, 0.0, 0.0, -87.0)  # mating coordinates they begin at
    held_at: float = 58.0  # [mm] from the TCP to the moving part's mating point in a rehearsal

    def __post_init__(self) -> None:
        for name in (self.moving, self.fixed):
            if name not in self.parts:
                raise ValueError(f"[parts.{name}] is missing")
        if self.moving_hand not in HANDS:
            raise ValueError(f"task.moving_hand must be one of {HANDS}")
        bodies = {self.moving, self.fixed, *(f"{h}_pads" for h in HANDS)}
        for p in self.space.all:
            if unknown := set(p.between) - bodies:
                raise ValueError(f"{p.name}: no body {sorted(unknown)}, there are {sorted(bodies)}")

    @property
    def other_hand(self) -> str:
        return "left" if self.moving_hand == "right" else "right"


def _build(cls: type, where: str, data: Mapping[str, Any]) -> Any:
    known = {f.name for f in fields(cls)}
    if wrong := sorted(set(data) - known):
        raise ValueError(f"[{where}]: unknown keys {wrong}")
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
    values = {
        k: {a: tuple(b) if isinstance(b, list) else b for a, b in v.items()}
        if isinstance(v, dict)
        else v
        for k, v in values.items()
    }
    try:
        return cls(**values)
    except TypeError as error:
        raise ValueError(f"[{where}]: {error}") from error


def from_mapping(data: Mapping[str, Any]) -> Task:
    head = dict(data["task"])
    return Task(
        **head,
        parts={k: _build(Part, f"parts.{k}", v) for k, v in data["parts"].items()},
        coupling=_build(Coupling, "coupling", data["coupling"]),
        robot=_build(Robot, "robot", data["robot"]),
        windows=_build(WindowSettings, "windows", data["windows"]),
        residuals={k: _build(Residual, f"residuals.{k}", v) for k, v in data["residuals"].items()},
        space=ParameterSpace(Parameter.from_mapping(p) for p in data["parameter"]),
        sim=_build(SimSettings, "sim", data.get("sim", {})),
        fields=dict(data.get("fields", {})),
        mujoco=dict(data.get("mujoco", {})),
        residual=settings_from(data["residual"]) if "residual" in data else None,
        motions=dict(data.get("motions", {})),
        start=tuple(data.get("start", Task.start)),
        held_at=float(data.get("held_at", Task.held_at)),
    )


def _read(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        data = tomllib.load(f)
    if shared := data.pop("include", None):
        base = _read(path.parent / shared)
        both = [*base.get("parameter", []), *data.get("parameter", [])]
        parts = {**base.get("parts", {})}
        for name, part in data.get("parts", {}).items():
            parts[name] = {**parts.get(name, {}), **part}
        data = {**base, **data, "parts": parts}
        if both:
            data["parameter"] = list({p.get("name"): p for p in both}.values())
    return data


def load(path: str | Path) -> Task:
    """A task file. ``include = "robot.toml"`` pulls in what it shares with other tasks: a section
    of its own replaces the shared one, a parameter only the one of the same name, and of a part
    only the numbers it names."""
    return from_mapping(_read(Path(path)))
