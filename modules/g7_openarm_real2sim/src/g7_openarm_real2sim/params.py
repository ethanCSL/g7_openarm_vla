"""What is to be found: named physical parameters, their range and the scale they are searched on.

A parameter says *what it is* (``kind``) and *what it acts on* (``between``, ``joints``,
``hand``), in the words of the task file. The simulator turns that into its own settings, so
the search and the analysis know nothing about threads, pads or PhysX.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

KINDS = {
    "friction": "Coulomb friction coefficient between two bodies",
    "stiffness": "contact stiffness between two bodies [N/m per contact point]",
    "clearance": "added to the gap between the surfaces of two parts, on every side [mm]",
    "grip_force": "force of each finger of a hand [N]",
    "joint_friction": "factor on the friction of joints",
    "delay": "from a command's time stamp until the motors follow it [s]",
}
SCALES = ("log", "linear")


@dataclass(frozen=True)
class Parameter:
    name: str
    kind: str
    low: float
    high: float
    initial: float
    scale: str = "log"
    between: tuple[str, ...] = ()
    joints: tuple[str, ...] = ()
    hand: str = ""
    fixed: bool = False  # keep the initial value, do not search
    prior: float = 0.0  # known beforehand to this standard deviation, on the search scale; 0: no

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"{self.name}: kind must be one of {sorted(KINDS)}, got {self.kind!r}")
        if self.scale not in SCALES:
            raise ValueError(f"{self.name}: scale must be one of {SCALES}, got {self.scale!r}")
        if not self.low <= self.initial <= self.high or self.low >= self.high:
            raise ValueError(f"{self.name}: needs low <= initial <= high and low < high")
        if self.scale == "log" and self.low <= 0:
            raise ValueError(f"{self.name}: a log scale needs a range above zero")
        if self.kind in ("friction", "stiffness", "clearance") and len(self.between) != 2:
            raise ValueError(f"{self.name}: a {self.kind} is between two bodies")
        if self.kind == "joint_friction" and not self.joints:
            raise ValueError(f"{self.name}: which joints?")
        if self.kind == "grip_force" and self.hand not in ("left", "right"):
            raise ValueError(f"{self.name}: hand must be left or right")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> Parameter:
        known = {f.name for f in fields(cls)}
        if wrong := sorted(set(data) - known):
            raise ValueError(f"[[parameter]] {data.get('name', '?')}: unknown keys {wrong}")
        values: dict[str, Any] = {
            k: tuple(v) if isinstance(v, list) else v for k, v in data.items()
        }
        return cls(**values)

    def to_scale(self, value: Any) -> Any:
        """Natural log on a log scale, so that a difference is a relative change."""
        return np.log(value) if self.scale == "log" else np.asarray(value, dtype=np.float64)

    def from_scale(self, x: Any) -> Any:
        return np.exp(x) if self.scale == "log" else np.asarray(x, dtype=np.float64)

    @property
    def span(self) -> float:
        return float(self.to_scale(self.high) - self.to_scale(self.low))


class ParameterSpace:
    """The searched parameters as a unit cube; the fixed ones come along with every point."""

    def __init__(self, parameters: Iterable[Parameter]) -> None:
        self.all = tuple(parameters)
        names = [p.name for p in self.all]
        if len(set(names)) != len(names):
            raise ValueError(f"two parameters have the same name: {names}")
        self.free = tuple(p for p in self.all if not p.fixed)
        if not self.free:
            raise ValueError("every parameter is fixed: nothing to find")

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.free]

    def __len__(self) -> int:
        return len(self.free)

    def initial(self) -> np.ndarray:
        return self.to_unit({p.name: p.initial for p in self.free})

    def to_unit(self, values: Mapping[str, Any]) -> np.ndarray:
        """{name: scalar or (P,)} -> (K,) or (P, K) in 0..1."""
        columns = [(p.to_scale(values[p.name]) - p.to_scale(p.low)) / p.span for p in self.free]
        return np.stack(columns, axis=-1).astype(np.float64)

    def values(self, unit: np.ndarray) -> dict[str, np.ndarray]:
        """(P, K) points -> {name: (P,)} physical values, fixed parameters included."""
        u = np.clip(np.atleast_2d(unit), 0.0, 1.0)
        out = {p.name: np.full(len(u), p.initial) for p in self.all}
        for k, p in enumerate(self.free):
            out[p.name] = p.from_scale(p.to_scale(p.low) + u[:, k] * p.span)
        return out

    def prior_residuals(self, unit: np.ndarray) -> np.ndarray:
        """(P, m) how many standard deviations the points are from what was known before."""
        u, start = np.atleast_2d(unit), self.initial()
        known = [k for k, p in enumerate(self.free) if p.prior > 0]
        width = np.array([self.free[k].prior / self.free[k].span for k in known])
        return (u[:, known] - start[known]) / width if known else np.zeros((len(u), 0))
