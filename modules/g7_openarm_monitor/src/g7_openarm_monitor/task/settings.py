"""console.toml as typed, validated settings."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path("console.toml")


@dataclass(frozen=True, slots=True)
class MocapSettings:
    setup: tuple[str, ...]
    launch: tuple[str, ...]
    off_mm: float
    end_others: bool

    def __post_init__(self) -> None:
        if not isinstance(self.end_others, bool):
            raise ValueError("console.toml: mocap.end_others must be true or false")
        if not isinstance(self.off_mm, int | float) or self.off_mm <= 0:
            raise ValueError(f"console.toml: mocap.off_mm must be positive, got {self.off_mm!r}")


@dataclass(frozen=True, slots=True)
class RobotSettings:
    ssh: str
    directory: str

    def __post_init__(self) -> None:
        # These become part of a command line on the robot computer.
        for name, pattern in (
            ("ssh", r"([\w.][\w.@-]*)?"),
            ("directory", r"~?[\w./-]+"),
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not re.fullmatch(pattern, value):
                raise ValueError(f"console.toml: robot.{name} cannot be {value!r}")


@dataclass(frozen=True, slots=True)
class CameraSettings:
    fps: int
    size: tuple[int, int]


@dataclass(frozen=True, slots=True)
class SessionSettings:
    trials: int
    trial_s: float
    reset_s: float


@dataclass(frozen=True, slots=True)
class ConsoleSettings:
    mocap: MocapSettings
    robot: RobotSettings
    cameras: CameraSettings
    session: SessionSettings


_SECTIONS = {
    "mocap": MocapSettings,
    "robot": RobotSettings,
    "cameras": CameraSettings,
    "session": SessionSettings,
}


def _section(cls: type, name: str, data: Mapping[str, Any]) -> Any:
    known = {f.name for f in fields(cls)}
    if set(data) != known:
        wrong = sorted(set(data) ^ known)
        raise ValueError(f"console.toml: missing or unknown keys in [{name}]: {wrong}")
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
    for key, value in values.items():
        numbers = value if isinstance(value, tuple) else (value,)
        if name in ("cameras", "session") and not all(
            isinstance(v, int | float) and v > 0 for v in numbers
        ):
            raise ValueError(f"console.toml: {name}.{key} must be positive, got {value!r}")
    return cls(**values)


def load(path: str | Path = DEFAULT_PATH) -> ConsoleSettings:
    with Path(path).open("rb") as f:
        data = tomllib.load(f)
    if set(data) != set(_SECTIONS):
        wrong = sorted(set(data) ^ set(_SECTIONS))
        raise ValueError(f"console.toml: missing or unknown sections {wrong}")
    return ConsoleSettings(**{n: _section(cls, n, data[n]) for n, cls in _SECTIONS.items()})
