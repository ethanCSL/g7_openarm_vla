"""policy.toml as typed settings."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path("policy.toml")


@dataclass(frozen=True, slots=True)
class ServerConfig:
    host: str
    port: int
    timeout_s: float


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    task: str
    fps: float
    image_height: int
    replan_s: float
    speed: float

    def __post_init__(self) -> None:
        if not (self.fps > 0 and 0 < self.speed <= 1 and self.replan_s >= 0):
            raise ValueError("policy: fps must be positive, speed in (0, 1], replan_s not negative")
        if self.image_height < 0:
            raise ValueError("policy.image_height must not be negative")


@dataclass(frozen=True, slots=True)
class LimitConfig:
    hand_m_s: float
    hand_deg_s: float
    gripper_per_s: float
    start_m: float
    start_deg: float

    def __post_init__(self) -> None:
        for f in fields(self):
            if not getattr(self, f.name) > 0:
                raise ValueError(f"limits.{f.name} must be positive")


@dataclass(frozen=True, slots=True)
class Config:
    server: ServerConfig
    policy: PolicyConfig
    limits: LimitConfig


def _section(kind: Any, data: dict[str, Any], name: str) -> Any:
    section = data.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"[{name}] is missing")
    kinds = {f.name: {"str": str, "int": int, "float": float}[str(f.type)] for f in fields(kind)}
    if section.keys() != kinds.keys():
        wrong = ", ".join(sorted(section.keys() ^ kinds.keys()))
        raise ValueError(f"[{name}] has missing or unknown settings: {wrong}")
    for key, value in section.items():
        fits = isinstance(value, (int, float) if kinds[key] is float else kinds[key])
        if not fits or isinstance(value, bool):
            raise ValueError(f"{name}.{key} must be a {kinds[key].__name__}, not {value!r}")
    return kind(**{key: kinds[key](value) for key, value in section.items()})


def load(path: Path = DEFAULT_PATH) -> Config:
    with path.open("rb") as f:
        data = tomllib.load(f)
    return Config(
        _section(ServerConfig, data, "server"),
        _section(PolicyConfig, data, "policy"),
        _section(LimitConfig, data, "limits"),
    )
