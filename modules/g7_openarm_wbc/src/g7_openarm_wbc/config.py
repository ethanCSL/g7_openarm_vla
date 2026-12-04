from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite, radians
from typing import Any

from g7_openarm_config import BaseConfig, DDSConfig


@dataclass(frozen=True, slots=True)
class WBCConfig(BaseConfig):
    hz: float
    dds: DDSConfig
    base_lpf_cutoff_hz: float = 3.0
    base_max_accel: float = 0.5  # m/s^2 and rad/s^2, speeding up
    base_max_decel: float = 0.5  # m/s^2 and rad/s^2, slowing down / reversing

    def __post_init__(self) -> None:
        if not isfinite(self.hz) or self.hz <= 0.0:
            raise ValueError(f"wbc.hz must be positive and finite, got {self.hz}")
        if not isfinite(self.base_lpf_cutoff_hz) or self.base_lpf_cutoff_hz <= 0.0:
            raise ValueError(
                "wbc.base_lpf_cutoff_hz must be positive and finite, "
                f"got {self.base_lpf_cutoff_hz}"
            )

        for name in ("base_max_accel", "base_max_decel"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"wbc.{name} must be positive and finite, got {value}")

    @property
    def interval(self) -> float:
        return 1.0 / self.hz

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any],
    ) -> WBCConfig:
        section = data.get("wbc")

        if not isinstance(section, Mapping):
            raise ValueError("Missing [wbc] section")

        return cls(
            hz=float(section["hz"]),
            dds=DDSConfig.from_mapping(data),
            base_lpf_cutoff_hz=float(section.get("base_lpf_cutoff_hz", 3.0)),
            base_max_accel=float(section.get("base_max_accel", 0.5)),
            base_max_decel=float(section.get("base_max_decel", 0.5)),
        )


config = WBCConfig.load()
