
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Sequence

from g7_openarm_config import BaseConfig, DDSConfig

MAX_POSE_SPEED = 0.3  # rad/s
DEFAULT_POSE_SPEED = 0.2  # rad/s
MAX_GIVE_UP = 1.0  # s; nobody expects arms that stood still for longer to move by themselves


@dataclass(frozen=True, slots=True)
class LowLevelConfig(BaseConfig):
    hz: float
    natural_frequency_raw: Sequence[float]
    natural_frequency: dict[str, float]
    damping_ratio_raw: Sequence[float]
    damping_ratio: dict[str, float]
    # Seconds without a new rt/lowstate before the lowlevel stops sending rt/lowcmd.
    lowstate_timeout: float
    base_max_velocity: tuple[float, ...]
    base_max_acceleration: tuple[float, ...]
    base_max_jerk: tuple[float, ...]
    dds: DDSConfig
    # Seconds without a new WBC command before the arms and wheels are brought to a stop ...
    wbclowcmd_timeout: float = 0.05
    # ... and before tracking ends, so that it takes a new `wbc start`. In between, the next
    # command goes on where the last one stopped: a busy computer misses one now and then.
    wbclowcmd_give_up: float = 0.5
    # Joint speed [rad/s] of the `pose` moves (at most MAX_POSE_SPEED).
    pose_max_speed: float = DEFAULT_POSE_SPEED

    def __post_init__(self) -> None:
        if not math.isfinite(self.hz) or self.hz <= 0.0:
            raise ValueError(
                f"lowlevel.hz must be positive and finite, got {self.hz}"
            )

        if not math.isfinite(self.lowstate_timeout) or self.lowstate_timeout <= 0.0:
            raise ValueError(
                f"lowlevel.lowstate_timeout must be positive, got {self.lowstate_timeout}"
            )

        if not math.isfinite(self.wbclowcmd_timeout) or self.wbclowcmd_timeout <= 0:
            raise ValueError("lowlevel.wbclowcmd_timeout must be positive and finite")

        if not self.wbclowcmd_timeout <= self.wbclowcmd_give_up <= MAX_GIVE_UP:
            raise ValueError(
                "lowlevel.wbclowcmd_give_up must be between wbclowcmd_timeout and "
                f"{MAX_GIVE_UP} s, got {self.wbclowcmd_give_up}"
            )

        if not (
            math.isfinite(self.pose_max_speed) and 0.0 < self.pose_max_speed <= MAX_POSE_SPEED
        ):
            raise ValueError(
                f"lowlevel.pose_max_speed must be in (0, {MAX_POSE_SPEED}] rad/s, "
                f"got {self.pose_max_speed}"
            )

        for name, raw, values in (
            (
                "natural_frequency",
                self.natural_frequency_raw,
                self.natural_frequency,
            ),
            (
                "damping_ratio",
                self.damping_ratio_raw,
                self.damping_ratio,
            ),
        ):
            if len(raw) != 7:
                raise ValueError(
                    f"lowlevel.{name} must contain 7 joint values, got {len(raw)}"
                )

            if any(not math.isfinite(value) for value in values.values()):
                raise ValueError(
                    f"lowlevel.{name} must contain only finite values"
                )

        if any(value <= 0.0 for value in self.natural_frequency.values()):
            raise ValueError(
                "lowlevel.natural_frequency must contain positive values"
            )

        if any(value < 0.0 for value in self.damping_ratio.values()):
            raise ValueError(
                "lowlevel.damping_ratio must contain non-negative values"
            )

        for name in ("base_max_velocity", "base_max_acceleration", "base_max_jerk"):
            values = getattr(self, name)
            if len(values) != 3 or any(
                not math.isfinite(value) or value <= 0.0 for value in values
            ):
                raise ValueError(
                    f"lowlevel.{name} must contain 3 positive finite values "
                    f"[vx, vy, wz], got {values}"
                )

    @property
    def interval(self) -> float:
        return 1.0 / self.hz

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any],
    ) -> LowLevelConfig:
        section = data.get("lowlevel")

        if not isinstance(section, Mapping):
            raise ValueError("Missing [lowlevel] section")

        natural_frequency_raw = section.get("natural_frequency")
        if (
            not isinstance(natural_frequency_raw, (list, tuple))
            or len(natural_frequency_raw) != 7
        ):
            raise ValueError(
                "lowlevel.natural_frequency must be an array of 7 joint values"
            )

        damping_ratio_raw = section.get("damping_ratio")
        if (
            not isinstance(damping_ratio_raw, (list, tuple))
            or len(damping_ratio_raw) != 7
        ):
            raise ValueError(
                "lowlevel.damping_ratio must be an array of 7 joint values"
            )

        return cls(
            hz=float(section["hz"]),
            natural_frequency_raw=natural_frequency_raw,
            natural_frequency={
                f"{side}{i + 1}": natural_frequency_raw[i]
                for side in ("L", "R")
                for i in range(7)
            },
            damping_ratio_raw=damping_ratio_raw,
            damping_ratio={
                f"{side}{i + 1}": damping_ratio_raw[i]
                for side in ("L", "R")
                for i in range(7)
            },
            lowstate_timeout=float(section["lowstate_timeout"]),
            wbclowcmd_timeout=float(section.get("wbclowcmd_timeout", 0.05)),
            wbclowcmd_give_up=float(section.get("wbclowcmd_give_up", 0.5)),
            pose_max_speed=float(section.get("pose_max_speed", DEFAULT_POSE_SPEED)),
            base_max_velocity=tuple(map(float, section["base_max_velocity"])),
            base_max_acceleration=tuple(map(float, section["base_max_acceleration"])),
            base_max_jerk=tuple(map(float, section["base_max_jerk"])),
            dds=DDSConfig.from_mapping(data),
        )


config = LowLevelConfig.load()
