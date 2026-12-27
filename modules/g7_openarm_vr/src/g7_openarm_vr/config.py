from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from g7_openarm_config import BaseConfig, DDSConfig


@dataclass(frozen=True, slots=True)
class VRConfig(BaseConfig):
    hz: float
    dds: DDSConfig
    # From the operator console, `wbc start` begins where the hands are instead of moving
    # them to where they hang with every joint at zero (reference.py).
    start_from_hands: bool = True

    def __post_init__(self) -> None:
        if self.hz <= 0.0:
            raise ValueError(f"vr.hz must be positive, got {self.hz}")
        if not isinstance(self.start_from_hands, bool):
            raise ValueError(
                f"vr.start_from_hands must be true or false, got {self.start_from_hands!r}"
            )

    @property
    def interval(self) -> float:
        return 1.0 / self.hz

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any],
    ) -> VRConfig:
        section = data.get("vr")

        if not isinstance(section, Mapping):
            raise ValueError("Missing [vr] section")

        return cls(
            hz=float(section["hz"]),
            dds=DDSConfig.from_mapping(data),
            start_from_hands=section.get("start_from_hands", True),
        )


config = VRConfig.load()
