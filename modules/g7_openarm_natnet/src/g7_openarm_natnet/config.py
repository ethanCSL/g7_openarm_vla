from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from g7_openarm_config import BaseConfig, DDSConfig


@dataclass(frozen=True, slots=True)
class NatNetConfig(BaseConfig):
    server_ip: str
    local_ip: str
    # Motive rigid body names for each rt/mocap field.
    base_link: str
    left_target: str
    right_target: str
    dds: DDSConfig

    def __post_init__(self) -> None:
        names = self.rigid_bodies
        if len(set(names)) != len(names):
            raise ValueError(f"natnet rigid body names must be distinct, got {list(names)}")

    @property
    def rigid_bodies(self) -> tuple[str, str, str]:
        """Motive names in Mocap field order (base_link, left_target, right_target)."""
        return (self.base_link, self.left_target, self.right_target)

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any],
    ) -> NatNetConfig:
        section = data.get("natnet")

        if not isinstance(section, Mapping):
            raise ValueError("Missing [natnet] section")

        return cls(
            server_ip=str(section["server_ip"]),
            local_ip=str(section["local_ip"]),
            base_link=str(section["base_link"]),
            left_target=str(section["left_target"]),
            right_target=str(section["right_target"]),
            dds=DDSConfig.from_mapping(data),
        )


config = NatNetConfig.load()
