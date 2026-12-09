from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from . import config as settings
from .base import BaseConfig

# Backward-compatible import for deployment tools.
INTERFACE_ENV = settings.INTERFACE_ENV


@dataclass(frozen=True, slots=True)
class DDSConfig(BaseConfig):
    domain_id: int
    interface: str

    def __post_init__(self) -> None:
        if type(self.domain_id) is not int:
            raise ValueError(f"dds.domain_id must be int, got {self.domain_id!r}")

        if self.domain_id < 0:
            raise ValueError(f"dds.domain_id must be non-negative, got {self.domain_id}")

        if not isinstance(self.interface, str) or not self.interface.strip():
            raise ValueError("dds.interface must be a non-empty string")

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any],
    ) -> DDSConfig:
        section = data.get("dds", {})

        if not isinstance(section, Mapping):
            raise ValueError("[dds] must be a table")

        domain_id = section.get("domain_id", settings.DEFAULT_DOMAIN_ID)
        interface = os.environ.get(INTERFACE_ENV) or section.get("interface", settings.DEFAULT_INTERFACE)

        if type(domain_id) is not int:
            raise ValueError(f"dds.domain_id must be int, got {domain_id!r}")

        if not isinstance(interface, str):
            raise ValueError(f"dds.interface must be str, got {interface!r}")

        return cls(
            domain_id=domain_id,
            interface=interface.strip(),
        )


config = DDSConfig.load()
