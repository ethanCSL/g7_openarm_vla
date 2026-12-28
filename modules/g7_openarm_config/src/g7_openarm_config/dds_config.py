from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .base import BaseConfig

# config.toml is shared by the robot computer and the controller computer, but each
# reaches the other through its own network card, so the interface can be set per
# machine without editing the file.
INTERFACE_ENV = "G7_DDS_INTERFACE"

# Unicast DDS (no multicast at all) between the robot computers: the robot-LAN
# address of every computer on the robot domain, this one's included, from
# [dds] peers in config.toml. Empty: multicast, the unitree default. Never used
# on "lo" (simulation). The environment variable overrides config.toml: a
# comma-separated list, or "none" for multicast.
PEERS_ENV = "G7_DDS_PEERS"
LOOPBACK = "lo"
_PEER = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*(:[0-9]{1,5})?")
_NO_PEERS = ("none", "multicast")


def parse_peers(value: Any, source: str = "dds.peers") -> tuple[str, ...]:
    """Peers from config.toml (a list) or PEERS_ENV (comma-separated; "none" or
    "" for none): IPv4 addresses or host names, optionally with :port."""
    if isinstance(value, str):
        items = [v for v in value.replace(" ", ",").split(",") if v]
        if len(items) <= 1 and (not items or items[0].lower() in _NO_PEERS):
            return ()
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise ValueError(f"{source} must be a list of addresses, got {value!r}")
    peers: list[str] = []
    for item in items:
        if not isinstance(item, str) or not _PEER.fullmatch(item.strip()):
            raise ValueError(f"{source}: not an address or host name: {item!r}")
        if item.strip() not in peers:
            peers.append(item.strip())
    return tuple(peers)


@dataclass(frozen=True, slots=True)
class DDSConfig(BaseConfig):
    domain_id: int
    interface: str
    peers: tuple[str, ...] = ()

    @property
    def unicast(self) -> bool:
        """True when DDS runs unicast to ``peers`` (set, and not on the loopback)."""
        return bool(self.peers) and self.interface != LOOPBACK

    def __post_init__(self) -> None:
        if type(self.domain_id) is not int:
            raise ValueError(f"dds.domain_id must be int, got {self.domain_id!r}")

        if self.domain_id < 0:
            raise ValueError(f"dds.domain_id must be non-negative, got {self.domain_id}")

        if not isinstance(self.interface, str) or not self.interface.strip():
            raise ValueError("dds.interface must be a non-empty string")

        if not isinstance(self.peers, tuple) or parse_peers(self.peers) != self.peers:
            raise ValueError(f"dds.peers must be a tuple of distinct addresses, got {self.peers!r}")

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any],
    ) -> DDSConfig:
        section = data.get("dds")

        if not isinstance(section, Mapping):
            raise ValueError("Missing [dds] section")

        domain_id = section.get("domain_id", 0)
        interface = os.environ.get(INTERFACE_ENV) or section.get("interface", "lo")

        if type(domain_id) is not int:
            raise ValueError(f"dds.domain_id must be int, got {domain_id!r}")

        if not isinstance(interface, str):
            raise ValueError(f"dds.interface must be str, got {interface!r}")

        env_peers = os.environ.get(PEERS_ENV)
        if env_peers is not None:
            peers = parse_peers(env_peers, PEERS_ENV)
        else:
            peers = parse_peers(section.get("peers", []))

        return cls(
            domain_id=domain_id,
            interface=interface.strip(),
            peers=peers,
        )


config = DDSConfig.load()
