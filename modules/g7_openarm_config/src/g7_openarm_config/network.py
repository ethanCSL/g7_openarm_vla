"""Which network card this computer uses for the robot's network: network.yaml.

The file lies next to config.toml and is the same on every computer. It lists one card per
computer, and a program takes the first that exists on its own. G7_DDS_INTERFACE still wins
over it, for one run.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path

import yaml

from .config import INTERFACE_ENV

NETWORK_FILENAME = "network.yaml"


def listed(path: Path) -> list[str]:
    """The cards of all computers; none without the file."""
    if not path.is_file():
        return []
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path} is not valid YAML: {error}") from error
    cards = data.get("interfaces") if isinstance(data, dict) else None
    if not isinstance(cards, dict) or not all(isinstance(c, str) and c for c in cards.values()):
        raise ValueError(
            f"{path}: `interfaces:` must list a network card per computer, e.g. `  thor: enP3p6s0`"
        )
    return list(cards.values())


def present() -> list[str]:
    return [name for _, name in socket.if_nameindex()]


def card_here(path: Path) -> str | None:
    """This computer's card, None when none of them is here."""
    here = present()
    return next((card for card in listed(path) if card in here), None)


def missing_card(path: Path) -> str:
    """Why DDS stays on this computer although the file names cards; "" when it does not."""
    cards = listed(path)
    if not cards or os.environ.get(INTERFACE_ENV) or card_here(path):
        return ""
    here = ", ".join(name for name in present() if name != "lo") or "none"
    return (
        f"none of the network cards in {NETWORK_FILENAME} ({', '.join(cards)}) is on this "
        f"computer (it has: {here}). Plug the card in, or write its name into {path}"
    )
