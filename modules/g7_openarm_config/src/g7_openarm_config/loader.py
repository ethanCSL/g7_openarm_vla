from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any

from .cameras import CAMERAS_FILENAME
from .cameras import read as read_cameras
from .network import NETWORK_FILENAME, card_here

CONFIG_FILENAME = "config.toml"


class ConfigError(RuntimeError):
    pass


def _search_upwards(start: Path) -> Path | None:
    current = start.resolve()

    if current.is_file():
        current = current.parent

    for directory in (current, *current.parents):
        candidate = directory / CONFIG_FILENAME

        if candidate.is_file():
            return candidate

    return None


def find_config_path(
    path: str | Path | None = None,
) -> Path:
    if path is not None:
        resolved = Path(path).expanduser().resolve()

        if not resolved.is_file():
            raise ConfigError(f"Config file does not exist: {resolved}")

        return resolved

    for start in (
        Path.cwd(),
        Path(__file__).resolve(),
    ):
        found = _search_upwards(start)

        if found is not None:
            return found

    raise ConfigError(f"Unable to locate {CONFIG_FILENAME}. ")


@lru_cache(maxsize=1)
def load_config_file(
    path: str | Path | None = None,
) -> dict[str, Any]:
    config_path = find_config_path(path)

    with config_path.open("rb") as file:
        data = tomllib.load(file)

    # The same config.toml goes on every computer, and network.yaml says which card each has.
    try:
        card = card_here(config_path.with_name(NETWORK_FILENAME))
        cameras_path = config_path.with_name(CAMERAS_FILENAME)
        head = read_cameras(cameras_path).head if cameras_path.is_file() else None
    except ValueError as error:
        raise ConfigError(str(error)) from error
    dds = data.setdefault("dds", {})
    if card and isinstance(dds, dict):
        dds["interface"] = card
    if head and isinstance(hommi := data.get("hommi"), dict):
        hommi["head_camera"] = head
    return data


def reload_config_file(
    path: str | Path | None = None,
) -> dict[str, Any]:
    load_config_file.cache_clear()
    return load_config_file(path)
