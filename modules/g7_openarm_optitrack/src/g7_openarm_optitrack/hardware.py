"""Joint zero offsets as the lines of config.toml that correct them on the robot."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

JOINTS = 7


def this_config() -> tuple[Path | None, dict[str, Any]]:
    """This computer's config.toml and its [hardware]; nothing when there is none."""
    from g7_openarm_config.loader import find_config_path

    try:
        path = find_config_path()
        with path.open("rb") as file:
            return path, tomllib.load(file).get("hardware", {})
    except Exception:
        return None, {}


def config_offsets(
    offsets: Mapping[str, np.ndarray], hardware: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Per arm: the change to <arm>_arm_offset (rad) and the result from ``hardware``
    ([hardware] of a config.toml: <arm>_arm_direction / <arm>_arm_offset). ``offsets``: true
    minus reported joint angles (7,) [rad]."""
    out = {}
    for arm, found in offsets.items():
        direction = hardware.get(f"{arm}_arm_direction")
        offset = hardware.get(f"{arm}_arm_offset")
        if direction is None or offset is None or len(direction) < JOINTS:
            continue
        change = np.array(direction[:JOINTS], dtype=np.float64) * found
        new = list(offset)
        for j in range(JOINTS):
            new[j] = round(float(offset[j]) + float(change[j]), 6)
        out[arm] = {"change": change, "old": list(offset), "new": new}
    return out


def config_lines(rows: dict[str, dict[str, Any]], path: Path | None) -> list[str]:
    if not rows:
        return ["(no [hardware] arm directions in config.toml: no change for the robot printed)"]
    lines = [
        "-- for the hardware interface (Thor's config.toml, [hardware]):",
        "   <arm>_arm_offset[i] += <arm>_arm_direction[i] * offset_i   [rad]",
        f"   directions and the old values below are this computer's ({path});",
        "   if Thor's offsets differ, add the change there instead. Not applied.",
    ]
    for arm, row in rows.items():
        lines.append(
            f"  {arm}: change " + "[" + ", ".join(f"{v:+.4f}" for v in row["change"]) + " ]"
        )
        lines.append(f"  {arm}_arm_offset = [ " + ", ".join(f"{v:.6f}" for v in row["new"]) + " ]")
    return lines
