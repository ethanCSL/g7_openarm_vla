"""Joint zero offsets as the lines of config.toml that correct them on the robot."""

from __future__ import annotations

import re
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


def _pattern(arm: str) -> str:
    return rf"^({arm}_arm_offset\s*=\s*)\[([^\]\n]*)\]"


def _numbers(values: list[float]) -> str:
    return " " + ", ".join(f"{v:.6f}" for v in values) + " "


def corrected(text: str, rows: dict[str, dict[str, Any]]) -> str:
    """The text of a config.toml with the new offsets, everything else as it was. ValueError
    where a line is not there as expected."""
    for arm, row in rows.items():
        new = f"[{_numbers(row['new'])}]"
        text, count = re.subn(_pattern(arm), lambda m, v=new: m[1] + v, text, flags=re.M)
        if count != 1:
            raise ValueError(f"{arm}_arm_offset is not on one line of its own")
    return text


def command_elsewhere(text: str, rows: dict[str, dict[str, Any]], directory: str) -> str:
    """The same change as a command for the other computer's terminal, which may still run an
    older version of this repository. It changes nothing unless the old values are those of
    ``text``, this computer's config.toml, and keeps the old file as config.toml.before."""
    checks, edits = [], []
    for arm, row in rows.items():
        if not (found := re.search(_pattern(arm), text, re.M)):
            raise ValueError(f"{arm}_arm_offset is not on one line of its own")
        checks.append(f"grep -qF '[{found[2]}]' config.toml")
        line = rf"^({arm}_arm_offset *= *)\[[^]]*\]"
        edits.append(f"-e 's/{line}/\\1[{_numbers(row['new'])}]/'")
    return (
        f"cd {directory} && {' && '.join(checks)} && sed -i.before -E {' '.join(edits)} "
        "config.toml && grep _arm_offset config.toml || echo 'NOT CHANGED: the old values differ'"
    )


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
