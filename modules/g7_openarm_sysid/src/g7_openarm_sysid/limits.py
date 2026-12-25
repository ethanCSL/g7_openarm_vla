import math
import xml.etree.ElementTree as ET
from functools import cache

from g7_openarm_config import find_config_path


@cache
def joint_limits(prefix: str) -> tuple[tuple[float, float], ...]:
    root = find_config_path().parent
    model = ET.parse(
        root / "modules/g7_openarm_mujoco/src/g7_openarm_mujoco/model/urdf/g7_openarm.urdf"
    )
    limits = []
    for i in range(1, 8):
        name = f"{prefix}_{i}_joint"
        element = model.find(f"joint[@name='{name}']/limit")
        if element is None:
            raise ValueError(f"Missing URDF limits for {name}")
        limits.append((float(element.attrib["lower"]), float(element.attrib["upper"])))
    return tuple(limits)


def check_initial(prefix: str, positions: tuple[float, ...]) -> None:
    for i, (q, (low, high)) in enumerate(zip(positions, joint_limits(prefix), strict=True), 1):
        # J4's nominal zero is its upper stop. Uncorrected encoders can report q > 0.
        if not math.isfinite(q) or (i != 4 and not low <= q <= high):
            raise ValueError(f"{prefix}J{i}: initial {q:.6f} rad outside [{low}, {high}]")
