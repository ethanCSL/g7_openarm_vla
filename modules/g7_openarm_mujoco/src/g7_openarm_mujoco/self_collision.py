"""Clearance between the robot's own collision meshes for given arm joint angles.

An offline check (scripts/check_optitrack_poses.py) for joint poses before the
real arms are sent there; it does not run in the control loop. MuJoCo measures
the convex hulls of the collision meshes, so distances err on the small side.
Things not in the model (OptiTrack marker trees, cables) are not seen: keep
the required clearances generous.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from importlib.resources import as_file, files

import mujoco
import numpy as np
import numpy.typing as npt

ARM_JOINT_NAMES = tuple(f"{side}_{i}_joint" for side in "LR" for i in range(1, 8))
FINGER_JOINT_NAMES = tuple(f"{side}_8_{finger}_joint" for side in "LR" for finger in "LR")
FINGER_OPEN = 0.045  # m, the finger slide range's open end: the widest hand
SEARCH_DISTANCE = 0.3  # m; anything farther is reported as this

# Body -> link number along its arm (link2 has no collision mesh).
_ARM_LINKS = {
    f"{side}_{name}": number
    for side in "LR"
    for name, number in (
        ("link1", 1),
        ("link3", 3),
        ("link4", 4),
        ("link5", 5),
        ("link6", 6),
        ("link7", 7),
        ("link8_L", 8),
        ("link8_R", 8),
    )
}
_TORSO_PREFIXES = ("AMR_base_link", "openarm_base_link", "chest_link", "HEAD_")

# Pair group -> required clearance [m].
REQUIRED = {
    "left-right arm": 0.05,  # any link of one arm to any link of the other
    "forearm/hand-body": 0.05,  # links 4-8 to the base, chest and head
    "upper arm-body": 0.01,  # link 3 hangs about 3 cm beside the chest by design
    "arm-itself": 0.02,  # links at least 3 apart on one arm, e.g. hand to upper arm
}


@dataclass(frozen=True)
class Clearance:
    group: str
    distance: float  # m; negative: the meshes overlap
    bodies: tuple[str, str]

    @property
    def required(self) -> float:
        return REQUIRED[self.group]

    @property
    def ok(self) -> bool:
        return self.distance >= self.required


def _pair_group(a: str, b: str) -> str | None:
    side_a = a[0] if a in _ARM_LINKS else None
    side_b = b[0] if b in _ARM_LINKS else None
    if side_a is None and side_b is None:
        return None  # torso to torso: fixed
    if side_a and side_b:
        if side_a != side_b:
            return "left-right arm"
        return "arm-itself" if abs(_ARM_LINKS[a] - _ARM_LINKS[b]) >= 3 else None
    link = _ARM_LINKS[a if side_a else b]
    other = b if side_a else a
    if not other.startswith(_TORSO_PREFIXES):
        return None
    if link == 1:
        return None  # the shoulder is mounted on the chest
    return "upper arm-body" if link == 3 else "forearm/hand-body"


class SelfCollision:
    def __init__(self, finger_opening: float = FINGER_OPEN) -> None:
        with as_file(files("g7_openarm_mujoco").joinpath("model")) as model_dir:
            self.model = mujoco.MjModel.from_xml_path((model_dir / "scene.xml").as_posix())
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._arm_qpos = np.array(
            [m.jnt_qposadr[m.joint(name).id] for name in ARM_JOINT_NAMES], dtype=int
        )
        self._finger_qpos = np.array(
            [m.jnt_qposadr[m.joint(name).id] for name in FINGER_JOINT_NAMES], dtype=int
        )
        self.finger_opening = finger_opening
        collision = [g for g in range(m.ngeom) if m.geom_conaffinity[g] or m.geom_contype[g]]
        collision = [g for g in collision if m.geom_bodyid[g] != 0]  # not the floor
        self._pairs: list[tuple[int, int, str]] = []
        for g1, g2 in itertools.combinations(collision, 2):
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            group = _pair_group(m.body(b1).name, m.body(b2).name)
            if group is not None:
                self._pairs.append((g1, g2, group))
        missing = set(REQUIRED) - {group for *_, group in self._pairs}
        if missing:
            raise RuntimeError(f"no collision pairs found for {sorted(missing)}")

    def clearances(self, q: npt.ArrayLike) -> dict[str, Clearance]:
        """Smallest clearance per pair group for 14 arm joint angles (L1..L7, R1..R7)."""
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (14,):
            raise ValueError(f"expected 14 arm joint angles, got shape {q.shape}")
        m, d = self.model, self.data
        d.qpos[:] = m.qpos0
        d.qpos[self._arm_qpos] = q
        d.qpos[self._finger_qpos] = self.finger_opening
        mujoco.mj_kinematics(m, d)
        fromto = np.zeros(6)
        worst: dict[str, Clearance] = {}
        for g1, g2, group in self._pairs:
            dist = mujoco.mj_geomDistance(m, d, g1, g2, SEARCH_DISTANCE, fromto)
            if group not in worst or dist < worst[group].distance:
                names = (m.body(m.geom_bodyid[g1]).name, m.body(m.geom_bodyid[g2]).name)
                worst[group] = Clearance(group, float(dist), names)
        return worst

    def path_clearances(
        self, q_from: npt.ArrayLike, q_to: npt.ArrayLike, step: float = np.deg2rad(2.0)
    ) -> dict[str, Clearance]:
        """Smallest clearance per group along the straight joint-space path."""
        a = np.asarray(q_from, dtype=np.float64)
        b = np.asarray(q_to, dtype=np.float64)
        n = max(2, int(np.ceil(np.max(np.abs(b - a)) / step)) + 1)
        worst: dict[str, Clearance] = {}
        for s in np.linspace(0.0, 1.0, n):
            for group, c in self.clearances(a + s * (b - a)).items():
                if group not in worst or c.distance < worst[group].distance:
                    worst[group] = c
        return worst
