"""One arm's hand pose from its joint angles, straight from the URDF the simulation loads.

The recordings are processed with PinnZoo, whose library is not available in Isaac Sim's
Python; tests/test_real2sim.py checks that both agree.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import poses


class ArmKinematics:
    """Fixed base link to ``tip``; ``joints`` are the names of the moving joints on the way."""

    def __init__(self, urdf: str | Path, tip: str) -> None:
        root = ET.parse(urdf).getroot()
        by_child = {j.find("child").attrib["link"]: j for j in root.iter("joint")}  # type: ignore[union-attr]
        chain, link = [], tip
        while link in by_child:
            chain.append(by_child[link])
            link = by_child[link].find("parent").attrib["link"]  # type: ignore[union-attr]
        self.base, self.joints = link, []
        self._steps: list[tuple[np.ndarray, np.ndarray | None]] = []
        for joint in reversed(chain):
            at = joint.find("origin")
            xyz, rpy = np.zeros(3), np.zeros(3)
            if at is not None:
                xyz = np.array([float(v) for v in at.attrib.get("xyz", "0 0 0").split()])
                rpy = np.array([float(v) for v in at.attrib.get("rpy", "0 0 0").split()])
            fixed = poses.compose(Rotation.from_euler("xyz", rpy).as_matrix(), xyz)
            if joint.attrib["type"] == "fixed":
                self._steps.append((fixed, None))
                continue
            if joint.attrib["type"] not in ("revolute", "continuous"):
                raise ValueError(f"{joint.attrib['name']}: only turning joints lead to a hand")
            axis = joint.find("axis")
            a = np.array([float(v) for v in axis.attrib["xyz"].split()])  # type: ignore[union-attr]
            self._steps.append((fixed, a / np.linalg.norm(a)))
            self.joints.append(joint.attrib["name"])

    def _walk(self, q: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        T = np.tile(np.eye(4), (len(q), 1, 1))
        axes, points, j = [], [], 0
        for fixed, axis in self._steps:
            T = T @ fixed
            if axis is None:
                continue
            axes.append(T[:, :3, :3] @ axis)
            points.append(T[:, :3, 3].copy())
            turn = np.tile(np.eye(4), (len(q), 1, 1))
            turn[:, :3, :3] = Rotation.from_rotvec(q[:, j, None] * axis).as_matrix()
            T, j = T @ turn, j + 1
        return T, axes, points

    def fk(self, q: np.ndarray) -> np.ndarray:
        """(N, J) or (J,) angles -> (N, 4, 4) or (4, 4) hand in the base link."""
        flat = np.atleast_2d(np.asarray(q, dtype=np.float64))
        T = self._walk(flat)[0]
        return T if np.ndim(q) == 2 else T[0]

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """(6, J): velocity [m/s] of, and turning [rad/s] at, the hand's origin, base axes."""
        T, axes, points = self._walk(np.asarray(q, dtype=np.float64)[None])
        at = T[0, :3, 3]
        return np.stack(
            [
                np.concatenate([np.cross(a[0], at - p[0]), a[0]])
                for a, p in zip(axes, points)  # noqa: B905
            ],
            axis=1,
        )

    def ik(
        self, goal: np.ndarray, start: np.ndarray, rounds: int = 60, rest: np.ndarray | None = None
    ) -> np.ndarray:
        """Angles near ``start`` that put the hand at ``goal``; ``rest``: angles to stay close to
        with the freedom that is left (NaN: that joint does not care)."""
        q = np.array(start, dtype=np.float64)
        for _ in range(rounds):
            T = self.fk(q)
            step = np.concatenate(
                [goal[:3, 3] - T[:3, 3], poses.rotvec(goal[:3, :3] @ T[:3, :3].T)]
            )
            if np.linalg.norm(step) < 1e-9 and rest is None:
                return q
            J = self.jacobian(q)
            pinv = J.T @ np.linalg.inv(J @ J.T + 1e-8 * np.eye(6))
            dq = pinv @ step
            if rest is not None:
                dq += (np.eye(len(q)) - pinv @ J) @ (0.3 * np.nan_to_num(rest - q))
            q += dq * min(1.0, 0.3 / max(float(np.abs(dq).max()), 1e-9))
        error = np.linalg.norm(self.fk(q)[:3, 3] - goal[:3, 3])
        if error > 1e-5:
            raise ValueError(f"no joint angles reach the pose, {error * 1e3:.2f} mm are left")
        return q
