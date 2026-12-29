"""The signals themselves, for the curves and the 3D view: 20 samples a second.

They are shown as they came, so that what is wrong with one can be seen. Poses are given in
the robot's base_link, from the arms' calibration, or in the base's rigid body without one.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from g7_openarm_contact.recording import RawRecording
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.calibration import Calibration
from g7_openarm_optitrack.kinematics import ARMS, JOINTS_PER_ARM, TcpKinematics

FEED_HZ = 20
HOLE_S = 0.06  # a sample older than this is not shown: the line has a gap there

# Where the joints of each arm sit (modules/g7_openarm_mujoco, g7_openarm_pinnzoo.urdf): the
# step from the last joint [m], then the axis it turns about. No link frame is turned against
# its parent, except the TCP. For drawing only; a test compares it with TcpKinematics.
_LEFT = (
    ((0.0, 0.0875, 0.82196), (0, -1, 0)),
    ((-0.0284, 0.065, 0.0), (1, 0, 0)),
    ((0.0284, 0.0, -0.051), (0, 0, -1)),
    ((0.0, -0.00005, -0.169), (0, 1, 0)),
    ((0.0, 0.0, -0.0955), (0, 0, -1)),
    ((0.0, 0.0, -0.1205), (-1, 0, 0)),
    ((0.0, 0.03175, 0.0), (0, -1, 0)),
)
_RIGHT = (
    ((0.0, -0.0875, 0.82196), (0, -1, 0)),
    ((-0.0284, -0.065, 0.0), (-1, 0, 0)),
    ((0.0284, 0.0, -0.051), (0, 0, -1)),
    ((0.0, 0.0, -0.169), (0, 1, 0)),
    ((0.0, 0.0, -0.0955), (0, 0, -1)),
    ((0.0, 0.0, -0.1205), (-1, 0, 0)),
    ((0.0, -0.0318, 0.0), (0, -1, 0)),
)
CHAIN = {"left": _LEFT, "right": _RIGHT}
TCP = {"left": (-0.00102, -0.03226, -0.20576), "right": (-0.00103, 0.03132, -0.20576)}
TCP_RPY = (np.pi, 0.0, -np.pi / 2)


def _rounded(rows: np.ndarray, digits: int) -> list[list[float] | None]:
    """Rows as JSON, None for one that is not known."""
    return [None if np.isnan(row).any() else [round(float(v), digits) for v in row] for row in rows]


def _held(t: np.ndarray, at: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The newest value at each time, NaN where that is older than HOLE_S."""
    out = np.full((len(at), *values.shape[1:]), np.nan)
    if len(t):
        i = np.searchsorted(t, at, side="right") - 1
        ok = (i >= 0) & (at - t[np.maximum(i, 0)] <= HOLE_S)
        out[ok] = values[i[ok]]
    return out


class Feed:
    def __init__(self, arms: Calibration | None) -> None:
        self._arms = arms
        self._kin = TcpKinematics()
        self._base: np.ndarray | None = None  # base_link in the world, as last seen
        self._until: float | None = None

    def hello(self) -> dict[str, Any]:
        """What the page needs to draw the arms, and the TCPs in the grippers' bodies."""

        def pose(T: np.ndarray) -> list[float]:
            x = se3.to_pose(T[None])[0]
            return [round(float(v) * (1e3 if i < 3 else 1), 5) for i, v in enumerate(x)]

        frames = {}
        if self._arms:
            frames = {arm: pose(se3.inv(Y)) for arm, Y in self._arms.marker_in_tcp.items()}
        offsets = [
            round(float(np.degrees(v)), 3)
            for arm in ARMS
            for v in (self._arms.offsets(arm) if self._arms else np.zeros(JOINTS_PER_ARM))
        ]
        return {
            "hz": FEED_HZ,
            "frames": frames,
            "offsets": offsets,
            "chain": {a: [[[1e3 * v for v in p], axis] for p, axis in CHAIN[a]] for a in ARMS},
            "tcp": {a: [1e3 * v for v in TCP[a]] for a in ARMS},
        }

    def restart(self) -> None:
        self._until = None

    def recalibrate(self, arms: Calibration) -> None:
        self._arms, self._base = arms, None

    def update(self, rec: RawRecording, until: float, zero: float) -> dict[str, Any]:
        """The samples since the last call, up to ``until``; times are told from ``zero``."""
        last = int(np.floor(until * FEED_HZ))
        first = int(np.floor(self._until * FEED_HZ)) + 1 if self._until is not None else last
        first = max(first, last - 2 * FEED_HZ)  # after a pause, only the end of it
        self._until = until
        at = np.arange(first, last + 1) / FEED_HZ
        out: dict[str, Any] = {"t": [round(float(t - zero), 2) for t in at]}

        nothing = np.full((len(at), 14), np.nan)
        state = {"q": nothing, "tau": nothing, "grip": nothing[:, :2]}
        if rec.state is not None:
            state = {k: _held(rec.state.t, at, rec.state.data[k]) for k in state}
        cmd = nothing
        if rec.cmd is not None:
            cmd = _held(rec.cmd.t, at, rec.cmd.data["q"])
        out["q"] = _rounded(np.degrees(state["q"]), 1)
        out["lag"] = _rounded(np.degrees(cmd - state["q"]), 2)
        out["tau"] = _rounded(state["tau"], 2)
        out["grip"] = _rounded(state["grip"], 2)

        poses = {}
        for body in {"base", *ARMS, *rec.mocap}:
            pose = np.full((len(at), 7), np.nan)
            if (track := rec.mocap.get(body)) is not None:
                # Motive lost the body: the driver sends zeros or the last pose again.
                usable = np.any(track.pose[:, :3] != 0.0, axis=1)
                usable[1:] &= np.any(track.pose[1:] != track.pose[:-1], axis=1)
                pose = _held(track.t[usable], at, track.pose[usable])
            poses[body] = pose
        in_base = self._in_base(poses)
        out["pose"] = {
            body: [
                None if row is None else [*(round(1e3 * v, 1) for v in row[:3]), *row[3:]]
                for row in _rounded(pose, 4)
            ]
            for body, pose in in_base.items()
        }
        out["off"] = {arm: self._off(arm, state["q"], in_base[arm]) for arm in ARMS}
        return out

    def _in_base(self, poses: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The base stands still between two samples, so one of them is enough for all."""
        seen = poses["base"][~np.isnan(poses["base"]).any(axis=1)]
        if len(seen):
            base = se3.from_pose(seen[-1:])[0]
            self._base = base @ self._arms.base_link_in_base_marker if self._arms else base
        out = {}
        for body, pose in poses.items():
            if body == "base":
                continue
            moved, ok = np.full_like(pose, np.nan), ~np.isnan(pose).any(axis=1)
            if self._base is not None and ok.any():
                moved[ok] = se3.to_pose(se3.inv(self._base) @ se3.from_pose(pose[ok]))
            out[body] = moved
        return out

    def _off(self, arm: str, q: np.ndarray, pose: np.ndarray) -> list[float] | None:
        """How far OptiTrack sees the TCP from where the joint angles put it: [mm, deg]."""
        if self._arms is None or arm not in self._arms.marker_in_tcp:
            return None
        ok = np.flatnonzero(~np.isnan(pose).any(axis=1) & ~np.isnan(q).any(axis=1))
        if not len(ok):
            return None
        i, joints = ok[-1], slice(0, 7) if arm == "left" else slice(7, 14)
        model = self._kin.tcp(arm, self._arms.model_q(arm, q[i, joints]))
        seen = se3.from_pose(pose[i : i + 1])[0] @ se3.inv(self._arms.marker_in_tcp[arm])
        apart = se3.inv(model) @ seen
        far = float(np.linalg.norm(seen[:3, 3] - model[:3, 3]))
        return [round(1e3 * far, 1), round(float(se3.angle_deg(apart[None])[0]), 2)]
