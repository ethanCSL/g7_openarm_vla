"""From joint signals to the contact: how the two parts would be to each other by the arms'
kinematics, how far that is behind the command, and what wrench explains the motor torques.

All of it in the axes of the fixed part's mating frame, so that the network need not learn the
arm, and the same numbers mean the same thing wherever the parts are. Batched torch code; the
URDF is only read when a model is made, its numbers are saved with the network.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

HANDS = ("left", "right")
MM, DEG = 1e3, 180.0 / np.pi
SOFTEN = 1e-3  # of the least squares for the wrench, against arm postures that cannot feel it


def times(A: Tensor, B: Tensor) -> Tensor:
    """A @ B. For very many tiny matrices torch's own takes eight times as long on a GPU."""
    return (A[..., :, :, None] * B[..., None, :, :]).sum(-2)


def _origin(joint: ET.Element) -> np.ndarray:
    T, at = np.eye(4), joint.find("origin")
    if at is None:
        return T
    r, p, y = (float(v) for v in at.attrib.get("rpy", "0 0 0").split())
    (cr, sr), (cp, sp), (cy, sy) = ((np.cos(a), np.sin(a)) for a in (r, p, y))
    T[:3, :3] = (
        np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    )
    T[:3, 3] = [float(v) for v in at.attrib.get("xyz", "0 0 0").split()]
    return T


def _chain(root: ET.Element, tip: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(7, 4, 4) fixed transform in front of every joint, (7, 3) their axes, (4, 4) the tip."""
    parents = {}
    for joint in root.iter("joint"):
        child = joint.find("child")
        if child is not None:
            parents[child.attrib["link"]] = joint
    path, link = [], tip
    while link in parents:
        path.append(parents[link])
        link = parents[link].find("parent").attrib["link"]  # type: ignore[union-attr]
    T, before, axes = np.eye(4), [], []
    for joint in reversed(path):
        T = T @ _origin(joint)
        if joint.attrib["type"] == "fixed":
            continue
        axis = np.array([float(v) for v in joint.find("axis").attrib["xyz"].split()])  # type: ignore[union-attr]
        before.append(T)
        axes.append(axis / np.linalg.norm(axis))
        T = np.eye(4)
    if len(axes) != 7:
        raise ValueError(f"{tip}: {len(axes)} joints lead to it, not 7")
    return np.stack(before), np.stack(axes), T


class Arms(nn.Module):
    """Forward kinematics and Jacobians of both hands."""

    before: Tensor
    axes: Tensor
    tip: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("before", torch.zeros(2, 7, 4, 4))
        self.register_buffer("axes", torch.zeros(2, 7, 3))
        self.register_buffer("tip", torch.zeros(2, 4, 4))

    @classmethod
    def from_urdf(cls, urdf: str | Path, tips: tuple[str, str]) -> Arms:
        root, out = ET.parse(urdf).getroot(), cls()
        parts = [_chain(root, tip) for tip in tips]
        for name, values in zip(("before", "axes", "tip"), zip(*parts, strict=True), strict=True):
            getattr(out, name).copy_(torch.as_tensor(np.stack(values)))
        return out

    def forward(
        self, q: Tensor, hands: Sequence[int] = (0, 1), jacobian: bool = True
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """(B, 14) -> (B, A, 3, 3) and (B, A, 3) of ``hands`` in the base, (B, A, 6, 7) m/s and
        rad/s of them per rad/s of their joints."""
        some = list(hands)
        before, axes, tip = self.before[some], self.axes[some], self.tip[some]
        angles = q.reshape(-1, 2, 7)[:, some, :, None, None]
        x, y, z = axes.unbind(-1)
        o = torch.zeros_like(x)
        K = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(-1, 7, 3, 3)
        # Every joint's turn is C + sin S + (1 - cos) V, with the transform in front of it in all.
        C = before[..., :3, :3]
        S = C @ K
        turns = C + torch.sin(angles) * S + (1.0 - torch.cos(angles)) * (S @ K)
        way = before[..., :3, 3:]
        R = torch.eye(3, dtype=q.dtype, device=q.device).expand(len(angles), len(some), 3, 3)
        p = q.new_zeros(len(angles), len(some), 3, 1)
        directions, points = [], []
        for j in range(7):
            p = p + times(R, way[:, j])
            R = times(R, turns[:, :, j])
            if jacobian:  # turning about its own axis does not move the axis
                directions.append(times(R, axes[:, j, :, None]))
                points.append(p)
        p = p + times(R, tip[:, :3, 3:])
        R = times(R, tip[:, :3, :3])
        if not jacobian:
            return R, p[..., 0], None
        turning = torch.cat(directions, -1)
        arm = p - torch.cat(points, -1)
        moving = torch.linalg.cross(turning, arm, dim=-2)
        return R, p[..., 0], torch.cat([moving, turning], -2)


def coordinates(R: Tensor, p: Tensor, base_R: Tensor, base_p: Tensor) -> Tensor:
    """(..., 6) window.COORDINATES of a frame in another one, turn within half a turn."""
    M = times(base_R.mT, R)
    at = times(base_R.mT, (p - base_p)[..., None])[..., 0] * MM
    zx, zy, zz = M[..., 0, 2], M[..., 1, 2], M[..., 2, 2]
    sin = torch.sqrt(zx**2 + zy**2)
    scale = torch.where(sin > 1e-6, torch.atan2(sin, zz) / sin.clamp_min(1e-6), 1.0) * DEG
    turn = torch.atan2(M[..., 1, 0] - M[..., 0, 1], M[..., 0, 0] + M[..., 1, 1]) * DEG
    return torch.stack([at[..., 2], at[..., 0], at[..., 1], -zy * scale, zx * scale, turn], -1)


def wrapped(change: Tensor) -> Tensor:
    """A change of coordinates with its turn brought within half a turn."""
    turn = change[..., 5:]
    return torch.cat([change[..., :5], turn - 360.0 * torch.round(turn / 360.0)], -1)


def turned(x: Tensor, by: Tensor) -> Tensor:
    """(..., 6) a way or a wrench, in the order of the coordinates, along the axes of a frame that
    is turned by ``by`` (...) deg about its own axis."""
    angle = torch.deg2rad(by)
    cos, sin = torch.cos(angle), torch.sin(angle)
    along, a, b, tilt_a, tilt_b, turn = x.unbind(-1)
    a, b = cos * a + sin * b, cos * b - sin * a
    tilt_a, tilt_b = cos * tilt_a + sin * tilt_b, cos * tilt_b - sin * tilt_a
    return torch.stack([along, a, b, tilt_a, tilt_b, turn], -1)


def scatter_turned(sd: Tensor, by: Tensor) -> Tensor:
    """The same for standard deviations, as if the two directions had nothing to do with each
    other."""
    angle = torch.deg2rad(by)
    cos, sin = torch.cos(angle) ** 2, torch.sin(angle) ** 2
    along, a, b, tilt_a, tilt_b, turn = (sd**2).unbind(-1)
    a, b = cos * a + sin * b, cos * b + sin * a
    tilt_a, tilt_b = cos * tilt_a + sin * tilt_b, cos * tilt_b + sin * tilt_a
    return torch.sqrt(torch.stack([along, a, b, tilt_a, tilt_b, turn], -1))


def placed(c: Tensor, by: Tensor) -> Tensor:
    """(..., 6) coordinates in a frame that is turned by ``by`` (...) deg about its own axis."""
    c = turned(c, by)
    return torch.cat([c[..., :5], c[..., 5:] - by[..., None]], -1)


def upright(R: Tensor) -> Tensor:
    """(N,) deg by which a frame, its axes the columns of ``R`` (N, 3, 3) in the base, is to be
    turned about its z so that it sees up, or forward if its axis is about vertical, along -y."""
    up, forward = R[:, 2, :2], R[:, 0, :2]
    seen = torch.where((torch.linalg.vector_norm(up, dim=1) > 0.3)[:, None], up, forward)
    return torch.atan2(seen[:, 1], seen[:, 0]) * DEG + 90.0


class Contact:
    """The parts at some joint angles (B, 14), by kinematics alone."""

    def __init__(
        self,
        arms: Arms,
        q: Tensor,
        axis: Tensor,
        in_hand: Tensor,
        hands: Sequence[int],
        jacobian: bool = False,
    ) -> None:
        """``axis``, ``in_hand``: (B, 4, 4); ``hands``: the one with the moving part (0 left, 1
        right), and the one with the fixed part when a hand holds that."""
        R, p, self.J = arms(q, hands, jacobian)
        self.R_fixed, self.p_fixed = axis[:, :3, :3], axis[:, :3, 3]
        if len(hands) > 1:
            self.p_fixed = p[:, 1] + times(R[:, 1], self.p_fixed[..., None])[..., 0]
            self.R_fixed = times(R[:, 1], self.R_fixed)
        self.p_hands = p
        self.R_part = times(R[:, 0], in_hand[:, :3, :3])
        self.p_part = p[:, 0] + times(R[:, 0], in_hand[:, :3, 3:])[..., 0]

    @property
    def coordinates(self) -> Tensor:
        return coordinates(self.R_part, self.p_part, self.R_fixed, self.p_fixed)

    def levers(self) -> Tensor:
        """(B, A, 6, 7) m/s and rad/s of the moving part's mating point per rad/s of a hand's
        joints, as if it went with that hand; in the order of the coordinates, along the fixed
        axes."""
        assert self.J is not None
        J = self.J
        away = (self.p_part[:, None] - self.p_hands)[..., None].expand_as(J[:, :, :3])
        v = J[:, :, :3] + torch.linalg.cross(J[:, :, 3:], away, dim=2)
        back = self.R_fixed.mT[:, None]
        v, w = back @ v, back @ J[:, :, 3:]
        return torch.cat([v[:, :, [2, 0, 1]], w], 2)


def rates(levers: Tensor, dq: Tensor) -> Tensor:
    """(B, ..., 6) mm/s and deg/s of the parts against each other when nothing slips. ``levers``
    (B, A, 6, 7), ``dq`` (B, ..., A, 7)."""
    out = torch.einsum("naij,n...aj->n...ai", levers, dq)
    out = out[..., 0, :] - out[..., 1, :] if levers.shape[1] > 1 else out[..., 0, :]
    return torch.cat([out[..., :3] * MM, out[..., 3:] * DEG], -1)


def wrenches(levers: Tensor, torque: Tensor) -> Tensor:
    """(B, ..., A, 6) the load on the moving part that asks for ``torque`` (B, ..., A, 7) more of
    the motors than free motion does, in the order of the coordinates [N], [N m]. For the hand that
    holds the fixed part it comes out with the opposite sign."""
    A = levers @ levers.mT
    A = A + SOFTEN * torch.eye(6, dtype=A.dtype, device=A.device)
    back = -torch.cholesky_solve(levers, torch.linalg.cholesky(A))
    return torch.einsum("naij,n...aj->n...ai", back, torque)
