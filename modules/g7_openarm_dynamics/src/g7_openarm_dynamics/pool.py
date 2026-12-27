"""All rollouts end to end on the training's device, and the windows drawn from them.

What the robot would not know exactly is made up anew for every window that is drawn: the zero
position of its joints, the noise of its sensors, how good its torque feedback is, and above all
where the parts' frames are. A model that never saw a wrong frame would trust the kinematics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from .frames import HANDS, MM, placed, turned, wrapped
from .rollout import SIGNALS, Rollout
from .window import MODES, Window


@dataclass(frozen=True)
class Errors:
    """Standard deviations of what is made up."""

    zero: float = 0.15  # deg, of a joint's zero position after the arm's calibration
    angle: float = 0.0002  # rad per sample
    speed: float = 0.003  # rad/s
    torque: float = 0.06  # N m per sample
    torque_scale: float = 0.10  # of the feedback less the feedforward, per joint
    torque_offset: float = 0.08  # N m, per joint
    axis: tuple[float, float] = (1.5, 0.7)  # mm, deg of the fixed part's frame
    in_hand: tuple[float, float] = (0.7, 0.7)  # of the moving part's
    turn: float = 1.0  # deg, of the fixed part's frame about the axis

    def none(self) -> Errors:
        return Errors(0, 0, 0, 0, 0, 0, (0, 0), (0, 0), 0)


FAST = 15.0  # mm on the way within the horizon: nobody goes at a contact like this


@dataclass
class Truth:
    """What the model is to say about a window; NaN or UNKNOWN where nobody knows."""

    mode: Tensor  # (N,)
    slip: Tensor  # (N, 2)
    pose: Tensor  # (N, 6) now
    way: Tensor  # (N, K, 6) from now on
    load: Tensor  # (N, K, 6)
    load_now: Tensor  # (N, 6)
    robot: Tensor  # (N, K, 3, 14) way, speed, extra torque
    from_: Tensor  # (N,) number of the rollout

    @property
    def fast(self) -> Tensor:
        """(N,) the parts are being brought to each other, at a speed that is not for contact."""
        return torch.linalg.vector_norm(self.way[:, -1, :3], dim=-1) > FAST

    def seen_from(self, by: Tensor) -> Truth:
        """The same for a fixed part whose frame is turned by ``by`` (N,) deg about its axis."""
        return replace(
            self,
            pose=placed(self.pose, by),
            way=turned(self.way, by[:, None]),
            load=turned(self.load, by[:, None]),
            load_now=turned(self.load_now, by),
        )


class Pool:
    def __init__(
        self, rollouts: Sequence[Rollout], history: int, horizon: int, device: str | torch.device
    ) -> None:
        self.history, self.horizon, self.device = history, horizon, torch.device(device)

        def stack(arrays: list[np.ndarray]) -> Tensor:
            return torch.as_tensor(np.concatenate(arrays), dtype=torch.float32).to(self.device)

        self.signals = {k: stack([r.signals[k] for r in rollouts]) for k in SIGNALS}
        self.pose, self.load = stack([r.pose for r in rollouts]), stack([r.load for r in rollouts])
        self.mode = stack([r.mode for r in rollouts]).long()
        self.slip = stack([r.slip for r in rollouts])
        self.axis = stack([r.axis[None] for r in rollouts])
        self.in_hand = stack([r.in_hand for r in rollouts])
        lengths = np.array([len(r) for r in rollouts])
        self.trials = len(rollouts)
        self.start = np.r_[0, np.cumsum(lengths)[:-1]]
        self.owner = torch.as_tensor(np.repeat(np.arange(len(rollouts)), lengths)).to(self.device)
        self.moving = {int(r.info.get("moving", 1)) for r in rollouts}
        self.holder = {str(r.info.get("holder", "fixture")) for r in rollouts}
        grasps = [_grasps(r) for r in rollouts]
        self.grasp = torch.as_tensor(
            np.concatenate([g + s for g, s in zip(grasps, self.start, strict=True)])
        ).to(self.device)
        self.ends = torch.as_tensor(
            np.concatenate(
                [_ends(r, history, horizon) + s for r, s in zip(rollouts, self.start, strict=True)]
            )
        ).to(self.device)

    def __len__(self) -> int:
        return len(self.ends)

    def counts(self) -> Tensor:
        """(4,) windows that end in each of MODES."""
        mode = self.mode[self.ends]
        return torch.bincount(mode[mode >= 0], minlength=len(MODES))

    def draw(
        self, ends: Tensor, errors: Errors, generator: torch.Generator
    ) -> tuple[Window, Tensor, Tensor, Truth]:
        """The windows that end at the samples ``ends``, the commands after them, and the truth."""
        n, h, k = len(ends), self.history, self.horizon
        before = ends[:, None] + torch.arange(1 - h, 1, device=self.device)
        after = ends[:, None] + torch.arange(1, k + 1, device=self.device)

        def noise(*shape: int) -> Tensor:
            return torch.randn(shape, generator=generator, device=self.device)

        x = {name: v[before] for name, v in self.signals.items()}
        zero = torch.deg2rad(torch.tensor(errors.zero)) * noise(n, 1, 14)
        clean = {name: self.signals[name][after] for name in ("q", "dq", "tau", "tau_cmd")}
        x["q"] = x["q"] + zero + errors.angle * noise(n, h, 14)
        x["dq"] = x["dq"] + errors.speed * noise(n, h, 14)
        scale = 1.0 + errors.torque_scale * noise(n, 1, 14)
        offset = errors.torque_offset * noise(n, 1, 14)
        x["tau"] = (
            x["tau_cmd"]
            + scale * (x["tau"] - x["tau_cmd"])
            + offset
            + errors.torque * noise(n, h, 14)
        )
        x["q_cmd"] = x["q_cmd"] + zero
        off_axis = noise(n, 6) * _sizes(self.axis, errors.axis, errors.turn)
        off_hand = noise(n, 6) * _sizes(self.axis, errors.in_hand, 0.0)
        axis = self.axis[self.owner[ends]] @ transform(off_axis)
        in_hand = self.in_hand[self.grasp[ends]] @ transform(off_hand)
        window = Window(**x, axis=axis, in_hand=in_hand)
        now = self.pose[ends]
        extra = clean["tau"] - clean["tau_cmd"]
        q_now = self.signals["q"][ends][:, None]
        truth = Truth(
            mode=self.mode[ends],
            slip=self.slip[ends],
            pose=now,
            way=self.pose[after] - now[:, None],
            load=self.load[after],
            load_now=self.load[ends],
            robot=torch.stack([clean["q"] - q_now, clean["dq"], extra], 2),
            from_=self.owner[ends],
        )
        q_cmd = self.signals["q_cmd"][after] + zero
        return window, q_cmd, self.signals["grip_cmd"][after], truth


def place_error(truth: Truth, now: Tensor) -> Tensor:
    """What has to be added to the coordinates by kinematics."""
    return wrapped(truth.pose - now)


def transform(c: Tensor) -> Tensor:
    """(N, 4, 4) with the small coordinates (N, 6); the turn may be large."""
    n = len(c)
    turn, tilt = torch.deg2rad(c[:, 5]), torch.deg2rad(c[:, 3:5])
    T = torch.zeros(n, 4, 4, dtype=c.dtype, device=c.device)
    zero, one = torch.zeros_like(turn), torch.ones_like(turn)
    cos, sin = torch.cos(turn), torch.sin(turn)
    about = torch.stack([cos, -sin, zero, sin, cos, zero, zero, zero, one], -1).reshape(n, 3, 3)
    angle = torch.linalg.vector_norm(tilt, dim=1).clamp_min(1e-9)
    x, y = tilt[:, 0] / angle, tilt[:, 1] / angle
    K = torch.stack([zero, zero, y, zero, zero, -x, -y, x, zero], -1).reshape(n, 3, 3)
    eye = torch.eye(3, dtype=c.dtype, device=c.device)
    lean = eye + torch.sin(angle)[:, None, None] * K + (1 - torch.cos(angle))[:, None, None] * K @ K
    T[:, :3, :3] = lean @ about
    T[:, :3, 3] = c[:, [1, 2, 0]] / MM
    T[:, 3, 3] = 1.0
    return T


def _sizes(like: Tensor, size: tuple[float, float], turn: float) -> Tensor:
    return like.new_tensor([size[0]] * 3 + [size[1]] * 2 + [turn])


def _grasps(r: Rollout) -> np.ndarray:
    """(T,) the sample at which the hand took hold of what it holds at each sample: where a robot
    could have known how the part sits in the hand."""
    hand = int(r.info.get("moving", HANDS.index("right")))
    closed = r.signals["grip_cmd"][:, hand] < 0.5
    # A little after the command: the fingers need time to get there.
    held = closed & np.r_[np.zeros(min(15, len(r)), dtype=bool), closed[:-15]][: len(r)]
    held[: np.argmax(~closed) if np.any(~closed) else len(r)] |= closed[0]
    begin = held & ~np.r_[False, held[:-1]]
    index = np.where(begin, np.arange(len(r)), 0)
    return np.maximum.accumulate(index)


def _ends(r: Rollout, history: int, horizon: int) -> np.ndarray:
    """Samples a window may end at: everything the robot says is there, and the truth ahead."""
    good = np.isfinite(r.pose).all(1)
    robot = np.ones(len(r), dtype=bool)
    for v in r.signals.values():
        robot &= np.isfinite(v).all(1)
    robot &= np.isfinite(r.in_hand[:, 0, 0]) | ~good
    bad = np.r_[0, np.cumsum(~robot)]
    lost = np.r_[0, np.cumsum(~np.isfinite(r.pose).all(1))]
    ends = np.arange(history - 1, len(r) - horizon)
    ends = ends[bad[ends + horizon + 1] == bad[ends + 1 - history]]
    return ends[good[ends] & (lost[ends + horizon + 1] == lost[ends])]
