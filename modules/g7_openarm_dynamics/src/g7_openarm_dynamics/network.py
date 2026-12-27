"""The ensemble: E networks of the same shape that share nothing, worked out side by side.

    window -> causal convolutions -> 64 features -> contact heads
                                                 |              |
                                                 +------+-------+
                                                        v
                      planned commands, tick by tick -> GRU -> the next 100 ms

The heads say what the contact is (mode, slip, where the parts really are); the GRU is told what
they say, starts from there and goes through the planned commands one tick at a time, so sample j
cannot know a command that is sent after it.

Every layer has the members as its first dimension. That is several times faster than E modules one
after the other, whose cost is mostly in starting so many small operations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .window import MODES, SLIPS

LOWEST, HIGHEST = -9.0, 4.0  # of a log variance, in units of the scatter of the training data


@dataclass
class Contacts:
    """What the heads say, in units of the training data's scatter; ``_v`` are log variances."""

    features: Tensor  # (E, N, D)
    mode: Tensor  # (E, N, 4) logits
    slip: Tensor  # (E, N, 2) logits
    place: Tensor  # (E, N, 6) error of the coordinates by kinematics
    place_v: Tensor


@dataclass
class Said(Contacts):
    parts: Tensor  # (E, N, K, 12) way of the parts, load
    parts_v: Tensor
    robot: Tensor  # (E, N, K, 3 J) way, speed and extra torque of the joints that take part
    unit: Tensor  # (N, K, 1) what one unit of a way is worth: more where the commands go far


def bounded(x: Tensor) -> Tensor:
    """A log variance that can neither run away nor collapse, with a gradient everywhere."""
    x = HIGHEST - F.softplus(HIGHEST - x)
    return LOWEST + F.softplus(x - LOWEST)


class Dense(nn.Module):
    """nn.Linear for every member: (E, N, inputs) -> (E, N, outputs)."""

    def __init__(self, members: int, inputs: int, outputs: int) -> None:
        super().__init__()
        size = 1.0 / math.sqrt(inputs)
        self.weight = nn.Parameter(torch.empty(members, inputs, outputs).uniform_(-size, size))
        self.bias = nn.Parameter(torch.empty(members, 1, outputs).uniform_(-size, size))

    def forward(self, x: Tensor) -> Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class Encoder(nn.Module):
    """Causal convolutions over 3 samples, each layer at half the rate of the one before. For the
    newest sample that is the same as dilations of 1, 2, 4, ... without working out all the others:
    ``layers`` of them see 2 ** (layers + 1) - 1 samples back."""

    def __init__(self, members: int, inputs: int, width: int, features: int, layers: int) -> None:
        super().__init__()
        e = self.members = members
        self.first = nn.Conv1d(e * inputs, e * width, 1, groups=e)
        self.layers = nn.ModuleList(
            nn.Conv1d(e * width, 2 * e * width, 3, stride=2, groups=e) for _ in range(layers)
        )
        self.back = nn.ModuleList(
            nn.Conv1d(e * width, e * width, 1, groups=e) for _ in range(layers)
        )
        self.last = Dense(e, width, features)
        self.scale = nn.Parameter(torch.ones(e, 1, features))
        self.shift = nn.Parameter(torch.zeros(e, 1, features))

    def forward(self, x: Tensor) -> Tensor:
        """(N, H, F), the same for all, -> (E, N, D) of the newest sample."""
        n = len(x)
        x = F.silu(self.first(x.mT.repeat(1, self.members, 1)))
        for layer, back in zip(self.layers, self.back, strict=True):
            begin = (x.shape[-1] - 1) % 2  # so that the newest sample is always among the outputs
            y = layer(F.pad(x, (2 - begin, 0)))
            y = F.glu(y.reshape(n, self.members, -1, y.shape[-1]), dim=2).flatten(1, 2)
            x = x[..., begin::2] + back(y)
        z = self.last(x[..., -1].reshape(n, self.members, -1).transpose(0, 1))
        return F.silu(F.layer_norm(z, z.shape[-1:]) * self.scale + self.shift)


class Steps(nn.Module):
    """A GRU for every member."""

    def __init__(self, members: int, inputs: int, hidden: int) -> None:
        super().__init__()
        self.gates = Dense(members, inputs + hidden, 2 * hidden)
        self.new = Dense(members, inputs + hidden, hidden)

    def forward(self, x: Tensor, h: Tensor) -> Tensor:
        """(E, N, K, G), (E, N, S) -> (E, N, K, S)"""
        out = []
        for now in x.unbind(2):
            keep, forget = torch.sigmoid(self.gates(torch.cat([now, h], -1))).chunk(2, -1)
            new = torch.tanh(self.new(torch.cat([now, forget * h], -1)))
            h = keep * h + (1.0 - keep) * new
            out.append(h)
        return torch.stack(out, 2)


class Ensemble(nn.Module):
    def __init__(
        self,
        members: int,
        inputs: int,
        planned: int,
        joints: int,
        width: int = 64,
        features: int = 64,
        hidden: int = 128,
        layers: int = 5,
    ) -> None:
        super().__init__()
        e = self.members = members
        self.encoder = Encoder(e, inputs, width, features, layers)
        self.heads = Dense(e, features, 64)
        self.mode, self.slip = Dense(e, 64, len(MODES)), Dense(e, 64, len(SLIPS))
        self.place = Dense(e, 64, 12)
        told = features + len(MODES) + len(SLIPS) + 6 + 6  # the last: where kinematics puts them
        self.start = Dense(e, told, hidden)
        self.context = Dense(e, told, 32)
        self.steps = Steps(e, planned + 32, hidden)
        self.joints = joints
        self.between = Dense(e, hidden, hidden)
        self.out = Dense(e, hidden, 24 + 3 * joints + 6 + 2 * joints)

    def read(self, history: Tensor) -> Contacts:
        """``history``: (N, H, F)"""
        z = self.encoder(history)
        h = F.silu(self.heads(z))
        place, spread = self.place(h).chunk(2, -1)
        return Contacts(z, self.mode(h), self.slip(h), place, bounded(spread))

    def forward(self, history: Tensor, planned: Tensor, now: Tensor, carried: Tensor) -> Said:
        """``planned``: (N, K, G); ``now``: (N, 6) coordinates by kinematics, scaled; ``carried``:
        (N, K, 6 + 2 J) ways and speeds if all went as the commands do, in units of the answers.

        How much of ``carried`` comes true is for the network to say, and what comes on top. In
        free motion that is nearly all of it at any speed, also at one it has never seen; against
        an obstacle it is nothing."""
        c, e, (n, k, _) = self.read(history), self.members, planned.shape
        told = torch.cat(
            [c.features, c.mode.softmax(-1), c.slip.sigmoid(), c.place, now.expand(e, -1, -1)], -1
        )
        context = self.context(told)[:, :, None].expand(-1, -1, k, -1)
        x = torch.cat([planned.expand(e, -1, -1, -1), context], -1)
        h = self.steps(x, torch.tanh(self.start(told))).reshape(e, n * k, -1)
        out = self.out(F.silu(self.between(h))).reshape(e, n, k, -1)
        j = self.joints
        parts, parts_v, robot, share = out.split([12, 12, 3 * j, 6 + 2 * j], -1)
        size = torch.sqrt(carried[..., :6].pow(2).mean(-1, keepdim=True))
        unit = 1.0 + 0.25 * F.relu(size - 2.0)
        true = torch.sigmoid(share) * carried
        parts = torch.cat([parts[..., :6] * unit + true[..., :6], parts[..., 6:]], -1)
        robot = torch.cat([robot[..., : 2 * j] * unit + true[..., 6:], robot[..., 2 * j :]], -1)
        parts_v = bounded(parts_v)
        parts_v = torch.cat([parts_v[..., :6] + 2.0 * torch.log(unit), parts_v[..., 6:]], -1)
        return Said(c.features, c.mode, c.slip, c.place, c.place_v, parts, parts_v, robot, unit)
