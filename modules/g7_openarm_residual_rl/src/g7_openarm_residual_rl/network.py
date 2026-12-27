"""The correction's network: what the robot sees in, six numbers in -1..1 out.

Trained with torch, used as ``Brain``: a few matrix products in numpy, the same in the workers of
the training and on the robot.
"""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


@dataclass
class Brain:
    mean: np.ndarray
    spread: np.ndarray
    weights: list[np.ndarray]
    biases: list[np.ndarray]
    noise: np.ndarray  # (6,) standard deviation, for training only

    def __call__(self, seen: np.ndarray) -> np.ndarray:
        x = np.clip((np.asarray(seen, dtype=np.float32) - self.mean) / self.spread, -8.0, 8.0)
        for k, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            x = x @ w.T + b
            if k < len(self.weights) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
        return np.tanh(x).astype(np.float64)


class Running(nn.Module):
    """Mean and spread of what comes in, learnt while training and kept in the file."""

    mean: torch.Tensor
    var: torch.Tensor
    count: torch.Tensor

    def __init__(self, width: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("var", torch.ones(width))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float64))

    @torch.no_grad()
    def learn(self, x: torch.Tensor) -> None:
        n, mean, var = len(x), x.mean(0), x.var(0, unbiased=False)
        total = self.count + n
        share, apart = float(n / total), mean - self.mean
        self.var.mul_(1 - share).add_(share * var + share * (1 - share) * apart**2)
        self.mean.add_(share * apart)
        self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + 1e-4)).clamp(-8.0, 8.0)


def layers(width: int, hidden: Sequence[int], out: int, norm: bool = False) -> nn.Sequential:
    parts: list[nn.Module] = []
    for size in hidden:
        parts += [nn.Linear(width, size)]
        if norm:
            parts += [nn.LayerNorm(size)]
        parts += [nn.ELU()]
        width = size
    return nn.Sequential(*parts, nn.Linear(width, out))


class Actor(nn.Module):
    """Starts at zero: an untrained correction does nothing."""

    def __init__(self, width: int, hidden: Sequence[int], log_std: float) -> None:
        super().__init__()
        self.width, self.hidden = width, tuple(hidden)
        self.scale = Running(width)
        self.body = layers(width, hidden, 6)
        last = self.body[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.log_std = nn.Parameter(torch.full((6,), log_std))

    def forward(self, seen: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.body(self.scale(seen)))

    def brain(self, axes: np.ndarray | None = None) -> Brain:
        """``axes``: which of the six are explored at all."""
        linear = [m for m in self.body if isinstance(m, nn.Linear)]
        noise = np.exp(self.log_std.detach().numpy())
        return Brain(
            self.scale.mean.numpy().copy(),
            np.sqrt(self.scale.var.numpy() + 1e-4),
            [m.weight.detach().numpy().copy() for m in linear],
            [m.bias.detach().numpy().copy() for m in linear],
            noise if axes is None else noise * axes,
        )


class Critic(nn.Module):
    def __init__(self, width: int, hidden: Sequence[int]) -> None:
        super().__init__()
        self.scale = Running(width)
        self.body = layers(width, hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(self.scale(x)).squeeze(-1)


def save(path: str | Path, actor: Actor, about: dict[str, Any], **more: nn.Module) -> None:
    """One file with everything a robot needs to know about the network."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".part")
    torch.save(
        {
            "about": json.dumps(about),
            "width": actor.width,
            "hidden": list(actor.hidden),
            "actor": actor.state_dict(),
            **{k: v.state_dict() for k, v in more.items()},
        },
        new,
    )
    new.replace(path)


def load(path: str | Path) -> tuple[Actor, dict[str, Any], dict[str, Any]]:
    """The actor, what was written about it, and the rest of the file."""
    data = torch.load(io.BytesIO(Path(path).read_bytes()), weights_only=True)
    actor = Actor(int(data["width"]), data["hidden"], 0.0)
    actor.load_state_dict(data["actor"])
    return actor.eval(), json.loads(data["about"]), data
