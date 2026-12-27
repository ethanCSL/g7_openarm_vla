r"""Training the residual: measure what every force does to the replays, then let the network
choose the forces.

A round has three steps.

1. Every window in which the parts come near each other is replayed with the network as it is,
   and again for every force and every stretch of 0.15 s, with that one output nudged a little.
   The changes of the whitened differences e (loss.py) are the columns of J.
2. For small changes d of the network's output the chi^2 of a window is then known without any
   further replay, chi^2(d) = |e + J d|^2, and so is its gradient. The network is trained on

       sum of soft(chi^2 / n) + effort * mean (force / limit)^2,

   the loss of the identification. ``effort`` makes no force the answer wherever force does not
   help. The output may not move further than ``far``: beyond, the nudges say nothing.
3. The windows of recordings that are not trained on (``check``) say whether it got better. The
   best network of all rounds is kept.

This took the place of PPO, which knows of a replay only whether it went well. On the rehearsals
it did no better than the steady brake below: the noise it has to explore with was as large as
what it was looking for. The simulator can be asked what a force does, so it is asked.

It starts from the best brake that is the same everywhere. That is one number and easily found,
and a network that does not do better is not worth having. Where no such brake helps it starts a
little on: below zero a brake is off, and a nudge changes nothing.

The parameters stay where the identification put them. The trials for the check are not trained
on, and neither may be the ones the result is reported on.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from .identify import Problem
from .loss import SOFT
from .residual import Net, Probe, Residual
from .simulator import Motion

MOST = 1e3  # standard deviations: a replay that flies apart is not the whole gradient
AT_ONCE = 2048  # replays whose motions are kept at the same time


@dataclass(frozen=True)
class Settings:
    rounds: int = 6
    hold: int = 15  # control ticks a nudge lasts
    nudge: float = 0.06  # of what goes into tanh
    far: float = 0.08  # that it may change in a round, likewise
    steps: int = 150  # of the optimiser in a round
    rate: float = 1e-3
    effort: float = 0.1
    decay: float = 0.3  # of the weights: with few recordings a simple rule is the better guess
    levels: tuple[float, ...] = (0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45)  # of a brake's limit
    seed: int = 0


@dataclass
class Learned:
    residual: Residual  # the best one on the check windows, maybe the steady one
    best: float  # its check cost
    steady: Residual  # the best brake that is the same everywhere, blank if none helps
    costs: list[tuple[int, float]] = field(default_factory=list)  # round, check cost
    history: list[dict[str, float]] = field(default_factory=list)


@dataclass
class Effect:
    """What the residual saw and said in some windows, and chi^2(d) of every window and group:
    base + 2 slope d + d bend d, for d the changes of its output in every stretch."""

    senses: torch.Tensor  # (W, T, O)
    said: torch.Tensor  # (W, T, C)
    gate: torch.Tensor  # (W, T)
    base: torch.Tensor  # (W, G)
    slope: torch.Tensor  # (W, G, S C)
    bend: torch.Tensor  # (W, G, S C, S C)


def _whitened(problem: Problem, motion: Motion, row: int, window: int) -> list[np.ndarray]:
    values = problem.loss.whitened(motion, row, window)
    return [np.clip(np.nan_to_num(x, nan=MOST), -MOST, MOST) for x in values]


def measure(
    problem: Problem,
    index: np.ndarray,
    point: np.ndarray,
    residual: Residual,
    cfg: Settings,
    rng: np.random.Generator,
) -> Effect:
    """Replay the windows ``index`` as they are and with every nudge."""
    outputs = len(residual.settings.names)
    stretches = int(np.ceil((problem.batch.ticks - 1) / cfg.hold))
    D, W, G = stretches * outputs, len(index), len(problem.loss.groups)
    none = Probe(np.zeros((W, stretches, outputs)), cfg.hold)
    plain = problem.replay_some(index, point, residual, none)
    assert plain.trace is not None
    base, slope, bend = np.zeros((W, G)), np.zeros((W, G, D)), np.zeros((W, G, D, D))
    several = max(AT_ONCE // D, 1)
    for start in range(0, W, several):
        some = index[start : start + several]
        # Up or down by chance: friction answers the two differently.
        size = cfg.nudge * rng.choice([-1.0, 1.0], (len(some), D))
        extra = np.zeros((len(some), D, D))
        extra[:, np.arange(D), np.arange(D)] = size
        probe = Probe(extra.reshape(-1, stretches, outputs), cfg.hold)
        motion = problem.replay_some(np.repeat(some, D), point, residual, probe)
        for i, w in enumerate(some):
            e = _whitened(problem, plain, start + i, w)
            nudged = [_whitened(problem, motion, i * D + k, w) for k in range(D)]
            for g in range(G):
                J = np.stack([(nudged[k][g] - e[g]) / size[i, k] for k in range(D)], axis=1)
                base[start + i, g] = e[g] @ e[g]
                slope[start + i, g], bend[start + i, g] = J.T @ e[g], J.T @ J
    trace = plain.trace
    return Effect(
        *(torch.tensor(x) for x in (trace.senses, trace.said, trace.gate, base, slope, bend))
    )


class Trained(nn.Module):
    """residual.Net with weights that can be trained."""

    def __init__(self, net: Net) -> None:
        super().__init__()
        self.w = nn.ParameterList([nn.Parameter(torch.tensor(np.array(w))) for w, _ in net.layers])
        self.b = nn.ParameterList([nn.Parameter(torch.tensor(np.array(b))) for _, b in net.layers])

    def net(self) -> Net:
        pairs = zip(self.w, self.b, strict=True)
        return Net([(w.detach().numpy().copy(), b.detach().numpy().copy()) for w, b in pairs])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for w, b in zip(self.w[:-1], self.b[:-1], strict=True):
            x = torch.tanh(x @ w + b)
        return x @ self.w[-1] + self.b[-1]


def fit(
    trained: Trained, effect: Effect, problem: Problem, index: np.ndarray, far: float, cfg: Settings
) -> tuple[float, float]:
    """Train the network on what was measured. The cost of the windows before and, if the nudges
    can be believed, after."""
    loss, ticks = problem.loss, effect.senses.shape[1]
    count = loss.count[index]
    n = torch.tensor(np.maximum(count, 1.0))
    share = torch.tensor(loss.weight / loss.weight.sum() * (count > 0))
    # The mean over the ticks of a stretch in which the gate lets something through.
    stretch = torch.arange(ticks) // cfg.hold
    open_ = torch.stack(
        [effect.gate * (stretch == s) for s in range(int(stretch.max()) + 1)], dim=2
    )
    open_ = open_ / torch.clamp(open_.sum(dim=1, keepdim=True), min=1e-6)
    optimiser = torch.optim.AdamW(trained.parameters(), lr=cfg.rate, weight_decay=cfg.decay)

    def cost() -> tuple[torch.Tensor, torch.Tensor]:
        said = trained(effect.senses)
        change = said - effect.said
        d = torch.einsum("wts,wtc->wsc", open_, change).flatten(1)
        chi2 = effect.base + 2.0 * torch.einsum("wgd,wd->wg", effect.slope, d)
        chi2 = chi2 + torch.einsum("wgde,wd,we->wg", effect.bend, d, d)
        chi2 = torch.clamp(chi2, min=0.0) / n
        off = (SOFT * torch.log1p(chi2 / SOFT) * share).sum(dim=1).mean()
        gate = effect.gate[..., None]
        effort = (gate * torch.tanh(said) ** 2).mean()
        beyond = (gate * torch.relu(change.abs() - far) ** 2).mean()
        return off, cfg.effort * effort + 10.0 * beyond

    before = float(cost()[0].detach())
    for _ in range(cfg.steps):
        off, rest = cost()
        optimiser.zero_grad()
        (off + rest).backward()
        optimiser.step()
    return before, float(cost()[0].detach())


def learn(
    train: Problem,
    check: Problem,
    point: np.ndarray,
    start: Residual,
    cfg: Settings,
    report: Callable[[str], None] = lambda _: None,
) -> Learned:
    """``point``: the identified parameters in the unit cube."""
    rng = np.random.default_rng(cfg.seed)
    without = train.replay(point[None], Residual.blank(start.settings, start.kind))
    # In the others there is nothing to learn: the gate stays shut.
    assert without.trace is not None
    near = np.flatnonzero(np.any(without.trace.gate > 1e-3, axis=1))
    if not len(near):
        raise ValueError("the parts are never near each other in the windows to train on")
    plain = float(check.cost(point[None])[0])
    report(
        f"without a residual the check windows cost {plain:.3f}; "
        f"the parts are near each other in {len(near)} of {len(train.windows)} windows to train on"
    )
    flat, best = steady(check, point, start, plain, cfg.levels)
    brakes = len(start.settings.channels)
    if flat is not start:
        level = np.tanh(flat.net.layers[-1][1][brakes:]) * start.settings.bounds[brakes:]
        report(f"with a brake of {np.round(level, 3)} everywhere {best:.3f}")
    learned = Learned(flat, best, flat, [(0, plain)])
    trained = Trained(flat.net)
    with torch.no_grad():
        trained.b[-1][brakes:].clamp_(min=cfg.nudge)
    far, last = cfg.far, None
    for number in range(1, cfg.rounds + 1):
        now = Residual(start.settings, start.kind, trained.net(), dict(start.about))
        effect = measure(train, near, point, now, cfg, rng)
        before, after = fit(trained, effect, train, near, far, cfg)
        if last is not None and last[0] - before < 0.25 * (last[0] - last[1]):
            far *= 0.5  # little came of what was foretold: smaller steps from now on
        last = before, after
        now = Residual(start.settings, start.kind, trained.net(), dict(start.about))
        cost = float(check.cost(point[None], now)[0])
        learned.costs.append((number, cost))
        learned.history.append({"round": number, "before": before, "foretold": after, "far": far})
        if cost < learned.best:
            learned.best, learned.residual = cost, now
        report(
            f"round {number}: training windows {before:.3f}, foretold {after:.3f}; "
            f"check cost {cost:.3f} (best {learned.best:.3f})"
        )
    return learned


def steady(
    check: Problem, point: np.ndarray, start: Residual, plain: float, levels: tuple[float, ...]
) -> tuple[Residual, float]:
    """The best brake that is the same at all times, one after the other if there are several,
    and its cost. ``start`` itself if none is better than ``plain``, its own cost."""
    best, cost = start, plain
    for i in range(len(start.settings.channels), len(start.settings.names)):
        base = best
        for level in levels:
            layers = [(np.array(w), np.array(b)) for w, b in base.net.layers]
            layers[-1][1][i] = np.arctanh(level)
            now = Residual(start.settings, start.kind, Net(layers), dict(start.about))
            if (new := float(check.cost(point[None], now)[0])) < cost:
                best, cost = now, new
    return best, cost
