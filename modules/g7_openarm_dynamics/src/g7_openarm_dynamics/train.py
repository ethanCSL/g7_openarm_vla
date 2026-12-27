"""Fits a contact model to rollouts, and goes on from an earlier one on recordings of the robot.

    loss = mode + slip + place + parts + robot + smooth

mode    cross entropy; rare modes are drawn more often and the logits put right afterwards
slip    binary cross entropy
place   how far the coordinates by kinematics are off the true ones   \\  Gaussian likelihood, each
parts   way of the parts and load between them, 1 to K ticks ahead     >  term weighted by its own
robot   way, speed and extra torque of the joints (squared error)     /   variance ** ``beta``
smooth  the same for the change from tick to tick of the way

What a data set does not know (the load in recordings) is left out of the loss. The members start
from different weights, and each of them never sees ``hide`` of the trials.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .frames import Arms
from .inputs import Setup, look, plan
from .labels import UNKNOWN
from .model import About, ContactModel, Settings, _doubt_ahead
from .network import Said
from .pool import Errors, Pool, Truth, place_error
from .window import MODES, Window

Say = Callable[[str], None]


@dataclass(frozen=True)
class Training:
    steps: int = 8000
    batch: int = 1024
    rate: float = 2e-3
    decay: float = 1e-4
    beta: float = 0.5  # Seitzer et al. 2022: 0 is the plain likelihood, 1 the squared error
    mode: float = 1.0
    slip: float = 0.5
    place: float = 0.3
    parts: float = 1.0
    robot: float = 0.5
    smooth: float = 0.2
    even: float = 0.5  # 0: modes as often as they are, 1: each of them equally often
    hide: float = 0.15  # share of the trials that a member is not shown
    seed: int = 0
    real: float = 0.5  # share of every batch from the second pool, when there is one
    # Weight of that pool's modes next to the first one's. Recordings have a mode only where it is
    # beyond doubt, so they would teach that a doubtful one never happens.
    real_mode: float = 0.0


def gaussian(mean: Tensor, log_var: Tensor, truth: Tensor, beta: float, seen: Tensor) -> Tensor:
    """Mean over what is known and ``seen`` (E, N) by the member. ``mean`` (E, N, ...), ``truth``
    (N, ...) in the same units, NaN where nobody knows."""
    known = torch.isfinite(truth) * seen.reshape(*seen.shape, *[1] * (truth.dim() - 1))
    off = mean - torch.nan_to_num(truth)
    loss = 0.5 * (off**2 * torch.exp(-log_var) + log_var)
    if beta > 0:
        loss = loss * torch.exp(beta * log_var).detach()
    return _mean(loss, known)


def _mean(loss: Tensor, known: Tensor) -> Tensor:
    """Every member's mean, added up: they have nothing to do with each other."""
    over = tuple(range(1, loss.dim()))
    return ((loss * known).sum(over) / known.sum(over).clamp_min(1)).sum()


def losses(
    said: Said, truth: Truth, now: Tensor, seen: Tensor, model: ContactModel, cfg: Training
) -> dict[str, Tensor]:
    """``now``: coordinates by kinematics; ``seen``: (E, N) which member is shown which window."""
    s, k, e = model.scales, said.parts.shape[2], len(said.parts)
    out = {}
    mode = truth.mode.expand(e, -1)
    out["mode"] = _mean(
        F.cross_entropy(
            said.mode.flatten(0, 1), mode.clamp_min(0).flatten(), reduction="none"
        ).reshape(e, -1),
        seen * (mode != UNKNOWN),
    )
    slip = truth.slip.expand(e, -1, -1)
    out["slip"] = _mean(
        F.binary_cross_entropy_with_logits(said.slip, slip.clamp_min(0), reduction="none"),
        seen[..., None] * (slip >= 0),
    )
    place = place_error(truth, now) / s.place_sd
    out["place"] = gaussian(said.place, said.place_v, place, cfg.beta, seen)
    parts = torch.cat([truth.way, truth.load], -1) / s.parts_sd[:k]
    out["parts"] = gaussian(said.parts, said.parts_v, parts, cfg.beta, seen)
    robot = truth.robot[..., model.setup.joints].flatten(2) / s.robot_sd[:k]
    robot = F.smooth_l1_loss(said.robot, robot.expand_as(said.robot), reduction="none")
    out["robot"] = _mean(2.0 * robot, seen[..., None, None])
    unit = s.parts_sd[:k, :6] / s.parts_sd[0, :6]
    a, b = (torch.diff(x[..., :6] * unit, dim=-2) for x in (said.parts, parts))
    smooth = F.smooth_l1_loss(a, b.expand_as(a), reduction="none")
    out["smooth"] = _mean(smooth, seen[..., None, None])
    return out


class Sampler:
    """Draws windows so that rare modes are not rare in training."""

    def __init__(self, pool: Pool, even: float) -> None:
        self.pool = pool
        mode = pool.mode[pool.ends]
        counts = pool.counts().float()
        weight = torch.where(counts > 0, (counts.clamp_min(1) / counts.sum()) ** -even, 0.0)
        known = mode >= 0
        self.weights = torch.where(known, weight[mode.clamp_min(0)], 1.0)
        self.total = torch.cumsum(self.weights.double(), 0)
        drawn = counts * weight
        # logits learned this way are too high by log(drawn share / real share)
        self.shift = torch.where(
            counts > 0,
            torch.log((drawn / drawn.sum()) / (counts / counts.sum()).clamp_min(1e-9)),
            0.0,
        )

    def __call__(self, n: int, generator: torch.Generator) -> Tensor:
        u = torch.rand(n, generator=generator, device=self.total.device, dtype=torch.float64)
        at = torch.searchsorted(self.total, u * self.total[-1])
        return self.pool.ends[at.clamp_max(len(self.pool) - 1)]


def _drawn(
    model: ContactModel, pool: Pool, ends: Tensor, errors: Errors, g: torch.Generator
) -> tuple[Window, Tensor, Tensor, Truth]:
    """Of the pool, with everything along the axes that the model thinks in."""
    window, q_cmd, grip_cmd, truth = pool.draw(ends, errors, g)
    window, by = model.level(window)
    return window, q_cmd, grip_cmd, truth.seen_from(by)


@torch.no_grad()
def measure(model: ContactModel, pool: Pool, sampler: Sampler, errors: Errors) -> None:
    """Fills in the scales from the training data, without the motions that only bring the parts to
    each other: next to those a contact would look like nothing."""
    g = torch.Generator(pool.device).manual_seed(1)
    seen, planned, place, parts, robot = [], [], [], [], []
    for _ in range(32):
        window, q_cmd, grip_cmd, truth = _drawn(model, pool, sampler(2048, g), errors, g)
        x, slow = look(model.arms, window, model.setup), ~truth.fast
        seen.append(x.history[slow, ::7].flatten(0, 1))
        told, _ = plan(model.arms, window, x, q_cmd, grip_cmd, model.setup)
        planned.append(told[slow].flatten(0, 1))
        place.append(place_error(truth, x.now)[slow])
        parts.append(torch.cat([truth.way, truth.load], -1)[slow])
        robot.append(truth.robot[..., model.setup.joints].flatten(2)[slow])
    s = model.scales
    for name, data in (("history", torch.cat(seen)), ("planned", torch.cat(planned))):
        getattr(s, f"{name}_mean").copy_(data.mean(0))
        sd = data.std(0)
        # What never changes tells nothing, and a tiny change of it later must not shout.
        getattr(s, f"{name}_sd").copy_(torch.where(sd > 1e-3, sd, 1e3))
    s.place_sd.copy_(torch.cat(place).std(0))
    ways = torch.cat(parts)
    size = torch.sqrt(torch.nanmean(ways**2, 0))
    size[:, 6:] = torch.sqrt(torch.nanmean(ways[..., 6:] ** 2, (0, 1)))
    s.parts_sd.copy_(torch.nan_to_num(size, nan=1.0).clamp_min(1e-4))
    s.robot_sd.copy_(torch.sqrt(torch.cat(robot).pow(2).mean(0)).clamp_min(1e-4))
    s.mode_shift.copy_(sampler.shift)


def fit(
    arms: Arms,
    train: Pool,
    check: Pool,
    setup: Setup,
    settings: Settings,
    cfg: Training,
    errors: Errors,
    about: About,
    say: Say = print,
    start: ContactModel | None = None,
    real: Pool | None = None,
) -> ContactModel:
    """``start``: go on from this model, with its scales. ``real``: recordings, ``cfg.real`` of
    every batch comes from them."""
    device = train.device
    model = start or ContactModel(arms, setup, settings, about)
    model = model.to(device).train()
    sampler = Sampler(train, cfg.even)
    more = None if real is None else Sampler(real, cfg.even)
    if start is None:
        measure(model, train, sampler, errors)
    begin = time.time()
    found = _steps(model, sampler, more, check, cfg, errors, say)
    model.eval()
    _doubts(model, check, errors)
    model.about.training = asdict(cfg) | {
        "errors": asdict(errors),
        "seconds": round(time.time() - begin),
        "checked": found,
        "windows": len(train),
    }
    return model


def _steps(
    model: ContactModel,
    sampler: Sampler,
    more: Sampler | None,
    check: Pool,
    cfg: Training,
    errors: Errors,
    say: Say,
) -> dict[str, float]:
    device = sampler.pool.device
    g = torch.Generator(device).manual_seed(cfg.seed)
    optimizer = torch.optim.AdamW(model.net.parameters(), cfg.rate, weight_decay=cfg.decay)
    warm = max(min(500, cfg.steps // 10), 1)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda i: min((i + 1) / warm, 1.0) * 0.5 * (1 + math.cos(math.pi * i / cfg.steps)),
    )
    weights = {k: getattr(cfg, k) for k in ("mode", "slip", "place", "parts", "robot", "smooth")}
    draws = [(sampler, cfg.batch, weights)]
    if more is not None:
        second = round(cfg.batch * cfg.real)
        other = weights | {"mode": cfg.mode * cfg.real_mode}
        draws = [(sampler, cfg.batch - second, weights), (more, second, other)]
    shown = [
        torch.rand(model.members, d.pool.trials, generator=g, device=device) >= cfg.hide
        if model.members > 1
        else torch.ones(1, d.pool.trials, dtype=torch.bool, device=device)
        for d, *_ in draws
    ]
    found: dict[str, float] = {}
    for step in range(cfg.steps):
        total = torch.zeros((), device=device)
        for (draw, n, weight), known in zip(draws, shown, strict=True):
            if n == 0:
                continue
            window, q_cmd, grip_cmd, truth = _drawn(model, draw.pool, draw(n, g), errors, g)
            *fed, place = model.prepared(window, q_cmd, grip_cmd)
            some = losses(model.net(*fed), truth, place, known[:, truth.from_], model, cfg)
            total = total + n / cfg.batch * sum(weight[k] * v for k, v in some.items())
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.net.parameters(), 1.0 * model.members)
        optimizer.step()
        schedule.step()
        if (step + 1) % max(cfg.steps // 8, 1) == 0:
            found = quick(model, check, errors)
            say(f"  step {step + 1}: " + "  ".join(f"{k} {v:.3f}" for k, v in found.items()))
    return found


@torch.no_grad()
def quick(model: ContactModel, pool: Pool, errors: Errors) -> dict[str, float]:
    """A few numbers from the check trials, always the same windows; the members' mean."""
    g = torch.Generator(pool.device).manual_seed(5)
    ends = pool.ends[torch.randint(len(pool), (8192,), generator=g, device=pool.device)]
    window, q_cmd, grip_cmd, truth = _drawn(model, pool, ends, errors, g)
    *fed, place = model.prepared(window, q_cmd, grip_cmd)
    said, s = model.net(*fed), model.scales
    k = said.parts.shape[2]
    parts = said.parts.mean(0) * s.parts_sd[:k]
    slow = ~truth.fast
    way, load = (parts[..., :6] - truth.way)[slow], parts[..., 6:] - truth.load
    mode = (said.mode - s.mode_shift).softmax(-1).mean(0).argmax(-1)
    recall = [
        float((mode[truth.mode == i] == i).float().mean())
        for i in range(len(MODES))
        if (truth.mode == i).any()
    ]
    off = place_error(truth, place) - said.place.mean(0) * s.place_sd

    def rms(x: Tensor) -> float:
        return float(torch.sqrt(torch.nanmean(x**2)))

    fast = (parts[..., :6] - truth.way)[~slow][:, -1, :3]
    return {
        "way s mm": rms(way[:, -1, 0]),
        "xy mm": rms(way[:, -1, 1:3]),
        "turn deg": rms(way[:, -1, 5]),
        "force N": rms(load[:, -1, :3]),
        "recall": sum(recall) / max(len(recall), 1),
        "place s mm": rms(off[:, 0]),
        "fast mm": rms(fast) if len(fast) else 0.0,
    }


@torch.no_grad()
def _doubts(model: ContactModel, pool: Pool, errors: Errors) -> None:
    """So that 1 is what the members usually disagree by on trials they have not seen."""
    s = model.scales
    s.doubt_read.fill_(1.0)
    s.doubt_ahead.fill_(1.0)
    if model.members < 2:
        return
    g = torch.Generator(pool.device).manual_seed(6)
    read, ahead = [], []
    for _ in range(8):
        ends = pool.ends[torch.randint(len(pool), (2048,), generator=g, device=pool.device)]
        window, q_cmd, grip_cmd, _ = _drawn(model, pool, ends, errors, g)
        *fed, _ = model.prepared(window, q_cmd, grip_cmd)
        said = model.net(*fed)
        read.append(model._doubt_read(said.mode - s.mode_shift, said.place))
        ahead.append(_doubt_ahead(said))
    s.doubt_read.copy_(torch.sqrt(torch.cat(read).pow(2).mean()))
    s.doubt_ahead.copy_(torch.sqrt(torch.cat(ahead).pow(2).mean(0)))


def split(names: Sequence[str], share: float, seed: int = 0) -> tuple[list[int], list[int]]:
    """Trials to learn from, and trials to check with."""
    order = torch.randperm(len(names), generator=torch.Generator().manual_seed(seed)).tolist()
    cut = max(round(share * len(names)), 1)
    return sorted(order[cut:]), sorted(order[:cut])
