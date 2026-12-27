"""Stage 1: PPO in simulation. The critic sees the truth, the network that acts does not."""

from __future__ import annotations

import contextlib
import json
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .contact import width_of
from .env import PRIVILEGED
from .fleet import Fleet
from .network import Actor, Critic, load, save
from .settings import Setup


def _log_prob(mean: torch.Tensor, log_std: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    z = (action - mean) / torch.exp(log_std)
    return (-0.5 * z**2 - log_std - 0.9189385).sum(-1)


def train(
    setup: Setup,
    out: Path,
    folders: Sequence[Path],
    seed: int = 0,
    threads: int = 2,
    start: Path | None = None,
) -> Path:
    """``start``: go on from this file, at the full size of the errors from the beginning on."""
    t, n = setup.training, setup.training.workers * setup.training.robots
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    quick = replace(setup, shape=replace(setup.shape, dt=t.dt))
    fleet = Fleet(quick, t.workers, t.robots, folders, seed=seed)
    width = width_of(setup)
    actor = Actor(width, setup.network.hidden, setup.network.log_std)
    critic = Critic(width + PRIVILEGED, setup.network.hidden)
    if start is not None:
        actor, _, rest = load(start)
        if actor.width != width:
            raise ValueError(f"{start} sees {actor.width} numbers, this setup gives {width}")
        actor.train()
        with contextlib.suppress(KeyError, RuntimeError):  # stage 2's critics are others
            critic.load_state_dict(rest["critic"])
    movable = [p for net in (actor, critic) for p in net.parameters()]
    optimiser = torch.optim.Adam(movable, lr=t.rate, eps=1e-5)
    recent: deque[dict[str, Any]] = deque(maxlen=300)
    rows, began, iterations = [], time.time(), max(t.steps // (t.rollout * n), 1)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "actor.pt"
    fleet.put(size=0.3 if start is None else 1.0)
    axes = torch.as_tensor(setup.size > 0)
    for k in range(iterations):
        share = k / max(iterations - 1, 1)
        if k % 5 == 0 and start is None:
            fleet.put(size=float(np.clip(0.3 + 0.7 * share / max(t.grow, 1e-6), 0.3, 1.0)))
        for group in optimiser.param_groups:
            group["lr"] = t.rate * (1.0 - 0.8 * share)
        got = fleet.collect(actor.brain(setup.size > 0), t.rollout)
        recent.extend(got.pop("finished"))
        x = {name: torch.as_tensor(v, dtype=torch.float32) for name, v in got.items()}
        with torch.no_grad():
            values = critic(torch.cat([x["seen"], x["truth"]], -1))
            then = critic(torch.cat([x["last"], x["last_truth"]], -1))
            after = critic(torch.cat([x["seen_after"], x["truth_after"]], -1))
        ends = x["ended"]
        # An episode that ran out of time could have gone on.
        rewards = x["reward"] + t.gamma * then * ends * (1 - x["failed"])
        gain, carry = torch.zeros_like(rewards), torch.zeros(n)
        for i in reversed(range(t.rollout)):
            delta = rewards[i] + t.gamma * after * (1 - ends[i]) - values[i]
            carry = delta + t.gamma * t.trace * (1 - ends[i]) * carry
            gain[i], after = carry, values[i]
        goal = (gain + values).reshape(-1)
        flat = [x[name].reshape(n * t.rollout, -1) for name in ("seen", "truth", "action")]
        gain = gain.reshape(-1)
        actor.scale.learn(flat[0])
        critic.scale.learn(torch.cat(flat[:2], 1))
        with torch.no_grad():
            old = _log_prob(actor(flat[0])[:, axes], actor.log_std[axes], flat[2][:, axes])
        kl = 0.0
        for _ in range(t.epochs):
            for batch in torch.randperm(len(goal)).chunk(t.batches):
                mean = actor(flat[0][batch])
                new = _log_prob(mean[:, axes], actor.log_std[axes], flat[2][batch][:, axes])
                ratio, g = torch.exp(new - old[batch]), gain[batch]
                g = (g - g.mean()) / (g.std() + 1e-6)
                surrogate = torch.min(ratio * g, ratio.clamp(1 - t.clip, 1 + t.clip) * g).mean()
                error = critic(torch.cat([flat[0][batch], flat[1][batch]], 1)) - goal[batch]
                loss = -surrogate + 0.5 * torch.nn.functional.huber_loss(
                    error, torch.zeros_like(error), delta=5.0
                )
                loss = loss - t.entropy * actor.log_std[axes].sum()
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(movable, 0.5)
                optimiser.step()
                with torch.no_grad():
                    actor.log_std.clamp_(-2.5, 0.0)
                kl = float((old[batch] - new).mean().detach())
            if kl > 0.03:
                break
        if k % 10 == 9 or k == iterations - 1:
            rows.append(_line(k, iterations, n * t.rollout, began, recent, actor, axes, kl))
            print(json.dumps(rows[-1]), flush=True)
            about = {"setup": setup.name, "seed": seed, "steps": rows[-1]["steps"]}
            save(path, actor, about, critic=critic)
            (out / "progress.json").write_text(json.dumps(rows))
    fleet.close()
    return path


def _line(
    k: int,
    iterations: int,
    size: int,
    began: float,
    recent: Sequence[dict[str, Any]],
    actor: Actor,
    axes: torch.Tensor,
    kl: float,
) -> dict[str, Any]:
    done = list(recent)

    def mean(name: str) -> float:
        return round(float(np.mean([float(d[name]) for d in done])), 3) if done else 0.0

    return {
        "iteration": k + 1,
        "of": iterations,
        "steps": (k + 1) * size,
        "minutes": round((time.time() - began) / 60, 1),
        "success": mean("success"),
        "mated": mean("mated"),
        "progress": mean("progress"),
        "return": mean("return"),
        "seconds": mean("seconds"),
        "peak_s": round(float(np.median([d["peak"][0] for d in done])), 1) if done else 0.0,
        "std": round(float(torch.exp(actor.log_std[axes]).detach().mean()), 3),
        "kl": round(kl, 4),
    }
