"""Stage 2: go on learning on the robot, from few episodes.

Off-policy, after ResFiT and RLPD: an ensemble of critics with layer norm, several updates for
every step of the robot, half of every batch from the simulation, and an actor that is held to
the one stage 1 ended with. Everything it needs of an episode is what the network saw, what it
did, and how it ended: the same out of the simulation and out of a log of node.py.

    simulated episodes --\\
                          >-- Learner -- actor.pt -- node.py on the robot, or a pretended robot
    robot's episodes ----/

Rewards come from ``seen`` too, so none of this needs OptiTrack; a person says how a run ended.
"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .network import Actor, load, save
from .observe import NOW
from .settings import Setup

OUTCOMES = ("unknown", "success", "failure", "time")  # of a run on the robot


@dataclass(frozen=True)
class Settings:
    critics: int = 5
    hidden: tuple[int, ...] = (128, 128)
    batch: int = 256
    updates: int = 4  # for every step of the robot
    ahead: int = 5  # steps of reward before the critics are asked
    gamma: float = 0.99
    follow: float = 0.005  # of the target critics
    rate: float = 3e-4
    anchor: float = 1.0  # pulls the actor to the one it started from
    every: int = 4  # updates of the critics for one of the actor
    warm: int = 4000  # updates of the critics alone, on the simulation, before the first run
    explore: float = 0.15  # standard deviation of the action on the robot
    share: float = 0.5  # of a batch that comes from the robot


@dataclass
class Episode:
    seen: np.ndarray  # (T + 1, width)
    action: np.ndarray  # (T, 6)
    outcome: str  # one of OUTCOMES
    seed: int = -1  # of the simulated Draw

    def __post_init__(self) -> None:
        if self.outcome not in OUTCOMES[1:]:
            raise ValueError(f"an episode has to end as one of {OUTCOMES[1:]}")
        if len(self.seen) != len(self.action) + 1:
            raise ValueError("one more observation than actions")


def rewards(setup: Setup, episode: Episode) -> np.ndarray:
    """(T,) with the weights of [training], but only from what the robot measures. The turns on
    a thread cannot be told from the hand's depth well enough: there only the end counts."""
    t, dt = setup.training, 1.0 / setup.correction.hz
    after = episode.seen[1:]
    out = dt * (t.second + t.effort * np.mean(episode.action**2, axis=1))
    over = np.max(np.abs(after[:, NOW + 5 : NOW + 11]), axis=1) - 1.0  # in budgets
    out = out + dt * t.overload * np.clip(over, 0.0, 3.0)
    if not setup.helix:
        depth = np.clip(episode.seen[:, NOW] * 10.0 / setup.goal.depth, 0.0, 1.0)
        out = out + t.progress * np.diff(np.maximum.accumulate(depth))
    out[-1] += {"success": t.success, "failure": t.failure}.get(episode.outcome, 0.0)
    return out


class Memory:
    """Steps with the next ``ahead`` rewards already added up."""

    KEYS = ("seen", "action", "gain", "then", "keep")

    def __init__(self, setup: Setup, how: Settings) -> None:
        self.setup, self.how = setup, how
        self.parts: dict[str, list[np.ndarray]] = {k: [] for k in self.KEYS}
        self.data: dict[str, torch.Tensor] = {}
        self.count = 0

    def add(self, episode: Episode) -> int:
        g, n, T = self.how.gamma, self.how.ahead, len(episode.action)
        r = np.r_[rewards(self.setup, episode), np.zeros(n)]
        gain = sum(g**k * r[k : k + T] for k in range(n))
        end = np.minimum(np.arange(T) + n, T)
        keep = g ** (end - np.arange(T))
        if episode.outcome != "time":  # nothing comes after a success or a failure
            keep = np.where(end == T, 0.0, keep)
        rows = (episode.seen[:-1], episode.action, gain, episode.seen[end], keep)
        for k, v in zip(self.KEYS, rows, strict=True):
            self.parts[k].append(np.asarray(v, dtype=np.float32))
        self.count += T
        self.data = {}
        return T

    def draw(self, size: int, rng: np.random.Generator) -> list[torch.Tensor]:
        if not self.data:
            self.parts = {k: [np.concatenate(v)] for k, v in self.parts.items()}
            self.data = {k: torch.from_numpy(v[0]) for k, v in self.parts.items()}
        rows = torch.from_numpy(rng.integers(self.count, size=size))
        return [self.data[k][rows] for k in self.KEYS]


class _Many(nn.Module):
    """One linear layer for each of ``n`` networks."""

    def __init__(self, n: int, width: int, out: int, norm: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, width, out))
        self.bias = nn.Parameter(torch.zeros(n, 1, out))
        for w in self.weight:
            nn.init.orthogonal_(w, 1.0 if norm else 0.1)
        self.norm = norm
        if norm:
            self.gain = nn.Parameter(torch.ones(n, 1, out))
            self.shift = nn.Parameter(torch.zeros(n, 1, out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.baddbmm(self.bias, x, self.weight)
        if not self.norm:
            return x
        x = nn.functional.layer_norm(x, x.shape[-1:])
        return nn.functional.elu(x * self.gain + self.shift)


class Critics(nn.Module):
    def __init__(self, n: int, width: int, hidden: Sequence[int]) -> None:
        super().__init__()
        sizes = [width + 6, *hidden]
        body = [_Many(n, a, b, True) for a, b in pairwise(sizes)]
        self.n, self.body = n, nn.Sequential(*body, _Many(n, sizes[-1], 1, False))

    def forward(self, seen: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """(n, B)"""
        x = torch.cat([seen, action], -1)
        return self.body(x.expand(self.n, *x.shape)).squeeze(-1)


class Learner:
    def __init__(
        self, setup: Setup, actor: Actor, how: Settings | None = None, seed: int = 0
    ) -> None:
        torch.manual_seed(seed)
        self.setup, self.how, self.rng = setup, how or Settings(), np.random.default_rng(seed)
        self.actor = copy.deepcopy(actor).train()
        self.first = copy.deepcopy(actor).eval().requires_grad_(False)
        self.actor.log_std.requires_grad_(False)
        self.actor.log_std.fill_(float(np.log(self.how.explore)))
        self.critics = Critics(self.how.critics, actor.width, self.how.hidden)
        self.slow = copy.deepcopy(self.critics).requires_grad_(False)
        self.optimisers = (
            torch.optim.Adam(self.critics.parameters(), lr=self.how.rate),
            torch.optim.Adam(self.actor.body.parameters(), lr=self.how.rate),
        )
        self.prior, self.robot = Memory(setup, self.how), Memory(setup, self.how)
        self.axes = torch.as_tensor(setup.size > 0, dtype=torch.float32)
        self.count = 0

    def _batch(self) -> list[torch.Tensor]:
        size, mine = self.how.batch, round(self.how.share * self.how.batch)
        if not self.robot.count:
            mine = 0
        elif not self.prior.count:
            mine = size
        parts = [
            m.draw(n, self.rng) for m, n in ((self.robot, mine), (self.prior, size - mine)) if n
        ]
        return [torch.cat(x) for x in zip(*parts, strict=True)]

    def update(self, times: int, actor: bool = True) -> dict[str, float]:
        h, about = self.how, {"critic": 0.0, "value": 0.0, "moved": 0.0}
        for _ in range(times):
            seen, action, gain, then, keep = self._batch()
            here, there = self.actor.scale(seen), self.actor.scale(then)
            with torch.no_grad():
                noise = (h.explore * torch.randn(len(then), 6)).clamp(-2 * h.explore, 2 * h.explore)
                after = (self.actor(then) + noise * self.axes).clamp(-1.0, 1.0)
                two = torch.randperm(h.critics)[:2]
                goal = gain + keep * self.slow(there, after)[two].min(0).values
            q = self.critics(here, action)
            loss = nn.functional.huber_loss(q, goal.expand_as(q), delta=5.0) * h.critics
            self.optimisers[0].zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.critics.parameters(), 10.0)
            self.optimisers[0].step()
            with torch.no_grad():
                for slow, fast in zip(
                    self.slow.parameters(), self.critics.parameters(), strict=True
                ):
                    slow.lerp_(fast, h.follow)
            self.count += 1
            about["critic"] = float(loss.detach()) / h.critics
            if actor and self.count % h.every == 0:
                about |= self._improve(seen, here)
        return about

    def _improve(self, seen: torch.Tensor, here: torch.Tensor) -> dict[str, float]:
        mine = self.actor(seen)
        value = self.critics(here, mine).mean(0)
        moved = (((mine - self.first(seen)) * self.axes) ** 2).sum(-1).mean()
        loss = -value.mean() / value.detach().abs().mean().clamp(min=1.0) + self.how.anchor * moved
        self.optimisers[1].zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.actor.body.parameters(), 1.0)
        self.optimisers[1].step()
        return {"value": float(value.detach().mean()), "moved": float(moved.detach()) ** 0.5}

    def warm(self) -> None:
        """The critics learn from the simulation what the first actor is worth."""
        if self.prior.count:
            self.update(self.how.warm, actor=False)

    def learn(self, episode: Episode) -> dict[str, float]:
        """After every run of the robot, while it is being set up again."""
        return self.update(self.how.updates * self.robot.add(episode))

    def write(self, path: Path, explore: bool, **about: Any) -> None:
        """The robot explores with a network that says so; the final one does not."""
        about |= {"setup": self.setup.name, "explore": self.how.explore if explore else 0.0}
        save(path, self.actor, about, critics=self.critics)


# ---------------------------------------------------------------- a pretended robot


def pretend(
    setup: Setup,
    robot: Setup,
    start: Path | None,
    folders: Sequence[Path],
    out: Path,
    how: Settings | None = None,
    minutes: float = 30.0,
    between: float = 15.0,
    look: float = 5.0,
    prior: int = 400,
    judged: int = 64,
    workers: int = 3,
    seed: int = 0,
    say: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Stage 2 on a simulated robot, ``robot``, that differs from ``setup``, the one of stage 1.
    ``start`` None: from an actor that does nothing and without the simulation's episodes.
    ``between``: s to put the parts back, robot time as well. ``look``: robot minutes between two
    comparisons on ``judged`` episodes that it never learns from."""
    from .contact import width_of
    from .env import reach_of
    from .fleet import Fleet, rollouts_of

    how = how or Settings()
    known = replace(setup, shape=replace(setup.shape, dt=setup.training.dt))
    hidden = replace(robot, shape=replace(robot.shape, dt=setup.training.dt))
    if start is None:
        actor = Actor(width_of(setup), setup.network.hidden, setup.network.log_std)
    else:
        actor = load(start)[0]
    learner = Learner(setup, actor, how, seed)
    if start is not None and prior:
        fleet = Fleet(known, workers, 8, folders, seed=seed)
        draws = reach_of(known, folders).draws(prior, 500_000 + 10_000 * seed)
        for episode in fleet.rollouts(draws, learner.actor.brain(setup.size > 0)):
            learner.prior.add(episode)
        fleet.close()
        learner.warm()
        say(f"{learner.prior.count} steps of the simulation")
    fleet = Fleet(hidden, workers, 8, folders, seed=seed)
    exam = reach_of(hidden, folders).draws(judged, 40_000)
    runs = reach_of(hidden, folders).draws(int(minutes * 60 / between) + 1, 600_000 + 10_000 * seed)
    mine, rng = None, np.random.default_rng([seed, 3])
    rows: list[dict[str, Any]] = []
    out.mkdir(parents=True, exist_ok=True)
    clock, following = 0.0, 0.0
    good: list[bool] = []
    began = time.time()
    for k, draw in enumerate(runs):
        if clock >= following or clock >= minutes * 60:
            reports = fleet.play(exam, learner.actor.brain())
            row = {
                "minutes": round(clock / 60, 1),
                "episodes": k,
                "success": float(np.mean([r["success"] for r in reports])),
                "mated": float(np.mean([r["mated"] for r in reports])),
                "peak": float(np.median([r["peak"][0] for r in reports])),
                "training": float(np.mean(good[-20:])) if good else None,
                "computing": round((time.time() - began) / 60, 1),
            }
            rows.append(row)
            say(json.dumps(row))
            (out / "finetune.json").write_text(json.dumps(rows))
            learner.write(out / "finetuned.pt", explore=False, minutes=row["minutes"])
            following += look * 60
            if clock >= minutes * 60:
                break
        if mine is None:
            from .env import Episodes

            mine = Episodes(hidden, 1, folders, seed=seed)
        episode = rollouts_of(mine, [draw], learner.actor.brain(setup.size > 0), rng)[0]
        good.append(episode.outcome == "success")
        clock += len(episode.action) / setup.correction.hz + between
        learner.learn(episode)
    fleet.close()
    return rows


# ---------------------------------------------------------------- the robot


def episode_of(path: Path, live: bool = True) -> Episode | None:
    """A log of node.py; None if nobody said how it ended or the correction was not live. With
    ``live`` False any run will do: what the policy wanted is in all of them."""
    with np.load(path) as data:
        about = json.loads(str(data["about"]))
        if live and (about.get("mode") != "live" or about.get("outcome", "unknown") == "unknown"):
            return None
        fine = ~data["stopped"].astype(bool)
        rows = np.flatnonzero(data["decided"].astype(bool) & fine)
        if len(rows) < 10:
            return None
        ended = about.get("outcome", "unknown")
        ended = "time" if ended == "unknown" else ended
        return Episode(data["seen"][rows], data["action"][rows[:-1]], ended)


def follow(
    learner: Learner,
    logs: Path,
    out: Path,
    idle: float = 1.0,
    until: Callable[[], bool] = lambda: False,
    say: Callable[[str], None] = print,
) -> None:
    """Learns from every new log in ``logs`` and writes ``out`` after each one. The node reads
    it again at the next ``wbc start``."""
    learner.write(out, explore=True, episodes=0)
    known: set[Path] = set()
    episodes, seconds = 0, 0.0
    while not until():
        new = sorted(set(logs.glob("*.npz")) - known)
        for path in new:
            known.add(path)
            episode = episode_of(path)
            if episode is None:
                say(f"{path.name}: left out, not live or without an outcome")
                continue
            about = learner.learn(episode)
            episodes, seconds = episodes + 1, seconds + len(episode.action) / 50.0
            learner.write(out, explore=True, episodes=episodes)
            say(
                f"{path.name}: {episode.outcome}; {episodes} runs, {seconds / 60:.1f} min moving, "
                f"{about['moved']:.2f} away from the first network"
            )
        if not new:
            time.sleep(idle)
