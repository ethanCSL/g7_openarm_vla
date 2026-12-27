r"""Is the residual worth anything? Asked on recordings that neither the parameters nor the
network have seen.

Better replays alone do not answer it. Three ways to be fooled are looked at one by one:

free space    While the parts are apart the residual must be nothing at all, and the replays the
              same as without it, to the last digit.
parameters    A network can also just make up for parameters that were found a little wrong. J is
              the change of the replays with the parameters (sensitivity.py), D the change the
              residual makes. The share of D that some change of the parameters could have made as
              well is 1 - min_a |D - J a|^2 / |D|^2. Searching the parameters once more on all the
              windows the network was trained on ("refit") is the same question asked in earnest.
the truth     In a rehearsal the missing force is known (unmodelled.py) and can be compared with
              the one that was learned. And there the residual can be put on top of the true
              parameters: one that made up for wrong parameters does harm there.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .identify import Problem
from .residual import Residual, Trace
from .sensitivity import STEP
from .simulator import Motion
from .unmodelled import Unmodelled

MOVING = {"helix": 3.0}  # deg/s from which on the direction of rubbing is certain
MOVING_ALONG = 1.0  # mm/s, for everything else


@dataclass
class Variant:
    """One way to simulate the unseen windows."""

    name: str
    point: np.ndarray  # (K,) in the unit cube
    residual: Residual | None = None
    beyond: Unmodelled | None = None  # the made-up robot's own secret: as good as it can get


@dataclass
class Measured:
    variant: Variant
    motion: Motion
    chi2: np.ndarray  # (W, G)
    errors: dict[str, np.ndarray]  # group -> (W,) rms in mm or deg


@dataclass
class Verdict:
    windows: int
    trials: list[str]
    of_trial: np.ndarray  # (W,) index into trials
    apart: np.ndarray  # (W,) not mated at the start
    measured: list[Measured]
    costs: dict[str, dict[str, float]]  # variant -> "all", "apart", "mated" and every trial
    gain: tuple[float, float, float] = (0.0, 0.0, 0.0)  # of the residual: cost, 95% interval
    free: dict[str, float] = field(default_factory=dict)
    share: float | None = None  # of the residual's effect that parameters could have as well
    learned: dict[str, float] = field(default_factory=dict)  # against the known missing force
    curve: tuple[np.ndarray, ...] | None = None  # place, true and learned force of every tick

    def of(self, name: str) -> Measured:
        return next(m for m in self.measured if m.variant.name == name)


def measure(problem: Problem, variant: Variant) -> Measured:
    sim: Any = problem.sim
    if variant.beyond is not None:
        sim.beyond = variant.beyond
    try:
        motion = problem.replay(variant.point[None], variant.residual)
    finally:
        if variant.beyond is not None:
            sim.beyond = None
    chi2 = problem.loss.mean_chi2(motion, 1)[0]
    return Measured(variant, motion, chi2, problem.loss.errors(motion))


def _cost(problem: Problem, chi2: np.ndarray, some: np.ndarray) -> float:
    """problem.loss.cost of the windows ``some`` alone."""
    loss = problem.loss
    used = (loss.count > 0)[some]
    from .loss import soften

    per_group = np.sum(soften(chi2[some]) * used, axis=0) / np.maximum(used.sum(axis=0), 1)
    return float(per_group @ loss.weight / loss.weight.sum())


def judge(
    problem: Problem,
    variants: Sequence[Variant],
    before: str,
    after: str,
    beyond: Unmodelled | None = None,
    seed: int = 0,
) -> Verdict:
    """``before`` and ``after``: the names of the variants without and with the residual."""
    windows, trials = problem.windows, problem.trials
    W = len(windows)
    used = sorted({w.trial for w in windows})
    of_trial = np.array([used.index(w.trial) for w in windows])
    apart = np.array(problem.loss.apart)
    measured = [measure(problem, v) for v in variants]
    parts = {"all": np.arange(W), "apart": np.flatnonzero(apart), "mated": np.flatnonzero(~apart)}
    parts |= {trials[k].name: np.flatnonzero(of_trial == i) for i, k in enumerate(used)}
    out = Verdict(
        windows=W,
        trials=[trials[k].name for k in used],
        of_trial=of_trial,
        apart=apart,
        measured=measured,
        costs={
            m.variant.name: {k: _cost(problem, m.chi2, v) for k, v in parts.items() if len(v)}
            for m in measured
        },
    )
    a, b = out.of(before), out.of(after)
    # Windows of one recording are not independent: whole recordings are drawn first.
    rng, drawn = np.random.default_rng(seed), []
    for _ in range(1000):
        some = np.concatenate(
            [rng.choice(g, len(g)) for g in (parts[t] for t in rng.choice(out.trials, len(used)))]
        )
        drawn.append(_cost(problem, a.chi2, some) - _cost(problem, b.chi2, some))
    low, high = np.percentile(drawn, [2.5, 97.5])
    out.gain = (out.costs[before]["all"] - out.costs[after]["all"], float(low), float(high))
    out.free = free_space(a.motion, b.motion, b.variant.residual)
    out.share = parameters_share(problem, a, b)
    if beyond is not None and b.motion.trace is not None and b.variant.residual is not None:
        out.learned, out.curve = against_truth(problem, b.motion.trace, b.variant.residual, beyond)
    return out


def free_space(plain: Motion, with_it: Motion, residual: Residual | None) -> dict[str, float]:
    trace = with_it.trace
    if trace is None or residual is None:
        return {}
    size = np.abs(trace.wrench) / residual.settings.bounds
    shut = trace.gate == 0.0
    never = np.all(shut, axis=1)
    moved = np.abs(plain.moving[never] - with_it.moving[never]).max(initial=0.0)
    open_ = trace.gate > 0.99
    return {
        "ticks_apart": float(shut.mean()),
        "largest_apart": float(size[shut].max(initial=0.0)),  # share of the limit
        "windows_apart": float(never.sum()),
        "difference_apart": float(moved),  # m, or of a rotation matrix
        "rms_touching": float(np.sqrt(np.mean(size[open_] ** 2))) if np.any(open_) else 0.0,
        "at_limit": float(np.mean(size[open_].max(axis=1) > 0.95)) if np.any(open_) else 0.0,
    }


def parameters_share(problem: Problem, before: Measured, after: Measured) -> float:
    """How much of what the residual does to the replays the parameters could do as well."""
    loss, K, W = problem.loss, len(problem.task.space), len(problem.windows)
    point = before.variant.point
    up = np.clip(point + STEP * np.eye(K), 0.0, 1.0)
    down = np.clip(point - STEP * np.eye(K), 0.0, 1.0)
    motion = problem.replay(np.concatenate([up, down]))
    width = np.diag(up - down)
    rows, target = [], []
    for w in range(W):
        plain = loss.whitened(before.motion, w, w)
        change = loss.whitened(after.motion, w, w)
        high = [loss.whitened(motion, p * W + w, w) for p in range(K)]
        low = [loss.whitened(motion, (K + p) * W + w, w) for p in range(K)]
        for g in range(len(loss.groups)):
            # The same say as in the cost, where a window that is far off counts less.
            chi2 = float(np.sum(np.clip(plain[g], -1e3, 1e3) ** 2))
            a = np.sqrt(loss.pull(w, g, chi2))
            stack = np.stack([(high[p][g] - low[p][g]) / width[p] for p in range(K)])
            rows.append(a * np.nan_to_num(np.clip(stack, -1e4, 1e4)))
            target.append(a * np.nan_to_num(np.clip(change[g] - plain[g], -1e3, 1e3)))
    J, d = np.concatenate(rows, axis=1).T, np.concatenate(target)
    total = float(d @ d)
    if total < 1e-12:
        return 0.0
    left = d - J @ np.linalg.lstsq(J, d, rcond=1e-6)[0]
    return 1.0 - float(left @ left) / total


def against_truth(
    problem: Problem, trace: Trace, residual: Residual, beyond: Unmodelled
) -> tuple[dict[str, float], tuple[np.ndarray, ...] | None]:
    """The learned force against the one that was put into the made-up robot, at the same places
    and speeds. Only while it moves: at rest rubbing holds with whatever it takes."""
    task = problem.task
    helix = task.coupling.kind == "helix"
    name, column = ("turn", 5) if helix else ("s", 0)
    names = residual.settings.names
    mine = [names.index(n) for n in (name, f"brake {name}") if n in names]
    if not mine:
        return {}, None
    c = trace.coords
    step = np.diff(c[..., column], axis=1)
    if helix:
        step -= 360.0 * np.round(step / 360.0)
    speed = np.concatenate([step[:, :1], step], axis=1) * task.windows.hz
    touch = float(task.mujoco.get("touch", residual.settings.touch))
    kind, past = task.coupling.kind, c[..., 0] - touch
    true = beyond.pushing(kind, past, c[..., 0], c[..., 5])
    true = true - np.sign(speed) * beyond.rubbing(kind, past, c[..., 0], c[..., 5], speed)
    got = np.zeros_like(speed)
    for i in mine:  # a brake has a size, the motion gives it its sign
        got += trace.wrench[..., i] * (-np.sign(speed) if names[i].startswith("brake") else 1.0)
    mated = ~np.array(problem.loss.apart)[:, None]
    slow = MOVING.get(task.coupling.kind, MOVING_ALONG)
    on = mated & (np.abs(speed) > slow) & (trace.gate > 0.99)
    if np.count_nonzero(on) < 10:
        return {}, None
    t, g = true[on], got[on]
    place = np.where(helix, (c[..., 5] + 180.0) % 360.0 - 180.0, c[..., 0])[on]
    others = [i for i in range(len(names)) if i not in mine]
    spent = np.abs(trace.wrench[..., others]) / residual.settings.bounds[others]
    return {
        "ticks": float(on.sum()),
        "correlation": float(np.corrcoef(t, g)[0, 1]) if np.std(g) > 0 else 0.0,
        "slope": float(t @ g / (t @ t)),
        "rms_true": float(np.sqrt(np.mean(t**2))),
        "rms_left": float(np.sqrt(np.mean((t - g) ** 2))),
        "others": float(np.sqrt(np.mean(spent[on] ** 2))) if others else 0.0,
    }, (place, np.sign(speed[on]), t, g)
