"""Finding the parameters: many replays of the same windows, each with other parameters."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .cmaes import CMAES
from .loss import Loss
from .placement import Placer
from .residual import Probe, Residual
from .simulator import Motion, Simulator, run_all
from .task import Task
from .trials import Trial, Window

ERRS_TOGETHER = 0.1  # s in which the difference of replay and recording keeps its sign


class Problem:
    """A set of windows, ready to be replayed at any point of the parameter space."""

    def __init__(
        self,
        task: Task,
        sim: Simulator,
        trials: Sequence[Trial],
        windows: Sequence[Window],
        placer: Placer,
    ) -> None:
        if not windows:
            raise ValueError("no window can be replayed: is the part grasped and tracked?")
        self.task, self.sim, self.trials, self.windows = task, sim, trials, list(windows)
        self.placer = placer
        self.batch, self.placed = placer.batch(trials, windows)
        self.loss = Loss(task, trials, windows, self.placed, placer.kin[task.moving_hand])

    def replay(self, points: np.ndarray, residual: Residual | None = None) -> Motion:
        """Every window at every point (P, K) of the unit cube, windows fastest."""
        P, W = len(points), len(self.windows)
        values = self.task.space.values(np.repeat(points, W, axis=0))
        return run_all(self.sim, self.batch.pick(np.tile(np.arange(W), P)), values, residual)

    def replay_some(
        self, index: np.ndarray, point: np.ndarray, residual: Residual, probe: Probe
    ) -> Motion:
        """The windows ``index``, once each, at one point, with a probe on top of the residual."""
        values = self.task.space.values(np.repeat(point[None], len(index), axis=0))
        return run_all(self.sim, self.batch.pick(index), values, residual, probe)

    def mean_chi2(self, points: np.ndarray, residual: Residual | None = None) -> np.ndarray:
        return self.loss.mean_chi2(self.replay(points, residual), len(points))

    def cost(self, points: np.ndarray, residual: Residual | None = None) -> np.ndarray:
        """(P,), what was known beforehand included."""
        prior = np.sum(self.task.space.prior_residuals(points) ** 2, axis=1)
        return self.loss.cost(self.mean_chi2(points, residual)) + prior / self.independent

    @property
    def independent(self) -> float:
        """How many of the compared values err independently: neighbours in time do not."""
        return max(float(self.loss.count.sum()) / (ERRS_TOGETHER * self.task.windows.hz), 1.0)

    def only(self, index: Sequence[int]) -> Problem:
        """The same with fewer windows."""
        return Problem(
            self.task, self.sim, self.trials, [self.windows[i] for i in index], self.placer
        )


@dataclass
class Search:
    best: np.ndarray  # (K,) in the unit cube: the mean of the last generations
    history: list[dict] = field(default_factory=list)  # one entry per generation


def search(
    problem: Problem,
    generations: int = 40,
    size: int = 16,
    sigma: float = 0.25,
    seed: int = 0,
    start: np.ndarray | None = None,
    stop_spread: float = 0.01,
    report: Callable[[str], None] = lambda _: None,
) -> Search:
    space = problem.task.space
    cma = CMAES(space.initial() if start is None else start, sigma, size, seed)
    history: list[dict] = []
    for generation in range(generations):
        points = cma.ask()
        cost = problem.cost(points)
        cma.tell(cost)
        mean = np.clip(cma.mean, 0.0, 1.0)
        history.append(
            {
                "mean": mean,
                "spread": cma.spread,
                "best_cost": float(cost.min()),
                "median_cost": float(np.median(cost)),
                "best_point": points[int(np.argmin(cost))],
            }
        )
        found = space.values(mean)
        report(
            f"{generation:3d}  cost {cost.min():8.3f} (median {np.median(cost):8.3f})  "
            + "  ".join(f"{p.name} {float(found[p.name][0]):.4g}" for p in space.free)
        )
        if np.all(cma.spread < stop_spread):
            break
    # One generation's mean still jumps about; what it jumps about is the answer.
    last = np.stack([h["mean"] for h in history[-5:]])
    return Search(last.mean(axis=0), history)
