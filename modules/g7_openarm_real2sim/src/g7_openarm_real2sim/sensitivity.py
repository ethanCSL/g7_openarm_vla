r"""What the windows can tell about the parameters at all: which ones, and which only together.

J is the change of the whitened residuals (loss.py) with the parameters, by replaying at small
steps to both sides, scaled to the search scale of every parameter. With the weights a the cost
gives to the residuals and n the number of values that err independently of each other,

    F = n sum a J J^T + prior    information
    C = F^-1                     covariance if the noise model is right
    S = C (sum_w g_w g_w^T) C    covariance when it is not, but the recordings err independently;
                                 g_w = n sum a J r is the score of recording w

A parameter pair with a correlation near +-1 cannot be told apart; an eigenvector of C with a
large eigenvalue is a direction in which the parameters can move together unseen.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .identify import Problem

UNKNOWN = 0.35  # standard deviation on a log scale (a factor of 1.4), or share of a linear range
STEP = 0.06  # in the unit cube, to both sides
TIED = 0.9  # correlation from which on two parameters are reported as not separable


@dataclass
class Sensitivity:
    names: list[str]
    scales: list[str]
    spans: np.ndarray  # (K,) width of the range on the search scale
    point: np.ndarray  # (K,) in the unit cube
    information: np.ndarray  # (K, K) on the search scale, prior included
    floor: np.ndarray  # (K,) what a parameter without any effect would seem to have
    covariance: np.ndarray  # C
    sandwich: np.ndarray  # S
    by_group: dict[str, np.ndarray]  # residual group -> (K,) information about every parameter

    @property
    def std(self) -> np.ndarray:
        """(K,) the larger of the two estimates; log scale: a relative error."""
        return np.sqrt(np.maximum(np.diag(self.covariance), np.diag(self.sandwich)))

    @property
    def correlation(self) -> np.ndarray:
        s = np.sqrt(np.diag(self.covariance))
        return np.asarray(self.covariance / np.outer(s, s))

    @property
    def seen(self) -> np.ndarray:
        """(K,) the parameter does change the replays, more than running them again does."""
        return np.asarray(np.diag(self.information) > 4.0 * self.floor)

    @property
    def limit(self) -> np.ndarray:
        """(K,) the standard deviation from which on a parameter counts as unknown."""
        return np.where(np.array(self.scales) == "log", UNKNOWN, UNKNOWN * self.spans / 2)

    def unknown(self) -> np.ndarray:
        """(K,) parameters these windows do not pin down."""
        return np.asarray(~self.seen | (self.std > self.limit))

    def tied(self) -> list[tuple[str, str, float]]:
        """Pairs that only show up together, with their correlation."""
        r, out = self.correlation, []
        for i in range(len(self.names)):
            for j in range(i):
                if abs(r[i, j]) > TIED and self.seen[i] and self.seen[j]:
                    out.append((self.names[j], self.names[i], float(r[i, j])))
        return sorted(out, key=lambda x: -abs(x[2]))

    def directions(self) -> list[tuple[float, np.ndarray]]:
        """Standard deviation and direction (unit vector on the search scale), worst first."""
        values, vectors = np.linalg.eigh(self.covariance)
        return [(float(np.sqrt(max(values[k], 0.0))), vectors[:, k]) for k in np.argsort(-values)]

    def constrained(self, i: int, j: int) -> tuple[float, float]:
        """(a, std): the combination ``x_i + a x_j`` that is known best, and how well. With log
        scales that is the product p_i p_j^a."""
        C = self.covariance[np.ix_([i, j], [i, j])]
        a = -C[0, 1] / C[1, 1]
        return float(a), float(np.sqrt(max(C[0, 0] + 2 * a * C[0, 1] + a * a * C[1, 1], 0.0)))


def _derivatives(
    problem: Problem, point: np.ndarray, step: float, repeats: int
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
    """Per window and group: J (K, m), the squares (K,) that the simulation's own scatter puts
    into J, and the residuals (m,) at ``point``; all weighted, so that J J^T is information."""
    loss, K, W = problem.loss, len(problem.task.space), len(problem.windows)
    up = np.clip(point + step * np.eye(K), 0.0, 1.0)
    down = np.clip(point - step * np.eye(K), 0.0, 1.0)
    points = np.concatenate([up, down, np.tile(point, (2 * repeats, 1))])
    motion = problem.replay(points)
    width = np.diag(up - down) * np.array([p.span for p in problem.task.space.free])
    independent = problem.independent
    for w in range(W):
        each = [loss.whitened(motion, p * W + w, w) for p in range(len(points))]
        for g in range(len(loss.groups)):
            r = np.nan_to_num(np.clip(np.stack([x[g] for x in each]), -1e4, 1e4))
            J = (r[:K] - r[K : 2 * K]) / width[:, None]
            again = r[2 * K :]
            scatter = np.mean(np.sum((again[:repeats] - again[repeats:]) ** 2, axis=1))
            here = again.mean(axis=0)
            # Where the same replay ends differently every time, a value says that much less.
            spread = scatter / 2.0 / max(np.count_nonzero(here), 1)
            pull = loss.pull(w, g, float(np.sum(here**2))) / (1.0 + spread)
            a = np.sqrt(independent * pull)
            yield w, g, a * J, a**2 * scatter / width**2, a * here


def _without_scatter(F: np.ndarray, scatter: np.ndarray) -> np.ndarray:
    """The scatter adds to every squared difference; what is left is the parameters' doing."""
    return np.asarray(F - np.diag(np.minimum(scatter, 0.9 * np.diag(F))))


def _known_before(problem: Problem) -> np.ndarray:
    """The priors, and that nothing is known worse than its range."""
    free = problem.task.space.free
    return np.diag([1.0 / p.span**2 + (1.0 / p.prior**2 if p.prior > 0 else 0.0) for p in free])


def most_telling(problem: Problem, point: np.ndarray, count: int, step: float = STEP) -> list[int]:
    """The ``count`` windows that together say most about all parameters: greedily, the one that
    adds most to log det F. Many windows of a recording show a robot that stands still."""
    K = len(problem.task.space)
    F, scatter = np.zeros((len(problem.windows), K, K)), np.zeros((len(problem.windows), K))
    for w, _, J, noise, _ in _derivatives(problem, point, step, repeats=1):
        F[w] += J @ J.T
        scatter[w] += noise
    F = np.stack([_without_scatter(*x) for x in zip(F, scatter, strict=True)])
    total, left = _known_before(problem), list(range(len(F)))
    out: list[int] = []
    while left and len(out) < count:
        gain = np.linalg.slogdet(total + F[left])[1]
        best = left.pop(int(np.argmax(gain)))
        total = total + F[best]
        out.append(best)
    return sorted(out)


def analyse(problem: Problem, point: np.ndarray, step: float = STEP) -> Sensitivity:
    """``step``: large enough to rise above the simulation's own
    scatter, which is measured by replaying the same point as often."""
    space, names = problem.task.space, [name for name, _ in problem.loss.groups]
    K = len(space)
    F, floor = np.zeros((K, K)), np.zeros(K)
    scores: dict[int, np.ndarray] = {}
    by_group = {name: np.zeros(K) for name in names}
    for w, g, J, noise, here in _derivatives(problem, point, step, repeats=K):
        F += J @ J.T
        floor += noise
        by_group[names[g]] += np.sum(J**2, axis=1)
        key = problem.windows[w].trial
        scores[key] = scores.get(key, np.zeros(K)) + J @ here
    known = _known_before(problem)
    F = _without_scatter(F, floor) + known
    C = np.linalg.inv(F)
    G = np.stack(list(scores.values()))
    n = len(G)
    return Sensitivity(
        names=space.names,
        scales=[p.scale for p in space.free],
        spans=np.array([p.span for p in space.free]),
        point=np.asarray(point, dtype=np.float64),
        information=F,
        floor=floor + np.diag(known),
        covariance=C,
        sandwich=C @ (G.T @ G) @ C * n / max(n - 1, 1),
        by_group=by_group,
    )
