"""CMA-ES (Hansen, The CMA Evolution Strategy: A Tutorial, arXiv:1604.00772) in the unit cube.

It only needs the order of the costs, never a derivative, so it copes with the jumps and the
noise of a contact simulation, and it asks for a whole generation at once, which is what a
simulator with many replays side by side is good at.
"""

from __future__ import annotations

import numpy as np


class CMAES:
    """Ask for points, tell their costs. Points outside the cube are moved onto its faces for the
    simulation and charged for the distance, so the distribution can sit against a limit."""

    def __init__(self, mean: np.ndarray, sigma: float, size: int, seed: int = 0) -> None:
        n = len(mean)
        self.mean, self.sigma, self.size = np.array(mean, dtype=np.float64), float(sigma), size
        self.rng = np.random.default_rng(seed)
        raw = np.log((size + 1) / 2) - np.log(np.arange(1, size + 1))
        self.mu = size // 2
        mu_eff = np.sum(raw[: self.mu]) ** 2 / np.sum(raw[: self.mu] ** 2)
        low = raw[self.mu :]
        mu_eff_low = np.sum(low) ** 2 / np.sum(low**2)
        self.cs = (mu_eff + 2) / (n + mu_eff + 5)
        self.ds = 1 + 2 * max(0.0, np.sqrt((mu_eff - 1) / (n + 1)) - 1) + self.cs
        self.cc = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
        self.c1 = 2 / ((n + 1.3) ** 2 + mu_eff)
        self.cmu = min(1 - self.c1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2) ** 2 + mu_eff))
        # Negative weights for the worse half, scaled so that C stays positive definite.
        limit = min(
            1 + self.c1 / self.cmu,
            1 + 2 * mu_eff_low / (mu_eff + 2),
            (1 - self.c1 - self.cmu) / (n * self.cmu),
        )
        self.w = np.where(raw >= 0, raw / raw[raw > 0].sum(), raw * limit / -raw[raw < 0].sum())
        self.mu_eff = mu_eff
        self.chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.C, self.ps, self.pc = np.eye(n), np.zeros(n), np.zeros(n)
        self.generation = 0
        self._decompose()

    def _decompose(self) -> None:
        values, self.B = np.linalg.eigh((self.C + self.C.T) / 2)
        self.D = np.sqrt(np.maximum(values, 1e-20))

    def ask(self) -> np.ndarray:
        """(size, n) points in the cube."""
        z = self.rng.normal(size=(self.size, len(self.mean)))
        self._x = self.mean + self.sigma * (z * self.D) @ self.B.T
        return np.clip(self._x, 0.0, 1.0)

    def tell(self, cost: np.ndarray) -> None:
        n, outside = len(self.mean), np.sum((self._x - np.clip(self._x, 0.0, 1.0)) ** 2, axis=1)
        cost = np.asarray(cost, dtype=np.float64)
        spread = np.subtract(*np.percentile(cost, [75, 25]))
        cost = cost + outside * (spread + 1e-12) / max(self.sigma**2 * np.mean(self.D**2), 1e-12)
        self.generation += 1
        y = (self._x[np.argsort(cost, kind="stable")] - self.mean) / self.sigma
        step = self.w[: self.mu] @ y[: self.mu]
        self.mean = self.mean + self.sigma * step
        white = self.B @ ((self.B.T @ step) / self.D)
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mu_eff) * white
        length = np.linalg.norm(self.ps)
        seen = np.sqrt(1 - (1 - self.cs) ** (2 * self.generation))
        going = bool(length / seen < (1.4 + 2 / (n + 1)) * self.chi)
        self.pc = (1 - self.cc) * self.pc + going * np.sqrt(
            self.cc * (2 - self.cc) * self.mu_eff
        ) * step
        size = np.sum(((y @ self.B) / self.D) ** 2, axis=1)
        w = np.where(self.w >= 0, self.w, self.w * n / np.maximum(size, 1e-12))
        lost = (1 - going) * self.cc * (2 - self.cc)
        self.C = (
            (1 + self.c1 * lost - self.c1 - self.cmu * self.w.sum()) * self.C
            + self.c1 * np.outer(self.pc, self.pc)
            + self.cmu * (w * y.T) @ y
        )
        self.sigma *= float(np.exp(min(1.0, self.cs / self.ds * (length / self.chi - 1))))
        self._decompose()

    @property
    def spread(self) -> np.ndarray:
        """(n,) standard deviation of the next points along every axis."""
        return np.asarray(self.sigma * np.sqrt(np.diag(self.C)))
