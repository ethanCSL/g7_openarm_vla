"""Methods against each other on the same episodes: same start, same errors, same friction."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from g7_openarm_real2sim.unmodelled import Unmodelled

from .env import reach_of
from .fleet import Fleet
from .network import load
from .observe import NOW
from .settings import Setup


def nothing(seen: np.ndarray) -> np.ndarray:
    return np.zeros((len(seen), 6))


class Search:
    """The controller somebody would write by hand on top of the policy: a spiral while the part
    stands on the other one's face, and giving way to side loads once it is in. It sees what the
    network sees."""

    def __init__(self, setup: Setup, speed: float = 8.0, pitch: float = 1.5, deep: float = 3.0):
        self.size, self.rate = np.array(setup.correction.size), np.array(setup.correction.rate)
        self.dt, self.speed, self.pitch, self.deep = 1 / setup.correction.hz, speed, pitch, deep
        self.angle = np.zeros(0)

    def __call__(self, seen: np.ndarray) -> np.ndarray:
        n = len(seen)
        if len(self.angle) != n:
            self.angle = np.zeros(n)
        offset, since = seen[:, :6] * self.size, seen[:, NOW - 1]
        depth, push = seen[:, NOW] * 10.0, seen[:, NOW + 5 : NOW + 11]
        self.angle[since <= 0.01] = 0.0
        stuck = (push[:, 0] > 0.3) & (depth < self.deep)
        radius = self.pitch * self.angle / (2 * np.pi)
        self.angle += stuck * self.speed * self.dt / np.maximum(radius, 0.5)
        most = 2 * np.pi * self.size[1] / self.pitch
        self.angle = np.where(self.angle > most, 0.0, self.angle)
        radius = self.pitch * self.angle / (2 * np.pi)
        goal = np.zeros((n, 6))
        goal[:, 1], goal[:, 2] = radius * np.cos(self.angle), radius * np.sin(self.angle)
        spiral = (goal - offset) / np.maximum(self.rate * self.dt, 1e-9)
        yielding = -np.clip(push, -1.0, 1.0) * np.array([0.0, 0.6, 0.6, 0.6, 0.6, 0.0])
        out = np.where((depth < self.deep)[:, None], spiral, yielding)
        out[:, [0, 3, 4, 5]] = np.where((depth < self.deep)[:, None], 0.0, out[:, [0, 3, 4, 5]])
        return np.clip(out, -1.0, 1.0)


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % interval of a rate."""
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    middle = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(middle - half, 0.0), min(middle + half, 1.0)


def paired(a: Sequence[bool], b: Sequence[bool]) -> float:
    """p of McNemar's exact test: are the episodes that only one of the two solves split evenly?"""
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def summary(name: str, reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(reports)
    good = [r for r in reports if r["success"]]
    low, high = wilson(len(good), n)
    peak = np.array([r["peak"] for r in reports])
    return {
        "method": name,
        "episodes": n,
        "success": len(good) / n,
        "low": low,
        "high": high,
        "mated": sum(r["mated"] for r in reports) / n,
        "seconds": float(np.median([r["seconds"] for r in good])) if good else float("nan"),
        "peak_along": float(np.median(peak[:, 0])),
        "peak_along_95": float(np.percentile(peak[:, 0], 95)),
        "why": {
            w: sum(r["why"] == w for r in reports) for w in sorted({r["why"] for r in reports})
        },
        "solved": [bool(r["success"]) for r in reports],
    }


def compare(
    setup: Setup,
    actors: dict[str, Path],
    folders: Sequence[Path],
    episodes: int = 100,
    seed: int = 10_000,
    workers: int = 8,
    robots: int = 8,
    size: float = 1.0,
    beyond: Unmodelled | None = None,
    scripted: bool = True,
    real: bool = False,
) -> list[dict[str, Any]]:
    """The bare policy, the policy inside the guard, the hand-written search and every network.
    ``real``: with the WBC and lowlevel programs of the robot, a dress rehearsal."""
    draws = reach_of(setup, folders).draws(episodes, seed, size)
    out = []
    if scripted:
        bare = Fleet(setup, workers, robots, folders, guarded=False, beyond=beyond, real=real)
        out.append(summary("policy", bare.play(draws, nothing)))
        bare.close()
    fleet = Fleet(setup, workers, robots, folders, beyond=beyond, real=real)
    if scripted:
        out.append(summary("policy + guard", fleet.play(draws, nothing)))
        out.append(summary("policy + guard + search", fleet.play(draws, Search(setup))))
    for name, path in actors.items():
        out.append(summary(name, fleet.play(draws, load(path)[0].brain())))
    fleet.close()
    for row in out[1:]:
        row["p_against_first"] = paired(out[0]["solved"], row["solved"])
    return out


def table(rows: Sequence[dict[str, Any]]) -> str:
    lines = [
        f"{'method':<28}{'success':>9}  {'95 % interval':<15}{'mated':>7}{'s':>6}{'peak N':>8}"
        f"{'95 %':>6}{'p':>9}  ended"
    ]
    for r in rows:
        p = f"{r['p_against_first']:.1g}" if "p_against_first" in r else ""
        lines.append(
            f"{r['method']:<28}{r['success']:>8.0%}   {r['low']:.0%} - {r['high']:<8.0%}"
            f"{r['mated']:>6.0%}{r['seconds']:>6.1f}{r['peak_along']:>8.1f}"
            f"{r['peak_along_95']:>6.0f}{p:>9}  {r['why']}"
        )
    return "\n".join(lines)


def write(path: Path, rows: Sequence[dict[str, Any]], **about: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"about": about, "rows": list(rows)}, indent=1), encoding="utf-8")
