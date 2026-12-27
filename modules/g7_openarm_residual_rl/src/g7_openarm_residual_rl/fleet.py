"""Episodes on many cores: one process per worker, a few robots in each.

The workers run the network themselves and report whole stretches. Waiting for each other at
every step would make the slowest one set the pace, on a computer that others use too.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from g7_openarm_real2sim.unmodelled import Unmodelled

from .env import Draw, Episodes
from .network import Brain
from .settings import Setup

if TYPE_CHECKING:
    from .finetune import Episode

Policy = Callable[[np.ndarray], np.ndarray]  # what is seen -> (N, 6) in -1..1; can be pickled

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _collect(env: Episodes, brain: Brain, steps: int, rng: np.random.Generator) -> dict[str, Any]:
    """``steps`` steps of every robot with exploration; continues where the last call ended."""
    if not hasattr(env, "now"):
        env.now = env.reset()  # type: ignore[attr-defined]
    seen, truth = env.now  # type: ignore[attr-defined]
    rows: dict[str, list[np.ndarray]] = {}
    finished: list[dict[str, Any]] = []
    for _ in range(steps):
        action = brain(seen) + brain.noise * rng.normal(size=(env.count, 6))
        step = env.step(action)
        row = {"seen": seen, "truth": truth, "action": action, "last": step.last}
        row |= {"last_truth": step.last_truth, "reward": step.reward, "ended": step.ended}
        for k, v in (row | {"failed": step.failed}).items():
            rows.setdefault(k, []).append(v)
        finished += step.finished
        seen, truth = step.seen, step.truth
    env.now = seen, truth  # type: ignore[attr-defined]
    out: dict[str, Any] = {k: np.stack(v) for k, v in rows.items()}
    return out | {"seen_after": seen, "truth_after": truth, "finished": finished}


def _play(env: Episodes, draws: list[Draw], policy: Policy) -> list[dict[str, Any]]:
    env.queue = list(draws)
    seen, _ = env.reset()
    reports: list[dict[str, Any]] = []
    while env.live.any():
        step = env.step(policy(seen))
        reports += step.finished
        seen = step.seen
    return reports


class Noisy:
    """A network with its exploration."""

    def __init__(self, brain: Brain, seed: int) -> None:
        self.brain, self.rng = brain, np.random.default_rng(seed)

    def __call__(self, seen: np.ndarray) -> np.ndarray:
        return self.brain(seen) + self.brain.noise * self.rng.normal(size=(len(seen), 6))


def rollouts_of(
    env: Episodes, draws: Sequence[Draw], brain: Brain, rng: np.random.Generator
) -> list[Episode]:
    """Every draw once, with exploration, as finetune.py needs them; in the order they end."""
    from .finetune import Episode

    env.queue = list(draws)
    seen, _ = env.reset()
    rows: list[tuple[list[np.ndarray], list[np.ndarray]]] = [([], []) for _ in range(env.count)]
    out: list[Episode] = []
    while env.live.any():
        live = env.live.copy()
        action = np.clip(brain(seen) + brain.noise * rng.normal(size=(env.count, 6)), -1.0, 1.0)
        step = env.step(action)
        why = {d["seed"]: d["why"] for d in step.finished}
        order = iter(step.finished)
        for i in np.flatnonzero(live):
            rows[i][0].append(seen[i])
            rows[i][1].append(action[i])
            if step.ended[i]:
                seed = next(order)["seed"]
                end = {"assembled": "success", "time": "time"}.get(why[seed], "failure")
                all_seen = np.stack([*rows[i][0], step.last[i]])
                out.append(Episode(all_seen, np.stack(rows[i][1]), end, seed))
                rows[i] = ([], [])
        seen = step.seen
    return out


def _work(pipe: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    try:
        env, rng = Episodes(*args, **kwargs), np.random.default_rng([kwargs["seed"], 9])
        pipe.send("ready")
        while True:
            what, value = pipe.recv()
            if what == "collect":
                pipe.send(_collect(env, value[0], value[1], rng))
            elif what == "play":
                pipe.send(_play(env, *value))
            elif what == "rollouts":
                pipe.send(rollouts_of(env, value[0], value[1], rng))
            elif what == "set":
                for k, v in value.items():
                    setattr(env, k, v)
                pipe.send(None)
            elif what == "log":
                env.keep_log()
                pipe.send(None)
            else:
                return
    except (EOFError, KeyboardInterrupt):
        return
    except Exception:
        pipe.send(RuntimeError(traceback.format_exc()))


class Fleet:
    """``workers`` processes with ``robots`` Episodes each."""

    def __init__(
        self,
        setup: Setup,
        workers: int,
        robots: int,
        folders: Sequence[Path],
        seed: int = 0,
        guarded: bool = True,
        beyond: Unmodelled | None = None,
        real: bool = False,
    ) -> None:
        self.workers, self.robots, self.count = workers, robots, workers * robots
        ctx = mp.get_context("spawn")  # torch's threads do not survive a fork
        old = {k: os.environ.get(k) for k in THREADS}
        os.environ.update(dict.fromkeys(THREADS, "1"))
        self.pipes, self.processes = [], []
        for w in range(workers):
            here, there = ctx.Pipe()
            process = ctx.Process(
                target=_work,
                args=(
                    there,
                    (setup, robots, list(folders)),
                    {
                        "seed": seed * 1000 + w,
                        "guarded": guarded,
                        "beyond": beyond,
                        "real": real,
                    },
                ),
                daemon=True,
            )
            process.start()
            there.close()
            self.pipes.append(here)
            self.processes.append(process)
        for k, v in old.items():
            if v is None:
                del os.environ[k]
            else:
                os.environ[k] = v
        self._answers()

    def _answers(self) -> list[Any]:
        out = [pipe.recv() for pipe in self.pipes]
        for one in out:
            if isinstance(one, Exception):
                raise one
        return out

    def _tell(self, what: str, values: Sequence[Any]) -> list[Any]:
        for pipe, value in zip(self.pipes, values, strict=True):
            pipe.send((what, value))
        return self._answers()

    def put(self, **values: Any) -> None:
        self._tell("set", [values] * self.workers)

    def keep_log(self) -> None:
        self._tell("log", [None] * self.workers)

    def play(self, draws: Sequence[Draw], policy: Policy) -> list[dict[str, Any]]:
        """Every draw once, each worker at its own pace; the reports in the order of the draws."""
        share = [(list(draws[w :: self.workers]), policy) for w in range(self.workers)]
        reports = [r for part in self._tell("play", share) for r in part]
        order = {d.seed: k for k, d in enumerate(draws)}
        return sorted(reports, key=lambda r: order[r["seed"]])

    def rollouts(self, draws: Sequence[Draw], brain: Brain) -> list[Episode]:
        share = [(list(draws[w :: self.workers]), brain) for w in range(self.workers)]
        return [e for part in self._tell("rollouts", share) for e in part]

    def collect(self, brain: Brain, steps: int) -> dict[str, Any]:
        """(steps, count, ...) of everything, with the network's exploration."""
        parts = self._tell("collect", [(brain, steps)] * self.workers)
        out: dict[str, Any] = {"finished": [x for p in parts for x in p.pop("finished")]}
        after = {
            k: np.concatenate([p.pop(k) for p in parts]) for k in ("seen_after", "truth_after")
        }
        return out | after | {k: np.concatenate([p[k] for p in parts], 1) for k in parts[0]}

    def close(self) -> None:
        for pipe in self.pipes:
            with contextlib.suppress(OSError):
                pipe.send(("close", None))
        for process in self.processes:
            process.join(5)
            if process.is_alive():
                process.terminate()
