"""What the rest of the package asks of a simulator: put the robot and the parts somewhere, play
the commands that were sent to the motors, and say where everything went.

isaac/world.py does it with Isaac Sim, tests/toy.py with a few lines of arithmetic. Neither
knows about recordings, windows or the search.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Protocol

import numpy as np

from .residual import Probe, Residual, Trace

COMMANDS = ("q", "dq", "tau", "kp", "kd")


@dataclass
class Batch:
    """N replays that run side by side. Poses are of the part models, in the robot's base."""

    q: np.ndarray  # (N, 14) L1..L7 R1..R7 [rad]
    dq: np.ndarray  # (N, 14)
    opening: np.ndarray  # (N, 2) finger joints of the left and right hand [m]
    moving: np.ndarray  # (N, 4, 4)
    fixed: np.ndarray  # (N, 4, 4)
    moving_velocity: np.ndarray  # (N, 6) of the moving part's origin: m/s, rad/s, base axes
    fixed_velocity: np.ndarray  # (N, 6)
    command: dict[str, np.ndarray]  # COMMANDS -> (N, K, 14), one row per control tick
    age: np.ndarray  # (N,) [s] how long before its sample a command was sent
    lead: int  # rows of ``command`` from before the start, for a command that arrives late
    hz: float  # of the commands and of the answer
    # (N, 6, 14) m/s and rad/s of the moving part's mating point per rad/s of every joint, held
    # still in its hand and seen from the hand that holds the fixed part. Only a residual needs it.
    lever: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.q)

    @property
    def ticks(self) -> int:
        return self.command["q"].shape[1] - self.lead

    def pick(self, index: np.ndarray) -> Batch:
        """The replays ``index``, repeated or in another order."""
        values = {
            f.name: getattr(self, f.name)[index]
            for f in fields(self)
            if f.name not in ("command", "lead", "hz") and getattr(self, f.name) is not None
        }
        command = {k: v[index] for k, v in self.command.items()}
        return Batch(**values, command=command, lead=self.lead, hz=self.hz)


@dataclass
class Motion:
    """Sample k is k / hz after the start; sample 0 is the start itself."""

    q: np.ndarray  # (N, T, 14)
    moving: np.ndarray  # (N, T, 4, 4)
    fixed: np.ndarray  # (N, T, 4, 4)
    trace: Trace | None = None  # what a residual did


def command_rows(
    time: float | np.ndarray, dt: float, delay: np.ndarray, batch: Batch
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the motors are told during the step ``time`` .. ``time + dt``: rows a and b of the
    commands and the share of b. A motor holds a command until the next one; when that comes in
    the middle of a step, the step gets the mean over time, so that the motion changes smoothly
    with the delay instead of in jumps of dt."""
    begin = (time - delay + batch.age) * batch.hz + batch.lead
    end = begin + dt * batch.hz
    a, b = np.floor(begin + 1e-9), np.floor(end + 1e-9)
    share = np.where(b > a, np.clip((end - b) / (dt * batch.hz), 0.0, 1.0), 1.0)
    last = batch.command["q"].shape[1] - 1
    return np.clip(a, 0, last).astype(int), np.clip(b, 0, last).astype(int), share


class Simulator(Protocol):
    size: int  # replays it runs at once

    def run(
        self,
        batch: Batch,
        values: Mapping[str, np.ndarray],
        residual: Residual | None = None,
        probe: Probe | None = None,
    ) -> Motion:
        """``values``: parameter -> (N,), a value for every replay. N is at most ``size``.
        ``probe`` is for the residual's training only."""
        ...


def run_all(
    sim: Simulator,
    batch: Batch,
    values: Mapping[str, np.ndarray],
    residual: Residual | None = None,
    probe: Probe | None = None,
) -> Motion:
    """Any number of replays, ``sim.size`` at a time."""
    parts = []
    for start in range(0, len(batch), sim.size):
        index = np.arange(start, min(start + sim.size, len(batch)))
        some = {k: v[index] for k, v in values.items()}
        if residual is None:
            parts.append(sim.run(batch.pick(index), some))
        else:
            tried = None if probe is None else probe.pick(index)
            parts.append(sim.run(batch.pick(index), some, residual, tried))
    q, moving, fixed = (
        np.concatenate([getattr(p, name) for p in parts]) for name in ("q", "moving", "fixed")
    )
    traces = [p.trace for p in parts if p.trace is not None]
    return Motion(q, moving, fixed, Trace.joined(traces) if traces else None)
