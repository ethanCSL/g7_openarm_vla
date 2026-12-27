r"""How far a replay is from the recording.

Every residual group (task file, ``[residuals.*]``) has its own white noise and its own error
that stays for a whole window: OptiTrack's slow bias, and what placement.py had to move. With r
the differences of one channel in one window,

    chi^2 = sum((r - mean r)^2) / noise^2 + (mean r)^2 / (bias^2 + noise^2 / n),

the exact likelihood of that noise model. Millimetres and degrees are never added up: each group
is divided by its own noise first, and then the groups' mean chi^2 are weighed against each other.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import poses
from .kinematics import ArmKinematics
from .placement import Placement
from .simulator import Motion
from .task import Residual, Task
from .trials import Trial, Window

SOFT = 10.0  # mean chi^2 of a window from which on it counts less and less


@dataclass
class Coordinates:
    """What is compared, in the recording's frames; (T, 6) mating coordinates or (T, 7) deg."""

    mating: np.ndarray
    grasp: np.ndarray  # the moving part against where it sat in the hand at the start
    joints: np.ndarray

    def of(self, source: str) -> np.ndarray:
        return np.asarray(getattr(self, source))


def _hand_joints(task: Task, q: np.ndarray) -> np.ndarray:
    return q[:, :7] if task.moving_hand == "left" else q[:, 7:]


def measured(trial: Trial, w: Window, seat: np.ndarray, task: Task) -> Coordinates:
    """``seat``: (4, 4) the recorded frame in the hand that both sides are compared with."""
    at = w.compared
    return Coordinates(
        poses.mating(trial.relative[at]),
        poses.mating(poses.inv(seat) @ trial.in_hand[at]),
        np.degrees(_hand_joints(task, trial.q[at])),
    )


def simulated(
    motion: Motion,
    row: int,
    w: Window,
    placed: Placement,
    seat: np.ndarray,
    task: Task,
    kin: ArmKinematics,
) -> Coordinates:
    at = slice(w.burn_in, w.burn_in + w.length)
    q = motion.q[row, at]
    moving = motion.moving[row, at] @ task.parts[task.moving].mating_frame
    fixed = motion.fixed[row, at] @ task.parts[task.fixed].mating_frame
    in_hand = placed.part_to_recording(poses.inv(kin.fk(_hand_joints(task, q))) @ moving)
    return Coordinates(
        poses.mating(placed.to_recording(poses.inv(fixed) @ moving)),
        poses.mating(poses.inv(seat) @ in_hand),
        np.degrees(_hand_joints(task, q)),
    )


def difference(sim: Coordinates, real: Coordinates, group: Residual) -> np.ndarray:
    """(T, C) simulated minus recorded, NaN where the recording has nothing."""
    d = sim.of(group.source) - real.of(group.source)
    if group.source != "joints":  # whole turns come from unwrapping, not from the motion
        level = np.nanmedian(d[:, 5]) if np.any(np.isfinite(d[:, 5])) else 0.0
        d[:, 5] -= 360.0 * np.round(level / 360.0)
    return np.asarray(d[:, group.columns])


def whiten(d: np.ndarray, group: Residual, apart: bool = False) -> np.ndarray:
    """(T + 1, C) values whose squares sum up to chi^2 of every channel; 0 where unseen."""
    if apart:
        d = d / group.apart
    ok = np.isfinite(d)
    n = np.maximum(ok.sum(axis=0), 1)
    mean = np.where(ok, d, 0.0).sum(axis=0) / n
    white = np.where(ok, d - mean, 0.0) / group.noise
    level = np.where(ok.any(axis=0), mean, 0.0) / np.sqrt(group.bias**2 + group.noise**2 / n)
    return np.concatenate([white, level[None]])


def surprises(d: np.ndarray, group: Residual, apart: bool = False) -> np.ndarray:
    """(T, C) the same chi^2, told sample by sample: how far each difference is from what the
    ones before it let expect, in standard deviations. Their squares sum up to the chi^2 of every
    channel, and none of them depends on what comes later, which is what a reward has to be."""
    if apart:
        d = d / group.apart
    ok = np.isfinite(d)
    x = np.where(ok, d, 0.0)
    before = np.cumsum(ok, axis=0) - ok
    known = before / group.noise**2 + 1.0 / max(group.bias, 1e-9) ** 2
    expected = (np.cumsum(x, axis=0) - x) / group.noise**2 / known
    return np.where(ok, (x - expected) / np.sqrt(group.noise**2 + 1.0 / known), 0.0)


def soften(x: np.ndarray) -> np.ndarray:
    """x for a small mean chi^2, growing like its logarithm for a large one: a window in which
    the nut catches the thread in one of the two and not in the other says little by how much."""
    return np.asarray(SOFT * np.log1p(x / SOFT))


class Loss:
    """The recordings' side of the comparison, prepared once for a set of windows."""

    def __init__(
        self,
        task: Task,
        trials: Sequence[Trial],
        windows: Sequence[Window],
        placed: Sequence[Placement],
        kin: ArmKinematics,
    ) -> None:
        self.task, self.windows, self.placed, self.kin = task, windows, placed, kin
        self.groups = [g for g in task.residuals.items() if g[1].weight > 0]
        self.seats, self.real = [], []
        self.apart = [not trials[w.trial].mated[w.start] for w in windows]
        for w in windows:
            trial = trials[w.trial]
            near = max(round(task.windows.average * task.windows.hz), 1)
            index = np.arange(w.start - near, w.start + near + 1)
            seat = poses.mean(trial.in_hand[index[trial.seen[index]]])
            real = measured(trial, w, seat, task)
            real.mating[~trial.seen[w.compared]] = np.nan
            real.grasp[~trial.seen[w.compared]] = np.nan
            self.seats.append(seat)
            self.real.append(real)
        # How many values a group compares in a window; the same for every simulation.
        self.count = np.array(
            [
                [np.isfinite(r.of(g.source)[:, g.columns]).sum() for _, g in self.groups]
                for r in self.real
            ],
            dtype=np.float64,
        )
        self.weight = np.array([g.weight for _, g in self.groups])

    def coordinates(self, motion: Motion, row: int, window: int) -> Coordinates:
        return simulated(
            motion,
            row,
            self.windows[window],
            self.placed[window],
            self.seats[window],
            self.task,
            self.kin,
        )

    def whitened(self, motion: Motion, row: int, window: int) -> list[np.ndarray]:
        """Per group, the values whose squares sum up to its chi^2."""
        sim, real = self.coordinates(motion, row, window), self.real[window]
        apart = self.apart[window]
        return [whiten(difference(sim, real, g), g, apart).ravel() for _, g in self.groups]

    def mean_chi2(self, motion: Motion, points: int) -> np.ndarray:
        """(points, W, G) for a motion with one row per point and window, windows fastest."""
        W = len(self.windows)
        out = np.empty((points, W, len(self.groups)))
        for row in range(points * W):
            p, w = divmod(row, W)
            chi2 = [float(np.sum(x**2)) for x in self.whitened(motion, row, w)]
            out[p, w] = np.array(chi2) / np.maximum(self.count[w], 1.0)
        # A replay in which something flew away.
        return np.nan_to_num(out, nan=1e6, posinf=1e6)

    def cost(self, mean_chi2: np.ndarray) -> np.ndarray:
        """(points,) 1 for a replay that is right up to the noise."""
        used = self.count > 0
        per_group = np.sum(soften(mean_chi2) * used, axis=1) / np.maximum(used.sum(axis=0), 1)
        return np.asarray(per_group @ self.weight / self.weight.sum())

    def pull(self, window: int, group: int, chi2: float) -> float:
        """How much the cost changes with this chi^2."""
        used = max(float((self.count[:, group] > 0).sum()), 1.0)
        n = max(float(self.count[window, group]), 1.0)
        share = self.weight[group] / self.weight.sum() / used / n
        return float(share / (1.0 + chi2 / n / SOFT))

    def errors(self, motion: Motion) -> dict[str, np.ndarray]:
        """rms over the compared samples, per group and window, in mm or deg: (W,) each."""
        out = {}
        for name, group in self.groups:
            rms = []
            for w in range(len(self.windows)):
                d = difference(self.coordinates(motion, w, w), self.real[w], group)
                ok = np.isfinite(d)
                rms.append(np.sqrt(np.sum(np.where(ok, d, 0.0) ** 2) / max(ok.sum(), 1)))
            out[name] = np.array(rms)
        return out
