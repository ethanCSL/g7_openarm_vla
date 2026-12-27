"""What the network sees: only what the robot itself measures and commands.

OptiTrack is for rewards and evaluation. At run time there is neither OptiTrack nor a force
sensor, so everything here comes from joint angles, motor commands and the policy's target:

    measured  the part in the hand against the nominal axis, by forward kinematics and the
              nominal grasp: off by a few mm and deg, but exact in its changes
    push      what the hand pushes with, out of the motors' torque less what gravity takes. It
              cannot tell friction of the joints from a load: some N along the arm. With the
              fixed part in the other hand, the mean of what the two hands feel
    windup    how far every joint's reference is ahead of the joint
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from g7_openarm_real2sim import poses

from .guard import Limiter, wrapped
from .settings import Setup

# N m that friction hides in every joint: how far each one's torque can be trusted.
HIDDEN = np.array([0.7, 0.7, 0.55, 1.0, 0.2, 0.2, 0.2])
LARGEST = np.array([40.0, 40.0, 40.0, 4.0, 4.0, 4.0])  # N, N m that can be expected at all
NOW = 6 + 6 + 6 + 6 + 6 + 2 + 2  # numbers that are only looked at now
THEN = 5 + 6 + 7  # and those that also count some steps ago
FADE = 50.0  # mm in front of the parts over which ``Observer.miss`` goes away


@dataclass
class View:
    """(N, ...) of one instant, in the nominal axis' mating coordinates."""

    axis: np.ndarray  # (N, 4, 4) nominal, in the base
    measured: np.ndarray  # (N, 6)
    policy: np.ndarray  # (N, 6) where the policy wants the part, less what it always misses by
    push: np.ndarray  # (N, 6) of the hand on the fixed part
    windup: np.ndarray  # (N, 7) rad of the moving arm
    # Of the hand that holds the fixed part, if one does, else zeros: (N, 6) where the policy
    # wants the fixed part instead of where it is, and what that hand pushes with
    aside: np.ndarray
    other: np.ndarray

    @property
    def load(self) -> np.ndarray:
        """(N, 6) the best guess at what is between the parts."""
        return 0.5 * (self.push - self.other) if np.any(self.other) else self.push


def coordinates(T: np.ndarray) -> np.ndarray:
    """poses.mating for poses that have nothing to do with each other: turn in -180..180."""
    return wrapped(poses.mating(T))


class Observer:
    def __init__(self, setup: Setup, count: int = 1) -> None:
        self.setup, self.count = setup, count
        self.arm = 1 if setup.task.moving_hand == "right" else 0
        self.joints = slice(self.arm * 7, self.arm * 7 + 7)
        self.in_hand = poses.from_mating([setup.task.held_at, 0, 0, 0, 0, 0])
        self.out = poses.inv(self.in_hand)
        # (N, 4, 4) nominal axis: in the base, or in the TCP of the hand that holds the part
        self.axis = np.tile(np.eye(4), (count, 1, 1))
        self.miss = np.zeros((count, 6))  # by which the policy misses every time: adapt.py
        self.push, self.other = np.zeros((count, 6)), np.zeros((count, 6))
        self.steps = max(setup.network.history) + 1
        self.past = np.zeros((count, self.steps, THEN))
        self.last_policy = np.zeros((count, 6))
        self.speed = np.zeros((count, 6))
        self.best = np.full(count, -np.inf)
        self.since = np.zeros(count)
        self.fresh = np.ones(count, dtype=bool)
        self.width = NOW + THEN * len(setup.network.history)

    def reset(self, i: int, axis: np.ndarray, miss: np.ndarray | float = 0.0) -> None:
        self.axis[i], self.miss[i] = axis, miss
        self.push[i], self.other[i], self.fresh[i] = 0.0, 0.0, True
        self.best[i], self.since[i], self.speed[i] = -np.inf, 0.0, 0.0

    def view(
        self,
        hand: np.ndarray,
        J: np.ndarray,
        pull: np.ndarray,
        windup: np.ndarray,
        target: np.ndarray,
        dt: float,
    ) -> View:
        """hand, target: (N, 2, 4, 4) measured and wanted TCPs; J: (N, 2, 6, 7); pull, windup:
        (N, 14). Call it once per control tick, it filters the load."""
        axis, two = self.axis, 1 - self.arm
        held = self.setup.holder == "hand"
        if held:
            axis = hand[:, two] @ self.axis
        back = poses.inv(axis)
        part = hand[:, self.arm] @ self.in_hand
        keep = dt / (self.setup.guard.lag + dt)
        load = push_of(J[:, self.arm], pull[:, self.joints], axis, hand[:, self.arm], part)
        self.push += keep * (load - self.push)
        aside = np.zeros_like(self.push)
        if held:
            joints = slice(two * 7, two * 7 + 7)
            load = push_of(J[:, two], pull[:, joints], axis, hand[:, two], part)
            self.other += keep * (load - self.other)
            aside = coordinates(back @ target[:, two] @ self.axis)
        measured = coordinates(back @ part)
        there = np.clip(1.0 + (measured[:, :1] - self.setup.guard.near) / FADE, 0.0, 1.0)
        return View(
            axis,
            measured,
            coordinates(back @ target[:, self.arm] @ self.in_hand) - there * self.miss,
            self.push.copy(),
            windup[:, self.joints],
            aside,
            self.other.copy(),
        )

    def targets(
        self, view: View, target: np.ndarray, coords: np.ndarray, aside: np.ndarray | None = None
    ) -> np.ndarray:
        """The policy's (N, 2, 4, 4) targets with the moving part sent to ``coords`` instead and
        the fixed one, if a hand holds it, to ``aside``."""
        out = target.copy()
        if aside is not None and self.setup.holder == "hand":
            out[:, 1 - self.arm] = view.axis @ poses.from_mating(aside) @ poses.inv(self.axis)
        out[:, self.arm] = view.axis @ poses.from_mating(coords) @ self.out
        return out

    def observe(
        self,
        view: View,
        limiter: Limiter,
        action: np.ndarray,
        grip: np.ndarray,
        closed: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """(N, width), once per step of the network. ``action``: its last one; ``grip``: (N,)
        openness of the moving hand and ``closed`` whether it is told to be."""
        size = np.maximum(limiter.size, 1e-6)
        scale = np.array([10.0, 5.0, 5.0, 4.0, 4.0, 30.0])
        now = np.concatenate(
            [view.measured[:, :5] / scale[:5], view.load / limiter.budget, view.windup * 20.0], 1
        )
        self.past = np.concatenate([now[:, None], self.past[:, :-1]], axis=1)
        self.past[self.fresh] = now[self.fresh, None]
        moved = wrapped(view.policy - self.last_policy) / dt
        moved[self.fresh] = 0.0
        self.speed += 0.3 * (moved - self.speed)
        self.last_policy = view.policy.copy()
        near = view.measured[:, 0] > limiter.guard.near
        self.since = np.where(near, self.since + dt, 0.0)
        self.best = np.maximum(self.best, view.measured[:, 0])
        self.fresh[:] = False
        lead = wrapped(view.policy - view.measured)
        rows = [
            limiter.offset / size,
            np.clip(lead / (2.0 * limiter.lead), -1.5, 1.5),
            np.clip(self.speed / scale / 4.0, -2.0, 2.0),
            np.clip((lead + limiter.offset) / (2.0 * limiter.lead), -1.5, 1.5),
            action,
            np.stack([grip, closed.astype(np.float64)], axis=1),
            np.stack(
                [
                    np.clip((self.best - view.measured[:, 0]) / 5.0, 0.0, 2.0),
                    np.minimum(self.since / 5.0, 2.0),
                ],
                axis=1,
            ),
        ]
        then = self.past[:, list(self.setup.network.history)].reshape(self.count, -1)
        out = np.concatenate([*rows, then], axis=1)
        return np.clip(np.nan_to_num(out), -10.0, 10.0).astype(np.float32)


def push_of(
    J: np.ndarray, pull: np.ndarray, axis: np.ndarray, hand: np.ndarray, part: np.ndarray
) -> np.ndarray:
    """(N, 6) force [N] and moment [N m] of the hand at the part's mating point, axes of
    ``axis``, s first: the load that explains the torques best, where a joint counts the less the
    more its friction can hide."""
    turn = np.swapaxes(axis[:, :3, :3], 1, 2)
    arm = part[:, :3, 3] - hand[:, :3, 3]
    linear = J[:, :3] + np.cross(np.swapaxes(J[:, 3:], 1, 2), arm[:, None]).swapaxes(1, 2)
    rows = np.concatenate([turn @ linear, turn @ J[:, 3:]], axis=1)
    weighted = rows / HIDDEN**2
    A = weighted @ np.swapaxes(rows, 1, 2) + np.diag(1.0 / LARGEST**2)
    load = np.linalg.solve(A, np.einsum("nij,nj->ni", weighted, pull)[..., None])[..., 0]
    return load[:, [2, 0, 1, 3, 4, 5]]
