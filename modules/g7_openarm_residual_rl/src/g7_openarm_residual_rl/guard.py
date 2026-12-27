"""The correction's limits and the limits on what is commanded in the end.

    offset   += action * rate, never more than ``size``: what the network may add
    lead      = policy + offset - measured hand, at most ``lead``
    back      = ``lead`` times how much of the budget the hand already pushes with
    command   = measured hand + lead - back

The robot's push grows with time for as long as the target is ahead of the hand (chain.py). With
``back`` it settles instead, the harder the further ahead the target is: at the budget for a full
lead, and at next to nothing where the policy wants to be where the hand is. Joint friction looks
like a push, so a part of the budget (``free``) does not count, or the hand would never arrive.

A hand that is to open gets rid of its push first (``grip``).

Everything is (N, 6) in the mating coordinates of the nominal axis, numpy only. Training and the
robot run this same code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .settings import Correction, Guard

if TYPE_CHECKING:
    from .observe import View


def wrapped(difference: np.ndarray) -> np.ndarray:
    """Coordinates with the turn in -180..180 deg."""
    out = np.array(difference, dtype=np.float64)
    out[..., 5] = (out[..., 5] + 180.0) % 360.0 - 180.0
    return out


class Limiter:
    def __init__(self, correction: Correction, guard: Guard, count: int = 1) -> None:
        self.size, self.rate = np.array(correction.size), np.array(correction.rate)
        self.guard, self.lead = guard, np.array(guard.lead)
        self.budget = np.array(guard.budget)
        self.offset = np.zeros((count, 6))
        self.scale = 1.0  # share of size and rate that is allowed: less for first runs on a robot
        self.closed = np.ones(count, dtype=bool)
        self.waited = np.zeros(count)  # s since the policy wanted the hand open
        self.unloading = np.zeros(count, dtype=bool)

    def reset(self, i: int | slice = slice(None)) -> None:
        self.offset[i], self.closed[i], self.waited[i], self.unloading[i] = 0.0, True, 0.0, False

    def grip(self, closed: np.ndarray, view: View, dt: float) -> np.ndarray:
        """(N,) whether the hand is to be closed, once per control tick. ``closed``: what the
        policy wants. The arms are soft: a hand that lets go while it pushes with 10 N jumps by
        some cm, so it gets rid of the push first and opens then."""
        g = self.guard
        self.waited = np.where(self.closed & ~closed, self.waited + dt, 0.0)
        most = np.maximum(np.abs(view.push), np.abs(view.other))
        light = np.all(most < g.light * self.budget, axis=1)
        self.unloading = self.closed & ~closed & ~light & (self.waited <= g.unload)
        self.closed = closed | self.unloading
        return self.closed.copy()

    def correct(self, action: np.ndarray, measured: np.ndarray, dt: float) -> np.ndarray:
        """Moves the offset by one step of the network and returns it. In front of the parts,
        where the correction has nothing to do yet, it goes back to zero."""
        near = measured[:, :1] > self.guard.near
        action = np.where(np.isfinite(action), np.clip(action, -1.0, 1.0), 0.0)
        step, size = self.rate * dt * max(self.scale, 1e-6), self.size * self.scale
        back = np.clip(-self.offset, -step, step)
        moved = self.offset + np.where(near, action * step, back)
        self.offset = np.clip(moved, -size, size)
        return self.offset

    def command(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        """Two times (N, 6): coordinates to command for the moving part, and for the fixed one if
        a hand holds it: that hand gives way under the same rules."""
        near = view.measured[:, :1] > self.guard.near
        lead = wrapped(view.policy + self.offset - view.measured)
        slack = np.where(self.closed, 1.0, self.guard.open)[:, None]
        moving = np.where(near, self.lead_for(lead, view.push, slack), lead)
        aside = np.where(near, self.lead_for(view.aside, view.other), view.aside)
        return view.measured + moving, aside

    def hold(self, where: np.ndarray, view: View) -> tuple[np.ndarray, np.ndarray]:
        """Coordinates to command to stay at ``where``, or to go back as far as the load asks;
        the fixed part stays where it is."""
        moving = self.lead_for(wrapped(where - view.measured), view.push)
        return view.measured + moving, self.lead_for(0.0 * view.aside, view.other)

    def lead_for(
        self, lead: np.ndarray, push: np.ndarray, slack: np.ndarray | float = 1.0
    ) -> np.ndarray:
        g, share = self.guard, push / self.budget
        over = (np.abs(share) - g.free) / (1.0 - g.free)
        back = np.sign(push) * np.clip(over, 0.0, 1.0 + g.retreat)
        inside = np.clip(lead, -self.lead * slack, self.lead * slack) - self.lead * back
        rid = -self.lead * np.clip(share, -1.0, 1.0)
        return np.where(self.unloading[:, None], rid, inside)

    def overloaded(self, push: np.ndarray) -> np.ndarray:
        """(N,) more than ``stop`` times the budget on any axis: something is wrong."""
        return np.any(np.abs(push) > self.guard.stop * self.budget, axis=1)
