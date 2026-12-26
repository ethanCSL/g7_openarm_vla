"""What holds the bolt, and how the bolt moves in it.

    left      the left gripper: the bolt goes where that hand goes, and can turn, slide
              and tilt between its pads, or fall out of them
    fixture   something that stands still, a vise or a clamp; the left hand has no part in it

A recording says which one (meta ``bolt_held_by``, `record --bolt`). When the left hand
moves, OptiTrack shows it too, see ``seen_holder``. Everything here compares two rigid
bodies OptiTrack sees; no arm model is involved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from g7_openarm_optitrack import se3

from .thread import axis_coordinates

HOLDERS = ("left", "fixture")
STEP_S = 0.25  # the bodies' motion is compared over steps this long
MOVED_MM = 3.0  # a step counts when the left hand would carry the bolt this far
MIN_STEPS_S = 0.5
FOLLOWS = 0.3  # the bolt follows what it moved this much less against than the other


@dataclass
class Hold:
    """The bolt in what holds it, on the common grid."""

    by: str  # HOLDERS
    closed: np.ndarray  # (N,) bool, the left gripper is around the bolt; always in a fixture
    moved: np.ndarray  # (N, 6) since before contact, as ``since`` has it
    T_holder: np.ndarray  # (N, 4, 4) left gripper body; the world for a fixture


def finite(T: np.ndarray) -> np.ndarray:
    """(N,) True where a pose (N, 4, 4) is there."""
    return np.all(np.isfinite(T.reshape(len(T), 16)), axis=1)


def seen_holder(T_left: np.ndarray, T_bolt: np.ndarray, hz: float) -> str | None:
    """Whether the bolt went with the left hand or stood still while that hand moved.
    None when the hand hardly moved or the bolt did neither."""
    k = max(round(STEP_S * hz), 1)
    if len(T_left) <= k:
        return None
    before, after = T_bolt[:-k, :3, 3], T_bolt[k:, :3, 3]
    carried = (T_left[k:] @ se3.inv(T_left[:-k]) @ T_bolt[:-k])[:, :3, 3]
    ok = np.isfinite(before + after + carried).all(axis=1)
    ok[ok] = np.linalg.norm(carried[ok] - before[ok], axis=1) * 1e3 > MOVED_MM
    if np.count_nonzero(ok) < MIN_STEPS_S * hz:
        return None
    in_hand = float(np.median(np.linalg.norm(after[ok] - carried[ok], axis=1)))
    in_world = float(np.median(np.linalg.norm(after[ok] - before[ok], axis=1)))
    if in_hand < FOLLOWS * in_world:
        return "left"
    return "fixture" if in_world < FOLLOWS * in_hand else None


def since(T: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """(N, 6) motion of the frames ``T`` since ``reference``, in their own axes there: x, y, z
    [mm], tilt about x and y, turn about z [deg]; the turn goes on past half a turn.

    ``reference``: a pose (4, 4), or the samples (N,) bool whose mean pose is meant; all NaN
    when none of those is there."""
    if reference.shape == (4, 4):
        c = axis_coordinates(se3.inv(reference) @ T)
        return np.column_stack([c.lateral, c.s, c.tilt, np.degrees(c.theta)])
    at = finite(T) & reference
    if not np.any(at):
        return np.full((len(T), 6), np.nan)
    out = since(T, se3.mean_pose(T[at]))
    out[:, 5] -= 360.0 * np.round(np.median(out[at, 5]) / 360.0)
    return out


def follow(
    by: str, T_axis: np.ndarray, T_left: np.ndarray | None, closed: np.ndarray, before: np.ndarray
) -> Hold:
    """``before``: samples shortly before contact, when the bolt was where it was grasped; or
    that pose itself (4, 4), of C in the left gripper's body or, for a fixture, in the world."""
    n = len(T_axis)
    if by == "fixture":
        world = np.tile(np.eye(4), (n, 1, 1))
        return Hold(by, np.ones(n, dtype=bool), since(T_axis, before), world)
    if T_left is None:
        T_left = np.full((n, 4, 4), np.nan)
    reference = before if before.shape == (4, 4) else before & closed
    return Hold(by, closed, since(se3.inv(T_left) @ T_axis, reference), T_left)
