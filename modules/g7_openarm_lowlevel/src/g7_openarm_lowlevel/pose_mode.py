"""Step the arms through a list of joint poses, one operator command at a time.

The operator console's ``pose N`` / ``pose next`` / ``pose prev`` put the
lowlevel in POSE mode (lowlevel_node.py). Pose 0 is ``general.initial_pos``,
poses 1..N come from the pose file (g7_openarm_lowlevel/poses.py).

Each move is the HOME move (InitialPoseSequencer): a straight joint-space line
at ``lowlevel.pose_max_speed``, fed as a velocity command through the
ReferenceGenerator's limits, never faster than that speed. It always ends in
HOLD; nothing moves again until the next command. A move also stops in HOLD
when a joint lags too far behind its reference or the lowstate is not finite;
the lowlevel adds ``hold`` and lost feedback.
"""

from __future__ import annotations

from collections import deque
from enum import Enum

import numpy as np
import numpy.typing as npt

from .initializer import ACTIVE_ARM_MASK, InitialPoseSequencer

FloatArray = npt.NDArray[np.float64]

# A move counts as done (the pose reached) once the path has ended and, over
# SETTLE_TIME, every active joint moved less than SETTLE_SPAN. A joint settled
# more than ARRIVE_TOLERANCE off the pose is reported (gravity and friction leave
# the real elbows a few degrees short); a blocked joint stops the move earlier
# (TRACKING_LIMIT).
SETTLE_TIME = 0.5  # s
SETTLE_SPAN = np.deg2rad(0.5)
ARRIVE_TOLERANCE = np.deg2rad(3.0)
SETTLE_TIMEOUT = 5.0  # s after the path ends
# A joint further than this behind its reference stops the move (blocked arm).
TRACKING_LIMIT = np.deg2rad(6.0)

JOINT_NAMES = tuple(f"{side}{j}" for side in "LR" for j in range(1, 8))


class PoseState(Enum):
    MOVING = "moving"
    HOLD = "hold"


def _worst_joint(error: FloatArray) -> tuple[str, float]:
    masked = np.where(ACTIVE_ARM_MASK, np.abs(error), 0.0)
    i = int(np.argmax(masked))
    return JOINT_NAMES[i], float(np.degrees(masked[i]))


class PoseStepper:
    """The pose-stepping state machine; the lowlevel control loop drives it.

    ``targets[0]`` is initial_pos, ``targets[1:]`` the file's poses. No DDS and
    no clock of its own: times come in as arguments, so it is easy to test.
    """

    def __init__(self, poses: npt.ArrayLike, home: npt.ArrayLike, speed: float) -> None:
        poses = np.atleast_2d(np.asarray(poses, dtype=np.float64))
        home = np.asarray(home, dtype=np.float64)
        if poses.shape[1:] != (14,) or home.shape != (14,):
            raise ValueError(f"expected poses (N, 14) and home (14,), got {poses.shape}")
        self.targets = np.vstack([home, poses])
        self.count = len(poses)
        self.speed = speed
        self.state = PoseState.HOLD
        self.reached: int | None = None  # last pose arrived at
        self.goal: int | None = None  # pose of the current or interrupted move
        self.message = ""  # why the last move ended
        self.blocked = False  # the last move ended on a lagging joint
        # How the last reached pose was arrived at: measured - target [deg] (14,).
        self.arrival: list[float] | None = None
        self.events: deque[str] = deque()  # log lines for the lowlevel's output
        self._move: InitialPoseSequencer | None = None
        self._move_start: float | None = None
        self._window: deque[tuple[float, FloatArray]] = deque()  # joints after the path ended
        self._settle_from: float | None = None

    def name(self, index: int | None) -> str:
        if index is None:
            return "no pose"
        return "pose 0 (initial_pos)" if index == 0 else f"pose {index}/{self.count}"

    # -- operator -----------------------------------------------------------

    def resolve(self, target: int | str) -> int | str:
        """``N``, ``"next"`` or ``"prev"`` -> pose index, or an error text."""
        base = 0 if self.reached is None else self.reached
        if target == "next":
            index = base + 1
        elif target == "prev":
            index = base - 1
        elif isinstance(target, int) and not isinstance(target, bool):
            index = target
        else:
            return f"pose takes a number, next or prev, not {target!r}"
        if not 0 <= index <= self.count:
            return f"there is no pose {index} (0 = initial_pos, 1-{self.count})"
        return index

    def go(self, target: int | str, q_ref: npt.ArrayLike) -> str:
        """Start the move to a pose; returns an error text, or "" when moving."""
        index = self.resolve(target)
        if isinstance(index, str):
            return index
        q_from = np.asarray(q_ref, dtype=np.float64)
        self._move = InitialPoseSequencer.plan(q_from, self.targets[index], speed=self.speed)
        self._move_start = None  # set by the first command()
        self._window.clear()
        self._settle_from = None
        self.goal = index
        self.state = PoseState.MOVING
        self.message = ""
        self.blocked = False
        self.arrival = None
        largest = np.max(np.where(ACTIVE_ARM_MASK, np.abs(self._move.goal - q_from), 0.0))
        self.events.append(
            f"moving to {self.name(index)} over {self._move.duration:.1f} s "
            f"(largest joint change {np.degrees(largest):.1f} deg)"
        )
        return ""

    def stop(self, reason: str) -> None:
        """Hold now (operator, lost feedback); the lowlevel holds the reference."""
        if self.state is PoseState.MOVING:
            self._end(f"stopped on the way to {self.name(self.goal)}: {reason}")

    def moved_elsewhere(self) -> None:
        """Something else (HOME, the WBC) moved the arms: no pose is reached any more."""
        self.stop("other command")
        self.reached = None

    def _end(self, message: str) -> None:
        self.state = PoseState.HOLD
        self._move = None
        self.message = message
        self.events.append(message)

    # -- control loop -------------------------------------------------------

    def command(self, now: float, q_ref: npt.ArrayLike, q: npt.ArrayLike) -> FloatArray:
        """Joint velocity command (14,) for the ReferenceGenerator; zero once in HOLD."""
        if self.state is not PoseState.MOVING:
            return np.zeros(14)
        q_ref = np.asarray(q_ref, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64)
        if not np.all(np.isfinite(q)):
            self._end(f"stopped on the way to {self.name(self.goal)}: non-finite joint angles")
            return np.zeros(14)
        joint, lag = _worst_joint(q_ref - q)
        if np.radians(lag) > TRACKING_LIMIT:
            self.blocked = True
            self._end(
                f"stopped on the way to {self.name(self.goal)}: {joint} is {lag:.1f} deg "
                f"from its reference (limit {np.degrees(TRACKING_LIMIT):.0f})"
            )
            return np.zeros(14)
        dq = self._follow(now, q_ref, q)
        # The path's catch-up feedback must not push a joint past the speed limit.
        return np.clip(dq, -self.speed, self.speed)

    def _follow(self, now: float, q_ref: FloatArray, q: FloatArray) -> FloatArray:
        move = self._move
        assert move is not None and self.goal is not None
        if self._move_start is None:
            self._move_start = now
        t = now - self._move_start
        dq = move.dq_command(t, q_ref)
        if t < move.duration:
            return dq
        if self._settle_from is None:
            self._settle_from = now
        self._window.append((now, q.copy()))
        while self._window[0][0] < now - SETTLE_TIME:
            self._window.popleft()
        span = np.ptp(np.stack([s for _, s in self._window]), axis=0)
        settled = (
            now - self._settle_from >= SETTLE_TIME
            and np.max(np.where(ACTIVE_ARM_MASK, span, 0.0)) <= SETTLE_SPAN
        )
        joint, off = _worst_joint(q - move.goal)
        if settled:
            self.reached = self.goal
            self.arrival = [round(float(v), 3) for v in np.degrees(q - move.goal)]
            warning = (
                f", more than {np.degrees(ARRIVE_TOLERANCE):.0f}"
                if np.radians(off) > ARRIVE_TOLERANCE
                else ""
            )
            self._end(
                f"reached {self.name(self.goal)} after {t:.1f} s "
                f"(worst joint {joint} {off:.1f} deg off{warning})"
            )
            return np.zeros(14)
        if t > move.duration + SETTLE_TIMEOUT:
            self._end(
                f"{self.name(self.goal)}: arms still moving {SETTLE_TIMEOUT:.0f} s after the "
                f"path ended ({joint} {off:.1f} deg off)"
            )
            return np.zeros(14)
        return dq

    def info(self) -> dict:
        """Plain-data state for the console (and the automatic OptiTrack calibration)."""
        return {
            "count": self.count,
            "state": self.state.value,
            "goal": self.goal,
            "reached": self.reached,
            "blocked": self.blocked,
            "message": self.message,
            "arrival_deg": self.arrival,
        }

    def progress(self, now: float) -> str:
        if self.state is not PoseState.MOVING or self._move is None:
            return self.message or f"holding, last reached {self.name(self.reached)}"
        elapsed = 0.0 if self._move_start is None else now - self._move_start
        left = max(0.0, self._move.duration - elapsed)
        tail = f"{np.ceil(left):.0f} s left" if left > 0 else "settling"
        return f"moving to {self.name(self.goal)}, {tail}"
