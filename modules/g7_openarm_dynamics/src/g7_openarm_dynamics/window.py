"""What goes into the contact model and what comes out of it.

Everything here can be a numpy array or a torch tensor; the model answers in kind. N windows at
once, H samples of history, K samples ahead, E members of the ensemble. The clock is 100 Hz.

    joints        L1..L7 R1..R7
    coordinates   s, x, y, tilt_x, tilt_y, turn [mm, mm, mm, deg, deg, deg] of the moving part's
                  mating frame in the fixed part's; s grows with depth
    load          the same order [N, N, N, N m, N m, N m]: what the fixed part does to the moving
                  one, at the moving one's mating point, along the fixed one's axes. Pressing the
                  parts together gives a negative load along s.

Row k of the commands is the last one sent up to sample k. A controller that asks before it sends
puts what it is about to send into the newest row.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

COORDINATES = ("s", "x", "y", "tilt_x", "tilt_y", "turn")
MODES = ("apart", "touching", "mated", "stuck")
SLIPS = ("turn", "slide")
JOINT_SIGNALS = ("q", "dq", "tau", "q_cmd", "dq_cmd", "tau_cmd", "kp", "kd")
HAND_SIGNALS = ("grip", "grip_cmd")
FRAMES = ("axis", "in_hand")


@dataclass
class Window:
    """The robot's own signals, newest sample last. No OptiTrack in here."""

    q: Any  # (N, H, 14) [rad]
    dq: Any
    tau: Any  # [N m] motor feedback
    q_cmd: Any  # the MIT command as sent to the motors
    dq_cmd: Any
    tau_cmd: Any
    kp: Any
    kd: Any
    grip: Any  # (N, H, 2) openness of the left and right hand, 0 closed
    grip_cmd: Any
    # As far as one knows them, a few millimetres and a degree off:
    axis: Any  # (N, 4, 4) fixed part's mating frame in its holder: base link or left TCP
    in_hand: Any  # (N, 4, 4) moving part's mating frame in the TCP that holds it

    def __len__(self) -> int:
        return len(self.q)

    def map(self, f: Any) -> Window:
        return replace(self, **{x.name: f(getattr(self, x.name)) for x in fields(self)})

    def pick(self, index: Any) -> Window:
        return self.map(lambda v: v[index])


@dataclass
class Reading:
    """What the model makes of a window."""

    features: Any  # (N, D) for a policy
    mode: Any  # (N, 4) probabilities of MODES
    slip: Any  # (N, 2) probabilities that the part turns, slides in the moving hand
    pose: Any  # (N, 6) where the parts really are to each other now
    pose_sd: Any  # (N, 6)
    doubt: Any  # (N,) how much the members disagree; about 1 on data like the training's


@dataclass
class Ahead:
    """Sample j is j + 1 ticks after the window's newest one. ``_sd`` is each member's own idea of
    the scatter; how far the members are apart says how little they know."""

    pose: Any  # (E, N, K, 6) change of the coordinates since the newest sample
    pose_sd: Any
    load: Any  # (E, N, K, 6)
    load_sd: Any
    q: Any  # (E, N, K, 14) the robot's own signals
    dq: Any
    tau: Any
    doubt: Any  # (N, K)
