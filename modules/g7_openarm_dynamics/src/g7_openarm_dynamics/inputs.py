"""Windows and planned commands -> the numbers the networks are fed.

``frame``  what frames.py makes of the signals: the parts' coordinates by kinematics (off by the
           error of the frames, a few mm), their way within the window (hardly off), speeds, how
           far the hand is behind its command, and the load that explains the motor torques
``joint``  the joints of the arms that take part: angle, speed, lag, extra torque
``raw``    the 78 numbers of g7_openarm_contact.windows: both arms' angles, speeds, torques, extra
           torques and commanded angles, and the grippers. To compare with, not to use

The extra torque is the feedback less the feedforward that was sent, which has gravity and inertia
in it already: what is left are the springs that push against friction and contact.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .frames import Arms, Contact, rates, wrapped, wrenches
from .window import Window

GROUPS = ("frame", "joint", "raw")
PLACE = (10.0, 5.0, 5.0, 5.0, 5.0)  # one unit of s, x, y [mm] and tilt [deg]
WAY = (1.0, 1.0, 1.0, 1.0, 1.0, 3.0)  # of a way within the window; larger ones are squeezed
RATE = (10.0, 10.0, 10.0, 10.0, 10.0, 30.0)  # mm/s, deg/s
LAG = (3.0, 3.0, 3.0, 2.0, 2.0, 3.0)
STEP = (0.25, 0.25, 0.25, 0.15, 0.15, 0.5)  # of a command per tick
LOAD = (5.0, 5.0, 5.0, 0.5, 0.5, 0.5)  # N, N m
JOINT_LAG = 0.02  # rad
HZ = 100.0
PIECE = 10  # samples of a window that share one lever: the arm hardly turns within 0.1 s


@dataclass(frozen=True)
class Setup:
    """What does not change from window to window."""

    holder: str = "fixture"  # who holds the fixed part: "fixture", or the hand that does
    moving: int = 1  # the hand with the moving part: 0 left, 1 right
    groups: tuple[str, ...] = ("frame", "joint")
    # How the parts' frames are turned about the axis means nothing, as for round parts, or for a
    # nut of which nobody knows where its thread starts. The model turns the fixed frame its own
    # way, counts the turn from the newest sample, and answers along the axes it was given.
    level: bool = True

    def __post_init__(self) -> None:
        if wrong := set(self.groups) - set(GROUPS):
            raise ValueError(f"no such inputs: {sorted(wrong)}, there are {GROUPS}")

    @property
    def hands(self) -> tuple[int, ...]:
        """The hands that take part, the moving one first."""
        return (self.moving,) if self.holder == "fixture" else (self.moving, 1 - self.moving)

    @property
    def joints(self) -> list[int]:
        return [7 * h + j for h in self.hands for j in range(7)]


def _by(x: Tensor, unit: tuple[float, ...]) -> Tensor:
    return x / x.new_tensor(unit)


def _place(c: Tensor) -> Tensor:
    turn = torch.deg2rad(c[..., 5:])
    return torch.cat([_by(c[..., :5], PLACE), torch.sin(turn), torch.cos(turn)], -1)


@dataclass
class Seen:
    """A window worked through once: for the encoder, and where the plan starts from."""

    history: Tensor  # (N, H, F)
    now: Tensor  # (N, 6) coordinates by kinematics at the newest sample
    told: Tensor  # (N, 6) the same for the newest command


def look(arms: Arms, window: Window, setup: Setup) -> Seen:
    n, h = window.q.shape[:2]
    hands = list(setup.hands)

    def flat(x: Tensor) -> Tensor:
        return x.reshape(-1, x.shape[-1])

    def every(T: Tensor, times: int) -> Tensor:
        return T[:, None].expand(n, times, 4, 4).reshape(n * times, 4, 4)

    both = torch.cat([window.q, window.q_cmd], 1)
    frames = every(window.axis, 2 * h), every(window.in_hand, 2 * h)
    c, goal = Contact(arms, flat(both), *frames, hands).coordinates.reshape(n, 2 * h, 6).chunk(2, 1)
    extra = window.tau - window.tau_cmd
    parts = []
    if "frame" in setup.groups:
        # The newest sample of each piece stands for it; the oldest piece may be shorter.
        pieces = -(-h // PIECE)
        at = torch.arange(h - 1 - PIECE * (pieces - 1), h, PIECE, device=window.q.device)
        fewer = every(window.axis, pieces), every(window.in_hand, pieces)
        levers = Contact(arms, flat(window.q[:, at]), *fewer, hands, True).levers()
        lead = pieces * PIECE - h

        def pieced(x: Tensor) -> Tensor:
            """(n pieces, PIECE, A, 7) of a signal of all joints."""
            x = torch.cat([x[:, :1].expand(-1, lead, -1), x], 1) if lead else x
            return x.reshape(n * pieces, PIECE, 2, 7)[:, :, hands]

        def whole(x: Tensor) -> Tensor:
            return x.reshape(n, pieces * PIECE, -1)[:, lead:]

        moved, wanted = (whole(rates(levers, pieced(x))) for x in (window.dq, window.dq_cmd))
        load = whole(_by(wrenches(levers, pieced(extra)), LOAD))
        turn = wrapped(c - c[:, -1:])[..., 5:] if setup.level else c[..., 5:]
        parts += [
            _place(torch.cat([c[..., :5], turn], -1)),
            torch.asinh(_by(wrapped(c - c[:, -1:]), WAY)),
            _by(moved, RATE),
            _by(wrapped(goal - c), LAG),
            _by(wanted - moved, RATE),
            load,
        ]
    if "joint" in setup.groups:
        some = setup.joints
        parts += [
            window.q[..., some],
            window.dq[..., some],
            (window.q_cmd - window.q)[..., some] / JOINT_LAG,
            extra[..., some],
        ]
    if "raw" in setup.groups:
        parts += [window.q, window.dq, window.tau, extra, window.q_cmd]
        slow = torch.diff(window.grip, dim=1, prepend=window.grip[:, :1])
        parts += [window.grip, 100.0 * slow, torch.zeros_like(window.grip), window.grip_cmd]
    else:
        parts += [window.grip[..., hands], window.grip_cmd[..., hands]]
    return Seen(torch.cat(parts, -1), c[:, -1], goal[:, -1])


def plan(
    arms: Arms, window: Window, seen: Seen, q_cmd: Tensor, grip_cmd: Tensor, setup: Setup
) -> tuple[Tensor, Tensor]:
    """(N, K, G) the commands to come, seen from where the parts are now; and (N, K, 6 + 2 J) the
    parts' way, the joints' way and speed if everything goes as the commands do."""
    n, k = q_cmd.shape[:2]

    def every(T: Tensor) -> Tensor:
        return T[:, None].expand(n, k, 4, 4).reshape(n * k, 4, 4)

    goal = Contact(
        arms,
        q_cmd.reshape(n * k, 14),
        every(window.axis),
        every(window.in_hand),
        setup.hands,
    ).coordinates.reshape(n, k, 6)
    ahead = wrapped(goal - seen.now[:, None])
    step = wrapped(torch.diff(goal, dim=1, prepend=seen.told[:, None]))
    some, order = setup.joints, list(setup.hands)
    told = window.q_cmd[:, -1:, some]
    q = q_cmd[..., some]
    speed = torch.diff(q, dim=1, prepend=told) * HZ
    carried = torch.cat([wrapped(goal - seen.told[:, None]), q - told, speed], -1)
    parts = [
        _by(ahead, LAG),
        _by(step, STEP),
        (q - window.q[:, -1:, some]) / JOINT_LAG,
        grip_cmd[..., order],
    ]
    return torch.cat(parts, -1), carried
