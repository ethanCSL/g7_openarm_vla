"""What the correction does on the robot, without DDS (node.py): between the policy and the WBC.

    policy -- Target --> Corrector -- Target --> WBC --> lowlevel --> motors

    shadow   passes the policy's targets on unchanged and only writes down what it would have done
    guard    the limits on the lead and the load, no correction
    live     both; ``scale`` (0..1) shrinks what the network may add, for the first runs

The training (env.py) goes through the same Observer and Limiter, tick by tick.

It stops by itself, and says why, when the policy or the robot's state is late, when a number is
not finite, and when the load is far over the budget. Stopping means: the hands are told to stay
where they are, a hand that pushes too hard goes back until it does not, and nothing more is
corrected until the operator starts it again. The WBC follows its last target for ever, so a node
that just went silent would leave the hand pushing.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from g7_openarm_real2sim import poses
from g7_openarm_real2sim.kinematics import ArmKinematics

from .chain import JOINT_MAX, JOINT_MIN
from .contact import Contact, width_of
from .guard import Limiter, wrapped
from .network import Brain
from .observe import Observer, View
from .settings import AXES, Setup

MODES = ("shadow", "guard", "live")
HZ = 100.0


@dataclass
class State:
    """The robot at one instant. Joints L1..L7 R1..R7."""

    at: float  # s, when it arrived
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    grip: np.ndarray  # (2,) openness
    gravity: np.ndarray  # N m, by the model the lowlevel uses
    command: dict[str, np.ndarray]  # q, dq, tau, kp, kd of rt/lowcmd
    command_at: float
    base: np.ndarray = field(default_factory=lambda: np.eye(4))  # in the odom frame


@dataclass
class Wanted:
    """The policy's targets, and what goes out to the WBC in the end."""

    at: float
    hand: np.ndarray  # (2, 4, 4) in the odom frame
    grip: np.ndarray  # (2,) openness


Kinematics = tuple[ArmKinematics, ArmKinematics]


def hands(kin: Kinematics, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(2, 4, 4) TCPs in the base and (2, 6, 7) their Jacobians."""
    both = [q[:7], q[7:]]
    pose = np.stack([k.fk(x) for k, x in zip(kin, both, strict=True)])
    return pose, np.stack([k.jacobian(x) for k, x in zip(kin, both, strict=True)])


class Corrector:
    def __init__(
        self,
        setup: Setup,
        brain: Brain | None,
        axis: np.ndarray,
        kin: Kinematics,
        mode: str = "shadow",
        scale: float = 1.0,
        contact: Contact | None = None,
        miss: np.ndarray | float = 0.0,
    ) -> None:
        """``axis``: the fixed part's nominal mating frame, in the base for a fixture, in the
        other hand's TCP if that holds it (``taught_axis`` below). ``contact``: M_theta, if the
        network was trained with one. ``miss``: (6,) in the axis' coordinates, by how much the
        policy misses every time; taken off its targets."""
        if bool(setup.network.contact) != (contact is not None):
            raise ValueError("[network] contact: the setup and what is given do not agree")
        self.setup, self.brain, self.kin = setup, brain, kin
        self.axis, self.miss = axis, miss
        self.observer = Observer(setup)
        self.limiter = Limiter(setup.correction, setup.guard)
        self.every = round(HZ / setup.correction.hz)
        self.contact = contact
        self.explore = 0.0  # standard deviation added to the action, while it still learns
        self.rng = np.random.default_rng()
        self.mode, self.scale = mode, scale
        self.start(mode, scale)

    def start(self, mode: str | None = None, scale: float | None = None) -> None:
        """Fresh, as at the start of an episode; also the way out of a stop."""
        mode = self.mode if mode is None else mode
        scale = self.scale if scale is None else scale
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode == "live" and self.brain is None:
            raise ValueError("live needs a network")
        if not 0.0 <= scale <= 1.0:
            raise ValueError("scale is a share, 0..1")
        self.mode, self.scale = mode, scale
        self.observer.reset(0, self.axis, self.miss)
        self.limiter.reset()
        self.limiter.scale = scale
        if self.contact:
            self.contact.reset(0)
        self.action, self.count = np.zeros((1, 6)), 0
        self.stopped = ""
        self.anchor = np.tile(np.eye(4), (2, 1, 1))  # hands, and where the part was, at a stop
        self.held = np.zeros((1, 6))
        self.closed, self.grip = np.ones(1, dtype=bool), np.zeros(2)
        self.seen = np.zeros((1, width_of(self.setup)), dtype=np.float32)

    def _check(self, now: float, state: State, wanted: Wanted, view: View) -> str:
        """Why it has to stop, or nothing."""
        late = self.setup.guard.late
        for what, at in (
            ("target from the policy", wanted.at),
            ("robot state", state.at),
            ("motor command", state.command_at),
        ):
            if now - at > late:
                return f"no {what} for {now - at:.2f} s"
        numbers = (state.q, state.dq, state.gravity, wanted.hand, wanted.grip, view.push)
        if not all(np.all(np.isfinite(x)) for x in numbers):
            return "a number is not finite"
        for hand, push in (("moving", view.push), ("holding", view.other)):
            if self.mode != "shadow" and bool(self.limiter.overloaded(push)[0]):
                k = int(np.argmax(np.abs(push[0]) / self.limiter.budget))
                unit = "N" if k < 3 else "N m"
                return f"the {hand} hand pushes with {push[0, k]:.1f} {unit} along {AXES[k]}"
        return ""

    def tick(self, now: float, state: State, wanted: Wanted) -> tuple[Wanted, dict[str, Any]]:
        """One control tick, 100 a second: what to send on, and what to write down."""
        dt, arm = 1.0 / HZ, self.observer.arm
        q = np.nan_to_num(state.q)
        hand, J = hands(self.kin, q)
        policy = (poses.inv(state.base) @ np.nan_to_num(wanted.hand))[None]
        c = state.command
        ahead = c["q"] - state.q
        pull = c["tau"] + c["kp"] * ahead + c["kd"] * (c["dq"] - state.dq) - state.gravity
        view = self.observer.view(
            hand[None], J[None], np.nan_to_num(pull)[None], np.nan_to_num(ahead)[None], policy, dt
        )
        if self.contact:
            rows = {f"{k}_cmd": c[k][None] for k in ("q", "dq", "tau")}
            rows |= {"q": q, "dq": state.dq, "tau": state.tau, "kp": c["kp"], "kd": c["kd"]}
            rows |= {"grip": state.grip, "grip_cmd": np.where(self.grip < 0.5, 0.0, 1.0)}
            self.contact.add(**{k: np.nan_to_num(v).reshape(1, -1) for k, v in rows.items()})
        if not self.stopped:
            self.stopped = self._check(now, state, wanted, view)
            if self.stopped:
                self.anchor, self.held = hand.copy(), view.measured.copy()
        grip = wanted.grip.copy()
        if self.stopped:
            grip = self.grip.copy()  # never let go because something is wrong
        else:
            self.closed = grip[arm : arm + 1] < 0.5
        decided = False
        if not self.stopped and self.count % self.every == 0:
            seen = self.observer.observe(
                view,
                self.limiter,
                self.action,
                state.grip[arm : arm + 1],
                self.closed,
                dt * self.every,
            )
            if self.contact:
                o = self.observer
                more = self.contact.read(o.axis, o.in_hand, view.measured)
                seen = np.concatenate([seen, more], axis=1)
            live = self.brain is not None and self.mode != "guard"
            self.action = self.brain(seen) if live and self.brain else np.zeros((1, 6))
            if live and self.explore > 0.0:
                noise = self.explore * self.rng.normal(size=(1, 6)) * (self.limiter.size > 0)
                self.action = np.clip(self.action + noise, -1.0, 1.0)
            self.seen, decided = seen, True
            self.limiter.correct(self.action, view.measured, dt * self.every)
        self.count += 1
        coords, out = view.policy, policy[0]
        if self.mode == "shadow":
            coords = self.limiter.command(view)[0]  # what it would have asked for
        elif self.stopped:
            coords, aside = self.limiter.hold(self.held, view)
            out = self.observer.targets(view, self.anchor[None], coords, aside)[0]
        else:
            if self.limiter.grip(self.closed, view, dt)[0] and not self.closed[0]:
                grip[arm] = self.grip[arm]  # gets rid of its push before it opens
            coords, aside = self.limiter.command(view)
            out = self.observer.targets(view, policy, coords, aside)[0]
        self.grip = grip.copy()
        about = {
            "policy": view.policy[0],
            "measured": view.measured[0],
            "push": view.push[0],
            "other": view.other[0],
            "action": self.action[0].copy(),
            "offset": self.limiter.offset[0].copy(),
            "coords": coords[0],
            "stopped": bool(self.stopped),
            "decided": decided,  # a step of the network, with what it saw
            "seen": self.seen[0],
        }
        return Wanted(now, state.base @ out, grip), about


def near_limits(q: np.ndarray, room: float = 0.05) -> list[str]:
    """Joints (L1..R7) that are closer than ``room`` rad to a limit."""
    low, high = np.tile(JOINT_MIN, 2), np.tile(JOINT_MAX, 2)
    close = np.flatnonzero((q - low < room) | (high - q < room))
    return [f"{'LR'[j // 7]}{j % 7 + 1}" for j in close]


# ---------------------------------------------------------------- the nominal axis


def taught_axis(
    setup: Setup, kin: Kinematics, q: np.ndarray, depth: float = 0.0, turn: float = 0.0
) -> np.ndarray:
    """The nominal axis out of joint angles (T, 14) read while the moving part, in its hand,
    stands ``depth`` mm deep and turned ``turn`` deg on the fixed one."""
    arm = 1 if setup.task.moving_hand == "right" else 0
    still = np.median(q, axis=0)
    if np.max(np.abs(q - still)) > 0.01:
        raise ValueError("the arms moved while they were read; hold them still")
    hand, _ = hands(kin, still)
    part = hand[arm] @ poses.from_mating([setup.task.held_at, 0, 0, 0, 0, 0])
    axis = part @ poses.inv(poses.from_mating([depth, 0, 0, 0, 0, turn]))
    return poses.inv(hand[1 - arm]) @ axis if setup.holder == "hand" else axis


def save_axis(path: Path, setup: Setup, axis: np.ndarray, **about: Any) -> None:
    pose = [round(float(x), 7) for x in poses.to_pose(axis)]
    data = {"setup": setup.name, "holder": setup.holder, "pose_xyz_wxyz": pose, **about}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def together(taught: Sequence[Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
    """Mean of several teachings (pose_xyz_wxyz each) and how far each one is from it, (N, 6) in
    mating coordinates."""
    each = [poses.from_pose(np.array(p)) for p in taught]
    off = wrapped(np.stack([poses.mating((poses.inv(each[0]) @ p)[None])[0] for p in each]))
    mean = off.mean(axis=0)
    return each[0] @ poses.from_mating(mean), off - mean


def load_axis(path: Path, setup: Setup, taught: bool = False) -> np.ndarray:
    """``taught``: as it was taught, if adapt.py moved it since."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["holder"] != setup.holder:
        raise ValueError(f"{path} is for a part held by the {data['holder']}")
    pose = data["pose_xyz_wxyz"]
    return poses.from_pose(np.array(data.get("taught_pose", pose) if taught else pose))


def load_miss(path: Path) -> np.ndarray:
    """(6,) what adapt.py found that the policy misses by; zeros if it did not look yet."""
    return np.array(json.loads(Path(path).read_text(encoding="utf-8")).get("miss", [0.0] * 6))


def taught_at(path: Path, setup: Setup) -> Setup:
    """The setup with its parts where they were taught, for training there."""
    pose = json.loads(Path(path).read_text(encoding="utf-8")).get("pose", {})
    return replace(setup, pose={**setup.pose, **{k: tuple(v) for k, v in pose.items()}})
