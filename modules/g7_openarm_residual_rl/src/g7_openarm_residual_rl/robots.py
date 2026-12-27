"""A few robots in one process: MuJoCo for arms, grasp and coupling, chain.py in front of them.

One ``tick`` is 10 ms, as on the robot: hand targets go in, and what the robot would measure
comes out. ``truth`` is only for rewards, the critic and evaluation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from g7_openarm_real2sim import poses
from g7_openarm_real2sim.kinematics import ArmKinematics
from g7_openarm_real2sim.mujoco_sim import SIDE, Shape, _World
from g7_openarm_real2sim.task import HANDS, Task
from g7_openarm_real2sim.unmodelled import Unmodelled

from . import chain

HZ = 100.0
LIMITS = (
    int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT),
    int(mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON),
    int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF),
)


@dataclass
class Noise:
    q: float = 1e-4  # rad
    dq: float = 0.01  # rad/s
    tau: float = 0.05  # N m


@dataclass
class Start:
    """One robot at the start of an episode. Poses are mating frames."""

    values: Mapping[str, float]  # the simulation's parameters
    q: np.ndarray  # (14,)
    fixed: np.ndarray  # (4, 4) in the base, as it is while the robot stands at q
    moving: np.ndarray  # (4, 4) in the base
    opening: float  # m, finger joints of the moving hand, squeezed already
    uneven: np.ndarray | None = None  # (14,) factor on the joints' friction
    beyond: Unmodelled | None = None


@dataclass
class Sensed:
    """What the robot knows, (N, ...). Poses are in the base."""

    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray  # the motors' torque estimate
    grip: np.ndarray  # (N, 2) openness
    hand: np.ndarray  # (N, 2, 4, 4) left, right TCP
    J: np.ndarray  # (N, 2, 6, 7) of the TCPs, linear rows first, base axes
    pull: np.ndarray  # (N, 14) commanded torque less gravity: load, friction and model error
    command: chain.Command  # in force now


@dataclass
class Truth:
    coords: np.ndarray  # (N, 6) mating coordinates, mm and deg
    load: np.ndarray  # (N, 6) of the fixed part on the moving one, in the fixed part's frame
    mated: np.ndarray  # (N,) bool
    in_hand: np.ndarray  # (N, 4, 4) moving part in the TCP
    axis: np.ndarray  # (N, 4, 4) fixed mating frame in the base


class World(_World):
    """mujoco_sim's robot, for motions that go wrong: a part can come out of the other one again,
    one that is pressed on the other's face or chamfer rubs on it sideways, and a nut that leans
    does not catch. Replays of recordings and scripted trials get along without."""

    BACK = 0.4  # mm in front of where the parts met from which on they are apart again
    # deg between the axes from which on the threads' starts slide past each other. M16 meshes in
    # Isaac Sim: below 3 deg every nut caught, from 3 to 4 deg 5 of 8, above that none of 8.
    LEAN = 3.5
    mated = False  # until a robot is put somewhere

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Nothing drives the other hand's fingers in mujoco_sim, and in a whole episode they fall
        # out of the hand. Here they stay where they are.
        fingers = self.task.robot.fingers[self.task.other_hand] if len(self.has) > 7 else ()
        for name in fingers:
            self.m.dof_damping[self.m.joint(name).dofadr[0]] = 1e6

    def step(self, row: Sequence[np.ndarray], closed: bool) -> None:
        super().step(row, closed)
        if self.mated and float(self.d.qpos[self.nut_q][2]) * 1e3 < self.shape.touch - self.BACK:
            self.couple(False)
            self.round = self._ahead(float(np.degrees(self.d.qpos[self.nut_q][5])))
        self.m.dof_frictionloss[self.nut_v][:2] = 0.0 if self.mated else self.mu * self.press

    def _start(self, turn: float) -> None:
        press, lean = self.press, np.degrees(np.hypot(*self.d.qpos[self.nut_q][3:5]))
        if self.task.coupling.kind == "helix" and lean > self.LEAN:
            self.press = 0.0  # nothing presses the starts together: it rides over them
        super()._start(turn)
        self.press = press


@dataclass
class _Robot:
    world: World
    sent: list[list[np.ndarray]] = field(default_factory=list)


class Robots:
    def __init__(
        self,
        task: Task,
        shape: Shape,
        model: Path,
        urdf: Path,
        count: int,
        held: bool = False,
        noise: Noise | None = None,
        seed: int = 0,
    ) -> None:
        """``held``: the other hand holds the fixed part, instead of the world."""
        self.task, self.count = task, count
        self.right = HANDS.index(task.moving_hand)
        self.other = 1 - self.right
        self.holder = f"{SIDE[task.other_hand]}_tcp" if held else ""
        self.robots = [
            # The other arm costs a third of the time and does nothing where it holds nothing.
            _Robot(World(task, shape, model, urdf, alone=not held, holder=self.holder))
            for _ in range(count)
        ]
        m, self.has = self.robots[0].world.m, self.robots[0].world.has
        self.sides = [0, 1] if held else [self.right]
        self.tips = {side: m.body(f"{'LR'[side]}_tcp").id for side in self.sides}
        self.kin = ArmKinematics(urdf, task.robot.hands[task.moving_hand])
        self.other_kin = ArmKinematics(urdf, task.robot.hands[task.other_hand])
        self.every = round(1.0 / HZ / shape.dt)
        self.dt = shape.dt
        self.low = chain.LowLevel(count, HZ)
        self.asked = np.zeros((count, 14))  # rad/s, what the WBC said one tick ago
        self.closed = np.ones(count, dtype=bool)
        self.torque = np.zeros((count, 14))
        self.noise, self.rng = noise or Noise(), np.random.default_rng(seed)
        self._M = np.tile(np.eye(14), (count, 1, 1))
        self._bias = np.zeros((count, 14))
        self._J = np.zeros((count, 2, 6, 7))
        self.hand = np.tile(np.eye(4), (count, 2, 1, 1))
        self._q, self._dq = np.zeros((count, 14)), np.zeros((count, 14))
        self._full = np.zeros((m.nv, m.nv))
        self._wide = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.command = self.low.command(self._M, self._bias, self._q, self._dq)

    # ---------------------------------------------------------------- one robot

    def reset(self, i: int, start: Start) -> None:
        r = self.robots[i]
        w = r.world
        uneven = None if start.uneven is None else start.uneven[w.has]
        w.set_parameters(dict(start.values), uneven, start.beyond)
        opening = np.array([0.0, 0.0])
        opening[self.right], opening[self.other] = start.opening, 0.0105 if self.holder else 0.03
        w.put(start.q, np.zeros(14), opening, start.moving, start.fixed, False)
        if self.holder:
            hand = self.other_kin.fk(start.q[self.other * 7 : self.other * 7 + 7])
            pose = poses.to_pose(poses.inv(hand) @ start.fixed)
            w.m.body_pos[w.fixed], w.m.body_quat[w.fixed] = pose[:3], pose[3:]
        else:
            other = slice(self.other * 7, self.other * 7 + 7)
            self._q[i, other] = start.q[other]
            self.hand[i, self.other] = self.other_kin.fk(start.q[other])
        self.low.reset(i, start.q)
        self.asked[i], self.closed[i], self.torque[i] = 0.0, True, 0.0
        self._look(i)
        one = [slice(i, i + 1)] * 4
        first = self._command_of(one[0])
        r.sent = [[x[0, self.has] for x in first.rows()]] * 4
        self._store(i, first)

    def _command_of(self, rows: slice) -> chain.Command:
        low = chain.LowLevel(self._q[rows].shape[0], HZ)
        low.q, low.dq, low.ddq = self.low.q[rows], self.low.dq[rows], self.low.ddq[rows]
        return low.command(self._M[rows], self._bias[rows], self._q[rows], self._dq[rows])

    def _store(self, i: int, command: chain.Command) -> None:
        for whole, one in zip(self.command.rows(), command.rows(), strict=True):
            whole[i] = one[0]

    def _look(self, i: int) -> None:
        """Kinematics and dynamics of robot i as it stands."""
        w = self.robots[i].world
        m, d = w.m, w.d
        mujoco.mj_forward(m, d)
        if hasattr(d, "qM"):
            mujoco.mj_fullM(m, self._full, d.qM)
        else:
            mujoco.mj_fullM(m, d, self._full)
        here = slice(int(w.has[0]), int(w.has[-1]) + 1)
        self._M[i, here, here] = self._full[w.arm_v][:, w.arm_v]
        self._bias[i, here] = d.qfrc_bias[w.arm_v]
        self._q[i, here], self._dq[i, here] = d.qpos[w.arm_q], d.qvel[w.arm_v]
        lin, ang = self._wide
        for side, body in self.tips.items():
            mujoco.mj_jacBody(m, d, lin, ang, body)
            at = side * 7 - here.start
            self._J[i, side, :3] = lin[:, w.arm_v][:, at : at + 7]
            self._J[i, side, 3:] = ang[:, w.arm_v][:, at : at + 7]
            self.hand[i, side, :3, :3] = d.xmat[body].reshape(3, 3)
            self.hand[i, side, :3, 3] = d.xpos[body]

    # ---------------------------------------------------------------- all of them

    def tick(self, target: np.ndarray, closed: np.ndarray, live: np.ndarray | None = None) -> None:
        """``target``: (N, 2, 4, 4) TCP poses in the base; ``closed``: (N,) the moving hand;
        ``live``: (N,) robots that move at all."""
        live = np.ones(self.count, dtype=bool) if live is None else live
        n = self.noise
        q = self._q + self.rng.normal(size=self._q.shape) * n.q
        dq = self._dq + self.rng.normal(size=self._q.shape) * n.dq
        self.command = self._control(target, q, dq, live)
        rows = self.command.rows()
        self.closed = np.asarray(closed, dtype=bool).copy()
        for i in np.flatnonzero(live):
            r = self.robots[i]
            r.sent = [*r.sent[1:], [x[i, self.has] for x in rows]]
            self._move(r, bool(self.closed[i]))
            self.torque[i, self.has] = r.world.torque
            self._look(int(i))

    def _control(
        self, target: np.ndarray, q: np.ndarray, dq: np.ndarray, live: np.ndarray
    ) -> chain.Command:
        """WBC and lowlevel. The lowlevel works with what the WBC said a tick ago."""
        asked, hand = self.asked, self.hand
        self.asked = chain.hand_velocity_law(
            self._J, hand[:, :, :3, 3], hand[:, :, :3, :3], target, q.reshape(-1, 2, 7)
        ).reshape(-1, 14)
        self.low.follow(asked, q)
        return self.low.command(self._M, self._bias, q, dq)

    def _move(self, r: _Robot, closed: bool) -> None:
        """The motors get a command ``delay`` after it was sent, in the middle of a step the mean
        over the step, as in mujoco_sim."""
        w, last = r.world, len(r.sent) - 1
        step = self.dt * HZ
        for sub in range(self.every):
            late = (sub * self.dt - w.delay) * HZ
            a, b = np.floor(late + 1e-9), np.floor(late + step + 1e-9)
            x = (late + step - b) / step if b > a else 1.0
            i, j = (int(np.clip(last + v, 0, last)) for v in (a, b))
            if i == j:
                w.step(r.sent[i], closed)
            else:
                w.step(
                    [u * (1 - x) + v * x for u, v in zip(r.sent[i], r.sent[j], strict=True)],
                    closed,
                )

    # ---------------------------------------------------------------- answers

    def sensed(self) -> Sensed:
        n, c = self.noise, self.command
        draw = self.rng.normal(size=(3, *self._q.shape))
        q, dq = self._q + draw[0] * n.q, self._dq + draw[1] * n.dq
        return Sensed(
            q=q,
            dq=dq,
            tau=self.torque + draw[2] * n.tau,
            grip=self._openings() / self.task.robot.stroke,
            hand=self.hand.copy(),
            J=self._J.copy(),
            pull=c.tau + c.kp * (c.q - q) + c.kd * (c.dq - dq) - self._bias,
            command=c,
        )

    def _openings(self) -> np.ndarray:
        """(N, 2) m, finger joints of both hands."""
        grip = np.zeros((self.count, 2))
        for i, r in enumerate(self.robots):
            grip[i, self.right] = r.world.d.qpos[r.world.finger_q].mean()
            if self.holder:
                grip[i, self.other] = r.world.d.qpos[r.world.other_q].mean()
        return grip

    def truth(self) -> Truth:
        n = self.count
        out = Truth(
            np.zeros((n, 6)),
            np.zeros((n, 6)),
            np.zeros(n, dtype=bool),
            np.tile(np.eye(4), (n, 1, 1)),
            np.tile(np.eye(4), (n, 1, 1)),
        )
        for i, r in enumerate(self.robots):
            w = r.world
            d = w.d
            x, y, s, *angles = d.qpos[w.nut_q]
            out.coords[i] = [s * 1e3, x * 1e3, y * 1e3, *np.degrees(angles)]
            out.load[i], out.mated[i] = self._load(w), w.mated
            pose = [poses.compose(d.xmat[b].reshape(3, 3), d.xpos[b]) for b in (w.fixed, w.moving)]
            out.axis[i] = pose[0]
            out.in_hand[i] = poses.inv(self.hand[i, self.right]) @ pose[1]
        return out

    def _load(self, w: World) -> np.ndarray:
        """Along s, x, y [N] and about x, y, s [N m], out of the limits and the dry friction that
        stand for the coupling."""
        d = w.d
        if not d.nefc:
            return np.zeros(6)
        rows = np.flatnonzero(np.isin(d.efc_type, LIMITS) & (d.efc_force != 0.0))
        J = d.efc_J.reshape(d.nefc, w.m.nv)[rows][:, w.nut_v]
        f = J.T @ d.efc_force[rows]
        return f[[2, 0, 1, 3, 4, 5]]
