"""The same episodes in Isaac Sim instead of MuJoCo: a check that a network did not learn the
quirks of one simulator. PhysX has the real shapes of thread, hole and pads in contact, where
robots.py has a coupling.

Only for playing a list of episodes: PhysX copies start together, so an episode that ends is not
followed by another one. Import it after isaaclab.app.AppLauncher has started the app.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from g7_openarm_real2sim import poses
from g7_openarm_real2sim.isaac.world import IsaacWorld
from g7_openarm_real2sim.kinematics import ArmKinematics
from g7_openarm_real2sim.mujoco_sim import Shape
from g7_openarm_real2sim.simulator import COMMANDS
from g7_openarm_real2sim.task import HANDS, Task

from . import chain
from .robots import HZ, Noise, Robots, Start, Truth, World

ON_THREAD = 1.6  # mm of depth from which on a nut that is let go stays where it is (28 of 28)


class IsaacRobots(Robots):
    """Robots with PhysX behind ``tick``. The contact between the parts is not measured here:
    ``truth().load`` is zero, look at the robot's own estimate instead."""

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
        world: IsaacWorld | None = None,
    ) -> None:
        """``model`` is MuJoCo's and not used, and of ``shape`` only where a thread starts.
        ``world``: one that is there already, Isaac Sim cannot build a second one."""
        self.task, self.count = task, count
        self.right = HANDS.index(task.moving_hand)
        self.other = 1 - self.right
        self.holder = task.other_hand if held else ""
        assets = _root_of(urdf, task.robot.urdf)
        self.world = world or IsaacWorld(task, assets, count, self.holder or "fixture")
        self.kin = ArmKinematics(urdf, task.robot.hands[task.moving_hand])
        self.other_kin = ArmKinematics(urdf, task.robot.hands[task.other_hand])
        self.kins = [self.kin, self.other_kin] if self.right == 0 else [self.other_kin, self.kin]
        self.dt = self.world.dt
        self.every = round(1.0 / HZ / self.dt)
        self.low = chain.LowLevel(count, HZ)
        self.asked = np.zeros((count, 14))
        self.closed = np.ones(count, dtype=bool)
        self.torque = np.zeros((count, 14))
        self.noise, self.rng = noise or Noise(), np.random.default_rng(seed)
        self._M = np.tile(np.eye(14), (count, 1, 1))
        self._bias = np.zeros((count, 14))
        self._J = np.zeros((count, 2, 6, 7))
        self.hand = np.tile(np.eye(4), (count, 2, 1, 1))
        self._q, self._dq = np.zeros((count, 14)), np.zeros((count, 14))
        self.command = self.low.command(self._M, self._bias, self._q, self._dq)
        self.starts: list[Start | None] = [None] * count
        self.sent: list[list[np.ndarray]] = []
        self.robots = [_Handle(self, i) for i in range(count)]  # type: ignore[misc]
        self.mated = np.zeros(count, dtype=bool)
        self.meets, self.touch = shape.meets, shape.touch
        self.ahead = np.zeros(count)  # deg of turn since the threads' starts last met
        self.waiting = False

    # ---------------------------------------------------------------- start

    def reset(self, i: int, start: Start) -> None:
        self.starts[i], self.waiting = start, True

    def _begin(self) -> None:
        """All of them at once, when the first one is looked at."""
        self.waiting = False
        starts = [s or self.starts[0] for s in self.starts]
        assert all(s is not None for s in starts)
        some: Any = starts
        task, w = self.task, self.world
        names = [p.name for p in task.space.all]
        initial = {p.name: p.initial for p in task.space.all}
        values = {n: np.array([s.values.get(n, initial[n]) for s in some]) for n in names}
        uneven = np.stack([np.ones(14) if s.uneven is None else s.uneven for s in some])
        w.set_parameters(values, uneven)
        w.bent[:] = 0.0
        mates = [poses.inv(task.parts[p].mating_frame) for p in (task.moving, task.fixed)]
        opening = np.full((self.count, 2), 0.03)
        opening[:, self.right] = task.parts[task.moving].finger_at + 2e-4
        if self.holder:
            opening[:, self.other] = task.parts[task.fixed].finger_at + 2e-4
        still = np.zeros((self.count, 6))
        w.put(
            np.stack([s.q for s in some]),
            np.zeros((self.count, 14)),
            opening,
            {
                "moving": np.stack([s.moving for s in some]) @ mates[0],
                "fixed": np.stack([s.fixed for s in some]) @ mates[1],
            },
            {"moving": still, "fixed": still},
        )
        self.mates = [poses.inv(m) for m in mates]
        for i, s in enumerate(some):
            self.low.reset(i, s.q)
        self.asked[:], self.closed[:], self.torque[:] = 0.0, True, 0.0
        self.mated[:], self.ahead[:] = False, 0.0
        self._look_all()
        self.command = self.low.command(self._M, self._bias, self._q, self._dq)
        self.sent = [list(self.command.rows())] * 4

    # ---------------------------------------------------------------- one tick

    def _look_all(self) -> None:
        import torch

        w = self.world
        view = w.robot.root_physx_view
        armature = torch.diag_embed(w.robot.data.joint_armature[:, w.arm])
        M = view.get_generalized_mass_matrices()[:, w.arm][:, :, w.arm] + armature
        bias = view.get_gravity_compensation_forces()
        bias = bias + view.get_coriolis_and_centrifugal_compensation_forces()
        numbers = (M, bias[:, w.arm], w.joints(), w.robot.data.joint_vel[:, w.arm])
        self._M, self._bias, self._q, self._dq = (x.double().cpu().numpy() for x in numbers)
        for side, kin in enumerate(self.kins):
            for i, q in enumerate(self._q[:, side * 7 : side * 7 + 7]):
                self.hand[i, side], self._J[i, side] = kin.fk(q), kin.jacobian(q)
        parts = [w._matrix(w.pose(name)) for name in ("moving", "fixed")]
        self.parts = [p @ m for p, m in zip(parts, self.mates, strict=True)]
        self.coords = poses.mating(poses.inv(self.parts[1]) @ self.parts[0])
        deep = self.coords[:, 0]
        if self.task.coupling.kind != "helix":
            self.mated = deep > 1.0
        elif self.meets is None:
            self.mated = deep > ON_THREAD
        else:  # on the thread from where the starts meet on, like robots.py's World
            ahead = np.mod(self.coords[:, 5] - self.meets, 360.0)
            caught = (self.ahead - ahead > 180.0) & (deep > self.touch - 0.2)
            self.mated = (self.mated | caught) & (deep > self.touch - World.BACK)
            self.ahead = ahead

    def tick(self, target: np.ndarray, closed: np.ndarray, live: np.ndarray | None = None) -> None:
        import torch

        live = np.ones(self.count, dtype=bool) if live is None else live
        n, w = self.noise, self.world
        q = self._q + self.rng.normal(size=self._q.shape) * n.q
        dq = self._dq + self.rng.normal(size=self._q.shape) * n.dq
        self.command = self._control(target, q, dq, live)
        self.sent = [*self.sent[1:], list(self.command.rows())]
        self.closed = np.asarray(closed, dtype=bool).copy()
        hand, last = self.task.moving_hand, len(self.sent) - 1
        ids = w.fingers[hand]
        wide = self.task.parts[self.task.moving].finger_at + 0.02
        on = {hand: torch.as_tensor(self.closed, device=w.device)}
        if self.holder:
            on[self.holder] = torch.ones_like(on[hand])
        rows, step = np.arange(self.count), self.dt * HZ
        columns = [np.stack([s[k] for s in self.sent]) for k in range(len(COMMANDS))]
        for sub in range(self.every):
            late = (sub * self.dt - w.delay) * HZ
            a, b = np.floor(late + 1e-9), np.floor(late + step + 1e-9)
            share = np.where(b > a, (late + step - b) / step, 1.0)[:, None]
            i, j = (np.clip(last + x, 0, last).astype(int) for x in (a, b))
            drive = [c[i, rows] * (1 - share) + c[j, rows] * share for c in columns]
            w.robot.drive(*(w.tensor(x) for x in drive))
            middle = w.robot.data.joint_pos[:, ids].mean(1, keepdim=True)
            w.target[:, ids] = torch.clamp(middle + 4e-4, max=wide)
            w.hold(on)
            w.step()
        self.torque = w.robot.data.applied_torque[:, w.arm].double().cpu().numpy()
        self._look_all()

    # ---------------------------------------------------------------- answers

    def sensed(self) -> Any:
        if self.waiting:
            self._begin()
        return super().sensed()

    def _openings(self) -> np.ndarray:
        w = self.world
        both = [w.robot.data.joint_pos[:, w.fingers[h]].mean(1) for h in HANDS]
        return np.stack([x.double().cpu().numpy() for x in both], axis=1)

    def truth(self) -> Truth:
        if self.waiting:
            self._begin()
        in_hand = poses.inv(self.hand[:, self.right]) @ self.parts[0]
        none = np.zeros((self.count, 6))
        return Truth(self.coords.copy(), none, self.mated.copy(), in_hand, self.parts[1].copy())


class _Handle:
    """What Episodes asks of a single robot."""

    def __init__(self, robots: IsaacRobots, i: int) -> None:
        self.robots, self.i = robots, i

    @property
    def world(self) -> _Handle:
        return self

    @property
    def mated(self) -> bool:
        return bool(self.robots.mated[self.i])


def _root_of(path: Path, name: str) -> Path:
    """The folder that ``name`` was found in."""
    return Path(str(path)[: -len(name)]) if str(path).endswith(name) else path.parent


def play(
    setup: Any, methods: dict[str, Any], folders: Sequence[Path], draws: Sequence[Any], copies: int
) -> dict[str, list[dict[str, Any]]]:
    """name -> (policy, guarded): every method on the same episodes, ``copies`` at a time."""
    from .env import Episodes

    world: IsaacWorld | None = None
    out = {}
    for name, (policy, guarded) in methods.items():
        reports: list[dict[str, Any]] = []
        for k in range(0, len(draws), copies):
            kind = partial(IsaacRobots, world=world)
            env = Episodes(setup, copies, folders, guarded=guarded, kind=kind)
            world = env.robots.world  # type: ignore[attr-defined]
            env.queue = list(draws[k : k + copies])
            seen, _ = env.reset()
            while env.live.any():
                step = env.step(policy(seen))
                reports += step.finished
                seen = step.seen
        order = {d.seed: k for k, d in enumerate(draws)}
        out[name] = sorted(reports, key=lambda r: order[r["seed"]])
    return out
