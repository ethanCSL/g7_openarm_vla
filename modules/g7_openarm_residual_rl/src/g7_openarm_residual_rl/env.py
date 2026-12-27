"""Training episodes: robots.py with everything drawn that is not known beforehand.

One step is one decision of the network (20 ms). The network sees Observer.observe. The critic,
the rewards and the evaluation may look at the truth, which OptiTrack gives on the robot.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from g7_openarm_real2sim import poses
from g7_openarm_real2sim.kinematics import ArmKinematics
from g7_openarm_real2sim.rehearsal import HOME, WORK
from g7_openarm_real2sim.unmodelled import Unmodelled

from .base import ScriptedBase, disc, off
from .contact import Contact
from .guard import Limiter
from .observe import Observer, View, coordinates
from .robots import HZ, Robots, Sensed, Start, Truth
from .settings import Setup, find

PRIVILEGED = 6 + 6 + 1 + 6 + 8 + 2
REASONS = ("running", "assembled", "time", "load", "lost", "dropped", "away")


@dataclass
class Draw:
    """Everything random about one episode, so that methods can be compared on the same ones."""

    seed: int
    values: dict[str, float]
    uneven: np.ndarray
    policy: np.ndarray  # (6,) constant error of its targets, from the real axis
    axis: np.ndarray  # (4, 4) nominal axis in the real one
    grasp: np.ndarray  # (4, 4) real grasp in the nominal one
    place: np.ndarray  # (6,) where the fixed part stands
    spin: float  # deg, turn of the fixed part about its axis
    beyond: dict[str, float] | None = None
    miss: np.ndarray = field(default_factory=lambda: np.zeros(6))  # what the robot knows of it

    @classmethod
    def of(cls, setup: Setup, seed: int, size: float = 1.0) -> Draw:
        rng = np.random.default_rng([seed, 77])
        values = {}
        for p in setup.task.space.all:
            low, high = setup.parameters[p.name]
            values[p.name] = float(p.from_scale(rng.uniform(p.to_scale(low), p.to_scale(high))))
        e = setup.errors
        most = np.array(e.policy) * size
        wrong = rng.uniform(-1.0, 1.0, 6) * most
        wrong[1:3] = disc(rng, 1.0) * most[1:3]
        wrong += np.array(e.bias) * size
        # Pads that lie on the part leave it three ways to be off: along the hand, across, and
        # turned about the way they close.
        grasp = np.eye(4)
        shift, tilt = rng.normal(size=2) * e.grasp[0] / 1e3, np.radians(rng.normal() * e.grasp[1])
        close = np.array(setup.task.robot.closing_axis)
        along, across = np.array([0.0, 0.0, 1.0]), np.cross([0.0, 0.0, 1.0], close)
        c, s = np.cos(tilt), np.sin(tilt)
        K = np.cross(np.eye(3), close)
        grasp[:3, :3] = np.eye(3) + s * K + (1 - c) * K @ K
        grasp[:3, 3] = shift[0] * along + shift[1] * across
        place = np.r_[rng.normal(size=3) * e.place[0], rng.normal(size=2) * e.place[1], 0.0]
        uneven = np.exp(rng.normal(0.0, setup.uneven, 14))
        axis = off(rng, (e.axis[0] * size, e.axis[1] * size))
        if e.tied:
            wrong = poses.mating((axis @ poses.from_mating(wrong))[None])[0]
        return cls(
            seed=seed,
            values=values,
            uneven=uneven,
            policy=wrong,
            axis=axis,
            grasp=grasp,
            place=np.clip(place, -2 * max(e.place), 2 * max(e.place)),
            spin=float(rng.uniform(*setup.spin)),
        )


@dataclass
class Step:
    seen: np.ndarray  # (N, width)
    truth: np.ndarray  # (N, PRIVILEGED)
    reward: np.ndarray  # (N,)
    ended: np.ndarray  # (N,) bool: a new episode starts with ``seen``
    failed: np.ndarray  # (N,) bool: it ended for good, not for lack of time
    last: np.ndarray  # (N, width) what was seen at the end of an episode, else like ``seen``
    last_truth: np.ndarray
    finished: list[dict[str, Any]]  # what became of the episodes that ended


class OutOfReach(ValueError):
    pass


@dataclass
class Place:
    """Where things are at the start of an episode, in the base."""

    nominal: np.ndarray  # the axis the robot has in its files
    true: np.ndarray  # and the real one
    policy: np.ndarray  # and the one the policy aims at
    in_hand: np.ndarray  # real grasp, the part in the TCP
    hand: np.ndarray  # TCP
    q: np.ndarray  # (7,) moving arm


class Reach:
    """Joint angles for a draw, or OutOfReach."""

    LOW = np.array([-1.39, -0.17, -0.52, -2.44, -1.54, -0.75, -1.54])
    HIGH = np.array([3.49, 3.31, 1.04, 0.0, 1.54, 0.75, 1.54])

    def __init__(self, setup: Setup, kin: ArmKinematics) -> None:
        self.setup, self.kin = setup, kin
        self.q = np.array(setup.pose.get("moving", WORK))
        self.q_other = np.array(setup.pose.get("other", HOME))
        self.in_hand = poses.from_mating([setup.task.held_at, 0, 0, 0, 0, 0])
        self.hole = kin.fk(self.q) @ self.in_hand
        self.rest = self.q.copy()
        self.rest[4] = np.nan  # J5 turns the part
        # Turned there in small steps, or the arm ends up in another posture.
        start, out = np.array(setup.start, dtype=np.float64), poses.inv(self.in_hand)
        self.near = self.q.copy()
        for turn in np.linspace(0.0, start[5], max(int(abs(start[5]) / 5.0), 1) + 1):
            goal = self.hole @ poses.from_mating([start[0], 0, 0, 0, 0, turn])
            self.near = kin.ik(goal @ out, self.near, rest=self.rest)

    def place(self, draw: Draw) -> Place:
        nominal = self.hole @ poses.from_mating(draw.place)
        true = nominal @ poses.inv(draw.axis)
        policy = true @ poses.from_mating(draw.policy)
        in_hand = self.in_hand @ draw.grasp
        hand = policy @ poses.from_mating(self.setup.start) @ poses.inv(in_hand)
        try:
            q = self.kin.ik(hand, self.near, rest=self.rest)
        except ValueError as error:
            raise OutOfReach(str(error)) from error
        if np.any(q < self.LOW) or np.any(q > self.HIGH):
            raise OutOfReach("over a joint limit")
        return Place(nominal, true, policy, in_hand, hand, q)

    def draws(self, count: int, seed: int, size: float = 1.0) -> list[Draw]:
        """The first ``count`` episodes from ``seed`` on that the arm can reach."""
        out: list[Draw] = []
        for k in range(20 * count):
            draw = Draw.of(self.setup, seed + k, size)
            try:
                self.place(draw)
            except OutOfReach:
                continue
            out.append(draw)
            if len(out) == count:
                return out
        raise RuntimeError("hardly any episode is within reach: [errors] place, start, [pose]")


@dataclass
class Session:
    """Runs on one robot in one place: the axis was taught once, so what is wrong with it is the
    same in every run. In training it is another one every time."""

    reach: Reach
    axis: np.ndarray  # (4, 4) nominal axis in the real one, like Draw's
    miss: np.ndarray = field(default_factory=lambda: np.zeros(6))  # like Draw's

    @classmethod
    def of(cls, reach: Reach, seed: int) -> Session:
        return cls(reach, off(np.random.default_rng([seed, 11]), reach.setup.errors.axis))

    def draws(self, count: int, seed: int) -> list[Draw]:
        out: list[Draw] = []
        for k in range(20 * count):
            draw = replace(Draw.of(self.reach.setup, seed + k), axis=self.axis, miss=self.miss)
            with contextlib.suppress(OutOfReach):
                self.reach.place(draw)
                out.append(draw)
            if len(out) == count:
                return out
        raise RuntimeError("hardly any episode is within reach")


def reach_of(setup: Setup, folders: Sequence[Path]) -> Reach:
    robot = setup.task.robot
    kin = ArmKinematics(find(robot.urdf, folders), robot.hands[setup.task.moving_hand])
    return Reach(setup, kin)


def stands_at(
    setup: Setup, folders: Sequence[Path], axis: np.ndarray, q: np.ndarray
) -> tuple[dict[str, list[float]], float, float]:
    """For parts taught at ``axis`` (taught_axis) with the arms at ``q`` (14,): the [pose] that
    trains there, and how far that is from the setup's own in mm and deg. OutOfReach if the
    episodes would mostly be."""
    reach = reach_of(setup, folders)
    arm = 1 if setup.task.moving_hand == "right" else 0
    moving, other = q[arm * 7 : arm * 7 + 7], q[(1 - arm) * 7 : (1 - arm) * 7 + 7]
    pose = {}
    if setup.holder == "hand":
        robot = setup.task.robot
        holding = ArmKinematics(find(robot.urdf, folders), robot.hands[setup.task.other_hand])
        axis = holding.fk(other) @ axis
        pose["other"] = [round(float(x), 5) for x in other]
    away = poses.inv(reach.hole) @ axis
    turned = np.degrees(np.arccos(np.clip((np.trace(away[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
    try:
        there = reach.kin.ik(axis @ poses.inv(reach.in_hand), moving)
        pose["moving"] = [round(float(x), 5) for x in there]
        new = replace(setup, pose={**setup.pose, **{k: tuple(v) for k, v in pose.items()}})
        reach_of(new, folders).draws(10, 0)
    except (ValueError, RuntimeError) as error:
        raise OutOfReach(str(error)) from error
    return pose, float(1e3 * np.linalg.norm(away[:3, 3])), float(turned)


class Episodes:
    """N robots, a new episode as soon as one ends."""

    def __init__(
        self,
        setup: Setup,
        count: int,
        folders: Sequence[Path],
        seed: int = 0,
        guarded: bool = True,
        beyond: Unmodelled | None = None,
        real: bool = False,
        kind: Callable[..., Robots] = Robots,
    ) -> None:
        """``guarded``: False takes the guard away as well, the bare policy on the bare robot.
        ``real``: the WBC and the lowlevel that run on the robot instead of chain.py.
        ``kind``: other robots, isaac.py's."""
        self.setup, self.count, self.guarded = setup, count, guarded
        self.beyond = beyond or (Unmodelled(**setup.beyond) if setup.beyond else None)
        task, shape = setup.task, setup.shape
        if real:
            from .stack import RealStack

            kind = RealStack
        self.robots = kind(
            task,
            shape,
            find(shape.model, folders),
            find(task.robot.urdf, folders),
            count,
            held=setup.holder == "hand",
            seed=seed,
        )
        self.rng = np.random.default_rng([seed, 1])
        self.base = ScriptedBase(setup, count, self.rng, HZ)
        self.observer = Observer(setup, count)
        self.limiter = Limiter(setup.correction, setup.guard, count)
        self.contact = Contact.load(setup, count, folders)
        self.dt = 1.0 / HZ
        self.every = round(HZ / setup.correction.hz)
        self.arm = self.observer.arm
        self.size = 1.0  # of the errors, for the curriculum
        self.queue: list[Draw] | None = None  # episodes to play, else drawn without end
        self.draws: list[Draw | None] = [None] * count
        self.believed = np.tile(np.eye(4), (count, 1, 1))  # the policy's axis, in the base or
        self.live = np.ones(count, dtype=bool)  # in the other hand
        self.rest = np.tile(np.eye(4), (count, 1, 1))  # where the other hand is to stay
        self.action = np.zeros((count, 6))
        self.time, self.held = np.zeros(count), np.zeros(count)
        self.best, self.centred = np.zeros(count), np.zeros(count)
        self.grasped = np.tile(np.eye(4), (count, 1, 1))  # when the hand closed last
        self.sight = self.grasped.copy()  # as the policy sees it
        self.shut = np.ones(count)  # s since the hand closed
        self.was_closed = np.ones(count, dtype=bool)
        self.peak, self.sum = np.zeros((count, 6)), np.zeros(count)
        self.mated_at = np.full(count, np.nan)
        self.level = np.zeros(count)
        self.log: list[list[dict[str, np.ndarray]]] | None = None
        self.reach = Reach(setup, self.robots.kin)
        self.sensed: Sensed
        self.view: View
        self.wanted: np.ndarray  # (N, 2, 4, 4) of the policy
        self.closed = np.ones(count, dtype=bool)
        self.told = self.closed.copy()  # by the policy

    # ---------------------------------------------------------------- episodes

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        for i in range(self.count):
            self._begin(i)
        self._look()
        return self._seen(), self._privileged(self.robots.truth())

    def _begin(self, i: int) -> None:
        if self.queue is None:
            for _ in range(20):
                draw = Draw.of(self.setup, int(self.rng.integers(2**31)), self.size)
                try:
                    self._place(i, draw)
                except OutOfReach:
                    continue
                return
            raise RuntimeError("no episode is within the arm's reach: [errors] place, [pose]")
        if self.queue:
            self._place(i, self.queue.pop(0))
        else:
            self.live[i], self.draws[i] = False, None

    def _place(self, i: int, draw: Draw) -> None:
        setup, robots, task = self.setup, self.robots, self.setup.task
        at = self.reach.place(draw)
        self.base.rng = np.random.default_rng([draw.seed, 5])
        both = np.zeros(14)
        both[self.observer.joints] = at.q
        both[robots.other * 7 : robots.other * 7 + 7] = self.reach.q_other
        values, part = draw.values, task.parts[task.moving]
        grip, stiff = values.get("grip_force", 15.0), values.get("pad_stiffness", 3e4)
        robots.reset(
            i,
            Start(
                values,
                both,
                at.true @ poses.about_z(np.radians(draw.spin)),
                at.hand @ at.in_hand,
                part.finger_at - grip / stiff,
                draw.uneven,
                Unmodelled(**draw.beyond) if draw.beyond else self.beyond,
            ),
        )
        other = robots.other_kin.fk(self.reach.q_other)
        self.rest[i] = other
        into = poses.inv(other) if setup.holder == "hand" else np.eye(4)
        self.observer.reset(i, into @ at.nominal, draw.miss)
        self.believed[i] = into @ at.policy
        if self.contact:
            self.contact.reset(i)
        self.base.reset(i, setup.start)
        self.limiter.reset(i)
        self.action[i], self.time[i], self.held[i], self.sum[i] = 0.0, 0.0, 0.0, 0.0
        self.grasped[i], self.sight[i] = at.in_hand, at.in_hand
        self.was_closed[i], self.peak[i], self.shut[i] = True, 0.0, 1.0
        self.mated_at[i], self.level[i] = np.nan, 0.0
        self.best[i] = setup.start[0]
        self.centred[i] = -self._beside(np.array([setup.start + draw.policy]))[0]
        self.draws[i], self.live[i], self.closed[i], self.told[i] = draw, True, True, True
        if self.log is not None:
            self.log[i] = []

    # ---------------------------------------------------------------- one step

    def step(self, action: np.ndarray) -> Step:
        """In the order of robot.Corrector: look, observe, correct, command; look, command."""
        s = self.setup.training
        self.action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        dt = self.dt * self.every
        self.limiter.correct(self.action, self.view.measured, dt)
        reward = np.zeros(self.count)
        ended = np.zeros(self.count, dtype=bool)
        why = np.zeros(self.count, dtype=int)
        for _ in range(self.every):
            closed = self.told
            if self.guarded:
                closed = self.limiter.grip(closed, self.view, self.dt)
                coords = self.limiter.command(self.view)
                target = self.observer.targets(self.view, self.wanted, *coords)
            else:
                bare = self.view.policy + self.limiter.offset
                target = self.observer.targets(self.view, self.wanted, bare)
            released = self.was_closed & ~closed & self.live
            for i in np.flatnonzero(released):
                loose = not self.robots.robots[i].world.mated
                if loose and self.rng.uniform() < self.setup.goal.drop:
                    ended[i], why[i] = True, REASONS.index("dropped")
            self.was_closed = np.where(self.live, closed, self.was_closed)
            self.closed = closed
            self._record(target)
            self.robots.tick(target, closed, self.live & ~ended)
            self.time[self.live] += self.dt
            self._look()
        truth = self.robots.truth()
        reward, ended, why = self._judge(truth, reward, ended, why, dt)
        reward += dt * (s.second + s.effort * np.mean(self.action**2, axis=1))
        reward = np.where(self.live, reward, 0.0)
        self.sum += reward
        seen, known = self._seen(), self._privileged(truth)
        last, last_truth, finished = seen.copy(), known.copy(), []
        ended &= self.live
        failed = ended & (why != REASONS.index("time"))
        if np.any(ended):
            for i in np.flatnonzero(ended):
                finished.append(self._report(int(i), REASONS[why[i]], truth))
                self._begin(int(i))
            seen[ended] = self._first(ended)[ended]
            known[ended] = self._privileged(self.robots.truth())[ended]
        return Step(seen, known, reward, ended, failed, last, last_truth, finished)

    def _policy(self) -> tuple[np.ndarray, np.ndarray]:
        """The policy's hand targets in the base, and its gripper."""
        axis = self.believed
        if self.setup.holder == "hand":
            # A policy sees where the bolt is now; it does not aim at where it was to be.
            axis = self.robots.hand[:, 1 - self.arm] @ axis
        part = self.robots.hand[:, self.arm] @ self.sight
        where = coordinates(poses.inv(axis) @ part)
        coords, closed = self.base.targets(where, self.closed, self.dt)
        out = np.empty((self.count, 2, 4, 4))
        out[:, 1 - self.arm] = self.rest
        # It also sees how the part sits in the hand at the start.
        out[:, self.arm] = axis @ poses.from_mating(coords) @ poses.inv(self.sight)
        return out, closed

    def _look(self) -> None:
        """What is measured and what the policy wants now, once per control tick."""
        self.sensed = self.robots.sensed()
        self.wanted, self.told = self._policy()
        x, c = self.sensed, self.sensed.command
        self.view = self.observer.view(x.hand, x.J, x.pull, c.q - x.q, self.wanted, self.dt)
        if self.contact:
            rows = dict(zip(("q_cmd", "dq_cmd", "tau_cmd", "kp", "kd"), c.rows(), strict=True))
            closed = np.where(self._hands_closed(), 0.0, 1.0)
            self.contact.add(q=x.q, dq=x.dq, tau=x.tau, grip=x.grip, grip_cmd=closed, **rows)

    def _seen(self) -> np.ndarray:
        seen = self.observer.observe(
            self.view,
            self.limiter,
            self.action,
            self.sensed.grip[:, self.arm],
            self.told,
            self.dt * self.every,
        )
        if self.contact is None:
            return seen
        o = self.observer
        return np.concatenate([seen, self.contact.read(o.axis, o.in_hand, self.view.measured)], 1)

    def _first(self, new: np.ndarray) -> np.ndarray:
        """The first observation of the episodes that just began; the others notice nothing."""
        parts = [self.observer, self.base, self]
        keep = [{k: v.copy() for k, v in vars(p).items() if self._per_robot(v)} for p in parts]
        view, sensed, contact = self.view, self.sensed, self.contact
        past = {k: v.copy() for k, v in contact.past.items()} if contact else {}
        self._look()
        out = self._seen()
        for part, old in zip(parts, keep, strict=True):
            for k, v in old.items():
                now = getattr(part, k)
                now[~new] = v[~new]
        if contact:
            for k, v in past.items():
                contact.past[k][~new] = v[~new]
        self.view, self.sensed = _rows(self.view, view, new), _rows(self.sensed, sensed, new)
        return out

    def _per_robot(self, value: Any) -> bool:
        return isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == self.count

    # ---------------------------------------------------------------- rewards, truth

    def _beside(self, coords: np.ndarray) -> np.ndarray:
        """0..1: how far the parts are out of line."""
        return np.minimum(np.hypot(coords[:, 1], coords[:, 2]) / 6.0, 1.0)

    def progress(self, truth: Truth) -> np.ndarray:
        """0..1 of the way to the goal. On a thread only turns count, and only once it holds."""
        g, s = self.setup.goal, truth.coords[:, 0]
        if not self.setup.helix:
            return np.clip(s / g.depth, 0.0, 1.0)
        turns = (s - self.level) / self.setup.task.coupling.lead
        return np.where(truth.mated, np.clip(turns / g.turns, 0.0, 1.0), 0.0)

    def _judge(
        self, truth: Truth, reward: np.ndarray, ended: np.ndarray, why: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t, g = self.setup.training, self.setup.goal
        first = truth.mated & np.isnan(self.mated_at)
        self.level = np.where(first, truth.coords[:, 0], self.level)
        self.mated_at = np.where(first, self.time, self.mated_at)
        now = self.progress(truth)
        # New bests only: going to and fro earns nothing.
        gained = np.maximum(now - np.maximum(self.best, 0.0), 0.0)
        self.best = np.maximum(self.best, now)
        reward += t.progress * gained
        if self.setup.helix:
            reward += t.success * 0.4 * first
        centred = -np.where(truth.mated, 0.0, self._beside(truth.coords))
        reward += t.centre * (centred - self.centred)
        self.centred = centred
        loaded = np.abs(truth.load) / self.limiter.budget
        reward += dt * t.overload * np.clip(np.max(loaded, axis=1) - 1.0, 0.0, 3.0)
        if self.setup.helix:
            # Nothing gives way sideways any more. This thread bears that for ever; a real one
            # binds, or the nut slides out of the hand.
            strain = np.clip(np.max(loaded[:, 1:5], axis=1), 0.0, 2.0)
            reward += dt * t.strain * np.where(truth.mated, strain, 0.0)
        self.peak = np.maximum(self.peak, np.abs(truth.load))
        moved = poses.inv(self.grasped) @ truth.in_hand
        away = np.linalg.norm(moved[:, :3, 3], axis=1) * 1e3
        turned = np.degrees(
            np.arccos(np.clip((np.trace(moved[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1))
        )
        self.shut = np.where(self.closed, self.shut + dt, 0.0)
        done = now >= 1.0
        self.held = np.where(done, self.held + dt, 0.0)
        for name, true in (
            ("time", self.time >= g.seconds),
            ("away", np.hypot(truth.coords[:, 1], truth.coords[:, 2]) > 25.0),
            ("lost", self.closed & ((away > g.slip[0]) | (turned > g.slip[1])) & ~self._regrip()),
            ("load", np.linalg.norm(truth.load[:, :3], axis=1) > g.break_load),
            ("assembled", self.held >= g.hold),
        ):
            hit = true & ~ended
            why, ended = np.where(hit, REASONS.index(name), why), ended | hit
        # A hand that lets go on purpose holds the part another way afterwards.
        loose = ~self.closed | self._regrip()
        self.grasped[loose] = truth.in_hand[loose]
        good = ended & (why == REASONS.index("assembled"))
        bad = ended & ~good & (why != REASONS.index("time"))
        reward += t.success * good + t.failure * bad
        return reward, ended, why

    def _regrip(self) -> np.ndarray:
        """(N,) the hand was told to close less than 0.4 s ago."""
        return self.shut < 0.4

    def _privileged(self, truth: Truth) -> np.ndarray:
        """(N, PRIVILEGED) for the critic."""
        scale = np.array([10.0, 5.0, 5.0, 4.0, 4.0, 90.0])
        values = np.zeros((self.count, 8))
        for i, draw in enumerate(self.draws):
            if draw is None:
                continue
            for k, p in enumerate(self.setup.task.space.all[:8]):
                values[i, k] = (p.to_scale(draw.values[p.name]) - p.to_scale(p.initial)) / p.span
        policy = np.stack([d.policy if d else np.zeros(6) for d in self.draws])
        rows = [
            truth.coords / scale,
            truth.load / self.limiter.budget,
            truth.mated[:, None],
            policy / scale,
            values,
            np.stack([self.time / self.setup.goal.seconds, np.maximum(self.best, 0.0)], axis=1),
        ]
        out = np.concatenate(rows, axis=1)
        return np.clip(np.nan_to_num(out), -10.0, 10.0).astype(np.float32)

    def _report(self, i: int, why: str, truth: Truth) -> dict[str, Any]:
        draw = self.draws[i]
        assert draw is not None
        out: dict[str, Any] = {
            "seed": draw.seed,
            "why": why,
            "success": why == "assembled",
            "mated": bool(np.isfinite(self.mated_at[i])),
            "mated_at": float(self.mated_at[i]),
            "seconds": float(self.time[i]),
            "progress": float(np.clip(self.best[i], 0.0, 1.0)),
            "peak": self.peak[i].tolist(),
            "return": float(self.sum[i]),
            "beside": float(np.hypot(*draw.policy[1:3])),
        }
        if self.log is not None:
            rows = self.log[i]
            out["log"] = {k: np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}
        return out

    # ---------------------------------------------------------------- recordings

    def keep_log(self) -> None:
        """From now on every report comes with the episode's 100 Hz signals: what M_theta and
        real2sim need of a trial, and the truth."""
        self.log = [[] for _ in range(self.count)]

    def _record(self, target: np.ndarray) -> None:
        if self.log is None:
            return
        x, truth, v = self.sensed, self.robots.truth(), self.view
        rows = dict(zip(("q_cmd", "dq_cmd", "tau_cmd", "kp", "kd"), x.command.rows(), strict=True))
        axis = truth.axis
        if self.setup.holder == "hand":  # like the nominal one in the hand that holds it
            axis = poses.inv(self.robots.hand[:, 1 - self.arm]) @ axis
        rows |= {
            "q": x.q,
            "dq": x.dq,
            "tau": x.tau,
            "grip": x.grip,
            "grip_cmd": np.where(self._hands_closed(), 0.0, 1.0),
            "axis": self.observer.axis,
            "in_hand": np.tile(self.observer.in_hand, (self.count, 1, 1)),
            "truth_pose": truth.coords,
            "truth_load": truth.load,
            "truth_mated": truth.mated,
            "in_hand_truth": truth.in_hand,
            "axis_truth": axis,
            "policy": v.policy,
            "offset": self.limiter.offset,
            "measured": v.measured,
            "push": v.push,
            "target": target,
        }
        for i in np.flatnonzero(self.live):
            self.log[i].append({k: np.array(row[i], copy=True) for k, row in rows.items()})

    def _hands_closed(self) -> np.ndarray:
        both = np.ones((self.count, 2), dtype=bool)
        both[:, self.arm] = self.closed
        both[:, 1 - self.arm] = self.setup.holder == "hand"
        return both


def _rows(new: Any, old: Any, which: np.ndarray) -> Any:
    """``old`` with the rows ``which`` of ``new``; both the same dataclass of arrays."""
    values = {}
    for f in fields(new):
        a, b = getattr(new, f.name), getattr(old, f.name)
        if is_dataclass(a):
            values[f.name] = _rows(a, b, which)
        else:
            values[f.name] = np.where(which.reshape(-1, *[1] * (a.ndim - 1)), a, b)
    return type(new)(**values)


def with_changes(setup: Setup, **changes: Mapping[str, Any]) -> Setup:
    """with_changes(setup, guard={"lead": ...}) for ablations."""
    new = {k: replace(getattr(setup, k), **v) for k, v in changes.items()}
    return replace(setup, **new)
