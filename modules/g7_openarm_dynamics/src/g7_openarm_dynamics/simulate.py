"""The distillation's source: whole trials in the identified MuJoCo simulation, with the neural
residual at work, that a contact model learns from.

What item 1 and 2 of the pipeline found goes in here: the parameters, drawn from what the
identification says about them jointly, and the residual. The residual was trained on windows of
0.6 s that start anywhere, and two of its senses are how far the part has slipped since the start.
Here it runs for a whole trial, so its start is kept ``ANCHOR`` behind: always within what it knows.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from g7_openarm_real2sim import poses
from g7_openarm_real2sim.kinematics import ArmKinematics
from g7_openarm_real2sim.mujoco_sim import AT_JOINT, AT_TENDON, Shape, _World, shape_from
from g7_openarm_real2sim.params import ParameterSpace
from g7_openarm_real2sim.rehearsal import HOME, WORK, Host
from g7_openarm_real2sim.residual import Acting, Residual, contact_frame, coordinates
from g7_openarm_real2sim.task import HANDS, Task
from g7_openarm_real2sim.unmodelled import Unmodelled

from . import drive, labels
from .rollout import Rollout, way_in_hand

AT_FRICTION = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
BAD = [int(getattr(mujoco.mjtWarning, f"mjWARN_BAD{x}")) for x in ("QPOS", "QVEL", "QACC")]
ANCHOR = 0.3  # s
RELEVER = 10  # ticks after which the arm's lever is worked out again
GONE = 40.0  # mm between where the part is and where the hand should have it: it fell
LEAST = 2.0  # s before that which are worth keeping


@dataclass(frozen=True)
class Belief:
    """The parameters as the identification left them, on their search scale."""

    space: ParameterSpace
    mean: np.ndarray
    covariance: np.ndarray

    @classmethod
    def load(cls, path: str | Path, space: ParameterSpace) -> Belief:
        found = json.loads(Path(path).read_text(encoding="utf-8"))
        if found["order"] != space.names:
            raise ValueError(f"{path}: its parameters are not those of the task file")
        return cls(space, np.array(found["mean_on_scale"]), np.array(found["covariance_on_scale"]))

    def best(self) -> dict[str, float]:
        return self._values(self.mean)

    def draw(self, rng: np.random.Generator, widen: float = 1.5) -> dict[str, float]:
        """One robot of the family: normal, and drawn again until it is within the ranges. What the
        recordings said nothing about comes out about even over its range."""
        low, high = (np.array([p.to_scale(v) for p, v in self._bounds(k)]) for k in ("low", "high"))
        root = np.linalg.cholesky(self.covariance + 1e-12 * np.eye(len(self.mean))) * widen
        for _ in range(2000):
            x = self.mean + root @ rng.normal(size=len(self.mean))
            if np.all((x >= low) & (x <= high)):
                return self._values(x)
        return self._values(np.clip(x, low, high))

    def _bounds(self, which: str) -> list[tuple[Any, float]]:
        return [(p, getattr(p, which)) for p in self.space.free]

    def _values(self, x: np.ndarray) -> dict[str, float]:
        out = {p.name: float(p.initial) for p in self.space.all}
        return out | {
            p.name: float(p.from_scale(v)) for p, v in zip(self.space.free, x, strict=True)
        }


@dataclass(frozen=True)
class Plan:
    """What to simulate."""

    seconds: float = 8.0
    exact: float = 0.5  # share of the trials with the best parameters; the others are drawn
    widen: float = 1.5  # standard deviations of the identification the draws are wider by
    uneven: float = 0.15  # scatter (log) of the joints' friction from joint to joint
    tilted: float = 1.5  # deg of a part in the hand, about the closing axis
    correction: drive.Correction = field(default_factory=drive.Correction)
    ways: Mapping[str, float] = field(default_factory=lambda: {"body": 0.65, "joints": 0.35})
    spread: float = 0.2  # rad around the working posture
    approached: float = 0.3  # share of the trials that begin with the parts being brought together
    work: tuple[float, ...] = tuple(
        WORK
    )  # (7,) rad of the moving arm, parts in front of each other
    # (7,) of the other arm when its hand holds the fixed part; empty: a fixture does.
    other: tuple[float, ...] = ()


@dataclass(frozen=True)
class Source:
    """The robot that is simulated: parameters, and what no parameter describes."""

    belief: Belief | None = None  # drawn from it
    values: Mapping[str, float] | None = None  # or exactly these
    residual: Residual | None = None  # what item 2 learned
    beyond: Unmodelled | None = None  # hidden effects of a made-up robot
    name: str = ""


_world: _World | None = None
_kin: tuple[ArmKinematics, ArmKinematics] | None = None  # moving hand, the other one


def _make(task: Task, shape: Shape, model: Path, urdf: Path, held: bool) -> None:
    global _world, _kin
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    hands = task.robot.hands
    _world = _World(task, shape, model, urdf, holder=hands[task.other_hand] if held else "")
    _kin = ArmKinematics(urdf, hands[task.moving_hand]), ArmKinematics(urdf, hands[task.other_hand])


def _between(w: _World) -> np.ndarray:
    """(6,) s, x, y [N], tilt x, y, turn [N m]: what the coupling did to the moving part in the
    last step, limits and friction alike."""
    d, nut = w.d, w.nut_v
    out = d.qfrc_applied[nut].copy()  # hidden effects
    if d.nefc:
        kinds, ids = d.efc_type, d.efc_id
        mine = kinds == AT_TENDON
        mine |= (kinds == AT_JOINT) & np.isin(ids, list(w.nut_joints.values()))
        mine |= (kinds == AT_FRICTION) & (ids >= nut.start) & (ids < nut.stop)
        if np.any(mine):
            J = d.efc_J.reshape(d.nefc, w.m.nv)[mine][:, nut]
            out += J.T @ d.efc_force[mine]
    return out[[2, 0, 1, 3, 4, 5]]


class _Residual:
    """The residual of item 2 in a trial of any length."""

    def __init__(self, residual: Residual, w: _World, kin: ArmKinematics, hz: float) -> None:
        self.w, self.kin, self.hz = w, kin, hz
        self.arm = slice(0, 7) if w.task.moving_hand == "left" else slice(7, 14)
        self.acting = Acting(residual, np, np.zeros((1, 6, 14)), hz)
        self.past: list[tuple[np.ndarray, np.ndarray]] = []
        self.back = round(ANCHOR * hz)
        self.tick = 0

    def __call__(
        self, fixed: np.ndarray, T: np.ndarray, q: np.ndarray, goal: np.ndarray
    ) -> np.ndarray:
        """Acts on the part until the next tick; its share of the load."""
        at, a = fixed @ T, self.acting
        if self.tick % RELEVER == 0:
            hand, J = self.kin.fk(q[self.arm]), self.kin.jacobian(q[self.arm])
            lever = np.zeros((1, 6, 14))
            lever[0, :3, self.arm] = J[:3] + np.cross(J[3:].T, at[:3, 3] - hand[:3, 3]).T
            lever[0, 3:, self.arm] = J[3:]
            a.lever = lever
        frame = contact_frame(np, fixed[None])
        c = coordinates(np, at[None], fixed[None], frame)
        self.past.append((c, q[None].copy()))
        if len(self.past) > self.back:
            self.past.pop(0)
        if a.before is None:
            a.before = c
        a.start = self.past[0]
        answer = a(at[None], fixed[None], q[None], goal[None])
        a.log.clear()
        self.w.add(at, answer)
        if (
            self.w.m.body_parentid[self.w.fixed] != 0
        ):  # a hand holds the other part: it feels it too
            d, f = self.w.d, self.w.fixed
            middle = d.xipos[f]
            d.xfrc_applied[f, :3] = -answer.force[0]
            d.xfrc_applied[f, 3:] = -answer.torque[0] - np.cross(
                answer.point[0] - middle, answer.force[0]
            )
        self.tick += 1
        R = fixed[:3, :3]
        return np.r_[(R.T @ answer.force[0])[[2, 0, 1]], R.T @ answer.torque[0]]


def _trial(
    seed: Sequence[int],
    source: Source,
    plan: Plan,
    limits: labels.Limits,
    path: Path | None,
) -> Rollout | str:
    """One trial, from drawing its motion to its labels; or what went wrong."""
    w = _world
    assert w is not None and _kin is not None
    kin, other_kin = _kin
    rng = np.random.default_rng(list(seed))
    task, part = w.task, w.task.parts[w.task.moving]
    work, holder = np.array(plan.work), None
    if plan.other:
        usual = kin.fk(work) @ poses.from_mating([task.held_at, 0, 0, 0, 0, 0])
        there = np.array(plan.other)
        holder = drive.Holder(other_kin, there, poses.inv(other_kin.fk(there)) @ usual)
    try:
        way = drive.draw(
            task,
            kin,
            rng,
            work,
            plan.seconds,
            plan.correction,
            plan.ways,
            plan.spread,
            holder=holder,
            approached=plan.approached,
        )
    except ValueError as error:
        return str(error)
    # The parameters come from a stream of their own: the same motions for every source.
    chance = np.random.default_rng([*seed, 1])
    if source.belief is None:
        assert source.values is not None
        values = dict(source.values)
    elif chance.random() < plan.exact:
        values = source.belief.best()
    else:
        values = source.belief.draw(chance, plan.widen)
    uneven = np.exp(rng.normal(0.0, plan.uneven, 14))
    hand = HANDS.index(task.moving_hand)
    own = slice(7 * hand, 7 * hand + 7)
    w.set_parameters(values, uneven, source.beyond)
    fixed = way.hole
    held = way.in_hand @ _leaning(
        rng.normal(0.0, plan.tilted), np.array(task.robot.closing_axis), way.in_hand
    )
    q0 = np.zeros(14)
    q0[7 - 7 * hand : 14 - 7 * hand] = HOME if way.other is None else way.other.q
    q0[own] = way.q[0]
    opening = np.array([0.03, 0.03])
    opening[hand] = part.finger_at - w.squeeze
    if way.other is not None:
        opening[1 - hand] = task.parts[task.fixed].finger_at
    _hold_fingers(w, opening[1 - hand])
    w.put(
        q0,
        np.zeros(14),
        opening,
        kin.fk(way.q[0]) @ held,
        fixed,
        None if way.coords[0, 0] > 0 else False,
    )
    if way.other is not None:  # it goes with the hand that has it, and does not slip there
        fixed = way.other.fixed_in_hand
        pose_in = poses.to_pose(fixed)
        w.m.body_pos[w.fixed], w.m.body_quat[w.fixed] = pose_in[:3], pose_in[3:]
    host = Host(1, way.hz, task.robot.kp_max, task.robot.kd_max)
    bodies = None
    if way.way == "body":
        bodies = {own.start: drive.Body(kin, way.q[0], way.hz)}
        if way.other is not None:
            bodies[7 - own.start] = drive.Body(other_kin, way.other.q, way.hz)
    acting = None if source.residual is None else _Residual(source.residual, w, kin, way.hz)
    out = _play(w, way, kin, bodies, host, acting, own, q0)
    if isinstance(out, str):
        return out
    signals, T, load, mated = out
    pose = poses.mating(T)
    pose[:, 5] += 360.0 * np.round((way.coords[0, 5] - pose[0, 5]) / 360.0)
    holds = fixed
    if way.other is not None:
        holds = other_kin.fk(signals["q"][:, 7 - own.start : 14 - own.start]) @ fixed
    in_hand = poses.inv(kin.fk(signals["q"][:, own])) @ holds @ T
    kind, closed = task.coupling.kind, way.closed[: len(T)]
    result = Rollout(
        signals,
        fixed,
        in_hand,
        pose,
        load,
        labels.modes(pose, load, mated, way.hz, kind, limits),
        labels.slips(way_in_hand(in_hand), closed, way.hz, limits),
        {
            "task": task.name,
            "kind": kind,
            "holder": "fixture" if way.other is None else task.other_hand,
            "moving": hand,
            "hz": way.hz,
            "source": source.name,
            "way": way.way,
            "followed": way.other is not None and way.other.followed,
            "seed": list(map(int, seed)),
            "values": values,
        },
    )
    if path is not None:
        result.save(path)
    return result


def _hold_fingers(w: _World, opening: float) -> None:
    """The other hand's fingers. Nothing drives them in ``_World``, and they would fall out."""
    m = w.m
    for name in w.task.robot.fingers[w.task.other_hand]:
        j = m.joint(name).id
        m.jnt_stiffness[j], m.qpos_spring[m.jnt_qposadr[j]] = 2e4, opening
        m.dof_damping[m.jnt_dofadr[j]] = 200.0


def _leaning(angle: float, closing: np.ndarray, in_hand: np.ndarray) -> np.ndarray:
    """A turn [deg] of the part about the way the pads close, at its mating point."""
    from scipy.spatial.transform import Rotation

    axis = in_hand[:3, :3].T @ closing
    return poses.compose(Rotation.from_rotvec(np.radians(angle) * axis).as_matrix(), np.zeros(3))


def _play(
    w: _World,
    way: drive.Path,
    kin: ArmKinematics,
    bodies: dict[int, drive.Body] | None,
    host: Host,
    acting: _Residual | None,
    own: slice,
    q0: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray] | str:
    m, d, hz, dt = w.m, w.d, way.hz, w.shape.dt
    every = round(1.0 / hz / dt)
    full = np.zeros((m.nv, m.nv))
    dq_way = np.gradient(way.q, 1.0 / hz, axis=0)
    ddq_way = np.gradient(dq_way, 1.0 / hz, axis=0)
    hand, other = own.start // 7, 1 - own.start // 7
    stroke = w.task.robot.stroke
    wide = (w.task.parts[w.task.moving].finger_at + 0.02) / stroke
    out = poses.inv(way.in_hand)
    sent: list[list[np.ndarray]] = []
    rows: dict[str, list[np.ndarray]] = {k: [] for k in ("q", "dq", "tau", "grip")}
    coords: list[np.ndarray] = []
    loads: list[np.ndarray] = []
    mated: list[bool] = []
    load, torque = np.zeros(6), np.zeros(14)
    ref = [q0.copy(), np.zeros(14), np.zeros(14)]
    for tick in range(len(way.q)):
        mujoco.mj_forward(m, d)
        mujoco.mj_fullM(m, d, full)
        q, dq = d.qpos[w.arm_q].copy(), d.qvel[w.arm_v].copy()
        _, T = w.state()
        if any(d.warning[i].number for i in BAD) or np.abs(dq).max() > 40.0:
            return "the simulation blew up"
        fixed = poses.compose(d.xmat[w.fixed].reshape(3, 3), d.xpos[w.fixed])
        if bodies is None:
            ref[0][own], ref[1][own], ref[2][own] = way.q[tick], dq_way[tick], ddq_way[tick]
        else:
            by = fixed if way.other is not None and way.other.followed else way.hole
            goals = {own.start: by @ poses.from_mating(way.coords[tick]) @ out}
            if way.other is not None:
                goals[7 - own.start] = way.other.goal[tick]
            for at, body in bodies.items():
                its = slice(at, at + 7)
                asked = body.ask(q[its], goals[at])
                ref[0][its], ref[1][its], ref[2][its] = body.step(q[its], asked)
        free = np.array([way.apart[tick] and bodies is None])
        M, bias = full[w.arm_v][:, w.arm_v], d.qfrc_bias[w.arm_v]
        command = host(M[None], bias[None], q[None], dq[None], [r[None] for r in ref], free)
        sent.append([x[0].copy() for x in command])
        grip = np.zeros(2)
        grip[hand], grip[other] = d.qpos[w.finger_q].mean(), d.qpos[w.other_q].mean()
        for name, value in (("q", q), ("dq", dq), ("tau", torque), ("grip", grip / stroke)):
            rows[name].append(value)
        lost = (poses.inv(fixed @ T) @ kin.fk(q[own]) @ way.in_hand)[:3, 3] * 1e3
        if np.linalg.norm(lost) > GONE:
            # Kept up to where the hand last had it: opened too early, or lost on the way.
            fell = tick - round(0.3 * hz)
            while fell > 0 and not way.closed[fell]:
                fell -= 1
            if fell < LEAST * hz:
                return "the part fell"
            rows = {name: v[:fell] for name, v in rows.items()}
            sent, coords = sent[:fell], coords[:fell]
            loads, mated = loads[:fell], mated[:fell]
            break
        coords.append(T)
        loads.append(load)
        mated.append(w.mated)
        pushed = np.zeros(6)
        if acting is not None:
            pushed = acting(fixed, T, q, sent[max(tick - 1, 0)][0])
        load = np.zeros(6)
        for sub in range(every):
            late = tick + (sub * dt - w.delay) * hz
            step = dt * hz
            a, b = np.floor(late + 1e-9), np.floor(late + step + 1e-9)
            x = (late + step - b) / step if b > a else 1.0
            i, j = (int(np.clip(v, 0, tick)) for v in (a, b))
            w.step(
                [u * (1 - x) + v * x for u, v in zip(sent[i], sent[j], strict=True)],
                bool(way.closed[tick]),
            )
            load += _between(w) / every
        load += pushed
        torque = w.torque.copy()
    names = ("q_cmd", "dq_cmd", "tau_cmd", "kp", "kd")
    told = {name: np.stack([s[i] for s in sent]) for i, name in enumerate(names)}
    grip_cmd = np.zeros((len(coords), 2))
    grip_cmd[:, hand] = np.where(way.closed[: len(coords)], 0.0, wide)
    grip_cmd[:, other] = rows["grip"][0][other]
    said = {name: np.stack(v) for name, v in rows.items()}
    signals = said | told | {"grip_cmd": grip_cmd}
    return signals, np.stack(coords), np.stack(loads), np.array(mated)


def simulate(
    task: Task,
    folders: Sequence[Path],
    source: Source,
    plan: Plan,
    trials: int,
    seed: int,
    workers: int,
    out: Path,
    limits: labels.Limits | None = None,
) -> dict[str, int]:
    """Writes ``trials`` rollouts to ``out``; what came of them."""

    def find(name: str) -> Path:
        for folder in folders:
            if (path := Path(folder).expanduser() / name).exists():
                return path
        raise FileNotFoundError(f"{name} is in none of {[str(f) for f in folders]}")

    if task.mujoco is None:
        raise ValueError(f"{task.name}: no [mujoco] in the task file")
    shape, limits = shape_from(task.mujoco), limits or labels.Limits()
    made: dict[str, int] = {"written": 0}
    args = (task, shape, find(shape.model), find(task.robot.urdf), bool(plan.other))
    with ProcessPoolExecutor(workers, initializer=_make, initargs=args) as pool:
        jobs = [
            pool.submit(_write, [seed, i], source, plan, limits, out / f"{seed:03d}_{i:05d}.npz")
            for i in range(trials)
        ]
        for job in as_completed(jobs):
            why = job.result()
            made["written" if why is None else why] = (
                made.get("written" if why is None else why, 0) + 1
            )
    (out / "about.json").write_text(
        json.dumps({"source": source.name, "seed": seed, "trials": trials, "made": made}, indent=2)
    )
    return made


def _write(
    seed: list[int], source: Source, plan: Plan, limits: labels.Limits, path: Path
) -> str | None:
    done = _trial(seed, source, plan, limits, path)
    return done if isinstance(done, str) else None
