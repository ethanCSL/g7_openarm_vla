"""A made-up recording session with parameters that are known, to try the identification on.

The robot is played by the simulator (``Player``), with the host's own control law at 100 Hz in
front of the motors. What an OptiTrack recording of it would look like is then written with the
same noise, slow bias, delay, dropouts and wrong frames as g7_openarm_contact's synthetic trials,
and processed by g7_openarm_contact itself, thread calibration included. From there on nothing
knows that the robot was not real.

This tells whether the program can find parameters and which ones; how well the simulation
describes the real robot, only real recordings can tell.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from . import poses
from .kinematics import ArmKinematics
from .programme import Move, Programme, plan
from .simulator import COMMANDS
from .task import Task

# The arm of m16_thread/g7: right forearm level, pointing along the bolt, so J5 turns the nut.
WORK = np.array([0.15, 0.0, 0.0, -np.pi / 2 + 0.15, 0.0, 0.0, 0.0])
HOME = np.array([-0.301, 0.0, 0.0, -2.268, 0.0, 0.0, -0.931])
JOINT_MIN = np.array([-1.39, -0.17, -0.52, -2.44, -1.57, -0.78, -1.57])
JOINT_MAX = np.array([3.49, 3.31, 1.04, 0.0, 1.57, 0.78, 1.57])
SHAKE = 3.0  # s
NATURAL_HZ = np.array([3.5, 3.5, 3.0, 3.0, 6.0, 6.0, 6.0])  # config.toml [lowlevel]
DAMPING_RATIO = np.array([0.8, 0.8, 0.8, 0.8, 0.9, 0.9, 0.9])
COUPLING_GATE = (0.01, 0.04)  # rad, controller.py of the lowlevel
CORRECTION_RATE, CORRECTION_MAX = 3.0, 0.08  # 1/s, rad


@dataclass
class Played:
    """The truth of N trials at ``hz``; poses are of the part models in the base."""

    hz: float
    q: np.ndarray  # (N, T, 14)
    dq: np.ndarray
    tau: np.ndarray  # what the motors put out
    opening: np.ndarray  # (N, T, 2) [m]
    moving: np.ndarray  # (N, T, 7)
    fixed: np.ndarray  # (N, T, 7)
    command_hz: float
    command: dict[str, np.ndarray]  # COMMANDS -> (N, K, 14) as sent, at command_hz

    def save(self, path: str | Path) -> None:
        arrays = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "command"}
        for k, v in arrays.items():
            if isinstance(v, np.ndarray):
                arrays[k] = v.astype(np.float32)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays, **{f"command_{k}": v for k, v in self.command.items()})

    @classmethod
    def load(cls, path: str | Path) -> Played:
        with np.load(path) as f:
            data = {k: f[k].astype(np.float64) for k in f.files}
        command = {k: data.pop(f"command_{k}") for k in COMMANDS}
        hz, command_hz = float(data.pop("hz")), float(data.pop("command_hz"))
        return cls(hz=hz, command_hz=command_hz, command=command, **data)


class Player(Protocol):
    """A simulator that can also run the host's side of the robot."""

    def play(
        self,
        programmes: Sequence[Programme],
        values: Mapping[str, np.ndarray],
        hole: np.ndarray,
        spin: np.ndarray,
        uneven: np.ndarray,
    ) -> Played:
        """``hole``: fixed mating frame in the base, turned by ``spin`` (N,) [deg] about its axis
        in each trial; ``uneven``: (N, 14) factor on every joint's friction."""
        ...


class Host:
    """The lowlevel's control law for N arms at 100 Hz (g7_robot.py has the formulas), and the
    slow correction of the references that takes out what the joints' friction leaves while
    nothing is touched yet; without it the nut arrives several millimetres beside the bolt."""

    def __init__(self, count: int, hz: float, kp_max: float, kd_max: float) -> None:
        self.w, self.z = np.tile(2 * np.pi * NATURAL_HZ, 2), np.tile(DAMPING_RATIO, 2)
        self.rate, self.limits = CORRECTION_RATE / hz, (kp_max, kd_max)
        self.correction = np.zeros((count, 14))

    def __call__(
        self,
        M: np.ndarray,
        bias: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        ref: Sequence[np.ndarray],
        free: np.ndarray,
    ) -> list[np.ndarray]:
        """COMMANDS as sent. M: (N, 14, 14) with armature; bias: gravity, centrifugal and
        Coriolis torques; ref: q, dq, ddq; free: (N,) bool."""
        w, z = self.w, self.z
        step = self.rate * (ref[0] - q) * free[:, None]
        self.correction = np.clip(self.correction + step, -CORRECTION_MAX, CORRECTION_MAX)
        goal = ref[0] + self.correction
        diagonal = np.einsum("nii->ni", M)
        error, rate = goal - q, ref[1] - dq
        wanted = w**2 * error + 2 * z * w * rate
        low, high = COUPLING_GATE
        worst = np.abs(error).reshape(-1, 2, 7).max(axis=2)
        gate = np.clip((high - worst) / (high - low), 0.0, 1.0).repeat(7, axis=1)
        coupling = np.einsum("nij,nj->ni", M, wanted) - diagonal * wanted
        tau = np.einsum("nij,nj->ni", M, ref[2]) + bias + gate * coupling
        kp = np.minimum(w**2 * diagonal, self.limits[0])
        return [goal, ref[1], tau, kp, np.minimum(2 * z * w * diagonal, self.limits[1])]


# ---------------------------------------------------------------- what the hand does


def _first_turn(rng: np.random.Generator, to: float) -> tuple[list[Move], float]:
    """Bring the nut to the bolt and turn it on, from -87 to ``to`` deg; and its depth then."""
    push = rng.uniform(1.0, 2.0)  # mm past the nut: the arm's spring presses it on
    s = 2.0 + (to + 87.0) / 180.0
    return [
        Move(1.0),
        Move(0.5, s=-1.0),
        Move(1.2),
        Move(0.6, s=1.4 + push),
        Move((to + 87.0) / 100.0 / rng.uniform(0.9, 1.3), s=s + push, turn=to),
        Move(0.3, s=s),
    ], s


def assembly_moves(rng: np.random.Generator) -> list[Move]:
    """Turn the nut on, let go, go back and turn again, twice."""
    push, speed = rng.uniform(1.0, 2.0), rng.uniform(0.9, 1.3)
    out, s = _first_turn(rng, 87.0)
    for _ in range(2):
        out += [
            Move(0.35, closed=False),
            Move(0.7, turn=-33.0, closed=False),
            Move(0.4),
            Move(0.2, s=s + push),
        ]
        s += 120.0 / 180.0
        out += [Move(1.1 / speed, s=s + push, turn=87.0), Move(0.3, s=s)]
    return [*out, Move(0.5)]


def probe_moves(rng: np.random.Generator) -> list[Move]:
    """The first turn, and then motions that load one thing at a time: to and fro within the
    thread's play, turning under different loads, along the axis up to where the pads slip."""
    out, s = _first_turn(rng, 66.0)
    pull = rng.uniform(5.0, 9.0)
    back = s - 80.0 / 180.0
    out += [
        Move(0.3),
        Move(1.0, wiggle_s=rng.uniform(1.0, 2.0), hz=3.0),
        Move(1.2, wiggle_turn=rng.uniform(6.0, 12.0), hz=2.5),
        # Turning backwards while pulling, forwards while pushing.
        Move(0.3, s=s - pull / 2),
        Move(0.9, s=back - pull / 2, turn=-14.0),
        Move(0.4, s=back + pull / 2),
        Move(0.9, s=s + pull / 2, turn=66.0),
        Move(0.3, s=s),
        # Until the pads slip, both ways.
        Move(0.7, s=s - pull - 3.0),
        Move(0.7, s=s + pull + 3.0),
        Move(0.5, s=s),
        Move(1.0, wiggle_turn=rng.uniform(10.0, 16.0), hz=1.5),
        Move(0.5),
    ]
    return out


SCRIPTS = {"assembly": assembly_moves, "probe": probe_moves}


def _moves(name: str, task: Task, rng: np.random.Generator) -> list[Move]:
    """The motion ``name`` of the task file, or one of the nut's written here."""
    if name in task.motions:
        return [
            Move(**{k: rng.uniform(*v) if isinstance(v, list) else v for k, v in move.items()})
            for move in task.motions[name]
        ]
    if name not in SCRIPTS or task.coupling.kind != "helix":
        raise ValueError(f"no motion {name!r}: [[motions.{name}]] is not in the task file")
    return SCRIPTS[name](rng)


def session(
    kin: ArmKinematics, task: Task, scripts: Sequence[str], seed: int, hz: float = 100.0
) -> list[Programme]:
    """One programme per entry of ``scripts``; all as long as the longest one."""
    in_hand = poses.from_mating([task.held_at, 0, 0, 0, 0, 0])
    hole, out = kin.fk(WORK) @ in_hand, []
    for i, name in enumerate(scripts):
        rng = np.random.default_rng([seed, i])
        out.append(
            plan(
                kin,
                hole,
                in_hand,
                WORK,
                task.start,
                _moves(name, task, rng),
                hz,
                shake=SHAKE,
                limits=(JOINT_MIN, JOINT_MAX),
            )
        )
    longest = max(len(p.q) for p in out)
    return [_stretched(p, longest) for p in out]


def _stretched(p: Programme, length: int) -> Programme:
    n = length - len(p.q)
    more: dict[str, Any] = {
        f.name: np.concatenate([v, np.repeat(v[-1:], n, axis=0)])
        for f in fields(p)
        if isinstance(v := getattr(p, f.name), np.ndarray)
    }
    return replace(p, **more)


def hole_in_base(kin: ArmKinematics, task: Task) -> np.ndarray:
    return kin.fk(WORK) @ poses.from_mating([task.held_at, 0, 0, 0, 0, 0])


# ---------------------------------------------------------------- what is recorded of it


def _along(T: np.ndarray) -> np.ndarray:
    """The part of a pose that goes along the axis."""
    return poses.from_mating([T[2, 3] * 1e3, 0, 0, 0, 0, 0])


def thread_start(task: Task) -> dict[str, float]:
    """Where the starts of the simulated thread meet, as ``synthetic.World`` wants it: the angle
    (rad), how deep (mm) the thread leads the nut there, and how far it climbs before."""
    c, shape = task.coupling, task.mujoco
    turn = shape.get("meets", (shape["touch"] - c.phase) / c.lead * 360.0)
    touch = c.on_helix(turn, shape["touch"])
    return {"phase": float(np.radians(turn)), "touch": touch, "climb": shape["climb"]}


def first_turn_finds(task: Task) -> tuple[float, float]:
    """[deg] From .. to: with the fixed part turned by so much, the first turn of the hand in
    ``session`` begins 30 to 100 deg before the starts of a thread meet."""
    turn = np.degrees(thread_start(task)["phase"]) if task.coupling.kind == "helix" else 15.0
    turn = (turn + 180.0) % 360.0 - 180.0
    return -55.0 - turn, 15.0 - turn


def recordings(
    played: Played,
    names: Sequence[str],
    task: Task,
    folder: str | Path,
    seed: int,
    noise_scale: float = 1.0,
    joint_zero_deg: float = 0.6,
) -> list[Path]:
    """Processed trials, one file per played trial: of a thread by g7_openarm_contact's whole
    pipeline, of other parts by its cleaning and resampling alone. Needs the workspace (PinnZoo),
    not Isaac Sim."""
    from g7_openarm_contact import clean, sync
    from g7_openarm_contact import config as contact_config
    from g7_openarm_contact import synthetic as syn
    from g7_openarm_contact import thread as thread_cal
    from g7_openarm_contact.pipeline import Calibrations, process
    from g7_openarm_contact.recording import ARMS, RawRecording, RobotStream
    from g7_openarm_optitrack.kinematics import TcpKinematics

    rng, kin, cfg = np.random.default_rng(seed), TcpKinematics(), contact_config.load()
    world = replace(
        syn.make_world(rng, kin, cfg.thread),
        joint_zero=np.radians(rng.normal(0.0, joint_zero_deg, 14)),
    )
    if helix := task.coupling.kind == "helix":
        world = replace(world, **thread_start(task))
    noise = syn.Noise()
    if noise_scale != 1.0:
        noise = syn.Noise(*[getattr(noise, f.name) * noise_scale for f in fields(noise)])
    if helix:
        threaded, touching = syn.make_hand_turned(world, cfg.thread, rng, noise)
        cals = Calibrations(
            thread_cal.calibrate(threaded, cfg.thread, cfg.clean, cfg.sync.hz, touching),
            syn.arm_calibration(world),
        )
        found = cals.thread.nut_in_axis
    else:  # the frames were marked in the parts by hand, along the axis anywhere
        found = poses.from_mating([rng.uniform(-20, 20), 0, 0, 0, 0, 0]) @ world.nut_in_axis
    nut, bolt = (task.parts[k].mating_frame for k in (task.moving, task.fixed))
    # What somebody would measure on the parts, half a millimetre off.
    marked = world.nut_in_axis @ poses.inv(found)
    mark_offset = -float(marked[2, 3]) * 1e3 + rng.normal(0.0, 0.5 * noise_scale)
    out = []
    duration = played.q.shape[1] / played.hz
    t_true = np.arange(played.q.shape[1]) / played.hz
    t_robot = np.arange(0.0, duration - 0.02, 1.0 / played.command_hz)
    t_mocap = np.arange(0.0, duration - 0.02, 1.0 / 120.0)

    def at(x: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(t, t_true, x[:, j]) for j in range(x.shape[1])], axis=1)

    def pose_at(x: np.ndarray, t: np.ndarray) -> np.ndarray:
        near = np.clip(np.round(t * played.hz).astype(int), 0, len(x) - 1)
        T = poses.from_pose(x[near])  # 2 ms steps: turning is small within one
        T[:, :3, 3] = at(x[:, :3], t)
        return T

    for i, name in enumerate(names):
        axis = pose_at(played.fixed[i], t_mocap) @ bolt
        part = pose_at(played.moving[i], t_mocap) @ nut
        q_mocap = at(played.q[i], t_mocap)
        hands = {arm: kin.tcp(arm, q_mocap[:, syn.ARM_SLICE[arm]]) for arm in ARMS}
        bodies = {
            "base": np.tile(poses.inv(world.base_marker), (len(t_mocap), 1, 1)),
            "left": hands["left"] @ world.hand_marker["left"],
            "right": hands["right"] @ world.hand_marker["right"],
            "bolt": axis @ poses.inv(world.axis_in_bolt),
            "nut": part @ world.nut_in_axis,
        }
        mocap = {k: syn._track(T, t_mocap, world, noise, rng) for k, T in bodies.items()}
        n = len(t_robot)
        arrival = np.maximum.accumulate(t_robot + np.abs(rng.normal(size=n)) * noise.jitter)
        openness = at(played.opening[i], t_robot) / task.robot.stroke
        q = at(played.q[i], t_robot)
        state = RobotStream(
            arrival,
            {
                "q": q - world.joint_zero + rng.normal(size=q.shape) * noise.joint,
                "dq": at(played.dq[i], t_robot),
                "tau": at(played.tau[i], t_robot) + rng.normal(size=q.shape) * noise.torque,
                "grip": openness,
                "grip_dq": np.gradient(openness, 1.0 / played.command_hz, axis=0),
                "grip_tau": np.zeros_like(openness),
            },
        )
        sent = {k: played.command[k][i][:n] for k in COMMANDS}
        command = RobotStream(
            arrival.copy(), {**sent, "q": sent["q"] - world.joint_zero, "grip": openness}
        )
        meta = {"trial": name, "session": "rehearsal", "synthetic": True, "bolt_held_by": "fixture"}
        raw = RawRecording(meta, mocap, state, command)
        path = Path(folder) / f"{name}.npz"
        if helix:
            trial = process(raw, cals, cfg, kin)
            trial.info["mark_offset_mm"] = mark_offset
            trial.save(path)
            out.append(path)
            continue
        delay = sync.estimate_delay(raw, kin, cfg.clean, cfg.sync)
        late = delay.seconds if delay else 0.0
        t = sync.common_grid(raw, late, cfg.sync.hz)
        T, valid = {}, np.ones(len(t), dtype=bool)
        for body, track in mocap.items():
            ok = clean.valid_frames(track, cfg.clean)
            T[body], seen = sync.resample_pose(track, ok, t, late, cfg.clean.max_gap)
            valid &= seen
        frames = {
            "moving_pose": T["nut"] @ poses.inv(found),
            "fixed_pose": T["bolt"] @ world.axis_in_bolt @ _along(marked),
        }
        hand = T[task.moving_hand] @ poses.inv(world.hand_marker[task.moving_hand])
        frames[f"moving_in_{task.moving_hand}"] = poses.inv(hand) @ frames["moving_pose"]
        arrays = {k: poses.to_pose(v) for k, v in frames.items()}
        for prefix, stream, resample in (
            ("state", state, sync.resample_state),
            ("cmd", command, sync.resample_command),
        ):
            for k, v in resample(stream, t, cfg.clean.max_gap).items():
                arrays[f"{prefix}_{k}"] = v
        info = {"trial": name, "fixed_held_by": "fixture", "mark_offset_mm": mark_offset}
        arrays |= {"t": t, "valid": valid, "cmd_age": sync.command_age(command, t)}
        np.savez_compressed(path, info=np.array(json.dumps(info)), **arrays)
        out.append(path)
    return out
