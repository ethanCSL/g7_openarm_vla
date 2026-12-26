"""A simulator made of a few lines of arithmetic, to test everything around the real one.

The arms' joints creep towards their commands, held back by friction. The part moves with the
hand until it is on the helix; there it turns with the hand as far as the pads' friction beats
the thread's, and its depth is the helix's within the play. What the pads can hold is pad friction
times grip force, so those two cannot be told apart, here as in reality.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from g7_openarm_real2sim import poses
from g7_openarm_real2sim.kinematics import ArmKinematics
from g7_openarm_real2sim.simulator import Batch, Motion, command_rows
from g7_openarm_real2sim.task import Task, from_mapping

URDF = "modules/g7_openarm_mujoco/src/g7_openarm_mujoco/model/urdf/g7_openarm.urdf"
REPO = Path(__file__).resolve().parents[3]
FRICTION = np.array([0.65, 0.68, 0.52, 0.99, 0.13, 0.135, 0.14])
WORK = np.array([0.15, 0.0, 0.0, -1.42, 0.0, 0.0, 0.0])  # the right forearm level, J5 turns the nut
HOME = np.array([-0.301, 0.0, 0.0, -2.268, 0.0, 0.0, -0.931])
HALF_PLAY = 0.06  # mm


def task(**changes: object) -> Task:
    data: dict = {
        "task": {"name": "toy", "moving": "nut", "fixed": "bolt", "moving_hand": "right"},
        "parts": {
            "nut": {"usd": "", "mating_axis": [0.0, 0.0, -1.0], "fold": 6, "finger_at": 0.0114},
            "bolt": {
                "usd": "",
                "mating_axis": [0.0, 0.0, -1.0],
                "mating_point": [0.0, 0.0, 0.04],
                "fold": 6,
            },
        },
        "coupling": {"kind": "helix", "lead": 2.0, "pitch": 2.0, "mated_modes": [2, 3]},
        "robot": {
            "package": "",
            "urdf": URDF,
            "hands": {"left": "L_tcp", "right": "R_tcp"},
            "pads": {"left": ["a"], "right": ["b"]},
            "fingers": {"left": ["c"], "right": ["d"]},
            "stroke": 0.045,
            "closing_axis": [1.0, 0.0, 0.0],
            "kp_max": 500.0,
            "kd_max": 5.0,
        },
        "windows": {
            "hz": 100.0,
            "length": 0.4,
            "burn_in": 0.1,
            "stride": 0.2,
            "min_tracked": 0.6,
            "average": 0.05,
        },
        "residuals": {
            "position": {
                "source": "mating",
                "channels": ["s", "x", "y"],
                "noise": 0.05,
                "bias": 0.1,
            },
            "rotation": {"source": "mating", "channels": ["turn"], "noise": 0.1, "bias": 0.5},
            "slip": {"source": "grasp", "channels": ["turn"], "noise": 0.1, "bias": 0.5},
            "joints": {"source": "joints", "channels": [4, 5, 6], "noise": 0.03, "bias": 0.05},
        },
        "parameter": [
            {
                "name": "thread_friction",
                "kind": "friction",
                "between": ["nut", "bolt"],
                "low": 0.05,
                "high": 0.4,
                "initial": 0.12,
            },
            {
                "name": "pad_friction",
                "kind": "friction",
                "between": ["right_pads", "nut"],
                "low": 0.2,
                "high": 1.5,
                "initial": 0.5,
            },
            {
                "name": "grip_force",
                "kind": "grip_force",
                "hand": "right",
                "low": 5.0,
                "high": 40.0,
                "initial": 14.0,
            },
            {
                "name": "wrist_friction",
                "kind": "joint_friction",
                "joints": ["R_5_joint"],
                "low": 0.3,
                "high": 3.0,
                "initial": 1.0,
            },
            {
                "name": "delay",
                "kind": "delay",
                "scale": "linear",
                "low": 0.0,
                "high": 0.03,
                "initial": 0.015,
            },
        ],
    }
    for key, value in changes.items():
        data[key] = value
    return from_mapping(data)


class Toy:
    """See simulator.Simulator."""

    def __init__(self, what: Task, size: int = 512, substeps: int = 4) -> None:
        self.task, self.size, self.substeps = what, size, substeps
        self.kin = ArmKinematics(REPO / URDF, "R_tcp")

    def joints(self, batch: Batch, values: dict) -> np.ndarray:
        n, sub = len(batch), self.substeps
        dt = 1.0 / batch.hz / sub
        factor = np.ones((n, 14))
        factor[:, 11] = values["wrist_friction"]
        friction = np.tile(FRICTION, 2) * factor
        q, out, rows = batch.q.copy(), [batch.q.copy()], np.arange(n)
        for k in range((batch.ticks - 1) * sub):
            a, b, share = command_rows(k * dt, dt, values["delay"], batch)
            goal, kp = (
                batch.command[name][rows, a] * (1 - share[:, None])
                + batch.command[name][rows, b] * share[:, None]
                for name in ("q", "kp")
            )
            error = goal - q
            stuck = friction / np.maximum(kp, 1e-3)
            q = q + 40.0 * dt * (error - np.clip(error, -stuck, stuck))
            if (k + 1) % sub == 0:
                out.append(q.copy())
        return np.stack(out, axis=1)

    def run(self, batch: Batch, values: dict) -> Motion:
        n, c = len(batch), self.task.coupling
        q = self.joints(batch, values)
        T = q.shape[1]
        hand = self.kin.fk(q[..., 7:].reshape(-1, 7)).reshape(n, T, 4, 4)
        nut, bolt = (self.task.parts[k].mating_frame for k in ("nut", "bolt"))
        moving, fixed = np.empty((n, T, 4, 4)), np.repeat(batch.fixed[:, None], T, axis=1)
        for i in range(n):
            grasp = poses.inv(hand[i, 0]) @ batch.moving[i] @ nut
            hole = batch.fixed[i] @ bolt
            free = poses.mating(poses.inv(hole) @ hand[i] @ grasp)
            got = free.copy()
            off = (free[0, 0] - c.lead / 360 * free[0, 5] - c.phase + 1.0) % 2.0 - 1.0
            if free[0, 0] > 1.0 and abs(off) < 0.3:
                hold = values["pad_friction"][i] * values["grip_force"][i]
                need = 40.0 * (values["thread_friction"][i] + 0.02)
                share = 1.0 / (1.0 + np.exp(-(hold - need) / 1.5))  # of the hand's turning
                turn = free[0, 5] + share * (free[:, 5] - free[0, 5])
                level = free[0, 0] - off - c.lead / 360 * free[0, 5]
                play = HALF_PLAY * (1.0 + 2.0 * values["thread_friction"][i])
                helix = level + c.lead / 360 * turn
                got[:, 0] = np.clip(free[:, 0], helix - play, helix + play)
                got[:, 5], got[:, 1:5] = turn, 0.0
            moving[i] = hole @ poses.from_mating(got) @ poses.inv(nut)
        return Motion(q, moving, fixed)


def record(
    sim: Toy,
    path: Path,
    truth: dict[str, float],
    seed: int,
    noise: float = 1.0,
    laid: tuple[float, float] = (25.0, 200.0),
) -> None:
    """A processed trial as the real pipeline would write it: the nut turned to and fro on the
    bolt. ``laid``: turn [deg] of the marked nut and bolt frames against the models'."""
    rng, hz, n = np.random.default_rng(seed), 100.0, 400
    t = np.arange(n) / hz
    kin = sim.kin
    seat = poses.from_mating([58.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    start = kin.fk(WORK) @ seat
    s0 = 6.0 + rng.uniform(0, 2)
    hole = start @ poses.inv(poses.from_mating([s0, 0.0, 0.0, 0.0, 0.0, 180.0 * s0]))
    turn = np.radians(40.0) * np.sin(2 * np.pi * rng.uniform(0.35, 0.5) * t + rng.uniform(0, 6))
    turn -= turn[0]
    push = 0.6 * np.sin(2 * np.pi * rng.uniform(0.8, 1.2) * t) * np.clip(t, 0, 1)
    command = np.tile(np.r_[HOME, WORK], (n, 1))
    for i in range(n):
        goal = hole @ poses.from_mating([s0 + turn[i] / np.pi + push[i], 0, 0, 0, 0, 180.0 * s0])
        command[i, 7:] = kin.ik(goal @ poses.inv(seat), command[max(i - 1, 0), 7:])
    command[:, 11] += turn * np.sign(kin.jacobian(WORK)[3:, 4] @ start[:3, 2])
    lead = 5
    rows = {
        "q": np.concatenate([np.repeat(command[:1], lead, 0), command]),
        "dq": np.zeros((n + lead, 14)),
        "tau": np.zeros((n + lead, 14)),
        "kp": np.tile(np.tile([75.0, 35.0, 30.0, 39.0, 12.0, 7.0, 15.5], 2), (n + lead, 1)),
        "kd": np.ones((n + lead, 14)),
    }
    nut, bolt = (sim.task.parts[k].mating_frame for k in ("nut", "bolt"))
    batch = Batch(
        q=command[:1],
        dq=np.zeros((1, 14)),
        opening=np.zeros((1, 2)),
        moving=(start @ poses.inv(nut))[None],
        fixed=(hole @ poses.inv(bolt))[None],
        moving_velocity=np.zeros((1, 6)),
        fixed_velocity=np.zeros((1, 6)),
        age=np.zeros(1),
        command={k: v[None] for k, v in rows.items()},
        lead=lead,
        hz=hz,
    )
    motion = sim.run(batch, {k: np.array([v]) for k, v in truth.items()})
    q = motion.q[0]
    a, b = (poses.about_z(np.radians(x)) for x in laid)

    def spoil(T: np.ndarray) -> np.ndarray:
        """0.05 mm and 0.05 deg of noise, a slow error of about the same size."""
        x = noise * (rng.normal(size=(len(T), 6)) + rng.normal(size=6)) * 0.05
        return T @ poses.from_mating(x)

    moving = spoil(motion.moving[0] @ nut @ a)
    fixed = spoil(motion.fixed[0] @ bolt @ b)
    valid = np.ones(n, dtype=bool)
    if noise:
        gap = rng.integers(100, 300)
        valid[gap : gap + 15] = False
    pose = {"nut_pose": poses.to_pose(moving), "bolt_pose": poses.to_pose(fixed)}
    pose["nut_in_right"] = poses.to_pose(poses.inv(kin.fk(q[:, 7:])) @ moving)
    for v in pose.values():
        v[~valid] = np.nan
    np.savez_compressed(
        path,
        info=np.array(json.dumps({"trial": path.stem, "bolt_held_by": "fixture"})),
        t=t,
        valid=valid,
        filled=np.zeros(n, dtype=bool),
        grasped=np.ones(n, dtype=bool),
        mode=np.full(n, 2),
        state_q=q + noise * 2e-4 * rng.normal(size=q.shape),
        state_dq=np.gradient(q, 1 / hz, axis=0),
        state_grip=np.full((n, 2), 0.25),
        **{f"cmd_{k}": v[lead:] for k, v in rows.items()},
        **pose,
    )


FIELDS = {
    "moving_pose": "nut_pose",
    "fixed_pose": "bolt_pose",
    "moving_in_right": "nut_in_right",
    "fixed_in_left": "bolt_in_left",
}
