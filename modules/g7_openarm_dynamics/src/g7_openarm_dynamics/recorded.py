"""Recordings of the robot as rollouts: what the lab's trials need before a model can go on
learning from them, or be judged by them.

It takes the processed trials of g7_openarm_contact, or whatever real2sim can read, through the
same task file. OptiTrack gives the truth about the parts. Nobody measures the load between them,
so that stays unknown, and the contact mode is only given where there is no doubt about it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from g7_openarm_real2sim import poses
from g7_openarm_real2sim.kinematics import ArmKinematics
from g7_openarm_real2sim.task import HANDS, Task
from g7_openarm_real2sim.trials import Trial, load_trials

from .labels import APART, MATED, STUCK, TOUCHING, UNKNOWN, speed
from .rollout import Rollout

SMOOTH = 2  # samples to either side: OptiTrack's noise is as large as the way of a slow part
CLEAR = 1.0  # mm in front of the first touch: nothing touches there for certain
MOVES, RESTS = 2.0, 0.3  # mm/s of a part that surely goes on, that surely does not
LAG = 4.0  # mm the hand is behind its command where a part that rests is surely held up
ASKED = 5.0  # deg/s of a hand that is surely told to go on turning
# g7_openarm_contact's labels -> window.MODES: no contact, face, engaged, jammed, in this order.
CONTACT_MODES = (APART, TOUCHING, MATED, STUCK)


def rollouts(
    paths: Iterable[str | Path], task: Task, kin: Mapping[str, ArmKinematics]
) -> list[Rollout]:
    files = [Path(p) for p in paths]
    return [
        convert(trial, path, task, kin)
        for trial, path in zip(load_trials(files, task), files, strict=True)
    ]


def convert(trial: Trial, path: Path, task: Task, kin: Mapping[str, ArmKinematics]) -> Rollout:
    with np.load(path, allow_pickle=False) as f:
        extra = {k: f[k] for k in ("state_tau", "cmd_grip", "mode") if k in f.files}
    if "state_tau" not in extra:
        raise ValueError(f"{path}: no state_tau, the model needs the motor torques")
    hand = HANDS.index(task.moving_hand)
    own = slice(7 * hand, 7 * hand + 7)
    ok = trial.seen & np.isfinite(trial.q).all(1)
    if trial.held_by == "fixture":
        tcp = np.full((len(trial), 4, 4), np.nan)
        tcp[ok] = kin[task.moving_hand].fk(trial.q[ok][:, own])
        fixed = tcp @ trial.in_hand @ poses.inv(trial.relative)
        good = ok & trial.grasped & np.isfinite(fixed[:, 0, 0])
    else:
        assert trial.fixed_in_hand is not None
        fixed = trial.fixed_in_hand
        good = ok & np.isfinite(fixed[:, 0, 0])
    if not np.any(good):
        raise ValueError(f"{path}: the two parts are never seen together")
    axis = poses.mean(fixed[good])
    pose = np.full((len(trial), 6), np.nan)
    pose[trial.seen] = poses.mating(trial.relative[trial.seen])
    pose = _smoothed(pose)
    grip_cmd = extra.get("cmd_grip", trial.openness).astype(np.float64).copy()
    grip_cmd[trial.grasped, hand] = 0.0  # a hand that holds a part was told to close
    signals = {
        "q": trial.q,
        "dq": trial.dq,
        "tau": extra["state_tau"].astype(np.float64),
        **{f"{k}_cmd": trial.command[k] for k in ("q", "dq", "tau")},
        **{k: trial.command[k] for k in ("kp", "kd")},
        "grip": trial.openness,
        "grip_cmd": grip_cmd,
    }
    n = len(trial)
    if "mode" in extra and task.coupling.mated_modes:
        known = np.array(CONTACT_MODES)[np.clip(extra["mode"], 0, len(CONTACT_MODES) - 1)]
        mode = np.where(extra["mode"] < 0, UNKNOWN, known).astype(np.int8)
        # "Jammed" there is a hand behind its command and a nut that stands still. At the end of a
        # turn the friction of the joints alone does that, so it is only sure while the command
        # goes on.
        asked = np.abs(asked_turn(trial, task, kin)) > ASKED
        mode[(mode == STUCK) & ~asked] = UNKNOWN
    else:
        mode = sure_modes(pose, trial, task, kin[task.moving_hand], own)
    info = {
        "task": task.name,
        "kind": task.coupling.kind,
        "holder": trial.held_by,
        "moving": hand,
        "hz": trial.hz,
        "source": "recorded",
        "trial": trial.name,
    }
    in_hand = _filled(trial.in_hand)
    unknown = np.full((n, 6), np.nan)
    return Rollout(
        signals, axis, in_hand, pose, unknown, mode, np.full((n, 2), UNKNOWN, np.int8), info
    )


def asked_turn(trial: Trial, task: Task, kin: Mapping[str, ArmKinematics]) -> np.ndarray:
    """(T,) deg/s about the part's axis that the hand, or both of them, are told to turn."""
    hands = {h: slice(7 * i, 7 * i + 7) for i, h in enumerate(HANDS)}
    told = np.nan_to_num(trial.command["q"])
    goal = kin[task.moving_hand].fk(told[:, hands[task.moving_hand]])
    if trial.held_by != "fixture":
        goal = poses.inv(kin[trial.held_by].fk(told[:, hands[trial.held_by]])) @ goal
    n, k = len(goal), max(round(0.05 * trial.hz), 1)
    a, b = np.clip(np.arange(n) - k, 0, n - 1), np.clip(np.arange(n) + k, 0, n - 1)
    turned = np.einsum("ni,ni->n", poses.rotvec(poses.inv(goal[a]) @ goal[b]), _axis(trial))
    return np.degrees(turned) * trial.hz / (b - a)


def _axis(trial: Trial) -> np.ndarray:
    """(T, 3) the way the part points, in the hand."""
    return _filled(trial.in_hand)[:, :3, 2]


def sure_modes(
    pose: np.ndarray, trial: Trial, task: Task, kin: ArmKinematics, own: slice
) -> np.ndarray:
    """(T,) MODES where depth, speed and lag leave no doubt, UNKNOWN elsewhere."""
    out = np.full(len(pose), UNKNOWN, np.int8)
    known = np.isfinite(pose).all(1) & np.isfinite(trial.q).all(1)
    going = np.abs(speed(np.nan_to_num(pose[:, 0]), trial.hz, 0.05))
    lag = np.zeros(len(pose))
    T, goal = (kin.fk(np.nan_to_num(x)[:, own]) for x in (trial.q, trial.command["q"]))
    axis = np.einsum("nij,nj->ni", T[:, :3, :3], _axis(trial))
    lag = np.abs(np.einsum("ni,ni->n", goal[:, :3, 3] - T[:, :3, 3], axis)) * 1e3
    out[known & (pose[:, 0] < -CLEAR)] = APART
    if task.coupling.kind != "helix":
        out[known & trial.mated & (going > MOVES)] = MATED
        out[known & trial.mated & (going < RESTS) & (lag > LAG)] = STUCK
    return out


def _smoothed(pose: np.ndarray) -> np.ndarray:
    """The value at each sample of a line through the ones around it; NaN near a gap."""
    n = len(pose)
    k = min(SMOOTH, (n - 1) // 2)
    padded = np.concatenate([np.full((k, 6), np.nan), pose, np.full((k, 6), np.nan)])
    return np.mean([padded[i : i + n] for i in range(2 * k + 1)], axis=0)


def _filled(T: np.ndarray) -> np.ndarray:
    """Without gaps: the last one seen, or the first."""
    ok = np.isfinite(T[:, 0, 0])
    if not np.any(ok):
        raise ValueError("the part is never seen in the hand")
    last = np.maximum.accumulate(np.where(ok, np.arange(len(T)), -1))
    return T[np.where(last < 0, int(np.argmax(ok)), last)]


def kinematics(task: Task, folders: Sequence[Path]) -> dict[str, ArmKinematics]:
    for folder in folders:
        if (path := Path(folder).expanduser() / task.robot.urdf).exists():
            return {h: ArmKinematics(path, task.robot.hands[h]) for h in HANDS}
    raise FileNotFoundError(f"{task.robot.urdf} is in none of {[str(f) for f in folders]}")
