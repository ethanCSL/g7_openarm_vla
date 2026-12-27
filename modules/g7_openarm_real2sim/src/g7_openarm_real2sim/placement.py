"""From a recorded moment to a start of the simulation, and back.

OptiTrack is good to about 0.1 mm and 0.1 deg. That is too coarse to put a thread into a thread
or a flat onto a pad, and which way a marker frame sits in the real part has nothing to do with
the part's model. So the measured poses are moved to the nearest ones the model allows:

1. The moving part is seated between the pads: its axis across the closing direction, a flat on
   the pad (turned by ``seat`` about its own axis), its middle halfway between the fingers.
2. While mated, it is put onto the coupling: on the helix at the measured turn, in line.
3. The fixed part is put where the hand's part then needs it. It is turned by ``phase`` about the
   axis, so that the thread starts of the models meet where those of the real parts do.

``to_recording`` undoes both turns, so the simulation is compared in the recording's own frames.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import poses
from .kinematics import ArmKinematics
from .simulator import COMMANDS, Batch
from .task import HANDS, Coupling, Part, Task
from .trials import Trial, Window, lead_rows

START_GAP = 2e-4  # m the pads start off the part; they close within a few ms
MAX_MISFIT = 1.0  # deg between the flats of a fixed part and the pads of the hand that holds it


def seat(measured: np.ndarray, part: Part, closing: np.ndarray) -> tuple[np.ndarray, float]:
    """The mating frame of the part model in the hand, seated, and the angle [deg] by which it is
    turned about its axis from the measured one."""
    c = closing / np.linalg.norm(closing)
    R, p = measured[:3, :3], measured[:3, 3]
    z = R[:, 2] - c * (c @ R[:, 2])
    if np.linalg.norm(z) < 0.5:
        raise ValueError("the part's mating axis is along the closing direction of the hand")
    z /= np.linalg.norm(z)
    # The least turn that brings the axis there.
    v, cos = np.cross(R[:, 2], z), float(R[:, 2] @ z)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    upright = poses.compose((np.eye(3) + K + K @ K / (1 + cos)) @ R, p - c * (c @ p))
    turn = 0.0
    if part.fold:
        x = upright[:3, :3].T @ c
        step = 360.0 / part.fold
        turn = (np.degrees(np.arctan2(x[1], x[0])) - part.flat_angle + step / 2) % step - step / 2
    return upright @ poses.about_z(np.radians(turn)), float(turn)


def couple(
    coords: np.ndarray, turned: float, real_phase: float | None, mated: bool, coupling: Coupling
) -> tuple[np.ndarray, float]:
    """(6,) measured mating coordinates, the seat's turn -> coordinates of the models, and the
    angle [deg] by which the fixed model is turned about the axis."""
    c = np.array(coords, dtype=np.float64)
    turn = turned
    if coupling.kind == "helix":
        assert real_phase is not None
        per_deg = coupling.lead / 360.0
        turn = turned - (real_phase - coupling.phase) / per_deg
        turn = (turn + 180.0) % 360.0 - 180.0
        if mated:
            off = c[0] - per_deg * c[5] - real_phase
            c[0] -= (off + coupling.pitch / 2) % coupling.pitch - coupling.pitch / 2
    if mated:
        c[1:5] = 0.0
        if coupling.kind == "keyed":  # the models fit at turn 0
            turn = turned + c[5]
    spin = np.radians(-turn)
    for i in (1, 3):  # sideways position and tilt are vectors across the axis
        c[i], c[i + 1] = (
            np.cos(spin) * c[i] - np.sin(spin) * c[i + 1],
            np.sin(spin) * c[i] + np.cos(spin) * c[i + 1],
        )
    c[5] += turned - turn
    return c, turn


@dataclass
class Placement:
    q: np.ndarray  # (14,) where the arms start
    shift: np.ndarray  # (14,) what was added to the recorded angles, and is to the commands
    moving: np.ndarray  # (4, 4) model poses in the base
    fixed: np.ndarray
    seat_turn: float  # [deg]
    fixed_turn: float  # [deg]
    misfit: float  # [deg] flats of the fixed part against the pads that hold it

    def to_recording(self, relative: np.ndarray) -> np.ndarray:
        """Pose of the models' mating frames against each other -> of the recorded frames."""
        return (
            poses.about_z(np.radians(self.fixed_turn))
            @ relative
            @ poses.about_z(np.radians(-self.seat_turn))
        )

    def part_to_recording(self, in_hand: np.ndarray) -> np.ndarray:
        """The moving model's mating frame in the hand -> the recorded frame in the hand."""
        return in_hand @ poses.about_z(np.radians(-self.seat_turn))


def start_pose(T: np.ndarray, seen: np.ndarray, at: int, near: int) -> np.ndarray:
    """Mean of the measured poses around sample ``at``; for what hardly moves meanwhile."""
    index = np.arange(max(at - near, 0), min(at + near + 1, len(T)))
    return poses.mean(T[index[seen[index]]])


def start_coords(trial: Trial, at: int, near: int) -> np.ndarray:
    """(6,) mating coordinates at sample ``at``: a line through the ones measured around it."""
    index = np.arange(max(at - near, 0), min(at + near + 1, len(trial)))
    index = index[trial.seen[index]]
    c = poses.mating(trial.relative[index])
    x = index - at
    if len(index) < 3 or np.ptp(x) < 2:
        return np.asarray(c.mean(axis=0))
    return np.asarray(np.polynomial.polynomial.polyfit(x, c, 1)[0])


def _age(trial: Trial, w: Window) -> float:
    ages = trial.age[w.start : w.stop]
    return float(np.median(ages[np.isfinite(ages)])) if np.any(np.isfinite(ages)) else 0.0


class Placer:
    """Recorded windows of a task -> starts of the simulation."""

    def __init__(self, task: Task, assets: str) -> None:
        self.task = task
        self.kin = {
            h: ArmKinematics(f"{assets}/{task.robot.urdf}", task.robot.hands[h]) for h in HANDS
        }
        self.closing = np.array(task.robot.closing_axis)

    def place(self, trial: Trial, start: int) -> Placement:
        task = self.task
        near = max(round(task.windows.average * task.windows.hz), 1)
        arm = slice(0, 7) if task.moving_hand == "left" else slice(7, 14)
        q, shift = trial.q[start].copy(), np.zeros(14)
        in_hand, seat_turn = seat(
            start_pose(trial.in_hand, trial.seen, start, near),
            task.parts[task.moving],
            self.closing,
        )
        coords, fixed_turn = couple(
            start_coords(trial, start, near),
            seat_turn,
            trial.phase,
            bool(trial.mated[start]),
            task.coupling,
        )
        part = self.kin[task.moving_hand].fk(q[arm]) @ in_hand
        hole = part @ poses.inv(poses.from_mating(coords))
        misfit = 0.0
        if trial.held_by != "fixture":
            assert trial.fixed_in_hand is not None
            other = slice(0, 7) if trial.held_by == "left" else slice(7, 14)
            model = task.parts[task.fixed]
            ok = np.isfinite(trial.fixed_in_hand[:, 0, 0])
            held = start_pose(trial.fixed_in_hand, ok, start, near) @ poses.about_z(
                np.radians(fixed_turn)
            )
            held, misfit = seat(held, model, self.closing)
            # The seat of the bolt is taken along its own axis, its turn from the thread.
            held = held @ poses.about_z(np.radians(-misfit))
            goal = hole @ poses.inv(held)
            shift[other] = self.kin[trial.held_by].ik(goal, q[other]) - q[other]
            q += shift
        return Placement(
            q=q,
            shift=shift,
            moving=part @ poses.inv(task.parts[task.moving].mating_frame),
            fixed=hole @ poses.inv(task.parts[task.fixed].mating_frame),
            seat_turn=seat_turn,
            fixed_turn=fixed_turn,
            misfit=misfit,
        )

    def velocity(self, hand: str, q: np.ndarray, dq: np.ndarray, body: np.ndarray) -> np.ndarray:
        """(6,) of the origin of ``body``, which goes along with the hand."""
        arm = slice(0, 7) if hand == "left" else slice(7, 14)
        kin = self.kin[hand]
        twist = kin.jacobian(q[arm]) @ dq[arm]
        lever = body[:3, 3] - kin.fk(q[arm])[:3, 3]
        return np.concatenate([twist[:3] + np.cross(twist[3:], lever), twist[3:]])

    def lever(self, q: np.ndarray, point: np.ndarray, held_by: str) -> np.ndarray:
        """(6, 14) m/s and rad/s of ``point``, which goes along with the moving part's hand, per
        rad/s of every joint; seen from the hand ``held_by`` when that holds the fixed part."""
        out = np.zeros((6, 14))
        for hand, sign in ((self.task.moving_hand, 1.0), (held_by, -1.0)):
            if hand == "fixture":
                continue
            arm = slice(0, 7) if hand == "left" else slice(7, 14)
            J = self.kin[hand].jacobian(q[arm])
            away = point - self.kin[hand].fk(q[arm])[:3, 3]
            out[:3, arm] = sign * (J[:3] + np.cross(J[3:].T, away).T)
            out[3:, arm] = sign * J[3:]
        return out

    def batch(
        self, trials: Sequence[Trial], windows: Sequence[Window]
    ) -> tuple[Batch, list[Placement]]:
        """One replay for every window, and what is needed to compare it with the recording."""
        task, lead = self.task, lead_rows(self.task)
        placed = [self.place(trials[w.trial], w.start) for w in windows]
        if (worst := max(abs(p.misfit) for p in placed)) > MAX_MISFIT:
            raise ValueError(
                f"the flats of the {task.fixed} are {worst:.1f} deg off the pads that hold it: "
                "turn them in its model against the thread (parts.<name>.flat_angle)"
            )
        opening, moving_v, fixed_v, levers = [], [], [], []
        tip = task.parts[task.moving].mating_frame[:, 3]
        command: dict[str, list[np.ndarray]] = {k: [] for k in COMMANDS}
        for w, p in zip(windows, placed, strict=True):
            trial = trials[w.trial]
            hands = np.nan_to_num(trial.openness[w.start]) * task.robot.stroke
            hands[HANDS.index(task.moving_hand)] = task.parts[task.moving].finger_at + START_GAP
            dq = trial.dq[w.start]
            moving_v.append(self.velocity(task.moving_hand, p.q, dq, p.moving))
            fixed_v.append(np.zeros(6))
            if trial.held_by != "fixture":
                hands[HANDS.index(trial.held_by)] = task.parts[task.fixed].finger_at + START_GAP
                fixed_v[-1] = self.velocity(trial.held_by, p.q, dq, p.fixed)
            opening.append(hands)
            levers.append(self.lever(p.q, (p.moving @ tip)[:3], trial.held_by))
            for k in COMMANDS:
                rows = trial.command[k][w.start - lead : w.stop]
                command[k].append(rows + p.shift if k == "q" else rows)
        stacked = {k: np.stack(v) for k, v in command.items()}
        stacked["kp"] = np.clip(stacked["kp"], 0.0, task.robot.kp_max)
        stacked["kd"] = np.clip(stacked["kd"], 0.0, task.robot.kd_max)
        return (
            Batch(
                q=np.stack([p.q for p in placed]),
                dq=np.stack([trials[w.trial].dq[w.start] for w in windows]),
                opening=np.stack(opening),
                age=np.array([_age(trials[w.trial], w) for w in windows]),
                moving=np.stack([p.moving for p in placed]),
                fixed=np.stack([p.fixed for p in placed]),
                moving_velocity=np.stack(moving_v),
                fixed_velocity=np.stack(fixed_v),
                command=stacked,
                lead=lead,
                hz=task.windows.hz,
                lever=np.stack(levers),
            ),
            placed,
        )
