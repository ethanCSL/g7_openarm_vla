"""What the robot side says about contact, expressed in the bolt-axis frame.

There is no force sensor. The arms run at low stiffness, so a contact force
shows as the hand falling behind its command. Two such lags are used:

    press    commanded minus measured axial position of the nut on the bolt [mm]
    windup   commanded minus measured rotation of the nut about the bolt axis [deg]

With the bolt in the left gripper both hands can give way, and the lag is the right
hand's minus the left hand's; with the bolt in a fixture it is the right hand's.

Both compare FK(q_cmd) with FK(q), the same kinematic model at nearly the same
angles, so a wrong joint zero or link length cancels (it does not when FK is
compared with OptiTrack). Gravity and friction make the hand lag too. The joints'
friction is taken off when a free-motion recording told how large it is
(FreeMotionModel); the median lag before contact is taken off in any case, and how
far it strayed from that is the least a lag must reach to mean contact
(``free_press``, ``free_windup``).

    yield    how far the bolt's holder was pushed away: the left hand off its command, or
             the fixture off its place [mm, deg]

The motor torques give a third sign of contact, ``torque_residual``: torque
minus what free motion explains, in standard deviations of free motion. It is an
input of the contact model; the labels use it only with signals.use_torque, since
the Damiao feedback may not be accurate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.calibration import Calibration
from g7_openarm_optitrack.gravity import GravityModel
from g7_openarm_optitrack.kinematics import TcpKinematics

from .holding import Hold, finite
from .recording import ARM_SLICE, JOINT_NAMES
from .smoothing import robust_sigma

SLOW_RATE = 0.2  # rad/s, the free lag is measured while no joint is faster than this
BREAKAWAY = 0.01  # rad a joint turns until its friction has built up against the turning
DEADBAND = 0.001  # rad, encoder noise that is no turning
RIDGE = 1e-6


@dataclass
class RobotSignals:
    press: np.ndarray  # (N,) [mm]
    windup: np.ndarray  # (N,) [deg]
    free_press: float  # [mm] 90 % of the free-motion lags are smaller
    free_windup: float  # [deg]
    friction_off: bool  # the free-motion model took the joints' friction off the lags
    yielded: np.ndarray  # (N, 6) holder off its command, C axes: mm, mm, mm, deg, deg, deg


def _lag(T_cmd: np.ndarray, T: np.ndarray, at: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """(N, 6) command minus measurement of a hand (N, 4, 4), along ``axes`` (N, 3, 3) [mm] at
    the point ``at`` (N, 3) and about them [deg]; axes and point in base_link."""
    D = T_cmd @ se3.inv(T)
    moved = np.einsum("nij,nj->ni", D[:, :3, :3], at) + D[:, :3, 3] - at
    turn, ok = np.full((len(D), 3), np.nan), finite(D)
    turn[ok] = se3.rotation_vectors(D[ok])
    seen = np.stack([moved * 1e3, np.degrees(turn)], axis=1)
    return np.einsum("nki,nij->nkj", seen, axes).reshape(len(D), 6)


def _fk(kin: TcpKinematics, arm: str, q: np.ndarray) -> np.ndarray:
    ok = np.all(np.isfinite(q), axis=1)
    T = np.full((len(q), 4, 4), np.nan)
    T[ok] = kin.tcp(arm, q[ok])
    return T


def robot_signals(
    kin: TcpKinematics,
    cal: Calibration,
    state: dict[str, np.ndarray],
    cmd: dict[str, np.ndarray],
    T_base: np.ndarray,
    T_axis: np.ndarray,
    T_nut: np.ndarray,
    baseline: np.ndarray,
    hold: Hold,
    free: FreeMotionModel | None = None,
    friction_start: np.ndarray | None = None,
) -> RobotSignals:
    """``T_base``, ``T_axis`` (the frame C) and ``T_nut`` in the OptiTrack world, invalid
    samples NaN; ``baseline``: samples before contact, where every lag is zero by definition;
    ``friction_start``: as in friction_state."""
    to_base = se3.inv(T_base @ cal.base_link_in_base_marker)
    C, nut = to_base @ T_axis, to_base @ T_nut
    axes, at = C[:, :3, :3], nut[:, :3, 3]
    friction = (
        free.lag(state, cmd, friction_start) if free is not None else np.zeros_like(state["q"])
    )

    def lag(arm: str, at: np.ndarray, off: np.ndarray | float) -> np.ndarray:
        joints = ARM_SLICE[arm]
        commanded = cal.model_q(arm, (cmd["q"] - off)[:, joints])
        measured = cal.model_q(arm, state["q"][:, joints])
        return _lag(_fk(kin, arm, commanded), _fk(kin, arm, measured), at, axes)

    def zeroed(x: np.ndarray) -> np.ndarray:
        reference = x[baseline & np.all(np.isfinite(x), axis=1)]
        return x - np.median(reference, axis=0) if len(reference) else x

    lags = lag("right", at, friction)
    yielded = hold.moved
    if hold.by == "left":
        lags = lags - lag("left", at, friction)
        yielded = zeroed(-lag("left", C[:, :3, 3], 0.0))
    lags = zeroed(lags)
    stray = np.abs(lags[baseline & np.all(np.isfinite(lags), axis=1)])
    free_lag = np.percentile(stray, 90, axis=0) if len(stray) else np.zeros(6)
    return RobotSignals(
        lags[:, 2],
        lags[:, 5],
        float(free_lag[2]),
        float(free_lag[5]),
        free is not None,
        yielded,
    )


# ---------------------------------------------------------------- free motion


def friction_state(q: np.ndarray, start: np.ndarray | None = None) -> np.ndarray:
    """(N, J) in -1..1: which way each joint's friction acts, and how much of it.

    Friction builds up over the first BREAKAWAY of turning one way and stays when the joint
    stops (Dahl's model), so it follows from where the joint has been, not from its speed: a
    joint that stopped still leans on it. ``start`` (J,): the state before the first sample,
    for a signal that goes on from an earlier piece (that piece's row for the same instant).
    """
    out = np.zeros_like(q)
    z = np.zeros(q.shape[1]) if start is None else np.asarray(start, dtype=np.float64)
    last = np.array([x[np.isfinite(x)][0] if np.any(np.isfinite(x)) else 0.0 for x in q.T])
    for i, now in enumerate(q):
        step = np.nan_to_num(now - last)
        moved = np.abs(step) > DEADBAND
        way = np.sign(step)
        z = np.where(moved, way + (z - way) * np.exp(-np.abs(step) / BREAKAWAY), z)
        last = np.where(moved, now, last)
        out[i] = z
    return out


@dataclass
class FreeMotionModel:
    """What the joints do without contact, linear per joint in gravity (URDF), a constant,
    Coulomb and viscous friction; fitted on free-motion recordings (batch A).

    ``torque``: the motor feedback, a first stand-in for the learned predictor of the plan.
    ``pull``: what the position error pulls with, kp (q_cmd - q) + kd (dq_cmd - dq). It makes
    up for friction and for an imperfect gravity feedforward, and says how far the arm lags
    without contact. It needs no torque feedback.
    """

    torque: np.ndarray  # (14, 4) weights
    torque_sigma: np.ndarray  # (14,) [Nm] of the free-motion residual
    pull: np.ndarray  # (14, 4)
    pull_sigma: np.ndarray  # (14,)

    @staticmethod
    def _terms(state: dict[str, np.ndarray], start: np.ndarray | None = None) -> np.ndarray:
        dq = state["dq"]
        gravity = np.full(dq.shape, np.nan)
        ok = np.all(np.isfinite(np.concatenate([state["q"], state["grip"]], axis=1)), axis=1)
        gravity[ok] = GravityModel().torques(state["q"][ok], grip=state["grip"][ok])
        return np.stack([gravity, np.ones_like(dq), friction_state(state["q"], start), dq], axis=-1)

    @staticmethod
    def _pull(state: dict[str, np.ndarray], cmd: dict[str, np.ndarray]) -> np.ndarray:
        return cmd["kp"] * (cmd["q"] - state["q"]) + cmd["kd"] * (cmd["dq"] - state["dq"])

    @classmethod
    def fit(
        cls, runs: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]]
    ) -> FreeMotionModel:
        """``runs``: state and command of each recording, sample by sample at the same times."""
        X = np.concatenate([cls._terms(state) for state, _ in runs])
        found = []
        for y in (
            np.concatenate([state["tau"] for state, _ in runs]),
            np.concatenate([cls._pull(state, cmd) for state, cmd in runs]),
        ):
            ok = np.all(np.isfinite(X), axis=(1, 2)) & np.all(np.isfinite(y), axis=1)
            if np.count_nonzero(ok) < 200:
                raise ValueError("too few free-motion samples to fit the free-motion model")
            weights, sigma = np.empty((14, 4)), np.empty(14)
            for j in range(14):
                A, b = X[ok, j], y[ok, j]
                weights[j] = np.linalg.solve(A.T @ A + RIDGE * len(b) * np.eye(4), A.T @ b)
                sigma[j] = max(robust_sigma(b - A @ weights[j]), 1e-3)
            found += [weights, sigma]
        return cls(*found)

    def residual(self, state: dict[str, np.ndarray]) -> np.ndarray:
        """(N, 14) torque that free motion does not explain, in standard deviations."""
        free = np.einsum("njk,jk->nj", self._terms(state), self.torque)
        return (state["tau"] - free) / self.torque_sigma

    def lag(
        self,
        state: dict[str, np.ndarray],
        cmd: dict[str, np.ndarray],
        start: np.ndarray | None = None,
    ) -> np.ndarray:
        """(N, 14) how far the command would be ahead of each joint without contact [rad].
        ``start``: as in friction_state."""
        pull = np.einsum("njk,jk->nj", self._terms(state, start), self.pull)
        free = pull - cmd["kd"] * (cmd["dq"] - state["dq"])
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(cmd["kp"] > 0, free / cmd["kp"], 0.0)

    def save(self, path: str | Path) -> None:
        data = {"joints": JOINT_NAMES, "terms": ["gravity", "constant", "coulomb", "viscous"]}
        data |= {k: v.round(6).tolist() for k, v in vars(self).items()}
        Path(path).write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> FreeMotionModel:
        data = json.loads(Path(path).read_text())
        names = ("torque", "torque_sigma", "pull", "pull_sigma")
        if missing := [k for k in names if k not in data]:
            raise ValueError(f"{path}: no {', '.join(missing)}: run `free-motion` again")
        return cls(*(np.array(data[k]) for k in names))
