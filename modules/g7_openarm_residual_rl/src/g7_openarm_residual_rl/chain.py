"""What happens on the robot between a hand target and the motors, for N robots at once.

A policy commands hand poses (``Target``). The WBC turns them into joint speeds and the lowlevel
integrates those into joint references. Training has to go through the same chain, because it is
not a spring between target and hand:

    WBC        dq = K (target - measured hand), about 10/s, whatever holds the hand back
    lowlevel   q_ref = integral of dq, let go of where |q_ref - q| gets past 0.05 rad
    motors     tau = kp (q_ref - q) + kd (dq_ref - dq) + model

A hand that is held back by a contact is therefore pushed harder and harder for as long as the
target stays ahead of it, until the lowlevel lets go. How far the target is ahead sets how fast
the push grows, not how large it is.

These are the formulas of g7_openarm_wbc.ik_solver and g7_openarm_lowlevel.reference_generator
while none of their limits is reached: the MPC's Cartesian limits, the torque governor and the
elbow escape are left out, the joints' limits are clipped. tests/test_chain.py compares the two.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# g7_openarm_wbc.ik_solver, one arm
R_POS = np.array([0.03, 0.03, 0.05, 0.03, 0.30, 0.50, 0.80])
R_ORI = np.array([0.80, 0.50, 0.30, 0.40, 0.05, 0.03, 0.03])
Q_POS, Q_ORI, ORI_POS, DAMPING = 200.0, 40.0, 20.0, 1e-4
POS_ERROR, QUAT_ERROR = 0.08, 0.1  # hand speed limits over the gain of 10/s
VEL_MAX = np.array([6.0, 5.0, 2.5, 2.5, 7.0, 4.5, 7.0])
ACCEL_MAX = np.array([10.0, 10.0, 15.0, 15.0, 30.0, 30.0, 30.0])
JOINT_MIN = np.array([-1.39, -0.17, -0.52, -2.44, -1.57, -0.78, -1.57])
JOINT_MAX = np.array([3.49, 3.31, 1.04, 0.0, 1.57, 0.78, 1.57])
MARGIN = 0.03  # rad the WBC keeps from them

# g7_openarm_lowlevel
JERK_MAX = np.array([100.0, 100.0, 150.0, 150.0, 300.0, 300.0, 300.0])
FILTER = 25.0  # rad/s, critically damped
NATURAL_HZ = np.array([3.5, 3.5, 3.0, 3.0, 6.0, 6.0, 6.0])  # config.toml
DAMPING_RATIO = np.array([0.8, 0.8, 0.8, 0.8, 0.9, 0.9, 0.9])
COUPLING_GATE = (0.01, 0.04)
LET_GO = (0.05, 0.10)  # rad of |q_ref - q| from which, and over how much, it stops following
KP_MAX, KD_MAX = 500.0, 5.0  # what the motors' command format carries


def turn_between(R: np.ndarray, target: np.ndarray) -> np.ndarray:
    """(..., 3) sin(half the angle) times the axis, in the common frame, from R to target."""
    E = target @ np.swapaxes(R, -1, -2)
    skew = np.stack(
        [E[..., 2, 1] - E[..., 1, 2], E[..., 0, 2] - E[..., 2, 0], E[..., 1, 0] - E[..., 0, 1]],
        axis=-1,
    )
    cos_half = 0.5 * np.sqrt(np.maximum(1.0 + np.trace(E, axis1=-2, axis2=-1), 1e-6))
    return skew / (4.0 * cos_half[..., None])


def hand_velocity_law(
    J: np.ndarray, p: np.ndarray, R: np.ndarray, target: np.ndarray, q: np.ndarray
) -> np.ndarray:
    """(..., 7) joint speeds [rad/s] the WBC asks for. J: (..., 6, 7) of the TCP, linear rows
    first; p, R: measured TCP; target: (..., 4, 4), all in one frame; q: (..., 7)."""
    Jp, Jw = J[..., :3, :], J[..., 3:, :]
    ahead = target[..., :3, 3] - p
    size = np.linalg.norm(ahead, axis=-1, keepdims=True)
    ahead = ahead * np.minimum(1.0, POS_ERROR / np.maximum(size, 1e-12))
    half = turn_between(R, target[..., :3, :3])
    # The WBC limits |quaternion - target quaternion| = 2 sin(angle / 4).
    sine = np.minimum(np.linalg.norm(half, axis=-1, keepdims=True), 1.0)
    quat = np.sqrt(np.maximum(2.0 - 2.0 * np.sqrt(1.0 - sine**2), 0.0))
    half = half * np.minimum(1.0, QUAT_ERROR / np.maximum(quat, 1e-12))
    JpJp, JwJw = np.swapaxes(Jp, -1, -2) @ Jp, np.swapaxes(Jw, -1, -2) @ Jw
    A_pos = 0.01 * Q_POS * JpJp + np.diag(R_POS + DAMPING)
    A_ori = 0.01 * Q_ORI * 0.25 * JwJw + np.diag(R_ORI + DAMPING) + ORI_POS * Q_POS * JpJp
    push = 0.1 * Q_POS * np.einsum("...ij,...i->...j", Jp, ahead)
    turn = 0.1 * Q_ORI * 0.5 * np.einsum("...ij,...i->...j", Jw, half)
    u = np.linalg.solve(A_pos, push[..., None]) + np.linalg.solve(A_ori, turn[..., None])
    low, high = _speed_limits(q)
    return np.clip(u[..., 0], low, high)


def _speed_limits(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the WBC allows so close to the joints' limits."""

    def cap(room: np.ndarray) -> np.ndarray:
        room = np.maximum(room, 0.0)
        return np.minimum(np.minimum(VEL_MAX, np.sqrt(2 * ACCEL_MAX * room)), room * 100.0)

    return -cap(q - JOINT_MIN - MARGIN), cap(JOINT_MAX - MARGIN - q)


@dataclass
class Command:
    """One MIT command per joint, as the lowlevel sends it: (N, 14) each."""

    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    kp: np.ndarray
    kd: np.ndarray

    def rows(self) -> list[np.ndarray]:
        return [self.q, self.dq, self.tau, self.kp, self.kd]


class LowLevel:
    """Joint references out of joint speeds, and the motors' command out of the references."""

    def __init__(self, count: int, hz: float = 100.0) -> None:
        self.dt = 1.0 / hz
        self.q, self.dq, self.ddq = (np.zeros((count, 14)) for _ in range(3))
        self.w, self.z = np.tile(2 * np.pi * NATURAL_HZ, 2), np.tile(DAMPING_RATIO, 2)
        self.limits = [np.tile(v, 2) for v in (JERK_MAX, ACCEL_MAX, VEL_MAX, JOINT_MIN, JOINT_MAX)]

    def reset(self, i: int, q: np.ndarray) -> None:
        self.q[i], self.dq[i], self.ddq[i] = q, 0.0, 0.0

    def follow(self, wanted: np.ndarray, q: np.ndarray) -> None:
        """One tick of ReferenceGenerator.generate; wanted: (N, 14) rad/s, q: measured."""
        dt = self.dt
        jerk, accel, vel, low, high = self.limits
        behind = self.q - q
        let_go = np.clip((np.abs(behind) - LET_GO[0]) / LET_GO[1], 0.0, 1.0)
        goal = (1.0 - let_go) * np.clip(wanted, -vel, vel) - 2.0 * let_go * behind
        goal = np.clip(goal, -vel, vel)
        goal = np.minimum(goal, np.sqrt(2.0 * accel * np.maximum(high - self.q, 0.0)))
        goal = np.maximum(goal, -np.sqrt(2.0 * accel * np.maximum(self.q - low, 0.0)))
        j = np.clip(FILTER**2 * (goal - self.dq) - 2.0 * FILTER * self.ddq, -jerk, jerk)
        ddq = np.clip(self.ddq + j * dt, -accel, accel)
        dq = np.clip(self.dq + 0.5 * (self.ddq + ddq) * dt, -vel, vel)
        next_q = self.q + 0.5 * (self.dq + dq) * dt
        hit = (next_q > high) | (next_q < low)
        self.q = np.clip(next_q, low, high)
        self.dq, self.ddq = np.where(hit, 0.0, dq), np.where(hit, 0.0, ddq)

    def command(self, M: np.ndarray, bias: np.ndarray, q: np.ndarray, dq: np.ndarray) -> Command:
        """Controller.update. M: (N, 14, 14) with armature; bias: gravity, centrifugal, Coriolis."""
        w, z = self.w, self.z
        error, rate = self.q - q, self.dq - dq
        diagonal = np.einsum("nii->ni", M)
        wanted = w**2 * error + 2 * z * w * rate
        low, high = COUPLING_GATE
        worst = np.abs(error).reshape(-1, 2, 7).max(axis=2)
        gate = np.clip((high - worst) / (high - low), 0.0, 1.0).repeat(7, axis=1)
        coupling = np.einsum("nij,nj->ni", M, wanted) - diagonal * wanted
        tau = np.einsum("nij,nj->ni", M, self.ddq) + bias + gate * coupling
        return Command(
            self.q.copy(),
            self.dq.copy(),
            tau,
            np.minimum(w**2 * diagonal, KP_MAX),
            np.minimum(2 * z * w * diagonal, KD_MAX),
        )
