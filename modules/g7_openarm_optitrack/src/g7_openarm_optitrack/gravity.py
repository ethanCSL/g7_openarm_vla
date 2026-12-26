"""Joint zero offsets from gravity torque: least squares on single-joint sweeps.

While joint j of an arm turns alone at constant speed (joint_sweep.py), its
motor holds the arm against gravity and pushes through friction:

    tau_j = k_j * G_j(q + d) + f_j * sign(dq_j)   [+ c_j with bias=True]

- G(q): the URDF's gravity torque (pinnzoo inverse dynamics at zero
  acceleration, with the joint velocities and the base orientation from
  rt/odom), evaluated at the corrected angles q + d.
- d: joint zero offsets, the convention of calibration.json: the true joint
  angle is the reported one plus d. For the hardware interface (damiao
  Motor::get_position() = raw + offset, then x <arm>_arm_direction) that is
  ``<arm>_arm_offset[i] += <arm>_arm_direction[i] * d_i``.
- k_j: torque scale (motor torque constant, gear, link masses); 1 when the
  torque feedback and the URDF agree.
- f_j: friction while turning (Coulomb plus viscous at the sweep speed).
  Up and down sweeps over the same angles tell it from gravity: their mean
  is gravity.
- c_j: a torque bias, only with ``bias=True``. It trades off against d unless
  the sweep covers a good part of the gravity curve, so it is off by default.

Only the moving joint's torque is used: a joint that stands still sticks
somewhere inside its friction band. Every sample of every sweep of an arm goes
into one fit of all its offsets, because an offset changes the gravity torque
of the other joints too (the joints before it turn gravity in its frame, the
joints after it move its centre of mass).

Limits. Gravity fixes a joint's zero relative to where the URDF puts the
centre of mass of everything after it: a few millimetres of centre-of-mass
error in the URDF look like an offset of (mass x error) / slope. ``slope``,
the gravity torque change per degree of the joint along its sweeps, says how
much that is: J1-J4 see 0.02-0.1 Nm/deg, the wrist joints about 0.01, so
wrist offsets are less certain than their standard deviations say. J1 of both
arms turns about base_link y: a pitch of the base shifts both J1 offsets alike
(a roll mostly J2, the two arms oppositely), and the sweeps cannot tell a tilt
from offsets. The tilt must come from outside: rt/odom, which is the IMU's only
when the base is driven and level otherwise, or a spirit level (``tilt_deg``,
`joint_sweep.py --tilt ROLL PITCH`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .sweep import Sweep, find_sweeps, joint_velocity
from .torque_log import TorqueRecording

FloatArray = npt.NDArray[np.float64]

ARMS = ("left", "right")
JOINTS = 7
ALL_JOINTS = tuple(range(1, JOINTS + 1))

FIT_HZ = 25.0  # samples per second of sweep that go into the fit
MIN_SPEED_RATIO = 0.5  # within a sweep, drop samples slower than this x its median speed
STEP_RAD = 1e-4  # finite difference step for dG/d(offset)
OFFSET_BOUND_RAD = np.deg2rad(15.0)
MAX_TILT_DEG = 10.0  # a larger base tilt is a typing error

# Verdicts.
WEAK_SLOPE_NM_PER_DEG = 0.015
OFFSET_STD_DEG = 0.5
SCALE_TOLERANCE = 0.25
MIN_SAMPLES = 50


# --------------------------------------------------------------- base tilt


def tilt_quat(roll_deg: float, pitch_deg: float) -> FloatArray:
    """Base orientation (w x y z) of a tilt, in the convention of g7-sysid-fit --tilt.

    Roll turns about body +x (positive: the left side, +y, is up), pitch about
    body +y (positive: the front, +x, is down). Heading does not matter to gravity.
    """
    if not (abs(roll_deg) <= MAX_TILT_DEG and abs(pitch_deg) <= MAX_TILT_DEG):  # nan too
        raise ValueError(
            f"base tilt {roll_deg:g} {pitch_deg:g}: roll and pitch in degrees, "
            f"at most {MAX_TILT_DEG:g}"
        )
    r, p = np.radians([roll_deg, pitch_deg]) / 2.0
    cr, sr, cp, sp = np.cos(r), np.sin(r), np.cos(p), np.sin(p)
    return np.array([cp * cr, cp * sr, sp * cr, -sp * sr])  # Ry(pitch) Rx(roll)


def quat_tilt(quat: npt.ArrayLike) -> tuple[float, float]:
    """(roll, pitch) in degrees of a base orientation w x y z, whatever its heading."""
    w, x, y, z = np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - x * z), -1.0, 1.0))
    return float(np.degrees(roll)), float(np.degrees(pitch))


# -------------------------------------------------------------------- model


class GravityModel:
    """Arm joint torques of the URDF (pinnzoo) at zero joint acceleration."""

    def __init__(self) -> None:
        from g7_openarm_pinnzoo import (
            PinnZooModel,
            pinnzoo_q_idx,
            pinnzoo_v_idx,
            pinnzoo_vdot_idx,
        )
        from g7_openarm_utils.layout import ARM_JOINT, Joint

        self.model = PinnZooModel()
        self._qi = np.array([pinnzoo_q_idx(j) for j in ARM_JOINT])
        self._vi = np.array([pinnzoo_v_idx(j) for j in ARM_JOINT])
        self._ti = np.array([pinnzoo_vdot_idx(j) for j in ARM_JOINT])
        self._grip = (pinnzoo_q_idx(Joint.L8), pinnzoo_q_idx(Joint.R8))

    def torques(
        self,
        q: npt.ArrayLike,
        dq: npt.ArrayLike | None = None,
        grip: npt.ArrayLike | None = None,
        quat: npt.ArrayLike | None = None,
    ) -> FloatArray:
        """(N, 14) torques for (N, 14) angles; dq (N, 14), grip (N, 2), quat (N, 4) w x y z."""
        from g7_openarm_pinnzoo import inverse_dynamics
        from g7_openarm_utils.layout import openness_to_qpos

        q = np.atleast_2d(np.asarray(q, dtype=np.float64))
        n = len(q)
        dq = np.zeros_like(q) if dq is None else np.atleast_2d(np.asarray(dq, dtype=np.float64))
        grip = np.zeros((n, 2)) if grip is None else np.atleast_2d(np.asarray(grip, np.float64))
        if quat is None:
            quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
        quat = np.atleast_2d(np.asarray(quat, dtype=np.float64))
        quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
        x = np.zeros(self.model.nx)
        vdot = np.zeros(self.model.nv)
        out = np.empty((n, len(self._qi)))
        for k in range(n):
            x[3:7] = quat[k] if len(quat) > 1 else quat[0]
            x[self._qi] = q[k]
            x[self._vi] = dq[k]
            g = grip[k] if len(grip) > 1 else grip[0]
            for side, idx in enumerate(self._grip):
                x[idx] = x[idx + 1] = openness_to_qpos(g[side])
            out[k] = inverse_dynamics(self.model, x, vdot)[self._ti]
        return out


def planned_slopes(plan: Any, model: GravityModel | None = None, points: int = 25) -> FloatArray:
    """(14,) RMS gravity slope [Nm/deg] of every swept joint along its planned sweep
    (sweep.Plan), nan for joints not swept."""
    model = model or GravityModel()
    out = np.full(2 * JOINTS, np.nan)
    for joint in plan.spec.joints:
        k = next(n for n, s in enumerate(plan.steps) if s.joint == joint and s.end == "high")
        for arm in plan.spec.arms:
            i = _arm_slice(arm).start + joint - 1
            qs = np.linspace(plan.low[i], plan.high[i], points)
            q = np.tile(plan.poses[k], (points, 1))
            q[:, i] = qs
            g = model.torques(q)[:, i]
            out[i] = float(np.sqrt(np.mean(np.gradient(g, qs) ** 2))) * np.pi / 180.0
    return out


# ------------------------------------------------------------------ samples


def _arm_slice(arm: str) -> slice:
    i = ARMS.index(arm)
    return slice(JOINTS * i, JOINTS * (i + 1))


@dataclass
class ArmSamples:
    """The samples of one arm a fit uses: positions into ``Samples.rows``."""

    arm: str
    pos: np.ndarray  # into Samples.rows
    joint: np.ndarray  # 0-based joint that turned
    sign: np.ndarray  # +1 / -1, its direction
    sweep: np.ndarray  # index into ``sweeps``
    sweeps: list[Sweep]


@dataclass
class Samples:
    rows: np.ndarray  # recording rows, every arm's samples
    arms: dict[str, ArmSamples]


def _bad_status(status: np.ndarray) -> np.ndarray:
    from g7_openarm_utils.hardware_link import STATUS_CMD_HOLD, STATUS_MOTOR_LOST

    return (status & (STATUS_CMD_HOLD | STATUS_MOTOR_LOST)) != 0


def select_samples(
    rec: TorqueRecording,
    tau: FloatArray,
    arms: Sequence[str] = ARMS,
    fit_hz: float = FIT_HZ,
) -> Samples:
    """Samples where one joint of an arm turned alone at its sweep speed, thinned to fit_hz."""
    usable = np.all(np.isfinite(rec.q), axis=1) & ~_bad_status(rec.status)
    per_arm: dict[str, tuple[list[np.ndarray], list[int], list[int], list[int], list[Sweep]]] = {}
    for arm in arms:
        sl = _arm_slice(arm)
        q = rec.q[:, sl]
        if not np.all(np.isfinite(q)) or np.ptp(q, axis=0).max() < 1e-6:
            continue
        sweeps = find_sweeps(rec.t, q, arm)
        velocity = joint_velocity(rec.t, q)
        chosen = ([], [], [], [], [])
        for sweep in sweeps:
            idx = sweep.index
            v = np.abs(velocity[idx, sweep.joint])
            keep = (
                usable[idx]
                & np.isfinite(tau[idx, sl][:, sweep.joint])
                & (v >= MIN_SPEED_RATIO * np.median(v))
            )
            idx = idx[keep]
            if len(idx) < 3:
                continue
            dt = np.median(np.diff(rec.t[idx])) if len(idx) > 1 else 1.0
            step = max(1, round(1.0 / (fit_hz * max(dt, 1e-6))))
            idx = idx[::step]
            chosen[0].append(idx)
            chosen[1].extend([sweep.joint] * len(idx))
            chosen[2].extend([sweep.direction] * len(idx))
            chosen[3].extend([len(chosen[4])] * len(idx))
            chosen[4].append(sweep)
        if chosen[0]:
            per_arm[arm] = chosen
    rows = (
        np.unique(np.concatenate([np.concatenate(c[0]) for c in per_arm.values()]))
        if (per_arm)
        else np.zeros(0, dtype=int)
    )
    out: dict[str, ArmSamples] = {}
    for arm, (idx, joint, sign, sweep, sweeps) in per_arm.items():
        out[arm] = ArmSamples(
            arm=arm,
            pos=np.searchsorted(rows, np.concatenate(idx)),
            joint=np.array(joint),
            sign=np.array(sign, dtype=np.float64),
            sweep=np.array(sweep),
            sweeps=sweeps,
        )
    return Samples(rows=rows, arms=out)


# ---------------------------------------------------------------------- fit


@dataclass
class ArmFit:
    arm: str
    offset_joints: tuple[int, ...]  # 1-based, fitted
    bias_fitted: bool
    offset: FloatArray = field(default_factory=lambda: np.zeros(JOINTS))  # [rad]
    offset_std: FloatArray = field(default_factory=lambda: np.full(JOINTS, np.nan))  # jackknife
    offset_std_gn: FloatArray = field(default_factory=lambda: np.full(JOINTS, np.nan))
    scale: FloatArray = field(default_factory=lambda: np.full(JOINTS, np.nan))
    friction: FloatArray = field(default_factory=lambda: np.full(JOINTS, np.nan))  # [Nm]
    bias: FloatArray = field(default_factory=lambda: np.full(JOINTS, np.nan))  # [Nm]
    rms: FloatArray = field(default_factory=lambda: np.full(JOINTS, np.nan))  # [Nm]
    rms_plain: FloatArray = field(default_factory=lambda: np.full(JOINTS, np.nan))  # offsets 0
    slope: FloatArray = field(default_factory=lambda: np.full(JOINTS, np.nan))  # [Nm/deg]
    samples: np.ndarray = field(default_factory=lambda: np.zeros(JOINTS, dtype=int))
    sweeps: np.ndarray = field(default_factory=lambda: np.zeros(JOINTS, dtype=int))
    span_deg: FloatArray = field(default_factory=lambda: np.zeros(JOINTS))
    notes: dict[int, list[str]] = field(default_factory=dict)  # 0-based joint -> verdicts
    # Per 0-based joint, for plots: angle [deg], measured torque minus friction (and
    # bias), the model k G(q + d), and k G(q) with the offsets left out [Nm].
    curves: dict[int, dict[str, FloatArray]] = field(default_factory=dict)

    def judge(self) -> None:
        self.notes = {}
        for j in range(JOINTS):
            notes = []
            if self.samples[j] == 0:
                self.notes[j] = ["no sweep"]
                continue
            if self.samples[j] < MIN_SAMPLES:
                notes.append(f"only {self.samples[j]} samples")
            if self.scale[j] < 0:
                notes.append("torque against gravity: torque or joint direction sign")
            elif abs(self.scale[j] - 1.0) > SCALE_TOLERANCE:
                notes.append(f"torque scale {self.scale[j]:.2f}: torque constant or URDF mass")
            if j + 1 in self.offset_joints:
                if self.slope[j] < WEAK_SLOPE_NM_PER_DEG:
                    notes.append("weak slope: the URDF's centre of mass matters")
                if self.offset_std[j] > np.deg2rad(OFFSET_STD_DEG):
                    notes.append(f"uncertain: +-{np.degrees(self.offset_std[j]):.2f} deg")
                if abs(self.offset[j]) >= OFFSET_BOUND_RAD - 1e-6:
                    notes.append("at the +-15 deg bound")
            if notes:
                self.notes[j] = notes

    def to_dict(self) -> dict[str, Any]:
        def deg(values: FloatArray) -> list[float | None]:
            return [None if not np.isfinite(v) else float(np.degrees(v)) for v in values]

        def plain(values: npt.ArrayLike) -> list[float | None]:
            return [None if not np.isfinite(v) else float(v) for v in np.asarray(values, float)]

        return {
            "offset_joints": list(self.offset_joints),
            "bias_fitted": self.bias_fitted,
            "offset_deg": deg(self.offset),
            "offset_std_deg": deg(self.offset_std),
            "offset_std_gauss_newton_deg": deg(self.offset_std_gn),
            "torque_scale": plain(self.scale),
            "friction_nm": plain(self.friction),
            "bias_nm": plain(self.bias),
            "rms_nm": plain(self.rms),
            "rms_without_offsets_nm": plain(self.rms_plain),
            "gravity_slope_nm_per_deg": plain(self.slope),
            "samples": [int(v) for v in self.samples],
            "sweeps": [int(v) for v in self.sweeps],
            "span_deg": plain(self.span_deg),
            "notes": {f"J{j + 1}": n for j, n in self.notes.items()},
        }


@dataclass
class _Problem:
    """One arm's data in the form the solver needs."""

    arm: str
    pos: np.ndarray
    joint: np.ndarray
    sign: np.ndarray
    sweep: np.ndarray
    tau: FloatArray  # (M,) measured torque of the moving joint
    joints: list[int]  # 0-based joints with data
    offset_joints: list[int]  # 0-based, fitted
    bias: bool

    def n_params(self) -> int:
        return len(self.offset_joints) + len(self.joints) * (3 if self.bias else 2)


class _Evaluator:
    """G(q + d) and dG/dd at the selected rows, cached per offset vector."""

    def __init__(self, model: GravityModel, q, dq, grip, quat) -> None:
        self.model, self.q, self.dq, self.grip, self.quat = model, q, dq, grip, quat
        self._key: bytes | None = None
        self._g: FloatArray | None = None
        self._dg: dict[int, FloatArray] = {}

    def _torques(self, offset: FloatArray) -> FloatArray:
        return self.model.torques(self.q + offset, self.dq, self.grip, self.quat)

    def at(self, offset: FloatArray, derivative_joints: Sequence[int]) -> tuple:
        """G (M, 14) and {joint: dG/d(offset of joint, both arms) (M, 14)}."""
        key = offset.tobytes()
        if key != self._key:
            self._key, self._g, self._dg = key, self._torques(offset), {}
        for j in derivative_joints:
            if j not in self._dg:
                step = offset.copy()
                step[[j, j + JOINTS]] += STEP_RAD
                self._dg[j] = (self._torques(step) - self._g) / STEP_RAD
        return self._g, self._dg


def _unpack(p: _Problem, x: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    offset = np.zeros(JOINTS)
    n = len(p.offset_joints)
    offset[p.offset_joints] = x[:n]
    k = np.full(JOINTS, np.nan)
    f = np.full(JOINTS, np.nan)
    c = np.zeros(JOINTS)
    m = len(p.joints)
    k[p.joints] = x[n : n + m]
    f[p.joints] = x[n + m : n + 2 * m]
    if p.bias:
        c[p.joints] = x[n + 2 * m : n + 3 * m]
    return offset, k, f, c


def _solve(
    problems: list[_Problem], ev: _Evaluator, weights: dict[str, FloatArray]
) -> tuple[dict[str, FloatArray], dict[str, tuple[FloatArray, FloatArray]]]:
    """Least squares of every arm at once (the arms share the G evaluations).

    Returns per arm the parameter vector and (weighted residuals, weighted Jacobian).
    """
    from scipy.optimize import least_squares

    sizes = [p.n_params() for p in problems]
    starts = np.cumsum([0, *sizes])
    deriv = sorted({j for p in problems for j in p.offset_joints})

    def offsets(x: FloatArray) -> FloatArray:
        full = np.zeros(2 * JOINTS)
        for p, s in zip(problems, starts, strict=False):
            full[_arm_slice(p.arm)] = _unpack(p, x[s : s + p.n_params()])[0]
        return full

    def parts(x: FloatArray):
        g, dg = ev.at(offsets(x), deriv)
        out = []
        for p, s in zip(problems, starts, strict=False):
            xa = x[s : s + p.n_params()]
            _, k, f, c = _unpack(p, xa)
            sl = _arm_slice(p.arm)
            gj = g[p.pos, sl][np.arange(len(p.pos)), p.joint]
            w = weights[p.arm][p.joint]
            r = (p.tau - (k[p.joint] * gj + f[p.joint] * p.sign + c[p.joint])) / w
            cols = []
            for j in p.offset_joints:
                dgj = dg[j][p.pos, sl][np.arange(len(p.pos)), p.joint]
                cols.append(-k[p.joint] * dgj / w)
            for which in (gj, p.sign, np.ones_like(gj)) if p.bias else (gj, p.sign):
                for j in p.joints:
                    cols.append(np.where(p.joint == j, -which / w, 0.0))
            out.append((r, np.column_stack(cols)))
        return out

    def fun(x: FloatArray) -> FloatArray:
        return np.concatenate([r for r, _ in parts(x)])

    def jac(x: FloatArray) -> FloatArray:
        blocks = parts(x)
        rows = sum(len(r) for r, _ in blocks)
        out = np.zeros((rows, starts[-1]))
        r0 = 0
        for (r, jb), s, size in zip(blocks, starts, sizes, strict=False):
            out[r0 : r0 + len(r), s : s + size] = jb
            r0 += len(r)
        return out

    x0 = np.concatenate(
        [
            np.concatenate(
                [
                    np.zeros(len(p.offset_joints)),
                    np.ones(len(p.joints)),
                    np.zeros(len(p.joints) * (2 if p.bias else 1)),
                ]
            )
            for p in problems
        ]
    )
    lower = np.full(len(x0), -np.inf)
    upper = np.full(len(x0), np.inf)
    for p, s in zip(problems, starts, strict=False):
        lower[s : s + len(p.offset_joints)] = -OFFSET_BOUND_RAD
        upper[s : s + len(p.offset_joints)] = OFFSET_BOUND_RAD
    result = least_squares(fun, x0, jac=jac, bounds=(lower, upper), method="trf", x_scale="jac")
    blocks = parts(result.x)
    params = {p.arm: result.x[s : s + p.n_params()] for p, s in zip(problems, starts, strict=False)}
    return params, {p.arm: blocks[i] for i, p in enumerate(problems)}


def _per_joint_rms(p: _Problem, r: FloatArray, w: FloatArray) -> FloatArray:
    out = np.full(JOINTS, np.nan)
    for j in p.joints:
        sel = p.joint == j
        out[j] = float(np.sqrt(np.mean((r[sel] * w[j]) ** 2)))
    return out


def _jackknife(p: _Problem, r: FloatArray, jm: FloatArray) -> FloatArray:
    """Delete-one-sweep jackknife std of every parameter (one Gauss-Newton step each)."""
    groups = np.unique(p.sweep)
    if len(groups) < 3:
        return np.full(jm.shape[1], np.nan)
    steps = []
    for g in groups:
        keep = p.sweep != g
        step, *_ = np.linalg.lstsq(jm[keep], -r[keep], rcond=None)
        steps.append(step)
    steps = np.array(steps)
    n = len(groups)
    return np.sqrt((n - 1) / n * np.sum((steps - steps.mean(axis=0)) ** 2, axis=0))


def fit(
    rec: TorqueRecording,
    *,
    offset_joints: Sequence[int] = ALL_JOINTS,
    bias: bool = False,
    torque: str = "est",
    arms: Sequence[str] = ARMS,
    fit_hz: float = FIT_HZ,
    model: GravityModel | None = None,
    tilt_deg: tuple[float, float] | None = None,
) -> tuple[dict[str, ArmFit], Samples]:
    """Fit offsets (1-based ``offset_joints``), scales and friction per arm.

    ``tilt_deg``: measured base (roll, pitch), see ``tilt_quat``; it replaces the
    recorded rt/odom orientation. None: rt/odom, level where it is missing.
    """
    if torque not in ("est", "cmd"):
        raise ValueError("torque must be 'est' (motor feedback) or 'cmd' (commanded)")
    tau_all = rec.tau if torque == "est" else rec.tau_cmd
    if not np.isfinite(tau_all).any():
        raise ValueError(f"the recording has no {'commanded ' if torque == 'cmd' else ''}torque")
    samples = select_samples(rec, tau_all, arms, fit_hz)
    if not samples.arms:
        raise ValueError("no single-joint sweep in the recording")
    model = model or GravityModel()
    rows = samples.rows
    if tilt_deg is not None:
        quat = np.tile(tilt_quat(*tilt_deg), (len(rows), 1))
    else:
        quat = rec.quat[rows]
        level = ~np.all(np.isfinite(quat), axis=1)
        quat = np.where(level[:, None], np.array([1.0, 0.0, 0.0, 0.0]), quat)
    ev = _Evaluator(model, rec.q[rows], rec.dq[rows], rec.grip[rows], quat)
    fitted = sorted({j - 1 for j in offset_joints})

    def problems(with_offsets: bool) -> list[_Problem]:
        out = []
        for arm, s in samples.arms.items():
            tau = tau_all[rows[s.pos], _arm_slice(arm)][np.arange(len(s.pos)), s.joint]
            joints = sorted(set(s.joint.tolist()))
            out.append(
                _Problem(
                    arm=arm,
                    pos=s.pos,
                    joint=s.joint,
                    sign=s.sign,
                    sweep=s.sweep,
                    tau=tau,
                    joints=joints,
                    offset_joints=[j for j in fitted if j in joints] if with_offsets else [],
                    bias=bias,
                )
            )
        return out

    plain = problems(False)
    ones = {p.arm: np.ones(JOINTS) for p in plain}
    _, plain_res = _solve(plain, ev, ones)
    weights = {
        p.arm: np.nan_to_num(_per_joint_rms(p, plain_res[p.arm][0], ones[p.arm]), nan=1.0)
        for p in plain
    }
    for w in weights.values():
        w[w <= 1e-6] = 1e-3
    _, plain_res = _solve(plain, ev, weights)
    full = problems(True)
    params, res = _solve(full, ev, weights)

    results: dict[str, ArmFit] = {}
    final = np.zeros(2 * JOINTS)
    for p in full:
        final[_arm_slice(p.arm)] = _unpack(p, params[p.arm])[0]
    g_fit, dg = ev.at(final, list(range(JOINTS)))  # the slopes where the fit ended
    g_zero, _ = ev.at(np.zeros(2 * JOINTS), [])
    for p, pp in zip(full, plain, strict=True):
        s = samples.arms[p.arm]
        offset, k, f, c = _unpack(p, params[p.arm])
        r, jm = res[p.arm]
        cov = np.linalg.pinv(jm.T @ jm)
        jack = _jackknife(p, r, jm)
        out = ArmFit(
            arm=p.arm, offset_joints=tuple(j + 1 for j in p.offset_joints), bias_fitted=bias
        )
        out.offset = offset
        n = len(p.offset_joints)
        out.offset_std[p.offset_joints] = jack[:n]
        out.offset_std_gn[p.offset_joints] = np.sqrt(np.diag(cov)[:n])
        out.scale, out.friction = k, f
        out.bias = np.where(np.isfinite(k), c, np.nan)
        out.rms = _per_joint_rms(p, r, weights[p.arm])
        out.rms_plain = _per_joint_rms(pp, plain_res[p.arm][0], weights[p.arm])
        sl = _arm_slice(p.arm)
        q_rows = rec.q[rows[s.pos], sl]
        for j in p.joints:
            sel = p.joint == j
            slope = dg[j][s.pos[sel], sl][:, j]
            out.slope[j] = float(np.sqrt(np.mean(slope**2))) * np.pi / 180.0
            out.samples[j] = int(sel.sum())
            out.sweeps[j] = len(set(s.sweep[sel].tolist()))
            out.span_deg[j] = float(np.degrees(np.ptp(q_rows[sel, j])))
            pos = s.pos[sel]
            out.curves[j] = {
                "q_deg": np.degrees(q_rows[sel, j]),
                "measured": p.tau[sel] - f[j] * p.sign[sel] - c[j],
                "model": k[j] * g_fit[pos, sl][:, j],
                "model_zero": k[j] * g_zero[pos, sl][:, j],
            }
        out.judge()
        results[p.arm] = out
    return results, samples


# -------------------------------------------------------------- reporting


def report_lines(fits: dict[str, ArmFit]) -> list[str]:
    lines = [
        f"{'arm':5s} {'joint':5s} {'offset [deg]':>15s} {'scale':>6s} {'fric':>6s}"
        f"{' bias' if any(f.bias_fitted for f in fits.values()) else ''}"
        f" {'rms (no offset) [Nm]':>21s} {'slope':>7s} {'span':>5s}  notes"
    ]
    for arm, fa in fits.items():
        for j in range(JOINTS):
            if fa.samples[j] == 0:
                lines.append(f"{arm:5s} J{j + 1:<4d} {'-':>15s}  no sweep")
                continue
            if j + 1 in fa.offset_joints:
                off = f"{np.degrees(fa.offset[j]):+6.2f}"
                std = fa.offset_std[j]
                off += f" +-{np.degrees(std):4.2f}" if np.isfinite(std) else "        "
            else:
                off = "(not fitted)"
            bias = f" {fa.bias[j]:+5.2f}" if fa.bias_fitted else ""
            rms = f"{fa.rms[j]:.3f} ({fa.rms_plain[j]:.3f})"
            flag = "! " + "; ".join(fa.notes[j]) if j in fa.notes else ""
            lines.append(
                f"{arm:5s} J{j + 1:<4d} {off:>15s} {fa.scale[j]:6.3f} {fa.friction[j]:6.3f}{bias}"
                f" {rms:>21s} {fa.slope[j]:7.4f} {fa.span_deg[j]:5.0f}  {flag}"
            )
    return lines


REPORT_LEGEND = (
    "offset: true angle = reported + offset (+- jackknife std over sweeps). scale: torque per\n"
    "URDF gravity torque (1). fric: friction while turning [Nm]. rms: fit residual, in brackets\n"
    "with every offset 0. slope: gravity torque change per degree of the joint along its\n"
    f"sweeps [Nm/deg]; below {WEAK_SLOPE_NM_PER_DEG} a few mm of centre-of-mass error in the "
    "URDF move\nthe offset by degrees. span: degrees swept."
)

# Reference palette (dataviz skill), light surface.
_SURFACE = "#ffffff"
_TEXT = "#191919"
_TEXT_2 = "#666666"
_GRID = "#e6e6e6"
_SERIES_1 = "#257de0"  # measured
_SERIES_2 = "#f47230"  # model with the offsets


def plot(fits: dict[str, ArmFit], path: str | Path, title: str = "") -> Path:
    """Torque against joint angle per arm and joint: measured minus friction, the
    fitted model, and the URDF with the offsets left out. Written to ``path`` (PNG)."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    arms = list(fits)
    fig, axes = plt.subplots(
        len(arms), JOINTS, figsize=(2.6 * JOINTS, 2.5 * len(arms) + 0.8), squeeze=False
    )
    fig.patch.set_facecolor(_SURFACE)
    for row, arm in enumerate(arms):
        fa = fits[arm]
        for j in range(JOINTS):
            ax = axes[row][j]
            ax.set_facecolor(_SURFACE)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(_TEXT_2)
            ax.tick_params(colors=_TEXT_2, labelsize=7)
            ax.grid(True, color=_GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            curve = fa.curves.get(j)
            if curve is None:
                ax.set_title(f"{arm} J{j + 1}: no sweep", fontsize=8, color=_TEXT)
                continue
            order = np.argsort(curve["q_deg"])
            ax.scatter(
                curve["q_deg"],
                curve["measured"],
                s=3,
                color=_SERIES_1,
                alpha=0.35,
                linewidths=0,
                label="measured - friction",
            )
            ax.plot(
                curve["q_deg"][order],
                curve["model_zero"][order],
                color=_TEXT_2,
                linewidth=1.2,
                linestyle=(0, (3, 2)),
                label="URDF, offset 0",
            )
            ax.plot(
                curve["q_deg"][order],
                curve["model"][order],
                color=_SERIES_2,
                linewidth=2.0,
                label="URDF at q + offset",
            )
            head = f"{arm} J{j + 1}"
            if j + 1 in fa.offset_joints:
                head += f": {np.degrees(fa.offset[j]):+.2f}°"
                if np.isfinite(fa.offset_std[j]):
                    head += f" ±{np.degrees(fa.offset_std[j]):.2f}"
            if j in fa.notes:
                head += " !"
            ax.set_title(head, fontsize=8, color=_TEXT)
            if row == len(arms) - 1:
                ax.set_xlabel("joint angle [deg]", fontsize=7, color=_TEXT_2)
            if j == 0:
                ax.set_ylabel("torque [Nm]", fontsize=7, color=_TEXT_2)
    handles, labels = next(
        (ax.get_legend_handles_labels() for ax in axes.flat if ax.get_legend_handles_labels()[0]),
        ([], []),
    )
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper right",
            ncol=3,
            fontsize=8,
            frameon=False,
            markerscale=4,
            labelcolor=_TEXT,
        )
    fig.suptitle(
        title or "Gravity torque against joint angle, friction removed",
        x=0.01,
        ha="left",
        fontsize=10,
        color=_TEXT,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = Path(path)
    fig.savefig(path, dpi=110, facecolor=_SURFACE)
    plt.close(fig)
    return path


def hardware_offsets(fits: dict[str, ArmFit], hardware: dict[str, Any]) -> dict[str, dict]:
    """Per arm: the change to <arm>_arm_offset (rad) and the result from ``hardware``
    ([hardware] of a config.toml: <arm>_arm_direction / <arm>_arm_offset)."""
    out = {}
    for arm, fa in fits.items():
        direction = hardware.get(f"{arm}_arm_direction")
        offset = hardware.get(f"{arm}_arm_offset")
        if direction is None or offset is None or len(direction) < JOINTS:
            continue
        change = np.array(direction[:JOINTS], dtype=np.float64) * fa.offset
        new = list(offset)
        for j in range(JOINTS):
            new[j] = round(float(offset[j]) + float(change[j]), 6)
        out[arm] = {"change": change, "old": list(offset), "new": new}
    return out


def common_j1(fits: dict[str, ArmFit]) -> float | None:
    """Mean J1 offset of both arms [rad]: what a base pitch would also give."""
    if not all(arm in fits and 1 in fits[arm].offset_joints for arm in ARMS):
        return None
    return float(np.mean([fits[arm].offset[0] for arm in ARMS]))
