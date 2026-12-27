"""One raw recording to one processed trial: the steps in order.

1. sync     OptiTrack onto the robot's clock, every stream on a 100 Hz grid
2. clean    bad frames out, short dropouts bridged, long ones left invalid
3. thread   nut pose in the bolt-axis frame, the bolt in what holds it, the hands' lag
4. labels   contact mode, flags, events, outcome
5. project  the measured pose moved to the nearest one the thread allows

With an [insertion] section in the settings, steps 3 to 5 are those of insertion.py: "bolt"
is then the standing part, "nut" the one that goes in, and "thread" the calibration of both.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.calibration import Calibration
from g7_openarm_optitrack.kinematics import TcpKinematics

from . import insertion, sync
from . import labels as thread_labels
from .clean import bridge, valid_frames
from .config import ContactConfig
from .holding import HOLDERS, follow, seen_holder
from .insertion import InsertionCalibration
from .labels import ENGAGED, FACE, INVALID, JAMMED, MODES, Labels, grasp_state
from .recording import RawRecording
from .signals import SLOW_RATE, FreeMotionModel, RobotSignals, robot_signals
from .smoothing import local_line, runs
from .thread import NutPose, ThreadCalibration

SMOOTH_S = 0.05  # half window of the fitted pose
PLAY_S = 0.15  # half window of where in the axial play the nut sits
PARTNERS = {
    "left": {"left": ("bolt",), "bolt": ("left",), "nut": ("right", "bolt")},
    "fixture": {"bolt": ("base",), "nut": ("right", "bolt")},
}
OTHER_NAMES = {
    "moving_pose": "nut_pose",
    "fixed_pose": "bolt_pose",
    "moving_in_right": "nut_in_right",
    "fixed_in_left": "bolt_in_left",
}
STATIC_BASELINE_S = 0.5
END_S = 0.5
GRASP_REFERENCE_S = 1.0  # before contact: both grippers hold their part, where they grasped it


@dataclass
class Processed:
    """One trial on the common grid. ``data`` holds (N, ...) arrays, ``info`` the rest."""

    data: dict[str, np.ndarray]
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def trial(self) -> str:
        return str(self.info["trial"])

    def __len__(self) -> int:
        return len(self.data["t"])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, info=np.array(json.dumps(self.info)), **self.data)

    @classmethod
    def load(cls, path: str | Path) -> Processed:
        with np.load(path, allow_pickle=False) as f:
            if "info" not in f.files:
                raise ValueError(f"{path}: not a processed trial")
            return cls({k: f[k] for k in f.files if k != "info"}, json.loads(str(f["info"])))


@dataclass
class Calibrations:
    thread: ThreadCalibration | InsertionCalibration
    arms: Calibration | None = None  # g7_openarm_optitrack's calibration.json
    free: FreeMotionModel | None = None
    delay: float | None = None  # [s] of the session; None: from each recording's own motion


def project(nut: NutPose, labels: Labels, thread: ThreadCalibration, cfg: ContactConfig) -> NutPose:
    """The nearest pose the thread allows.

    On the thread the axis is the bolt's up to the play, and the axial position
    is the helix's at that angle up to the play, which makes the feed as exact
    as the angle. On the face the nut cannot be deeper than the thread start. A
    cross-threaded nut follows neither and is only smoothed.
    """
    hz, spec = cfg.sync.hz, cfg.thread
    half = int(SMOOTH_S * hz)
    theta = local_line(nut.theta, half, hz)[0]
    s, lateral = local_line(nut.s, half, hz)[0], local_line(nut.lateral, half, hz)[0]
    tilt = local_line(nut.tilt, half, hz)[0]
    fitted = s.copy()

    error = thread.helix_error(s, theta, spec.pitch)
    on = (labels.mode == ENGAGED) | (labels.mode == JAMMED)
    on &= ~labels.cross_thread & (np.abs(error) < spec.pitch / 4)
    for start, stop in runs(on):
        part = error[start:stop]
        level = local_line(part, int(PLAY_S * hz), hz)[0]
        level = np.where(np.isfinite(level), level, part)
        fitted[start:stop] = s[start:stop] - part
        fitted[start:stop] += np.clip(level, -spec.axial_play / 2, spec.axial_play / 2)
    if thread.touch is not None:
        face = (labels.mode == FACE) & ~labels.cross_thread  # crossed, it does get deeper
        fitted[face] = np.minimum(fitted[face], thread.touch[1])
    # Blend, so a change of mode is not a step in the feed.
    correction = local_line(fitted - s, half, hz)[0]
    fitted = np.where(np.isfinite(correction), s + correction, fitted)

    def limited(x: np.ndarray, limit: float) -> np.ndarray:
        size = np.linalg.norm(x, axis=1)
        scale = np.where(on & (size > limit), limit / np.maximum(size, 1e-9), 1.0)
        return x * scale[:, None]

    return NutPose(
        fitted, theta, limited(lateral, spec.radial_play), limited(tilt, spec.engaged_tilt)
    )


def _nan_where(T: np.ndarray, bad: np.ndarray) -> np.ndarray:
    out = T.copy()
    out[bad] = np.nan
    return out


def _poses(T: np.ndarray) -> np.ndarray:
    out = np.full((len(T), 7), np.nan)
    ok = np.all(np.isfinite(T.reshape(len(T), 16)), axis=1)
    out[ok] = se3.to_pose(T[ok])
    return out


def bolt_holder(rec: RawRecording, cfg: ContactConfig, seen: str | None) -> tuple[str, str]:
    """What holds the bolt (holding.HOLDERS), and a warning when the recording says otherwise."""
    said = rec.meta.get("bolt_held_by") or cfg.record.bolt_held_by
    if said not in HOLDERS:
        raise ValueError(f"{rec.trial}: bolt_held_by must be one of {HOLDERS}, got {said!r}")
    if seen is None or seen == said:
        return said, ""
    what = "went with the left hand" if seen == "left" else "stood still while the left hand moved"
    return seen, f"recorded as bolt held by {said!r}, but the bolt {what}: taken as {seen!r}"


def process(
    rec: RawRecording, cals: Calibrations, cfg: ContactConfig, kin: TcpKinematics | None = None
) -> Processed:
    hz = cfg.sync.hz
    if (cfg.insertion is not None) != isinstance(cals.thread, InsertionCalibration):
        raise ValueError("the settings and the calibration are not of the same kind of task")
    warnings: list[str] = []
    info: dict[str, Any] = {"trial": rec.trial, "meta": rec.meta, "warnings": warnings}

    # 1. One clock.
    kin = kin or TcpKinematics()
    own = sync.estimate_delay(rec, kin, cfg.clean, cfg.sync)
    if own is not None and own.std > cfg.sync.max_delay_std:
        own = None
    if cals.delay is not None:
        delay = cals.delay
        if own is not None and abs(own.seconds - delay) > max(0.005, 5 * own.std):
            warnings.append(
                f"this recording's motion says {own.describe()}, the session's delay is "
                f"{delay * 1e3:+.1f} ms"
            )
    elif own is not None:
        delay = own.seconds
    else:
        delay = 0.0
        if rec.state is not None:
            warnings.append("the OptiTrack delay is unknown: too little motion, 0 ms assumed")
    info["delay_ms"] = delay * 1e3
    info["delay_own_ms"] = own.seconds * 1e3 if own is not None else None
    info["delay_own_std_ms"] = own.std * 1e3 if own is not None else None
    t = sync.common_grid(rec, delay, hz)

    # 2. Clean poses on the grid.
    T: dict[str, np.ndarray] = {}
    valid: dict[str, np.ndarray] = {}
    dropped: dict[str, float] = {}
    for body, track in rec.mocap.items():
        ok = valid_frames(track, cfg.clean)
        dropped[body] = float(np.mean(~ok))
        T[body], valid[body] = sync.resample_pose(track, ok, t, delay, cfg.clean.max_gap)
    seen = None
    if "left" in T:
        seen = seen_holder(*(_nan_where(T[b], ~valid[b]) for b in ("left", "bolt")), hz)
    held_by, doubt = bolt_holder(rec, cfg, seen)
    info["bolt_held_by"] = held_by
    if doubt:
        warnings.append(doubt)
    filled = np.zeros(len(t), dtype=bool)
    for body, partners in PARTNERS[held_by].items():
        if body in T:
            partners = tuple(p for p in partners if p in T)
            filled |= bridge(T, valid, body, partners, hz, cfg.clean)
    info["dropped_frames"] = dropped
    both = valid["bolt"] & valid["nut"]
    info["tracked"] = float(np.mean(both))
    if info["tracked"] < 0.8:
        warnings.append(f"bolt and nut are tracked together only {info['tracked']:.0%} of the time")

    # 3. The bolt-axis frame.
    nut = cals.thread.nut_pose(T["bolt"], T["nut"], both)
    T_axis = _nan_where(T["bolt"] @ cals.thread.axis_in_bolt, ~both)
    T_nut_axis = _nan_where(T["nut"] @ se3.inv(cals.thread.nut_in_axis), ~both)
    T_hand = _nan_where(T["right"], ~valid["right"]) if "right" in T else None

    T_left = _nan_where(T["left"], ~valid["left"]) if "left" in T else None
    state = sync.resample_state(rec.state, t, cfg.clean.max_gap) if rec.state else None
    cmd = sync.resample_command(rec.cmd, t, cfg.clean.max_gap) if rec.cmd else None

    # Before contact: every lag is zero, both grippers hold what they grasped.
    near = cals.thread.touch[0] if cals.thread.touch else 0.0
    on_axis = np.nan_to_num(np.linalg.norm(nut.lateral, axis=1)) < cfg.across
    s = np.nan_to_num(nut.s, nan=-np.inf)
    reached = np.flatnonzero(on_axis & (s > near - cfg.signals.baseline_mm))
    before = np.arange(len(t)) < (reached[0] if len(reached) else len(t))
    if state:
        before &= np.max(np.abs(np.nan_to_num(state["dq"], nan=np.inf)), axis=1) < SLOW_RATE
    clean_zero = np.count_nonzero(before) >= STATIC_BASELINE_S * hz
    if not clean_zero:
        before = np.arange(len(t)) < int(STATIC_BASELINE_S * hz)
    if len(reached):
        grasp = before & (np.cumsum(before) > np.count_nonzero(before) - GRASP_REFERENCE_S * hz)
    else:
        grasp = before & (np.cumsum(before) <= GRASP_REFERENCE_S * hz)
    around = np.ones((len(t), 2), dtype=bool)  # left gripper around the bolt, right around the nut
    if state:
        around = np.column_stack(
            [grasp_state(state["grip"][:, i], grasp, cfg.signals.grasp_open) for i in (0, 1)]
        )
    hold = follow(held_by, T_axis, T_left, around[:, 0], grasp)

    robot: RobotSignals | None = None
    if state and cmd and cals.arms is not None and "base" in T:
        if not clean_zero:
            warnings.append("no free motion before contact: press and wind-up have no clean zero")
        T_base = _nan_where(T["base"], ~valid["base"])
        robot = robot_signals(
            kin, cals.arms, state, cmd, T_base, T_axis, T_nut_axis, before, hold, cals.free
        )
        info["free_press_mm"], info["free_windup_deg"] = robot.free_press, robot.free_windup
    else:
        warnings.append(
            "no command signals or arm calibration: jams cannot be told from standing still"
        )
    torque = cals.free.residual(state) if state and cals.free is not None else None

    # 4. Labels.
    kind = insertion if cfg.insertion is not None else thread_labels
    labels = kind.label(
        t, nut, both, T_hand, T_nut_axis, around[:, 1], hold, robot, torque, cals.thread, cfg
    )
    info |= kind.outcome(t, nut, labels, T_hand, T_nut_axis, hold, cfg)
    info["tracked_at_end"] = {
        body: bool(np.any(valid[body][-int(END_S * hz) :])) for body in ("bolt", "nut")
    }
    info["events"] = labels.events
    known = labels.mode != INVALID
    sure = labels.confidence[known]
    info["confidence"] = float(np.mean(sure)) if len(sure) else 0.0
    info["doubtful"] = float(np.mean(sure < cfg.labels.review_confidence)) if len(sure) else 1.0
    info["mode_share"] = {
        name: float(np.mean(labels.mode[known] == i)) if len(sure) else 0.0
        for i, name in enumerate(MODES)
    }

    # 5. The pose the thread allows.
    if isinstance(cals.thread, InsertionCalibration):
        fitted = insertion.project(nut, labels, cals.thread, cfg)
    else:
        fitted = project(nut, labels, cals.thread, cfg)
    moved = np.abs(fitted.s - labels.s)[(labels.mode == ENGAGED) & np.isfinite(fitted.s)]
    info["projection_mm"] = float(np.sqrt(np.mean(moved**2))) if len(moved) else None

    data: dict[str, np.ndarray] = {
        "t": t,
        "valid": both,
        "filled": filled,
        "s_raw": nut.s,
        "theta_raw": nut.theta,
        "lateral_raw": nut.lateral,
        "tilt_raw": nut.tilt,
        "s": fitted.s,
        "theta": fitted.theta,
        "lateral": fitted.lateral,
        "tilt": fitted.tilt,
        "mode": labels.mode,
        "confidence": labels.confidence,
        "slip_turn": labels.slip_turn,
        "slip_axial": labels.slip_axial,
        "cross_thread": labels.cross_thread,
        "spinning": labels.spinning,
        "bolt_turn": labels.bolt_turn,
        "bolt_slide": labels.bolt_slide,
        "bolt_tilt": labels.bolt_tilt,
        "grasped": labels.grasped,
        "bolt_held": hold.closed,
        "bolt_moved": hold.moved,
        "lead_ratio": labels.lead_ratio,
        "lead_ratio_std": labels.lead_ratio_std,
        "helix_error": labels.helix_error,
    } | labels.extra
    if robot is not None and cals.arms is not None:
        data |= {"press": robot.press, "windup": robot.windup, "yield": robot.yielded}
        to_base = se3.inv(
            _nan_where(T["base"], ~valid["base"]) @ cals.arms.base_link_in_base_marker
        )
        data |= {"bolt_pose": _poses(to_base @ T_axis), "nut_pose": _poses(to_base @ T_nut_axis)}
        # As grasped: what a simulation needs to put the parts into the hands of its own arms.
        for name, arm, part in (
            ("bolt_in_left", "left", T_axis),
            ("nut_in_right", "right", T_nut_axis),
        ):
            if arm in T and (arm == "right" or held_by == "left"):
                hand = _nan_where(T[arm], ~valid[arm]) @ se3.inv(cals.arms.marker_in_tcp[arm])
                data[name] = _poses(se3.inv(hand) @ part)
            else:
                data[name] = np.full((len(t), 7), np.nan)
    if cfg.insertion is not None:  # also under the names real2sim uses for parts of any kind
        for name, same in OTHER_NAMES.items():
            if same in data:
                data[name] = data[same]
        # The frames sit at the leading face and at the face it goes in at.
        info |= {"kind": insertion.KIND, "fixed_held_by": held_by, "mark_offset_mm": 0.0}
    if torque is not None:
        data["torque_residual"] = torque
    if state:
        data |= {f"state_{k}": v for k, v in state.items()}
    if cmd:
        data |= {f"cmd_{k}": v for k, v in cmd.items()}
        data["cmd_age"] = sync.command_age(rec.cmd, t)
    return Processed(data, info)
