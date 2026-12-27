"""Parts that go straight into each other: a peg in a hole, a plug in a socket.

The same steps and the same output as for bolt and nut, with other evidence. The standing
part takes the bolt's place and the moving one the nut's, also in the names of the arrays:

    C      in the standing part: on its axis at the face the other goes in at, z into it
    N      in the moving part: on its axis at its leading face
    s      how deep the leading face is [mm]; 0 at the face, ``depth`` fully in

    no contact   not at the face yet; hand on its command
    face         resting on the face or the chamfer, sliding about to find the hole
    engaged      in the hole, past the chamfer: goes in, or waits, or is all the way in
    jammed       in the hole, not all the way in, pushed hard and standing still

No force sensor is needed. How hard the parts are pushed shows in how far the hands lag
behind their commands along the axis (RobotSignals.press), as wind-up does for the nut.

``calibrate`` finds the axis in both rigid bodies from a recording of the parts pushed
together by hand: whatever the marker plates look like, inside the hole the moving part can
only go along one line. A round one that is also turned shows where the axis is; for a keyed
one it is taken to pass through the origin of its rigid body.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from g7_openarm_optitrack import se3

from .config import CleanConfig, ContactConfig, InsertionConfig
from .holding import Hold, since
from .labels import (
    AIR_MM,
    COST_CAP,
    ENGAGED,
    FACE,
    FAST_TURN,
    INVALID,
    JAMMED,
    NO_CONTACT,
    PRESS_RANGE_MM,
    RATE_S,
    SMOOTH_S,
    Evidence,
    Labels,
    bolt_held_at_end,
    bolt_shift,
    common_events,
    decode,
    gauss,
    lasting,
    left_behind,
    listed,
    on_thread,
    over,
    slips,
)
from .recording import RawRecording
from .signals import RobotSignals
from .smoothing import local_line, robust_sigma, runs
from .thread import (
    FIT_SAMPLES,
    POS_SIGMA_MM,
    TILT_SIGMA_DEG,
    TOUCH_PERCENTILES,
    NutPose,
    ThreadCalibrationError,
    axis_coordinates,
    axis_line,
    frame,
    paired_poses,
    tilted,
)

KIND = "insertion"
START_S = 0.5  # fully in and still, at the beginning of the calibration recording
STILL_MM = 0.5
LEAST_STROKE = 0.4  # of the depth, that the calibration must have seen
TURN_SIGMA_DEG = 1.0
TURNED_DEG = 25.0  # turning this far shows where the axis is
LOOSE_MM = 30.0  # how far the axis may be off the rigid body's origin when nothing shows it
DEPTH_OFF_MM = 1.0
MIN_SEARCH_S = 0.1
MIN_SEATED_S = 0.2
END_S = 0.3
JAM_S = 0.3


@dataclass
class InsertionCalibration:
    """Where the axis is in both rigid bodies. Used like thread.ThreadCalibration."""

    axis_in_bolt: np.ndarray  # (4, 4): C in the standing part's rigid body
    nut_in_axis: np.ndarray  # (4, 4): the moving part's rigid body in N
    depth: float  # [mm] s when fully in, the configured one
    stroke: float  # [mm] how far it was moved in the hole
    turned: float  # [deg] ... and turned
    play: float  # [mm] robust sideways spread in the hole: play and OptiTrack noise
    tilt_play: float  # [deg]
    touch: tuple[float, float] | None  # [mm] s of the part resting on the face
    created: str = ""
    kind: str = KIND

    def nut_pose(self, T_bolt: np.ndarray, T_nut: np.ndarray, valid: np.ndarray) -> NutPose:
        T = se3.inv(self.axis_in_bolt) @ se3.inv(T_bolt) @ T_nut @ se3.inv(self.nut_in_axis)
        T[~valid] = np.nan
        return axis_coordinates(T)

    def describe(self) -> list[str]:
        axis = "found by turning" if self.turned > TURNED_DEG else "taken through the marker origin"
        lines = [
            f"moved {self.stroke:.1f} mm in the hole, turned {self.turned:.0f} deg: the axis is "
            f"{axis}",
            f"spread in the hole {self.play:.2f} mm, {self.tilt_play:.2f} deg "
            "(play and OptiTrack noise)",
        ]
        if self.touch is None:
            lines.append("no touch recording: the face is where depth in the settings puts it")
            return lines
        middle = float(np.mean(self.touch))
        lines.append(f"resting on the face: s {self.touch[0]:.2f}..{self.touch[1]:.2f} mm")
        if abs(middle) > DEPTH_OFF_MM:
            lines.append(
                f"WARNING the face is {middle:+.1f} mm off: insertion.depth is rather "
                f"{self.depth - middle:.1f} mm than {self.depth:.1f} mm"
            )
        return lines

    def save(self, path: str | Path) -> None:
        data = asdict(self)
        for key in ("axis_in_bolt", "nut_in_axis"):
            data[key] = [round(float(v), 9) for v in se3.to_pose(getattr(self, key))]
        data["created"] = self.created or datetime.now().isoformat(timespec="seconds")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> InsertionCalibration:
        data = json.loads(Path(path).read_text())
        if data.get("kind") != KIND:
            raise ValueError(f"{path}: a calibration of a thread, not of an insertion")
        for key in ("axis_in_bolt", "nut_in_axis"):
            data[key] = se3.from_pose(data[key])
        data["touch"] = tuple(data["touch"]) if data["touch"] else None
        return cls(**data)


def calibrate(
    inserted: RawRecording,
    part: InsertionConfig,
    clean: CleanConfig,
    hz: float,
    touch: RawRecording | None = None,
) -> InsertionCalibration:
    """``inserted`` starts still with the part all the way in; then it is pulled almost out
    and pushed in again by hand, a few times, a round one also turned. ``touch`` is its leading
    face held flat against the face beside the hole and slid about."""
    bolt, nut = paired_poses(inserted, clean, hz)
    if len(bolt) < 50:
        raise ThreadCalibrationError("the two parts are hardly ever tracked together")
    M = se3.inv(bolt) @ nut
    first = M[: int(START_S * hz)]
    if np.percentile(np.linalg.norm(first[:, :3, 3] - M[0][:3, 3], axis=1), 90) > STILL_MM / 1e3:
        raise ThreadCalibrationError(
            "the recording must start with the part all the way in and still for a second"
        )
    home = se3.mean_pose(first)
    turned = float(np.max(se3.angle_deg(M @ se3.inv(home))))
    p = M[:, :3, 3]
    if turned > TURNED_DEG:
        axis, point = axis_line(M @ se3.inv(home))
    else:  # it only moved: along the axis
        axis, point = np.linalg.svd(p - p.mean(axis=0), full_matrices=False)[2][0], home[:3, 3]
    if (home[:3, 3] - p.mean(axis=0)) @ axis < 0:
        axis = -axis  # z goes in, and it started all the way in
    A0 = frame(axis, point)
    inside = se3.inv(A0) @ home
    # N: on the same line, at the leading face, ahead of the rigid body's origin; no turn when
    # fully in, so a keyed part's turn is its error.
    N0 = se3.inv(home) @ A0
    N0 = N0 @ se3.from_rotvec(np.zeros(3), [0, 0, inside[2, 3] + part.origin_to_face / 1e3])
    pick = np.linspace(0, len(M) - 1, min(FIT_SAMPLES, len(M))).round().astype(int)
    s0 = axis_coordinates(se3.inv(A0) @ M @ N0).s
    full = float(np.median(s0[: len(first)]))
    out = part.depth - part.chamfer  # further back it is not guided any more
    pick = pick[s0[pick] > full - out]
    stroke = float(np.ptp(np.percentile(s0[s0 > full - out], [1, 99])))
    if stroke < LEAST_STROKE * part.depth:
        raise ThreadCalibrationError(
            f"moved only {stroke:.1f} mm in the hole: pull it almost out ({part.depth:.0f} mm "
            "deep) and push it in again, three times"
        )

    def coordinates(params: np.ndarray, poses: np.ndarray) -> NutPose:
        return axis_coordinates(se3.inv(tilted(A0, params[:4])) @ poses @ tilted(N0, params[4:8]))

    def residuals(params: np.ndarray) -> np.ndarray:
        c = coordinates(params, M[pick])
        # Without turning, only the difference between the two axes' places shows: stay near.
        return np.concatenate(
            [
                c.lateral.ravel() / POS_SIGMA_MM,
                c.tilt.ravel() / TILT_SIGMA_DEG,
                params[[2, 3, 6, 7]] * 1e3 / LOOSE_MM,
            ]
        )

    scale = np.array([1e-3] * 2 + [1e-4] * 2 + [1e-3] * 2 + [1e-4] * 2)
    fit = least_squares(residuals, np.zeros(8), loss="soft_l1", x_scale=scale)
    A, N = tilted(A0, fit.x[:4]), tilted(N0, fit.x[4:8])
    c = coordinates(fit.x, M)
    A = A @ se3.from_rotvec(np.zeros(3), [0, 0, (np.median(c.s[: len(first)]) - part.depth) / 1e3])
    c = coordinates(fit.x, M[pick])
    cal = InsertionCalibration(
        axis_in_bolt=A,
        nut_in_axis=se3.inv(N),
        depth=part.depth,
        stroke=stroke,
        turned=turned,
        play=max(robust_sigma(c.lateral[:, i]) for i in (0, 1)),
        tilt_play=max(robust_sigma(c.tilt[:, i]) for i in (0, 1)),
        touch=None,
    )
    if touch is not None:
        bolt, nut = paired_poses(touch, clean, hz)
        rest = cal.nut_pose(bolt, nut, np.ones(len(bolt), dtype=bool)).s
        low, high = np.percentile(rest, TOUCH_PERCENTILES)
        cal.touch = (float(low), float(high))
    return cal


def _turn_off(theta: np.ndarray) -> np.ndarray:
    """[deg] a keyed part's turn away from the one it goes in with."""
    return (np.degrees(theta) + 180.0) % 360.0 - 180.0


def rest_range(cal: InsertionCalibration, part: InsertionConfig) -> tuple[float, float]:
    """[mm] s of a part resting on the face, or as far in as the chamfer lets it."""
    low, high = cal.touch or (0.0, 0.0)
    return low, high + part.chamfer


def mode_costs(
    nut: NutPose,
    s: np.ndarray,
    speed: np.ndarray,
    robot: RobotSignals | None,
    torque: np.ndarray | None,
    grasped: np.ndarray,
    hands: int,
    cal: InsertionCalibration,
    part: InsertionConfig,
    cfg: ContactConfig,
) -> np.ndarray:
    """(N, 4) negative log-likelihood per sample. ``speed``: into the hole [mm/s]; ``hands``:
    how many of them push, 1 against a fixture."""
    L = cfg.labels
    evidence = Evidence(len(s))
    low, high = rest_range(cal, part)
    off = np.linalg.norm(nut.lateral, axis=1)

    beside = np.nan_to_num(off) > part.face_radius
    evidence.add({FACE: COST_CAP, ENGAGED: COST_CAP, JAMMED: COST_CAP}, beside)
    loose = over(off, part.radial_play, L.lateral_sigma)
    if part.turn_play:
        loose = loose + over(np.abs(_turn_off(nut.theta)), part.turn_play, TURN_SIGMA_DEG)
    evidence.add({ENGAGED: loose, JAMMED: loose}, ~beside)

    # Depth: only in the hole it gets past the face. In the air it can be anywhere in front.
    air = np.log(AIR_MM / (high - low + 2 * L.s_sigma))
    above, deep = over(-s, -low, L.s_sigma), over(s, high, L.s_sigma)
    inside = over(-s, -high, L.s_sigma)
    evidence.add(
        {
            NO_CONTACT: air + over(s, low, L.s_sigma),
            FACE: above + deep,
            ENGAGED: inside,
            JAMMED: inside + over(s, cal.depth - part.seated, L.s_sigma),
        },
        ~beside,
    )
    tilted = over(nut.tilt_deg, part.tilt_play, 0.5)
    evidence.add({ENGAGED: tilted}, np.isfinite(nut.tilt_deg))

    # The hands' lag behind their commands along the axis, while the part is held.
    speed = np.nan_to_num(speed)
    standing = over(np.abs(speed), part.stall_speed, part.stall_speed / 2)
    if robot is None:
        evidence.add({JAMMED: COST_CAP})
    else:
        held = grasped & np.isfinite(robot.press)
        push = np.nan_to_num(robot.press)
        unpressed = gauss(push, 0.0, max(L.press_sigma, robot.free_press / 1.64))
        pressed = np.log(PRESS_RANGE_MM)
        evidence.add(
            {NO_CONTACT: unpressed, FACE: pressed, ENGAGED: pressed, JAMMED: pressed}, held
        )
        limit = hands * (part.jam_free_mm if robot.friction_off else part.jam_mm)
        limit = max(limit, robot.free_press)
        # Pushed hard and still going in is a tight fit; pushed hard at the bottom is all the
        # way in; pulled hard and standing still is held by a latch: none of them a jam.
        blocked = over(push, limit, part.jam_sigma)
        blocked[(np.abs(speed) > part.stall_speed) | (s > cal.depth - part.seated)] = 0.0
        stuck = over(-push, -limit, part.jam_sigma) + standing
        evidence.add({ENGAGED: blocked, JAMMED: stuck}, held)
        evidence.add({JAMMED: COST_CAP}, ~held)
    if torque is not None and cfg.signals.use_torque:
        size = np.sqrt(np.nanmean(torque**2, axis=1))
        evidence.add({NO_CONTACT: over(size, cfg.signals.torque_sigma, 1.0)}, np.isfinite(size))
    return evidence.costs


def label(
    t: np.ndarray,
    nut: NutPose,
    valid: np.ndarray,
    T_hand: np.ndarray | None,
    T_nut_axis: np.ndarray,
    grasped: np.ndarray,
    hold: Hold,
    robot: RobotSignals | None,
    torque: np.ndarray | None,
    cal: InsertionCalibration,
    cfg: ContactConfig,
) -> Labels:
    part = _part(cfg)
    hz, n = cfg.sync.hz, len(t)
    s = local_line(nut.s, int(SMOOTH_S * hz), hz)[0]
    s = np.where(np.isfinite(s), s, nut.s)
    half = int(RATE_S * hz)
    speed = local_line(nut.s, half, hz)[1]
    sideways = np.linalg.norm(local_line(nut.lateral, half, hz)[1], axis=1)
    rate = np.degrees(local_line(nut.theta, half, hz)[1])
    none = np.zeros(n, dtype=bool)
    slip_turn = slip_axial = bolt_turn = bolt_slide = bolt_tilt = none
    if T_hand is not None:
        slip_turn, slip_axial, _ = slips(
            since(se3.inv(T_hand) @ T_nut_axis, grasped), grasped, hz, cfg
        )
    if hold.by == "left":
        bolt_turn, bolt_slide, bolt_tilt = slips(hold.moved, hold.closed, hz, cfg)
    hands = 2 if hold.by == "left" else 1
    costs = mode_costs(nut, s, speed, robot, torque, grasped, hands, cal, part, cfg)
    mode, confidence = decode(costs, valid, hz, cfg)
    tilt = local_line(nut.tilt_deg, int(SMOOTH_S * hz), hz)[0]
    moving = (np.nan_to_num(sideways) > part.search_speed) | (
        np.abs(np.nan_to_num(rate)) > FAST_TURN
    )
    seated = (mode == ENGAGED) & (s > cal.depth - part.seated)
    out = Labels(
        mode=mode,
        confidence=confidence,
        slip_turn=slip_turn & valid,
        slip_axial=slip_axial & valid,
        cross_thread=(mode == JAMMED) & (np.nan_to_num(tilt) > part.tilt_play),
        spinning=lasting((mode == FACE) & moving, int(MIN_SEARCH_S * hz)),
        bolt_turn=bolt_turn & valid,
        bolt_slide=bolt_slide & valid,
        bolt_tilt=bolt_tilt & valid,
        grasped=grasped,
        lead_ratio=np.full(n, np.nan),
        lead_ratio_std=np.full(n, np.inf),
        helix_error=np.full(n, np.nan),
        s=s,
        extra={"seated": lasting(seated, int(MIN_SEATED_S * hz))},
    )
    found = common_events(t, out, T_hand, T_nut_axis, hold)
    for index in on_thread(mode):
        found.append((t[index[0]], "engaged"))
        far = np.flatnonzero(s[index] > rest_range(cal, part)[1] + part.confirm)
        if len(far):
            found.append((t[index[far[0]]], "engaged_confirmed"))
    found += [(t[start], "seated") for start, _ in runs(out.extra["seated"])]
    out.events = listed(found)
    return out


def _part(cfg: ContactConfig) -> InsertionConfig:
    if cfg.insertion is None:
        raise ValueError("the settings have no [insertion] section: they describe a thread")
    return cfg.insertion


def outcome(
    t: np.ndarray,
    nut: NutPose,
    labels: Labels,
    T_hand: np.ndarray | None,
    T_nut_axis: np.ndarray,
    hold: Hold,
    cfg: ContactConfig,
) -> dict:
    """A success is the part all the way in at the end, and the other still held."""
    mode, hz, seated = labels.mode, cfg.sync.hz, labels.extra["seated"]
    seen = mode != INVALID
    inside = (mode == ENGAGED) | (mode == JAMMED)
    last = seated[seen][-int(END_S * hz) :] if np.any(seen) else np.zeros(1)
    names = {e["event"] for e in labels.events}
    stages = {
        "contact": "contact" in names,
        "engaged": "engaged_confirmed" in names,
        "seated": bool(np.any(seated)),
        "seated_at_end": bool(np.mean(last) > 0.5),
        "bolt_held_at_end": bolt_held_at_end(hold, hz),
    }
    left = left_behind(nut, labels, T_hand, T_nut_axis)
    if all(stages.values()):
        result = "success"
    elif not stages["bolt_held_at_end"]:
        result = "bolt_dropped"
    elif left:
        result = left
    elif np.count_nonzero(mode == JAMMED) > JAM_S * hz:
        result = "jam"
    elif not stages["engaged"]:
        result = "never_inserted"
    else:
        result = "incomplete"
    return {
        "outcome": result,
        "stages": stages,
        "turns": 0.0,
        "depth_mm": float(np.max(labels.s[inside])) if np.any(inside) else 0.0,
        "bolt_shift": bolt_shift(hold),
    }


def project(nut: NutPose, labels: Labels, cal: InsertionCalibration, cfg: ContactConfig) -> NutPose:
    """The nearest pose the hole allows: in it, no further sideways or tilted than its play and
    no deeper than its bottom; on the face, no deeper than the chamfer."""
    part, hz = _part(cfg), cfg.sync.hz
    half = int(SMOOTH_S * hz)
    s, lateral, tilt = (local_line(x, half, hz)[0] for x in (nut.s, nut.lateral, nut.tilt))
    theta = local_line(nut.theta, half, hz)[0]
    on = (labels.mode == ENGAGED) | (labels.mode == JAMMED)
    fitted = s.copy()
    fitted[on] = np.minimum(fitted[on], cal.depth)
    face = labels.mode == FACE
    fitted[face] = np.minimum(fitted[face], rest_range(cal, part)[1])
    # Blend, so a change of mode is not a step in the depth.
    correction = local_line(fitted - s, half, hz)[0]
    fitted = np.where(np.isfinite(correction), s + correction, fitted)

    def limited(x: np.ndarray, limit: float) -> np.ndarray:
        size = np.linalg.norm(x, axis=1)
        return x * np.where(on & (size > limit), limit / np.maximum(size, 1e-9), 1.0)[:, None]

    return NutPose(fitted, theta, limited(lateral, part.radial_play), limited(tilt, part.tilt_play))
