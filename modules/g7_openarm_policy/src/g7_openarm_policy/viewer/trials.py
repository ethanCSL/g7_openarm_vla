"""One recording of the console as an episode of a LeRobot dataset, without converting it.

`policy.py convert` keeps what a policy may see and leaves out trials it cannot use. To look at
what was collected everything counts, also OptiTrack, a trial without pictures, and the moments
in which a stream was silent. So nothing is cut here: a step holds the newest sample that had
arrived by then, and NaN, a gap in the curve, where there was none for MAX_AGE_S.

The page makes one chart out of the names before the dot (site.py), and draws the signals that
have the same name in different features over each other.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from g7_openarm_contact import calibrations, recording
from g7_openarm_contact.recording import BodyTrack, RawRecording, RobotStream
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.calibration import Calibration
from g7_openarm_optitrack.dataset import DEFAULT_CALIBRATION
from g7_openarm_optitrack.kinematics import TcpKinematics

from ..episodes import FIXED_BASE, newest, read_times
from ..layout import JOINTS, SIDES, FloatArray, in_base
from ..lerobot import write_video
from . import retime

FPS = 30
STILL_M, STILL_DEG = 0.005, 0.5  # a base that moved less than this stood still
BLANK = (320, 240)
ROLES = ("base", *SIDES)  # what the recorder calls the bodies on the robot

HANDS = [f"{side}_hand_mm.{axis}" for side in SIDES for axis in "xyz"]
ANGLES = [f"{side}_joint_deg.{j}" for side in SIDES for j in range(1, 8)]
ANGLES += [f"{side}_gripper" for side in SIDES]
APART = [f"hand_error_mm.{side}" for side in SIDES]
LAG = [f"{side}_lag_deg.{j}" for side in SIDES for j in range(1, 8)]
TORQUE = [f"{side}_torque_Nm.{j}" for side in SIDES for j in range(1, 8)]


@dataclass(frozen=True)
class Trial:
    """What is known about a recording without reading all of it."""

    path: Path
    name: str
    task: str
    start: float  # on the controller's clock
    frames: int
    bodies: tuple[str, ...]  # that OptiTrack sent, without the base and the grippers
    targets: bool  # the hand poses the WBC followed were kept
    compared: bool  # OptiTrack's hands can be compared with the joint angles
    meta: dict[str, Any] = field(compare=False, repr=False)
    stamp: int  # of the file, to notice another one with this name

    @property
    def seconds(self) -> float:
        return self.frames / FPS

    @property
    def grid(self) -> FloatArray:
        return self.start + np.arange(self.frames) / FPS

    @property
    def videos(self) -> dict[str, Path]:
        """Camera -> its video, looked up anew: they may arrive after the recording."""
        folder = self.path.parent / "video" / self.name
        return {f.stem: f for f in sorted(folder.glob("*.mp4")) if f.with_suffix(".csv").is_file()}


def look(path: Path) -> Trial:
    """Raises ValueError, OSError or KeyError for something that is not a recording."""
    stamp = path.stat().st_mtime_ns
    meta = recording.load_meta(path)
    with np.load(path, allow_pickle=False) as f:
        bodies = tuple(k[6:-2] for k in f.files if k.startswith("mocap_") and k.endswith("_t"))
        targets = "extra_target_t" in f.files
        clocks = [k for k in ("state_t", "cmd_t") if k in f.files]
        times = [f[k] for k in clocks or [f"mocap_{body}_t" for body in bodies]]
    times = [t for t in times if len(t)]
    if not times:
        raise ValueError(f"{path}: nothing was recorded")
    start, stop = min(t[0] for t in times), max(t[-1] for t in times)
    return Trial(
        path,
        path.stem,
        str(meta.get("task") or "").strip(),
        float(start),
        int((stop - start) * FPS) + 1,
        tuple(body for body in bodies if body not in ROLES),
        targets,
        set(ROLES) <= set(bodies) and _calibration_file(meta).is_file(),
        meta,
        stamp,
    )


def features(trials: Iterable[Trial]) -> dict[str, list[str]]:
    """Every signal that one of the trials has, in the order in which the page shows them.
    Angles in degrees, positions in millimetres in the robot's base frame."""
    trials = list(trials)
    out = {"hand.from_joints": HANDS}
    if any(trial.targets for trial in trials):
        out["hand.target"] = HANDS
    if any(trial.compared for trial in trials):
        out |= {"hand.optitrack": HANDS, "optitrack_minus_joints": APART}
    for body in sorted({body for trial in trials for body in trial.bodies}):
        out[f"optitrack.{body}"] = [
            f"{body}_{what}.{axis}" for what in ("mm", "turn_deg") for axis in "xyz"
        ]
    out |= {"observation.state": ANGLES, "action": ANGLES}
    return out | {"command_minus_joint": LAG, "motor_torque": TORQUE}


def _held(t: FloatArray, values: np.ndarray, grid: FloatArray) -> FloatArray:
    out = np.full((len(grid), *values.shape[1:]), np.nan)
    if len(t):
        index, fresh = newest(t, grid)
        out[fresh] = values[index[fresh]]
    return out


def _tracked(track: BodyTrack) -> BodyTrack:
    """Motive lost the body: the driver sends zeros or the last pose again (as in feed.py)."""
    usable = np.any(track.pose[:, :3] != 0.0, axis=1)
    usable[1:] &= np.any(track.pose[1:] != track.pose[:-1], axis=1)
    return BodyTrack(track.t[usable], track.pose[usable])


def _filled(poses: FloatArray) -> FloatArray:
    """Every step without a pose gets the last one before it, the first ones the next."""
    known = np.flatnonzero(~np.isnan(poses).any(axis=1))
    if not len(known):
        return poses
    at = np.searchsorted(known, np.arange(len(poses)), side="right") - 1
    return poses[known[np.maximum(at, 0)]]


def _still(T: FloatArray) -> FloatArray:
    """A base that did not move has one pose; its markers' noise would shake everything else."""
    if (
        np.linalg.norm(T[:, :3, 3] - T[0, :3, 3], axis=1).max() < STILL_M
        and se3.angle_deg(T @ se3.inv(T[0])).max() < STILL_DEG
    ):
        return np.broadcast_to(se3.mean_pose(T), T.shape)
    return T


def turned_deg(T: FloatArray) -> FloatArray:
    """How far a body has turned since it was first seen, about the base's x, y and z: a nut on a
    bolt along x climbs steadily in x, also past whole turns. NaN where it was not seen.

    The sum of the small turns from step to step. The one rotation from the first pose to this one
    would jump near whole turns, where its axis is whatever little the bolt has tilted meanwhile.
    """
    out = np.full((len(T), 3), np.nan)
    seen = np.flatnonzero(~np.isnan(T).any(axis=(1, 2)))
    if len(seen):
        steps = (T[seen[1:]] @ se3.inv(T[seen[:-1]]))[:, :3, :3]
        turns = np.degrees(se3.rotation_vectors(steps)).reshape(-1, 3)
        out[seen] = np.vstack([np.zeros(3), np.cumsum(turns, axis=0)])
    return out


def _calibration_file(meta: dict[str, Any]) -> Path:
    return calibrations.of(meta, DEFAULT_CALIBRATION.name, DEFAULT_CALIBRATION)


def calibration(rec: RawRecording) -> Calibration | None:
    try:
        return Calibration.load(_calibration_file(rec.meta))
    except (OSError, ValueError, KeyError):
        return None


def signals(
    rec: RawRecording, grid: FloatArray, kinematics: TcpKinematics
) -> dict[str, FloatArray]:
    """The features of one recording, (N, their names) each. NaN is a gap."""
    n = len(grid)

    def held(stream: RobotStream | None, name: str, width: int) -> FloatArray:
        if stream is None:
            return np.full((n, width), np.nan)
        return _held(stream.t, stream.data[name], grid)

    q, asked = held(rec.state, "q", 14), held(rec.cmd, "q", 14)
    arms, targets, seen = calibration(rec), _targets(rec, grid), _seen(rec, grid)
    if arms:
        seen = {name: se3.inv(arms.base_link_in_base_marker) @ T for name, T in seen.items()}
    by_joints, by_target, by_mocap = (np.full((n, 2, 3), np.nan) for _ in range(3))
    known = ~np.isnan(q).any(axis=1)
    for i, side in enumerate(SIDES):
        angles = q[known][:, JOINTS[side]]
        if len(angles):
            angles = arms.model_q(side, angles) if arms else angles
            by_joints[known, i] = kinematics.tcp(side, angles)[:, :3, 3]
        if side in targets:
            by_target[:, i] = targets[side][:, :3, 3]
        if side in seen and arms and side in arms.marker_in_tcp:
            by_mocap[:, i] = (seen[side] @ se3.inv(arms.marker_in_tcp[side]))[:, :3, 3]
    out = {
        "hand.from_joints": 1e3 * by_joints.reshape(n, 6),
        "hand.target": 1e3 * by_target.reshape(n, 6),
        "hand.optitrack": 1e3 * by_mocap.reshape(n, 6),
        "optitrack_minus_joints": 1e3 * np.linalg.norm(by_mocap - by_joints, axis=2),
        "observation.state": np.hstack([np.degrees(q), held(rec.state, "grip", 2)]),
        "action": np.hstack([np.degrees(asked), held(rec.cmd, "grip", 2)]),
        "command_minus_joint": np.degrees(asked - q),
        "motor_torque": held(rec.state, "tau", 14),
    }
    for name, T in seen.items():
        out[f"optitrack.{name}"] = np.hstack([1e3 * T[:, :3, 3], turned_deg(T)])
    return out


def _seen(rec: RawRecording, grid: FloatArray) -> dict[str, FloatArray]:
    """The other rigid bodies in the base's, (N, 4, 4), NaN while Motive does not track them."""
    poses = {}
    for name, track in rec.mocap.items():
        track = _tracked(track)
        poses[name] = _held(track.t, track.pose, grid)
    base = _filled(poses.pop("base", np.full((len(grid), 7), np.nan)))
    if np.isnan(base).any():
        return {}
    world, out = _still(se3.from_pose(base)), {}
    for name, pose in poses.items():
        ok = ~np.isnan(pose).any(axis=1)
        out[name] = np.full((len(grid), 4, 4), np.nan)
        if ok.any():
            out[name][ok] = se3.inv(world[ok]) @ se3.from_pose(pose[ok])
    return out


def _targets(rec: RawRecording, grid: FloatArray) -> dict[str, FloatArray]:
    """The hand poses the WBC followed, in the base frame; none in recordings without them."""
    extra = rec.extra
    if "target_t" not in extra:
        return {}
    base = np.tile(FIXED_BASE, (len(grid), 1))
    if "odom_t" in extra:
        base = _filled(_held(extra["odom_t"], extra["odom_pose"], grid))
    out = {}
    for side in SIDES:
        pose = _held(extra["target_t"], extra[f"target_{side}"], grid)
        ok = ~np.isnan(pose).any(axis=1) & ~np.isnan(base).any(axis=1)
        out[side] = np.full((len(grid), 4, 4), np.nan)
        out[side][ok] = in_base(pose[ok], base[ok])
    return out


class Reader:
    """Recordings as parquet files and videos. The videos are kept for the next time."""

    def __init__(self, cache: Path) -> None:
        self._cache = cache
        self._busy: dict[Path, threading.Lock] = {}
        self._lock = threading.Lock()

    @cached_property
    def kinematics(self) -> TcpKinematics:
        return TcpKinematics()

    def parquet(self, trial: Trial, episode: int, text: str, wanted: dict[str, list[str]]) -> bytes:
        """``wanted``: the features of the dataset. This trial may lack some of them."""
        n, rec = trial.frames, recording.load(trial.path, every_body=True)
        with self._lock:  # the kinematics keep their buffers between calls
            found = signals(rec, trial.grid, self.kinematics)
        data: dict[str, pa.Array] = {}
        for feature, names in wanted.items():
            values = found.get(feature, np.full((n, len(names)), np.nan)).astype(np.float32)
            rows = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), len(names))
            # Null in every row: the page leaves the signal out instead of drawing empty axes.
            data[feature] = pa.nulls(n, rows.type) if np.isnan(values).all() else rows
        data["timestamp"] = pa.array(np.arange(n, dtype=np.float32) / FPS)
        data["frame_index"] = data["index"] = pa.array(np.arange(n))
        data["episode_index"] = pa.array(np.full(n, episode))
        data["task_index"] = pa.array(np.zeros(n, np.int64))
        data["language_instruction"] = pa.array([text] * n)
        out = io.BytesIO()
        pq.write_table(pa.table(data), out)
        return out.getvalue()

    def video(self, trial: Trial, camera: str) -> Path:
        """One picture per step. Written when it is first asked for; a later caller waits."""
        source = trial.videos.get(camera)
        stamp = source.stat().st_mtime_ns if source else trial.stamp
        goal = self._cache / f"{trial.name}-{trial.stamp:x}" / f"{camera}-{stamp:x}.mp4"
        with self._lock:
            busy = self._busy.setdefault(goal, threading.Lock())
        with busy:
            if goal.is_file():
                os.utime(goal)  # used: see tidy()
                return goal
            goal.parent.mkdir(parents=True, exist_ok=True)
            partial = goal.with_name(f".{goal.name}")
            if source is None or len(times := read_times(source.with_suffix(".csv"))) == 0:
                _blank(partial, trial.frames, f"{camera}: no video")
            elif not retime.copy(source, times - trial.start, trial.seconds, partial):
                index = np.clip(
                    np.searchsorted(times, trial.grid, side="right") - 1, 0, len(times) - 1
                )
                write_video(source, index, partial, FPS, 0)
            partial.replace(goal)
            return goal


def _blank(goal: Path, frames: int, text: str) -> None:
    """A grey video that says why there is none: every episode must have every camera."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg is needed to show the videos: sudo apt install ffmpeg")
    image = np.full((BLANK[1], BLANK[0], 3), 40, np.uint8)
    cv2.putText(image, text, (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (170, 170, 170), 1)
    still = goal.with_suffix(".png")
    cv2.imwrite(str(still), image)
    command = (
        f"-loglevel error -y -i {still.name} -vf format=yuv420p,loop=-1:1,setpts=N/{FPS}/TB "
        f"-r {FPS} -frames:v {frames} -c:v libx264 -preset ultrafast {goal.name}"
    ).split()
    try:
        subprocess.run([ffmpeg, *command], cwd=goal.parent, check=True)
    finally:
        still.unlink()


def tidy(cache: Path, keep_s: float, now: float) -> None:
    """Forgets videos that nobody has looked at for ``keep_s``. The recordings are untouched."""
    for file in cache.glob("*/*.mp4"):
        if now - file.stat().st_mtime > keep_s:
            file.unlink(missing_ok=True)
    for folder in cache.glob("*"):
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
