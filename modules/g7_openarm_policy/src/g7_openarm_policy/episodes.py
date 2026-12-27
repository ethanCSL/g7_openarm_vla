"""One recorded trial as one training episode: every stream on the video's constant frame rate.

At each step an episode holds what the policy would have had at that moment on the robot: the
newest picture of every camera and the newest rt/lowstate that had *arrived* by then, on the
controller's clock. The action of a step is the hand target the WBC followed at that moment
(``extra_target_*``, recorder.py).

Recordings made before the recorder kept the target have none; the hand poses are then taken
from the joint angles in rt/lowcmd. They follow the target a little behind it.

Only the longest stretch in which every stream was alive is used, and the still time at its
ends is cut: a policy that is shown much standing still learns to stand still.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from g7_openarm_contact import recording
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_utils.hardware_link import STATUS_CMD_HOLD, STATUS_MOTOR_LOST

from .layout import ACTION, SIDES, STATE, FloatArray, in_base, join, state_parts, to_9d

MAX_AGE_S = 0.1  # something older than this is not "now" any more
MIN_S = 2.0  # GR00T predicts 40 steps ahead: at 30 fps a shorter episode has no whole chunk
LEAD_S, TAIL_S = 0.2, 1.5  # still time that is kept before the first and after the last motion
STILL_M, STILL_DEG, STILL_GRIP = 0.002, 1.0, 0.02
# state_estimator/odom_node.py sends this when the wheels are off (control_mode "arm-only").
FIXED_BASE = (0.0, 0.0, 0.160631, 1.0, 0.0, 0.0, 0.0)


class Unusable(Exception):
    """This recording cannot become an episode; the text says why."""


@dataclass
class Episode:
    trial: str
    task: str
    state: np.ndarray  # (N, layout.STATE)
    action: np.ndarray  # (N, layout.ACTION)
    frames: dict[str, np.ndarray]  # camera -> (N,) which frame of its video
    videos: dict[str, Path]
    notes: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.state)


def read_times(path: Path) -> FloatArray:
    """When each frame of a video arrived."""
    with path.open(newline="") as f:
        times = [float(row["arrived_s"]) for row in csv.DictReader(f)]
    return np.array(times, dtype=np.float64)


def newest(t: FloatArray, grid: FloatArray) -> tuple[np.ndarray, np.ndarray]:
    """For every moment of ``grid`` the last sample at or before it, and whether that is fresh."""
    index = np.searchsorted(t, grid, side="right") - 1
    fresh = index >= 0
    index = np.maximum(index, 0)
    return index, fresh & (grid - t[index] <= MAX_AGE_S)


def longest_run(ok: np.ndarray) -> slice:
    edges = np.flatnonzero(np.diff(np.concatenate([[False], ok, [False]]).astype(int)))
    if not len(edges):
        return slice(0, 0)
    starts, stops = edges[::2], edges[1::2]
    best = int(np.argmax(stops - starts))
    return slice(int(starts[best]), int(stops[best]))


def moving(poses: dict[str, FloatArray], grip: FloatArray) -> slice | None:
    """From the first step that differs from the beginning to the last that differs from the end."""

    def differs(i: int) -> np.ndarray:
        out = np.any(np.abs(grip - grip[i]) > STILL_GRIP, axis=1)
        for T in poses.values():
            out |= np.linalg.norm(T[:, :3, 3] - T[i, :3, 3], axis=1) > STILL_M
            out |= se3.angle_deg(T @ se3.inv(T[i])) > STILL_DEG
        return out

    begin, end = differs(0), differs(-1)
    if not begin.any():
        return None
    return slice(int(np.argmax(begin)), len(end) - int(np.argmax(end[::-1])))


def build(
    path: Path,
    videos: Path,
    cameras: tuple[str, ...],
    fps: int,
    kinematics: TcpKinematics,
    trim: bool = True,
    task: str = "",
) -> Episode:
    """``videos``: the folder with a folder per trial. ``task``: instead of the recorded text."""
    try:
        rec = recording.load(path, every_body=True)
    except (OSError, ValueError, KeyError) as e:
        raise Unusable(f"cannot be read: {e}") from e
    task = task or str(rec.meta.get("task", "")).strip()
    if not task:
        raise Unusable("no task text: give one with --task")
    if rec.state is None or rec.cmd is None:
        raise Unusable("rt/lowstate or rt/lowcmd is missing")
    notes = []

    folder = videos / rec.trial
    files = {name: folder / f"{name}.mp4" for name in cameras}
    if missing := [
        name for name, f in files.items() if not (f.is_file() and f.with_suffix(".csv").is_file())
    ]:
        raise Unusable(f"no video of {', '.join(missing)}")
    seen = {name: read_times(f.with_suffix(".csv")) for name, f in files.items()}
    if empty := [name for name, t in seen.items() if len(t) < 2]:
        raise Unusable(f"no frames of {', '.join(empty)}")

    extra = rec.extra
    streams = {**seen, "rt/lowstate": rec.state.t, "rt/lowcmd": rec.cmd.t}
    targets = "target_t" in extra
    if targets:
        streams["rt/wbctarget"] = extra["target_t"]
    if targets and "odom_t" in extra:
        streams["rt/odom"] = extra["odom_t"]

    start = max(t[0] for t in streams.values())
    stop = min(t[-1] for t in streams.values())
    grid = start + np.arange(int(max(stop - start, 0.0) * fps) + 1) / fps
    ok = np.ones(len(grid), dtype=bool)
    at = {}
    for name, t in streams.items():
        at[name], fresh = newest(t, grid)
        ok &= fresh
    if "state_status" in extra:
        ok &= (
            extra["state_status"][at["rt/lowstate"]] & (STATUS_CMD_HOLD | STATUS_MOTOR_LOST)
        ) == 0
    run = longest_run(ok)
    lost = len(grid) - (run.stop - run.start)
    if (run.stop - run.start) < MIN_S * fps:
        raise Unusable(
            f"only {(run.stop - run.start) / fps:.1f} s with every stream alive "
            f"(they overlap for {max(stop - start, 0.0):.1f} s)"
        )
    if lost:
        notes.append(f"{lost / fps:.1f} s left out: a stream was missing or the robot held")
    at = {name: index[run] for name, index in at.items()}

    s, c = at["rt/lowstate"], at["rt/lowcmd"]
    measured, asked = rec.state.data, rec.cmd.data
    hands: dict[str, FloatArray] = {}
    if targets:
        k = at["rt/wbctarget"]
        base = np.tile(FIXED_BASE, (len(k), 1))
        if "rt/odom" in at:
            base = extra["odom_pose"][at["rt/odom"]]
            if np.ptp(base[:, :3], axis=0).max() > 0.01:
                notes.append("the base moved: the policy does not command it")
        else:
            notes.append("no rt/odom: the base is taken to stand still")
        hands = {side: in_base(extra[f"target_{side}"][k], base) for side in SIDES}
        grip = np.clip(extra["target_grip"][k], 0.0, 1.0)
    else:
        notes.append("no rt/wbctarget: the hand poses come from the joint angles in rt/lowcmd")
        for side, part in (("left", slice(0, 7)), ("right", slice(7, 14))):
            hands[side] = kinematics.tcp(side, asked["q"][c][:, part])
        grip = np.clip(asked["grip"][c], 0.0, 1.0)

    keep = slice(0, len(s))
    if trim:
        motion = moving(hands, grip)
        if motion is None:
            raise Unusable("nothing was asked to move")
        keep = slice(
            max(motion.start - round(LEAD_S * fps), 0),
            min(motion.stop + round(TAIL_S * fps), len(s)),
        )
        if keep.stop - keep.start < MIN_S * fps:
            raise Unusable(f"only {(keep.stop - keep.start) / fps:.1f} s with motion")

    s, c = s[keep], c[keep]
    action = {f"{side}_eef": to_9d(hands[side][keep]) for side in SIDES}
    action |= {f"{side}_gripper": grip[keep, i] for i, side in enumerate(SIDES)}
    action |= {"left_arm": asked["q"][c][:, :7], "right_arm": asked["q"][c][:, 7:]}
    state = state_parts(kinematics, measured["q"][s], measured["tau"][s], measured["grip"][s])
    episode = Episode(
        rec.trial,
        task,
        join(STATE, state),
        join(ACTION, action),
        {name: at[name][keep] for name in cameras},
        files,
        notes,
    )
    if not (np.isfinite(episode.state).all() and np.isfinite(episode.action).all()):
        raise Unusable("not every number is finite")
    apart = [
        np.linalg.norm(state[f"{side}_eef"][:, :3] - action[f"{side}_eef"][:, :3], axis=1)
        for side in SIDES
    ]
    if (far := float(np.median(np.stack(apart)))) > 0.05:
        notes.append(f"the hands are {far * 100:.0f} cm (median) from where they were asked to be")
    return episode
