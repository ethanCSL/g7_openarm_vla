"""Recordings as the console writes them, made up: both arms move, and every video frame shows
its own number, so a test can tell which frame ended up at which step."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from g7_openarm_contact.recording import RawRecording, RobotStream
from g7_openarm_monitor.task.cameras import _encoder
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.kinematics import TcpKinematics

T0 = 1.8e9
START = np.array([-0.301, 0.0, 0.0, -2.268, 0.0, 0.0, -0.931])
SIZE = (320, 240)
BITS = 12


def coded(index: int, shade: int = 60) -> np.ndarray:
    """A picture with ``index`` in black and white squares."""
    image = np.full((SIZE[1], SIZE[0], 3), shade, np.uint8)
    for bit in range(BITS):
        x, y = 40 + 40 * (bit % 6), 60 + 60 * (bit // 6)
        cv2.rectangle(
            image, (x, y), (x + 32, y + 40), (255,) * 3 if index >> bit & 1 else (0,) * 3, -1
        )
    return image


def decoded(image: np.ndarray) -> int:
    image = cv2.resize(image, SIZE)
    return sum(
        1 << bit
        for bit in range(BITS)
        if image[60 + 60 * (bit // 6) + 20, 40 + 40 * (bit % 6) + 16].mean() > 128
    )


def film(folder: Path, arrived: np.ndarray, fps: int = 30) -> None:
    folder.parent.mkdir(parents=True, exist_ok=True)
    feed = _encoder(folder.with_suffix(".mp4"), SIZE, fps)
    for i in range(len(arrived)):
        feed(coded(i))
    feed(None)
    rows = "".join(f"{i},{t:.6f},\n" for i, t in enumerate(arrived))
    folder.with_suffix(".csv").write_text("frame,arrived_s,taken_s\n" + rows)


def joints(t: np.ndarray, begin: float, end: float, rng: np.random.Generator) -> np.ndarray:
    """Both arms still at START, moving from ``begin`` to ``end``, and still again: (N, 14)."""
    u = np.clip((t - begin) / (end - begin), 0.0, 1.0)
    wave = np.sin(np.pi * u)[:, None] * rng.uniform(0.1, 0.4, 14)
    drift = (u * u * (3 - 2 * u))[:, None] * rng.uniform(-0.2, 0.2, 14)
    return np.tile(START, 2) + wave + drift


def trial(
    out: Path,
    name: str,
    kinematics: TcpKinematics,
    seconds: float = 8.0,
    task: str = "turn the nut onto the bolt",
    targets: bool = True,
    base: np.ndarray | None = None,
    cameras: tuple[str, ...] = ("head", "left_wrist", "right_wrist"),
    seed: int = 0,
) -> RawRecording:
    """Saves <name>.npz and its videos. The arms follow their command 40 ms late."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, seconds, 0.01)
    begin, end = 0.25 * seconds, 0.75 * seconds
    phase = np.random.default_rng(seed + 1)
    q_cmd = joints(t, begin, end, phase)
    q = joints(t - 0.04, begin, end, np.random.default_rng(seed + 1))
    grip = np.stack([np.where(t > seconds / 2, 0.1, 0.9), np.full_like(t, 0.3)], axis=1)
    n = len(t)
    state = {
        "q": q, "dq": np.gradient(q, 0.01, axis=0), "tau": rng.normal(0, 0.1, (n, 14)),
        "grip": grip, "grip_dq": np.zeros((n, 2)), "grip_tau": np.zeros((n, 2)),
    }  # fmt: skip
    cmd = {
        "q": q_cmd, "dq": np.zeros((n, 14)), "tau": np.zeros((n, 14)),
        "kp": np.ones((n, 14)), "kd": np.ones((n, 14)), "grip": grip,
    }  # fmt: skip
    extra = {"state_status": np.zeros(n, np.int64)}
    if targets:
        where = np.array([0.4, -0.2, 0.16, 1.0, 0.0, 0.0, 0.3]) if base is None else base
        for side, part in (("left", slice(0, 7)), ("right", slice(7, 14))):
            hand = kinematics.tcp(side, q_cmd[:, part])
            extra[f"target_{side}"] = se3.to_pose(se3.from_pose(where) @ hand)
        extra |= {"target_t": T0 + t + 0.003, "target_grip": grip}
        extra |= {"odom_t": T0 + t + 0.001, "odom_pose": np.tile(where, (n, 1))}
    rec = RawRecording(
        {"trial": name, "task": task}, {},
        RobotStream(T0 + t, state), RobotStream(T0 + t + 0.005, cmd), extra=extra,
    )  # fmt: skip
    rec.save(out / f"{name}.npz")
    for i, camera in enumerate(cameras):
        times = np.arange(0.01 * (i + 1), seconds - 0.05 * i, 1 / 30)
        film(out / "video" / name / camera, T0 + times + rng.uniform(0, 0.008, len(times)))
    return rec
