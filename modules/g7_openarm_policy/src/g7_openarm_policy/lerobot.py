"""Writes episodes as a LeRobot v2.1 dataset with GR00T's meta/modality.json.

GR00T N1.7 reads version 2 only: one parquet file per episode, one video per episode and
camera, everything else in meta/. The videos are written again, one frame per step: the
recorded ones have their own frame times and may have lost some.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .episodes import Episode, Unusable
from .layout import ACTION, STATE, modality, names, resized, width

CHUNK = 1000  # episodes per folder
DATA = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
KEY_FRAMES = 10  # training reads single frames; far apart key frames make that slow


def pick(path: Path, wanted: np.ndarray) -> Iterator[np.ndarray]:
    """The frames ``wanted`` (ascending, some twice, some never) of a video, BGR."""
    capture = cv2.VideoCapture(str(path))
    try:
        at, image = -1, None
        for index in wanted:
            while at < index:
                ok, image = capture.read()
                if not ok:
                    raise Unusable(f"{path.name} ends at frame {at + 1}, {index} is needed")
                at += 1
            assert image is not None
            yield image
    finally:
        capture.release()


def write_video(source: Path, wanted: np.ndarray, goal: Path, fps: int, height: int) -> list[int]:
    """H.264, one frame per step. ``height`` 0 keeps the size. The shape (h, w, 3) written."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg is needed to write the videos: sudo apt install ffmpeg")
    goal.parent.mkdir(parents=True, exist_ok=True)
    encoder: subprocess.Popen[bytes] | None = None
    size = (0, 0)
    try:
        for original in pick(source, wanted):
            image = resized(original, height)
            if encoder is None:
                size = (image.shape[1], image.shape[0])
                command = (
                    f"-loglevel error -y -f rawvideo -pix_fmt bgr24 -s {size[0]}x{size[1]} "
                    f"-r {fps} -i - -an -c:v libx264 -preset veryfast -crf 18 -g {KEY_FRAMES} "
                    "-pix_fmt yuv420p"
                ).split()
                encoder = subprocess.Popen([ffmpeg, *command, str(goal)], stdin=subprocess.PIPE)
            assert encoder.stdin
            encoder.stdin.write(image.tobytes())
    finally:
        if encoder is not None and encoder.stdin:
            encoder.stdin.close()
            failed = encoder.wait()
    if encoder is None or failed:
        raise RuntimeError(f"ffmpeg could not write {goal}")
    return [size[1], size[0], 3]


class Writer:
    def __init__(self, root: Path, cameras: tuple[str, ...], fps: int, height: int = 0) -> None:
        self.root, self.cameras, self.fps, self.height = root, cameras, fps, height
        self.lengths: list[int] = []
        self._episodes: list[dict[str, Any]] = []
        self._tasks: dict[str, int] = {}
        self._shapes: dict[str, list[int]] = {}

    def add(self, episode: Episode) -> None:
        index, n = len(self.lengths), len(episode)
        where = {"episode_chunk": index // CHUNK, "episode_index": index}
        goals = {
            name: self.root / VIDEO.format(video_key=f"observation.images.{name}", **where)
            for name in self.cameras
        }
        try:
            for name, goal in goals.items():
                source, wanted = episode.videos[name], episode.frames[name]
                shape = write_video(source, wanted, goal, self.fps, self.height)
                if self._shapes.setdefault(name, shape) != shape:
                    raise Unusable(f"{name} is {shape[1]}x{shape[0]}, the trials before were not")
        except Unusable:
            for goal in goals.values():
                goal.unlink(missing_ok=True)
            raise
        task = self._tasks.setdefault(episode.task, len(self._tasks))
        first = sum(self.lengths)
        table = pa.table(
            {
                "observation.state": pa.FixedSizeListArray.from_arrays(
                    pa.array(episode.state.ravel()), width(STATE)
                ),
                "action": pa.FixedSizeListArray.from_arrays(
                    pa.array(episode.action.ravel()), width(ACTION)
                ),
                "timestamp": pa.array(np.arange(n, dtype=np.float32) / self.fps),
                "frame_index": pa.array(np.arange(n)),
                "episode_index": pa.array(np.full(n, index)),
                "index": pa.array(np.arange(first, first + n)),
                "task_index": pa.array(np.full(n, task)),
            }
        )
        path = self.root / DATA.format(**where)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        self.lengths.append(n)
        self._episodes.append(
            {
                "episode_index": index,
                "tasks": [episode.task],
                "length": n,
                "trial": episode.trial,
                "notes": episode.notes,
            }
        )

    def _features(self) -> dict[str, Any]:
        def numbers(kind: str, table: dict[str, int] | None = None) -> dict[str, Any]:
            size = width(table) if table else 1
            return {"dtype": kind, "shape": [size], "names": names(table) if table else None}

        video = {
            f"observation.images.{name}": {
                "dtype": "video",
                "shape": shape,
                "names": ["height", "width", "channels"],
                "info": {
                    "video.height": shape[0],
                    "video.width": shape[1],
                    "video.channels": 3,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "video.fps": self.fps,
                    "has_audio": False,
                },
            }
            for name, shape in self._shapes.items()
        }
        whole = ("frame_index", "episode_index", "index", "task_index")
        return {
            "observation.state": numbers("float32", STATE),
            "action": numbers("float32", ACTION),
            **video,
            "timestamp": numbers("float32"),
            **{name: numbers("int64") for name in whole},
        }

    def close(self) -> None:
        """meta/, last: a dataset without it was not finished."""
        count = len(self.lengths)
        info = {
            "codebase_version": "v2.1",
            "robot_type": "g7_openarm",
            "total_episodes": count,
            "total_frames": sum(self.lengths),
            "total_tasks": len(self._tasks),
            "total_videos": count * len(self.cameras),
            "total_chunks": (count - 1) // CHUNK + 1,
            "chunks_size": CHUNK,
            "fps": self.fps,
            "splits": {"train": f"0:{count}"},
            "data_path": DATA,
            "video_path": VIDEO,
            "features": self._features(),
        }
        meta = self.root / "meta"
        meta.mkdir(parents=True, exist_ok=True)

        def lines(rows: list[dict[str, Any]]) -> str:
            return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)

        tasks = [{"task_index": i, "task": task} for task, i in self._tasks.items()]
        (meta / "episodes.jsonl").write_text(lines(self._episodes), encoding="utf-8")
        (meta / "tasks.jsonl").write_text(lines(tasks), encoding="utf-8")
        (meta / "modality.json").write_text(json.dumps(modality(self.cameras), indent=2))
        (meta / "info.json").write_text(json.dumps(info, indent=2))
