"""The datasets the page can open, in LeRobot's layout.

    recordings/<task>    the console's recordings of one task, made into episodes while reading
    datasets/<name>      what `policy.py convert` or LeRobot wrote (v2.0, v2.1 or v3.0)

The page asks for files by the names LeRobot gives them. For recordings there are no such files:
`Recorded.file` makes each one when it is asked for.
"""

# ruff: noqa: RUF001 (the page is in Chinese)
from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import cv2

from g7_openarm_monitor.task.recorder import slug

from .trials import BLANK, FPS, Reader, Trial, features, look

DATA = "data/episode_{episode_index:06d}.parquet"
VIDEO = "videos/{video_key}/episode_{episode_index:06d}.mp4"
IMAGES = "observation.images."
KEPT_TABLES = 32
DISCARD = "要丟掉的話，在操作台的「試驗」清單找到這些名稱，按「丟掉」，再重新整理這一頁。"
CONVERT = "這是轉好的資料集。要拿掉的話，在操作台丟掉這些試驗，再重新執行 policy.py convert。"


def _lines(rows: Iterable[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def _json(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False).encode()


def clock(t: float) -> str:
    return time.strftime("%m-%d %H:%M:%S", time.localtime(t))


@dataclass(frozen=True)
class Recorded:
    name: str
    task: str
    trials: tuple[Trial, ...]  # in the order they were made; the page's episode numbers
    problems: dict[str, list[str]]  # trial -> what the console said after it
    org: str = "recordings"

    @cached_property
    def cameras(self) -> tuple[str, ...]:
        """Of all trials: one that lacks a camera gets a grey video for it."""
        return tuple(sorted({camera for trial in self.trials for camera in trial.videos}))

    @cached_property
    def signals(self) -> dict[str, list[str]]:
        return features(self.trials)

    @property
    def seconds(self) -> float:
        return sum(trial.seconds for trial in self.trials)

    def text(self, trial: Trial) -> str:
        """What stands above the curves."""
        note = str(trial.meta.get("note") or "").strip()
        said = [f"備註：{note}"] if note else []
        said += [f"注意：{problem}" for problem in self.problems.get(trial.name, [])]
        return "\n".join([self.task or "（沒有填任務）", *said])

    def file(self, path: str, tables: Tables, reader: Reader) -> bytes | Path | None:
        if path == "meta/info.json":
            return _json(self._info())
        if path == "meta/episodes.jsonl":
            return _lines(
                {"episode_index": i, "tasks": [self.task or "（沒有填任務）"], "length": t.frames}
                for i, t in enumerate(self.trials)
            )
        if path == "meta/tasks.jsonl":
            return _lines([{"task_index": 0, "task": self.task or "（沒有填任務）"}])
        if path == "meta/trials.json":
            names = [trial.name for trial in self.trials]
            labels = [f"{i} · {clock(trial.start)}" for i, trial in enumerate(self.trials)]
            return _json({"names": names, "labels": labels, "note": DISCARD})
        asked = re.fullmatch(r"(?:data|videos/(.+))/episode_(\d{6})\.(parquet|mp4)", path)
        if asked is None or int(asked[2]) >= len(self.trials):
            return None
        episode, trial = int(asked[2]), self.trials[int(asked[2])]
        if asked[3] == "parquet" and asked[1] is None:
            return tables.get(self, episode, reader)
        camera = (asked[1] or "").removeprefix(IMAGES)
        if asked[3] == "mp4" and camera in self.cameras:
            return reader.video(trial, camera)
        return None

    def _info(self) -> dict[str, Any]:
        def shape(kind: str, names: list[str] | None = None) -> dict[str, Any]:
            return {"dtype": kind, "shape": [len(names or [0])], "names": names}

        count = len(self.trials)
        videos = {}
        for camera in self.cameras:
            width, height = self._size(camera)
            videos[f"{IMAGES}{camera}"] = {
                "dtype": "video",
                "shape": [height, width, 3],
                "names": ["height", "width", "channels"],
                "info": {"video.fps": FPS, "video.codec": "h264", "video.pix_fmt": "yuv420p"},
            }
        numbers = ("frame_index", "episode_index", "index", "task_index")
        return {
            "codebase_version": "v2.1",
            # Not "openarm": the page would show LeRobot's own OpenArm, whose joints turn otherwise.
            "robot_type": "g7",
            "total_episodes": count,
            "total_frames": sum(trial.frames for trial in self.trials),
            "total_tasks": 1,
            "total_videos": count * len(videos),
            "total_chunks": 1,
            "chunks_size": 1_000_000,
            "fps": FPS,
            "splits": {"train": f"0:{count}"},
            "data_path": DATA,
            "video_path": VIDEO,
            "features": {name: shape("float32", names) for name, names in self.signals.items()}
            | videos
            | {"timestamp": shape("float32")}
            | {name: shape("int64") for name in numbers},
        }

    def _size(self, camera: str) -> tuple[int, int]:
        for trial in reversed(self.trials):
            if path := trial.videos.get(camera):
                video = cv2.VideoCapture(str(path))
                try:
                    size = (
                        int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
                        int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    )
                finally:
                    video.release()
                if all(size):
                    return size
        return BLANK


@dataclass(frozen=True)
class Converted:
    name: str
    root: Path
    org: str = "datasets"

    @cached_property
    def info(self) -> dict[str, Any]:
        return json.loads((self.root / "meta" / "info.json").read_text(encoding="utf-8"))

    @cached_property
    def episodes(self) -> list[dict[str, Any]]:
        """Which recording each episode is from. LeRobot's own datasets do not say."""
        try:
            text = (self.root / "meta" / "episodes.jsonl").read_text(encoding="utf-8")
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        except (OSError, ValueError):
            return []

    @property
    def cameras(self) -> tuple[str, ...]:
        found = (k for k, f in self.info["features"].items() if f.get("dtype") == "video")
        return tuple(name.removeprefix(IMAGES) for name in found)

    @property
    def seconds(self) -> float:
        return self.info["total_frames"] / self.info["fps"]

    def file(self, path: str, tables: Tables, reader: Reader) -> bytes | Path | None:
        if path == "meta/trials.json":
            names = [str(episode.get("trial", "")) for episode in self.episodes]
            return _json({"names": names, "labels": [], "note": CONVERT}) if any(names) else None
        file = (self.root / path).resolve()
        return file if file.is_relative_to(self.root.resolve()) and file.is_file() else None


Dataset = Recorded | Converted


class Tables:
    """The last few parquet files: the page reads each in several pieces."""

    def __init__(self) -> None:
        self._kept: OrderedDict[Any, bytes] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, dataset: Recorded, episode: int, reader: Reader) -> bytes:
        trial, text = dataset.trials[episode], dataset.text(dataset.trials[episode])
        key = (trial.path, trial.stamp, episode, text, tuple(dataset.signals))
        with self._lock:
            if key in self._kept:
                self._kept.move_to_end(key)
                return self._kept[key]
        data = reader.parquet(trial, episode, text, dataset.signals)
        with self._lock:
            self._kept[key] = data
            while len(self._kept) > KEPT_TABLES:
                self._kept.popitem(last=False)
        return data


def _problems(folder: Path) -> dict[str, list[str]]:
    try:
        rows = json.loads((folder / "console" / "trials.json").read_text(encoding="utf-8"))
        return {row["trial"]: list(row.get("problems") or []) for row in rows}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


class Library:
    def __init__(self, paths: list[Path], reader: Reader) -> None:
        self.paths, self.reader, self.tables = paths, reader, Tables()
        self.unreadable: dict[str, str] = {}
        self._seen: dict[Path, Trial] = {}
        self._datasets: dict[tuple[str, str], Dataset] = {}
        self._lock = threading.Lock()

    def scan(self) -> list[Dataset]:
        """Looks again: trials are recorded, and thrown away, while the page is open."""
        with self._lock:
            found: list[Dataset] = []
            names: set[tuple[str, str]] = set()

            def unused(org: str, name: str) -> str:
                other, count = name, 1
                while (org, other) in names:
                    count += 1
                    other = f"{name}-{count}"
                names.add((org, other))
                return other

            self.unreadable = {}
            for path in self.paths:
                for root in _converted(path):
                    parts = root.relative_to(path).parts or (path.resolve().name,)
                    name = slug("-".join(parts))
                    found.append(Converted(unused("datasets", name), root))
                by_task: dict[str, list[Trial]] = {}
                for file in sorted(path.glob("*.npz")) if path.is_dir() else [path]:
                    if file.suffix == ".npz" and (trial := self._look(file)):
                        by_task.setdefault(trial.task, []).append(trial)
                problems = _problems(path if path.is_dir() else path.parent)
                for task, trials in by_task.items():
                    trials.sort(key=lambda trial: trial.start)
                    name = unused("recordings", slug(task))
                    found.append(Recorded(name, task, tuple(trials), problems))
            self._datasets = {(dataset.org, dataset.name): dataset for dataset in found}
            return found

    def _look(self, file: Path) -> Trial | None:
        try:
            known = self._seen.get(file)
            if known is None or known.stamp != file.stat().st_mtime_ns:
                known = self._seen[file] = look(file)
            return known
        except (OSError, ValueError, KeyError, BadZipFile) as e:
            self.unreadable[file.name] = str(e)
            return None

    def find(self, org: str, name: str) -> Dataset | None:
        return self._datasets.get((org, name))

    def file(self, org: str, name: str, path: str) -> bytes | Path | None:
        if path == "meta/info.json" or not self._datasets:  # the first thing the page asks for
            self.scan()
        dataset = self.find(org, name)
        return dataset.file(path, self.tables, self.reader) if dataset else None


def _converted(path: Path) -> list[Path]:
    """Folders with a LeRobot dataset, at most two levels down (datasets/nut/train)."""
    patterns = ("meta/info.json", "*/meta/info.json", "*/*/meta/info.json")
    return sorted({file.parent.parent for pattern in patterns for file in path.glob(pattern)})
