"""The three cameras: a small live picture for the page, and a video per trial.

    uv run scripts/task_monitor.py cameras --head zed2

A program of its own, so nothing here can delay the recorder or the monitor. The console
starts it and writes ``start NAME`` and ``stop`` to its input; the live pictures and the
status go through files in memory (PREVIEWS). The serial numbers and the kind of head camera
are [hommi]'s in config.toml, because these are the policy's cameras.

A video has a constant frame rate, a camera does not quite: the time of every frame, on the
clock of the other streams, is in the CSV file next to it.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

NAMES = ("head", "left_wrist", "right_wrist")
KINDS = ("realsense", "zed2", "fake")
PREVIEWS = Path("/dev/shm" if Path("/dev/shm").is_dir() else "/tmp") / f"g7-cameras-{os.getuid()}"
PREVIEW_HZ, PREVIEW_WIDTH, PREVIEW_QUALITY = 10.0, 480, 75
RETRY_S = 3.0
SILENT_S = 1.0
WAITING = 90  # frames the encoder may be behind before some are dropped


class Camera(Protocol):
    def read(self) -> tuple[np.ndarray, float | None]:
        """The next BGR image, and when the camera says it took it [s], if it does."""

    def close(self) -> None: ...


class RealSense:
    """Colour of a D435i."""

    def __init__(self, serial: str, size: tuple[int, int], fps: int) -> None:
        import pyrealsense2 as rs

        if not serial:
            raise ValueError("no serial number in [hommi] of config.toml")
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, *size, rs.format.bgr8, fps)
        self._pipeline = rs.pipeline()
        self._pipeline.start(config)
        self._computer_clock = rs.timestamp_domain.global_time

    def read(self) -> tuple[np.ndarray, float | None]:
        frame = self._pipeline.wait_for_frames(1000).get_color_frame()
        if not frame:
            raise RuntimeError("a frame without colour")
        # Global time is the camera's clock fitted to this computer's.
        known = frame.get_frame_timestamp_domain() == self._computer_clock
        return np.asanyarray(
            frame.get_data()
        ).copy(), frame.get_timestamp() / 1e3 if known else None

    def close(self) -> None:
        self._pipeline.stop()


class Zed2:
    """The left eye of a ZED 2, rectified as the policy's head camera is (zed_camera.py)."""

    def __init__(self, fps: int) -> None:
        from g7_openarm_hommi import zed_camera

        self._rectify = zed_camera.Rectifier(zed_camera.load_zed_conf(), zed_camera.STEREO_SIZE)
        node, (width, height) = zed_camera.find_zed2(), zed_camera.CAPTURE_SIZE
        self._capture = cv2.VideoCapture(node, cv2.CAP_V4L2)
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, 2 * width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._capture.set(cv2.CAP_PROP_FPS, fps)
        ok, frame = self._capture.read()
        if not ok or frame.shape[:2] != (height, 2 * width):
            self._capture.release()
            raise RuntimeError(f"{node} does not send both eyes at {2 * width} x {height}")

    def read(self) -> tuple[np.ndarray, float | None]:
        ok, frame = self._capture.read()
        if not ok:
            raise RuntimeError("no frame")
        half = frame.shape[1] // 2
        return self._rectify(frame[:, :half], frame[:, half:])[0], None

    def close(self) -> None:
        self._capture.release()


class Fake:
    """A moving test picture that says it is one."""

    def __init__(self, name: str, size: tuple[int, int], fps: int) -> None:
        self._name, self._size, self._period = name, size, 1.0 / fps
        self._due = time.monotonic()
        w, h = size
        x, y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
        shade = {"head": (90, 70, 50), "left_wrist": (120, 80, 30), "right_wrist": (40, 80, 130)}
        base = np.array(shade[name], float)
        self._back = (base * (0.5 + 0.5 * x[..., None]) + 60 * y[..., None]).astype(np.uint8)

    def read(self) -> tuple[np.ndarray, float | None]:
        self._due = max(self._due + self._period, time.monotonic())
        time.sleep(max(self._due - time.monotonic(), 0.0))
        now, (w, h) = time.time(), self._size
        image = self._back.copy()
        at = (int(w * (0.5 + 0.35 * np.sin(now))), int(h * (0.55 + 0.2 * np.cos(1.7 * now))))
        cv2.circle(image, at, h // 10, (225, 225, 225), -1, cv2.LINE_AA)
        for text, line in ((f"TEST PICTURE  {self._name}", 1), (f"{now % 1000:.2f}", 2)):
            place = (w // 40, line * h // 12)
            cv2.putText(image, text, place, 0, h / 700, (255, 255, 255), 1, cv2.LINE_AA)
        return image, now

    def close(self) -> None:
        pass


def _encoder(path: Path, size: tuple[int, int], fps: int) -> Callable[[np.ndarray | None], None]:
    """Takes BGR frames, and None at the end. H.264 where ffmpeg is there, else MPEG-4."""
    if ffmpeg := shutil.which("ffmpeg"):
        form = f"-f rawvideo -pix_fmt bgr24 -s {size[0]}x{size[1]} -r {fps} -i -".split()
        # A key frame a second: training reads single frames, not whole videos.
        code = f"-c:v libx264 -preset veryfast -crf 18 -g {fps} -pix_fmt yuv420p -threads 2".split()
        process = subprocess.Popen(
            [ffmpeg, "-loglevel", "error", "-y", *form, "-an", *code, str(path)],
            stdin=subprocess.PIPE,
            start_new_session=True,
        )
        assert process.stdin
        pipe = process.stdin

        def feed(frame: np.ndarray | None) -> None:
            if frame is not None:
                pipe.write(frame.tobytes())
                return
            pipe.close()
            if process.wait(30):
                raise RuntimeError(f"ffmpeg failed with code {process.returncode}")

        return feed
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {path}")

    def write(frame: np.ndarray | None) -> None:
        if frame is None:
            writer.release()
        else:
            writer.write(frame)

    return write


class Video:
    """One trial of one camera, written by its own thread."""

    def __init__(self, path: Path, size: tuple[int, int], fps: int) -> None:
        self.path, self.frames, self.dropped, self.error = path, 0, 0, ""
        self.start: float | None = None  # when the first frame arrived
        self.gap, self._newest = 0.0, time.time()  # s, the longest time without a picture
        self._queue: queue.Queue[tuple[np.ndarray, float, float | None] | None]
        self._queue = queue.Queue(WAITING)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._write, args=(size, fps), daemon=True)
        self._thread.start()

    def add(self, image: np.ndarray, arrived: float, taken: float | None) -> None:
        self._waited(arrived)
        try:
            self._queue.put_nowait((image, arrived, taken))
            self.start = self.start or arrived
        except queue.Full:
            self.dropped += 1

    def _waited(self, now: float) -> None:
        self.gap, self._newest = max(self.gap, now - self._newest), now

    def _write(self, size: tuple[int, int], fps: int) -> None:
        try:
            feed = _encoder(self.path, size, fps)
            with self.path.with_suffix(".csv").open("w") as times:
                times.write("frame,arrived_s,taken_s\n")
                while item := self._queue.get():
                    image, arrived, taken = item
                    feed(image)
                    said = "" if taken is None else f"{taken:.6f}"
                    times.write(f"{self.frames},{arrived:.6f},{said}\n")
                    self.frames += 1
            feed(None)
        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
            self.error = str(e) or type(e).__name__
            while self._queue.get():  # nothing may wait for a video that failed
                pass

    def finish(self) -> dict[str, Any]:
        self._waited(time.time())
        self._queue.put(None)
        self._thread.join(40.0)
        return {
            "frames": self.frames,
            "dropped": self.dropped,
            "start": self.start,
            "error": self.error,
            "gap": round(self.gap, 1),
        }


class Station:
    """One camera: opened, and opened again when it fails, its newest picture on show."""

    def __init__(self, name: str, kind: str, open_: Callable[[], Camera], fps: int) -> None:
        self.name, self.kind, self._open, self._fps = name, kind, open_, fps
        self._lock = threading.Lock()
        self._newest: np.ndarray | None = None
        self._arrivals: deque[float] = deque(maxlen=2 * fps)
        self._error = ""
        self._video: Video | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            camera: Camera | None = None
            try:
                camera = self._open()
                while not self._stop.is_set():
                    image, taken = camera.read()
                    now = time.time()
                    with self._lock:
                        self._newest, self._error = image, ""
                        self._arrivals.append(now)
                        if self._video:
                            self._video.add(image, now, taken)
            except Exception as e:  # a camera that is unplugged must not end the others
                with self._lock:
                    self._error = str(e).strip().splitlines()[0][:200] if str(e) else repr(e)
                    self._newest = None
                    self._arrivals.clear()
            finally:
                if camera:
                    with contextlib.suppress(Exception):
                        camera.close()
            self._stop.wait(RETRY_S)

    def preview(self) -> bytes | None:
        with self._lock:
            image = self._newest
        if image is None:
            return None
        h, w = image.shape[:2]
        small = cv2.resize(
            image, (PREVIEW_WIDTH, round(h * PREVIEW_WIDTH / w)), interpolation=cv2.INTER_AREA
        )
        ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_QUALITY])
        return data.tobytes() if ok else None

    def status(self) -> dict[str, Any]:
        with self._lock:
            now, times = time.time(), list(self._arrivals)
            size = None if self._newest is None else list(self._newest.shape[1::-1])
            error = self._error
            video = self._video
        late = not times or times[-1] < now - SILENT_S
        recent = [t for t in times if t > now - 1.0]
        return {
            "kind": self.kind,
            "state": "error" if error else "opening" if late else "ok",
            "error": error,
            "fps": len(recent),
            "size": size,
            "recording": video.frames if video else None,
        }

    def start(self, folder: Path) -> str:
        """Begins a video; what is wrong instead, where there is no picture to record."""
        with self._lock:
            if self._newest is None:
                return self._error or "no picture yet"
            h, w = self._newest.shape[:2]
            self._video = Video(folder / f"{self.name}.mp4", (w, h), self._fps)
        return ""

    def finish(self) -> dict[str, Any] | None:
        with self._lock:
            video, self._video = self._video, None
        return video.finish() if video else None

    def close(self) -> None:
        self._stop.set()
        self._thread.join(3.0)


def _store(path: Path, data: bytes) -> None:
    """Whole or not at all: the console reads while this writes."""
    partial = path.with_name(f".{path.name}.partial")
    partial.write_bytes(data)
    partial.replace(path)


class Cameras:
    def __init__(self, stations: list[Station], out: Path, previews: Path = PREVIEWS) -> None:
        self.stations, self._out, self._previews = stations, out, previews
        self._trial: str | None = None
        self._last: dict[str, Any] | None = None
        self._missing: dict[str, str] = {}  # cameras without a picture as the trial began
        previews.mkdir(mode=0o700, parents=True, exist_ok=True)
        if previews.stat().st_uid != os.getuid():
            raise SystemExit(f"{previews} belongs to somebody else")
        for old in previews.glob("*.jpg"):
            old.unlink()

    def start(self, trial: str) -> None:
        if not re.fullmatch(r"[\w-]{1,80}", trial):
            raise ValueError(f"not a name for a recording: {trial!r}")
        self.stop()
        self._trial, folder, self._missing = trial, self._out / trial, {}
        for station in self.stations:
            if problem := station.start(folder):
                self._missing[station.name] = problem
                print(f"{station.name}: not recorded, {problem}")
        print(f"recording {folder}")

    def stop(self) -> None:
        if self._trial is None:
            return
        trial, self._trial = self._trial, None
        done = {s.name: v for s in self.stations if (v := s.finish())}
        self._last = {"trial": trial, "videos": done, "missing": self._missing}
        for name, video in done.items():
            more = f", {video['dropped']} dropped" if video["dropped"] else ""
            print(f"{trial} {name}: {video['frames']} frames{more} {video['error']}")
        self.report()

    def report(self) -> None:
        cameras = {station.name: station.status() for station in self.stations}
        status = {"updated": time.time(), "cameras": cameras, "trial": self._trial}
        _store(self._previews / "status.json", json.dumps(status | {"last": self._last}).encode())

    def show(self) -> None:
        for station in self.stations:
            path = self._previews / f"{station.name}.jpg"
            if data := station.preview():
                _store(path, data)
            else:
                path.unlink(missing_ok=True)

    def run(self, lines: queue.Queue[str | None]) -> None:
        """Until the input ends."""
        due = told = time.monotonic()
        while True:
            with contextlib.suppress(queue.Empty):
                line = lines.get(timeout=max(due - time.monotonic(), 0.0))
                if line is None:
                    return
                word, _, trial = line.partition(" ")
                if word == "start":
                    try:
                        self.start(trial)
                    except ValueError as e:
                        print(e)
                elif word == "stop":
                    self.stop()
                continue
            self.show()
            now = time.monotonic()
            due = max(due + 1.0 / PREVIEW_HZ, now)
            if now >= told:
                self.report()
                told = now + 0.5

    def close(self) -> None:
        self.stop()
        for station in self.stations:
            station.close()
        for path in self._previews.glob("*"):
            path.unlink(missing_ok=True)


def read_status(previews: Path = PREVIEWS) -> dict[str, Any] | None:
    """What the camera program does, None when none is running."""
    try:
        status = json.loads((previews / "status.json").read_text())
    except (OSError, ValueError):
        return None
    # Finishing the videos of a long trial takes a moment, during which it does not report.
    return status if time.time() - status.get("updated", 0.0) < 10.0 else None


def stations(
    head: str, size: tuple[int, int], fps: int, hommi: Mapping[str, Any], fake: bool = False
) -> list[Station]:
    def opener(name: str, kind: str) -> Callable[[], Camera]:
        if kind == "fake":
            return lambda: Fake(name, size, fps)
        if kind == "zed2":
            return lambda: Zed2(fps)
        serial = str(hommi.get(f"{name}_camera_serial", ""))
        return lambda: RealSense(serial, size, fps)

    kinds = dict.fromkeys(NAMES, "realsense") | {"head": head}
    if fake:
        kinds = dict.fromkeys(NAMES, "fake")
    return [Station(name, kind, opener(name, kind), fps) for name, kind in kinds.items()]


def hommi_section(path: Path = Path("config.toml")) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f).get("hommi", {})


def read_input() -> queue.Queue[str | None]:
    lines: queue.Queue[str | None] = queue.Queue()

    def read() -> None:
        for line in sys.stdin:
            lines.put(line.strip())
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    return lines
