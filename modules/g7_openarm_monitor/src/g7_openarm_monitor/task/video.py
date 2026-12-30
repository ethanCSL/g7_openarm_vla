"""Packing the pictures of one camera into one video per trial.

H.264 with ffmpeg where it is installed, else with GStreamer, which Thor has: there the graphics
card does the work. A video has a constant frame rate, a camera does not quite: the time of
every frame is in the CSV file next to it.
"""

from __future__ import annotations

import functools
import queue
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from g7_openarm_config.cameras import COMPRESSION

# Frames the encoder may be behind before some are dropped: Thor's graphics card takes 1.1 s to
# begin a video, and three begin together.
WAITING = 300
TRY_S = 20.0  # a graphics card that sleeps takes a while
# Best first; {fps} makes a key frame a second: training reads single frames, not whole videos.
# {nv} and {x264} look about the same, compared on a D435i's pictures.
GSTREAMER = (
    "nvh264enc rc-mode=constqp qp-const={nv} gop-size={fps}",
    "x264enc pass=qual quantizer={x264} speed-preset=veryfast key-int-max={fps} threads=2",
)
CLOCK_COLUMN = "clock_ahead_s"


def _settings(fps: int, compression: int) -> dict[str, int]:
    return {"fps": fps, "nv": compression, "x264": max(compression - 9, 1)}


def _gstreamer(
    element: str, path: Path, size: tuple[int, int], fps: int, compression: int = COMPRESSION
) -> list[str]:
    settings = _settings(fps, compression)
    form = f"format=bgr width={size[0]} height={size[1]} framerate={fps}/1"
    kind = "I420" if element.startswith("x264enc") else "NV12"
    return [
        *f"gst-launch-1.0 -q fdsrc fd=0 ! rawvideoparse {form} ! videoconvert".split(),
        *f"! video/x-raw,format={kind} ! {element.format(**settings)}".split(),
        *["!", "video/x-h264,profile=high", "!", "h264parse", "!", "mp4mux", "!", "filesink"],
        f"location={path}",
    ]


def _ffmpeg(path: Path, size: tuple[int, int], fps: int, compression: int) -> list[str]:
    crf = _settings(fps, compression)["x264"]
    form = f"-f rawvideo -pix_fmt bgr24 -s {size[0]}x{size[1]} -r {fps} -i -".split()
    code = f"-c:v libx264 -preset veryfast -crf {crf} -g {fps} -pix_fmt yuv420p -threads 2".split()
    return ["ffmpeg", "-loglevel", "error", "-y", *form, "-an", *code, str(path)]


@functools.cache
def packer() -> str:
    """What packs the videos on this computer: ffmpeg, a GStreamer element, or mp4v."""
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    if shutil.which("gst-launch-1.0"):
        for element in GSTREAMER:
            # An element that is installed may still not run, or not know one of the settings.
            command = _gstreamer(element, Path("/dev/null"), (640, 480), 30)
            command = [*command[:-2], "fakesink"]
            pictures = bytes(640 * 480 * 3 * 5)
            try:
                done = subprocess.run(command, input=pictures, capture_output=True, timeout=TRY_S)
            except (OSError, subprocess.SubprocessError):
                continue
            if done.returncode == 0:
                return element
    return "mp4v"


def encoder(
    path: Path, size: tuple[int, int], fps: int, compression: int = COMPRESSION
) -> Callable[[np.ndarray | None], None]:
    """Takes BGR frames, and None at the end."""
    kind = packer()
    if kind == "mp4v":
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise RuntimeError(f"cannot write {path}")

        def write(frame: np.ndarray | None) -> None:
            if frame is None:
                writer.release()
            else:
                writer.write(frame)

        return write

    if kind == "ffmpeg":
        command = _ffmpeg(path, size, fps, compression)
    else:
        command = _gstreamer(kind, path, size, fps, compression)
    process = subprocess.Popen(command, stdin=subprocess.PIPE, start_new_session=True)
    assert process.stdin
    pipe = process.stdin

    def feed(frame: np.ndarray | None) -> None:
        if frame is not None:
            pipe.write(frame.tobytes())
            return
        pipe.close()
        if process.wait(30):
            raise RuntimeError(f"{command[0]} failed with code {process.returncode}")

    return feed


class Video:
    """One trial of one camera, written by its own thread."""

    def __init__(
        self,
        path: Path,
        size: tuple[int, int],
        fps: int,
        ahead: Callable[[], float] = lambda: 0.0,
        compression: int = COMPRESSION,
    ) -> None:
        """``ahead``: how far this computer's clock is ahead [s] of the one that records the arms
        and OptiTrack. The times that are written are that computer's. ``compression``: see
        cameras.yaml."""
        self.path, self.frames, self.dropped, self.error = path, 0, 0, ""
        self.start: float | None = None  # when the first frame arrived, on the other clock
        self.gap, self._newest = 0.0, time.time()  # s, the longest time without a picture
        self._ahead = ahead
        self._queue: queue.Queue[tuple[np.ndarray, float, float | None, float] | None]
        self._queue = queue.Queue(WAITING)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(
            target=self._write, args=(size, fps, compression), daemon=True
        )
        self._thread.start()

    def add(self, image: np.ndarray, arrived: float, taken: float | None) -> None:
        self._waited(arrived)
        ahead = self._ahead()
        try:
            self._queue.put_nowait((image, arrived, taken, ahead))
            self.start = self.start or arrived - ahead
        except queue.Full:
            self.dropped += 1

    def _waited(self, now: float) -> None:
        self.gap, self._newest = max(self.gap, now - self._newest), now

    def _write(self, size: tuple[int, int], fps: int, compression: int) -> None:
        try:
            feed = encoder(self.path, size, fps, compression)
            with self.path.with_suffix(".csv").open("w") as times:
                times.write(f"frame,arrived_s,taken_s,{CLOCK_COLUMN}\n")
                while item := self._queue.get():
                    image, arrived, taken, ahead = item
                    feed(image)
                    said = "" if taken is None else f"{taken - ahead:.6f}"
                    times.write(f"{self.frames},{arrived - ahead:.6f},{said},{ahead:.6f}\n")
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
