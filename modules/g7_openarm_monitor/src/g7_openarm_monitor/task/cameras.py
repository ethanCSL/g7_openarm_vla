"""The three cameras: a small live picture for the page, and a video per trial.

    uv run scripts/task_monitor.py cameras

A program of its own, so nothing here can delay the recorder or the monitor. The console
starts it and writes ``start NAME`` and ``stop`` to its input; the live pictures and the
status go through files in memory (PREVIEWS). Pictures are only made while somebody looks at
them, see picture(); the videos do not depend on it. cameras.yaml says which camera is where.
Cameras that are plugged into another computer: remote_cameras.py.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import re
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from g7_openarm_config import cameras as layout
from g7_openarm_config import load_config_file

from .video import Video

NAMES = layout.PLACES
# Cameras that have no place yet, on show while somebody chooses.
SPARES = tuple(f"spare_{i}" for i in range(1, 5))
LOOKING_S = 15.0  # after the page has asked for the last time
PREVIEWS = Path("/dev/shm" if Path("/dev/shm").is_dir() else "/tmp") / f"g7-cameras-{os.getuid()}"
PREVIEW_HZ, PREVIEW_WIDTH, PREVIEW_QUALITY = 10.0, 480, 75
WATCHED_S = 2.0  # after a picture has been asked for the last time
RETRY_S = 3.0
SILENT_S = 1.0


TURNS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def upright(image: np.ndarray, rotate: int) -> np.ndarray:
    """A copy, turned clockwise by ``rotate`` degrees."""
    return cv2.rotate(image, TURNS[rotate]) if rotate else image.copy()


class Camera(Protocol):
    where: dict[str, str]  # its USB port, its serial number, and what is odd about them

    def read(self) -> tuple[np.ndarray, float | None]:
        """The next BGR image, and when the camera says it took it [s], if it does."""

    def close(self) -> None: ...


class RealSense:
    """Colour of a D435i, upright as cameras.yaml says."""

    def __init__(
        self, serial: str, size: tuple[int, int], fps: int, rotate: int | None = None
    ) -> None:
        import pyrealsense2 as rs

        if not serial:
            where = layout.load().address
            there = "" if layout.is_here(where) else f", the cameras are on {where}"
            raise ValueError(f"not plugged in here, see {layout.CAMERAS_FILENAME}{there}")
        self.where = {"serial": serial}
        self._rotate = layout.rotation(serial) if rotate is None else rotate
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
        image = upright(np.asanyarray(frame.get_data()), self._rotate)
        return image, frame.get_timestamp() / 1e3 if known else None

    def close(self) -> None:
        self._pipeline.stop()


class Zed2:
    """The left eye of a ZED 2, rectified as the policy's head camera is (zed_camera.py)."""

    def __init__(self, fps: int, rotate: int | None = None) -> None:
        from g7_openarm_hommi import zed_camera

        self.where: dict[str, str] = {}
        self._rotate = layout.rotation() if rotate is None else rotate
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
        return upright(self._rectify(frame[:, :half], frame[:, half:])[0], self._rotate), None

    def close(self) -> None:
        self._capture.release()


class Fake:
    """A moving test picture that says it is one."""

    def __init__(self, name: str, size: tuple[int, int], fps: int) -> None:
        self._name, self._size, self._period = name, size, 1.0 / fps
        self.where: dict[str, str] = {}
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


class Station:
    """One camera: opened, and opened again when it fails, its newest picture on show."""

    def __init__(
        self,
        name: str,
        kind: str,
        open_: Callable[[], Camera],
        fps: int,
        ahead: Callable[[], float] = lambda: 0.0,
        compression: int = layout.COMPRESSION,
    ) -> None:
        """``ahead`` and ``compression``: see Video."""
        self.name, self.kind, self._open, self._fps = name, kind, open_, fps
        self._ahead, self._where = ahead, dict[str, str]()
        self._compression = compression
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
                self._where = camera.where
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
            **self._where,
        }

    def start(self, folder: Path) -> str:
        """Begins a video; what is wrong instead, where there is no picture to record."""
        with self._lock:
            if self._newest is None:
                return self._error or "no picture yet"
            h, w = self._newest.shape[:2]
            path = folder / f"{self.name}.mp4"
            self._video = Video(path, (w, h), self._fps, self._ahead, self._compression)
        return ""

    def finish(self) -> dict[str, Any] | None:
        with self._lock:
            video, self._video = self._video, None
        return video.finish() if video else None

    def is_at(self, camera: layout.Plugged) -> bool:
        """Whether this is the camera whose picture it shows."""
        where = self._where
        if camera.serial and where.get("serial"):
            return camera.serial == where["serial"]
        return bool(camera.port) and camera.port == where.get("port")

    def end(self) -> None:
        self._stop.set()

    def close(self) -> None:
        self.end()
        self._thread.join(3.0)


def close(stations: list[Station], previews: Path) -> None:
    """All at once, and their pictures are gone."""
    for station in stations:
        station.end()
    for station in stations:
        station.close()
        (previews / f"{station.name}.jpg").unlink(missing_ok=True)


def store(path: Path, data: bytes) -> None:
    """Whole or not at all: the console reads while this writes."""
    partial = path.with_name(f".{path.name}.partial")
    partial.write_bytes(data)
    partial.replace(path)


def picture(name: str, previews: Path = PREVIEWS) -> bytes | None:
    """The newest one. Asking for it is also what makes the next ones come."""
    if name not in NAMES and name not in SPARES:
        return None
    with contextlib.suppress(OSError):
        (previews / "watched").touch()
        return (previews / f"{name}.jpg").read_bytes()
    return None


def watched(previews: Path) -> bool:
    """Whether somebody looks at the pictures. If not, there are none: a picture that is still
    here when somebody looks again would be an old one."""
    with contextlib.suppress(OSError):
        if time.time() - (previews / "watched").stat().st_mtime < WATCHED_S:
            return True
    for path in previews.glob("*.jpg"):
        path.unlink(missing_ok=True)
    return False


class Cameras:
    def __init__(
        self,
        stations: list[Station],
        out: Path,
        previews: Path = PREVIEWS,
        placed: Placed | None = None,
        finished: Callable[[Path, dict[str, Any]], None] = lambda folder, last: None,
    ) -> None:
        """``placed``: where the stations come from, asked again and again. ``finished``: called
        with the folder of every trial and what became of its videos."""
        self.stations, self._out, self._previews = stations, out, previews
        self._placed, self._finished = placed, finished
        self._trial: str | None = None
        self._last: dict[str, Any] | None = None
        self._missing: dict[str, str] = {}  # cameras without a picture as the trial began
        self._spares: dict[str, tuple[layout.Plugged, Station]] = {}
        self._plugged: list[layout.Plugged] | None = None  # None: nobody chooses
        self._looked, self._asking, self._wrong = -math.inf, False, ""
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
        self._show_spares()  # none while recording

    def stop(self) -> None:
        if self._trial is None:
            return
        trial, self._trial = self._trial, None
        done = {s.name: v for s in self.stations if (v := s.finish())}
        self._last = {"trial": trial, "videos": done, "missing": self._missing}
        if done:
            self._finished(self._out / trial, self._last)
        for name, video in done.items():
            more = f", {video['dropped']} dropped" if video["dropped"] else ""
            print(f"{trial} {name}: {video['frames']} frames{more} {video['error']}")
        self.report()

    def report(self) -> None:
        cameras = {station.name: station.status() for station in self.stations}
        status = {"updated": time.time(), "cameras": cameras, "trial": self._trial}
        status |= {"last": self._last, "problem": self._placed.problem if self._placed else ""}
        status |= {"spares": {name: s.status() for name, (_, s) in self._spares.items()}}
        status |= {"setup": self._setup()}
        store(self._previews / "status.json", json.dumps(status).encode())

    def _look_again(self) -> None:
        """At cameras.yaml: a camera may have got another place."""
        if self._placed is None or self._trial is not None:
            return
        if (make := self._placed.changed()) is not None:
            # These first: a camera can be open only once, and may be going to another place.
            close([*self.stations, *(s for _, s in self._spares.values())], self._previews)
            self._spares.clear()
            self.stations = make()

    # ------------------------------------------------- choosing which one is where

    def look(self) -> None:
        """Somebody chooses: tell what is plugged in, and show also the cameras without a place."""
        if self._placed is None or self._trial is not None:
            return
        self._looked = time.monotonic()
        if self._asking:
            return
        self._asking = True

        def ask() -> None:
            try:
                self._plugged = layout.plugged()
            except RuntimeError as e:  # librealsense's own
                self._wrong = str(e)
            finally:
                self._asking = False

        threading.Thread(target=ask, daemon=True).start()

    def choose(self, asked: Any) -> None:
        """A choice of the page, see layout.choice."""
        if self._placed is None or self._trial is not None:
            return
        try:
            self._placed.choose(asked)
            self._wrong = ""
        except (OSError, ValueError) as e:
            self._wrong = str(e)
        self._look_again()

    def _place_of(self, camera: layout.Plugged) -> str | None:
        assert self._placed and self._plugged is not None
        for place in self._placed.layout.places.values():
            with contextlib.suppress(layout.CameraError):
                if layout.choose(place, self._plugged) == camera:
                    return place.name
        return None

    def _show_spares(self) -> None:
        if self._trial is not None or time.monotonic() - self._looked > LOOKING_S:
            self._plugged = None
        spare = [c for c in self._plugged or [] if self._place_of(c) is None]
        gone = [name for name, (camera, _) in self._spares.items() if camera not in spare]
        close([self._spares.pop(name)[1] for name in gone], self._previews)
        shown = [camera for camera, _ in self._spares.values()]
        free = [name for name in SPARES if name not in self._spares]
        for name, camera in zip(free, (c for c in spare if c not in shown), strict=False):
            assert self._placed
            self._spares[name] = camera, self._placed.spare(name, camera)

    def _setup(self) -> dict[str, Any] | None:
        """For the page. None where the pictures do not come from cameras.yaml."""
        if self._placed is None:
            return None
        said, listed = self._placed.layout, None
        if self._plugged is not None:
            shown = {name: station for name, (_, station) in self._spares.items()}
            shown |= {station.name: station for station in self.stations}
            listed = [
                asdict(camera)
                | {
                    "place": self._place_of(camera),
                    "picture": next((n for n, s in shown.items() if s.is_at(camera)), None),
                }
                for camera in self._plugged
            ]
        return {
            "places": {name: asdict(place) for name, place in said.places.items()},
            "compression": said.compression,
            "local": said.local,
            "plugged": listed,
            "error": self._wrong,
        }

    # --------------------------------------------------------------------- pictures

    def show(self) -> None:
        if not watched(self._previews):
            return
        for station in [*self.stations, *(s for _, s in self._spares.values())]:
            path = self._previews / f"{station.name}.jpg"
            if data := station.preview():
                store(path, data)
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
                elif word == "look":
                    self.look()
                elif word == "layout":
                    with contextlib.suppress(json.JSONDecodeError):
                        self.choose(json.loads(trial))
                continue
            self.show()
            now = time.monotonic()
            due = max(due + 1.0 / PREVIEW_HZ, now)
            if now >= told:
                self._look_again()
                self._show_spares()
                self.report()
                told = now + 0.5

    def close(self) -> None:
        self.stop()
        close([*self.stations, *(s for _, s in self._spares.values())], self._previews)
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


def _open(place: layout.Place, size: tuple[int, int], fps: int) -> Camera:
    """The camera that is there now: it may have been changed, or put into another port."""
    found = layout.choose(place, layout.plugged())
    camera = (
        Zed2(fps, place.rotate)
        if place.kind == "zed2"
        else RealSense(found.serial, size, fps, place.rotate)
    )
    note = layout.remark(place, found)
    camera.where = {"port": found.port, "serial": found.serial, "note": note}
    return camera


class Placed:
    """The stations that cameras.yaml describes, and new ones when somebody has changed it."""

    def __init__(
        self,
        path: Path,
        size: tuple[int, int],
        fps: int,
        ahead: Callable[[], float] = lambda: 0.0,
    ) -> None:
        self._path, self._size, self._fps, self._ahead = path, size, fps, ahead
        self._seen: list[tuple[int, int]] | None = None
        self.layout = layout.Layout("", {})
        self.problem = ""

    def choose(self, asked: Any) -> None:
        layout.choose_places(self._path, asked)

    def spare(self, name: str, camera: layout.Plugged) -> Station:
        """Shows a camera that has no place, as it is mounted."""
        place = layout.Place(name, camera.kind, camera.port, camera.serial)
        opener = partial(_open, place, self._size, self._fps)
        return Station(name, camera.kind, opener, self._fps)

    def stations(self) -> list[Station] | None:
        """None while the files are as they were, or cannot be read."""
        make = self.changed()
        return make and make()

    def changed(self) -> Callable[[], list[Station]] | None:
        """Opens what they say now, where that is something new."""
        now = []
        for path in (self._path, self._path.with_name(layout.LOCAL_FILENAME)):
            try:
                stat = path.stat()
                now.append((stat.st_mtime_ns, stat.st_size))
            except OSError:
                now.append((0, 0))
        if now == self._seen:
            return None
        self._seen = now
        try:
            said = layout.read(self._path)
        except (OSError, ValueError) as e:
            self.problem = str(e)
            return None
        self.layout = said
        self.problem = "" if said.places else f"no camera in {self._path.name}"

        def opener(place: layout.Place) -> Callable[[], Camera]:
            return lambda: _open(place, self._size, self._fps)

        return lambda: [
            Station(p.name, p.kind, opener(p), self._fps, self._ahead, said.compression)
            for p in said.places.values()
        ]


def fakes(
    size: tuple[int, int], fps: int, ahead: Callable[[], float] = lambda: 0.0
) -> list[Station]:
    def opener(name: str) -> Callable[[], Camera]:
        return lambda: Fake(name, size, fps)

    return [Station(name, "fake", opener(name), fps, ahead) for name in NAMES]


def hommi_section() -> dict[str, Any]:
    """[hommi] of config.toml with what cameras.yaml says, for programs that open the cameras by
    their serial numbers (the policy): ``head_camera`` and ``<place>_camera_serial``."""
    places = layout.load()
    section = dict(load_config_file().get("hommi", {})) | {"head_camera": places.head}
    for name in NAMES:
        with contextlib.suppress(layout.CameraError):
            section[f"{name}_camera_serial"] = layout.serial_of(name, places)
    return section


def read_input() -> queue.Queue[str | None]:
    lines: queue.Queue[str | None] = queue.Queue()

    def read() -> None:
        for line in sys.stdin:
            lines.put(line.strip())
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    return lines
