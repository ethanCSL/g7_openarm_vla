"""Stands in for the D435i library: a test picture per serial number of lab.toml."""

from __future__ import annotations

import enum
import time

import numpy as np

from g7_openarm_monitor.task.cameras import NAMES, Fake
from g7_openarm_rehearsal.lab import CAMERA_PORTS, Faults, load

stream = enum.Enum("stream", "color depth")
format = enum.Enum("format", "bgr8 z16")
timestamp_domain = enum.Enum("timestamp_domain", "hardware_clock system_time global_time")
camera_info = enum.Enum(
    "camera_info", "name serial_number asic_serial_number physical_port usb_type_descriptor"
)


def _plugged() -> list[str]:
    return [s for s in load().cameras if s not in Faults().of("camera")]


class config:
    def __init__(self) -> None:
        self.serial, self.size, self.fps = "", (640, 480), 30

    def enable_device(self, serial: str) -> None:
        self.serial = serial

    def enable_stream(self, kind: stream, width: int, height: int, form: format, fps: int) -> None:
        self.size, self.fps = (width, height), fps


class _Frame:
    def __init__(self, image: np.ndarray, taken: float) -> None:
        self._image, self._taken = image, taken

    def get_color_frame(self) -> _Frame:
        return self

    def get_data(self) -> np.ndarray:
        return self._image

    def get_timestamp(self) -> float:
        return self._taken * 1e3

    def get_frame_timestamp_domain(self) -> timestamp_domain:
        return timestamp_domain.global_time


class pipeline:
    def start(self, wanted: config) -> None:
        if wanted.serial not in _plugged():
            raise RuntimeError("No device connected")
        name = NAMES[load().cameras.index(wanted.serial)]
        self._camera = Fake(name, wanted.size, wanted.fps)
        self._serial, self._faults = wanted.serial, Faults()

    def wait_for_frames(self, timeout_ms: int = 5000) -> _Frame:
        if self._serial in self._faults.of("camera"):
            time.sleep(timeout_ms / 1e3)
            raise RuntimeError(f"Frame didn't arrive within {timeout_ms}")
        image, taken = self._camera.read()
        assert taken is not None
        return _Frame(image, taken - 0.02)

    def stop(self) -> None: ...


class _Device:
    def __init__(self, serial: str) -> None:
        port = CAMERA_PORTS[load().cameras.index(serial)]
        self._info = {
            camera_info.name: "Intel RealSense D435I (pretended)",
            camera_info.serial_number: serial,
            camera_info.asic_serial_number: f"9{serial}",
            camera_info.physical_port: f"/sys/devices/x/usb{port[0]}/{port}/{port}:1.0/video0",
            camera_info.usb_type_descriptor: "3.2",
        }

    def get_info(self, what: camera_info) -> str:
        return self._info[what]

    def supports(self, what: camera_info) -> bool:
        return what in self._info


class context:
    def query_devices(self) -> list[_Device]:
        return [_Device(serial) for serial in _plugged()]

    @property
    def devices(self) -> list[_Device]:
        return self.query_devices()
