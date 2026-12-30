"""Stands in for the Xsens library: the calls of g7_openarm_hardware.imu, answered with the
heading of the pretended base (wheels.py). While the fault "imu" is on there is no IMU."""

from __future__ import annotations

import math
import threading
import time
from types import SimpleNamespace

from g7_openarm_rehearsal.lab import Faults
from g7_openarm_rehearsal.wheels import WHEELS

Acceleration, RateOfTurn, Quaternion = "acceleration", "rate of turn", "quaternion"
_faults = Faults()


class XsOutputConfiguration:
    def __init__(self, what: str, hz: int) -> None:
        self.what, self.hz = what, hz


class XsCallback:
    def onLiveDataAvailable(self, dev, packet) -> None: ...


class _Id:
    def is_mti(self) -> bool:
        return True

    def is_mtig(self) -> bool:
        return False


class _Port:
    def device_id(self) -> _Id:
        return _Id()

    def port_name(self) -> str:
        return "/dev/pretended-mti"

    def baud_rate(self) -> int:
        return 921600


def baud_rate_to_numeric(rate: int) -> int:
    return rate


class XsScanner:
    @staticmethod
    def scan_ports() -> list[_Port]:
        return [] if _faults.on("imu") else [_Port()]


class _Packet:
    def __init__(self) -> None:
        with WHEELS.lock:
            self._yaw, self._rate = float(WHEELS.pose[2]), float(WHEELS.twist[2])

    def orientation_quaternion(self) -> SimpleNamespace:
        half = self._yaw / 2
        return SimpleNamespace(w=math.cos(half), x=0.0, y=0.0, z=math.sin(half))

    def orientation_euler(self) -> SimpleNamespace:
        return SimpleNamespace(roll=0.0, pitch=0.0, yaw=math.degrees(self._yaw))

    def calibrated_acc(self) -> tuple[float, float, float]:
        return 0.0, 0.0, 9.81

    def calibrated_gyr(self) -> tuple[float, float, float]:
        return 0.0, 0.0, self._rate


class _Device:
    def __init__(self) -> None:
        self._callbacks: list[XsCallback] = []
        self._hz, self._over = 100, threading.Event()

    def last_result_text(self) -> str:
        return "ok"

    def goto_config(self) -> bool:
        return True

    def read_emts_and_device_configuration(self) -> bool:
        return True

    def set_output_configuration(self, outputs: list[XsOutputConfiguration]) -> bool:
        self._hz = outputs[0].hz
        return True

    def goto_measurement(self) -> bool:
        threading.Thread(target=self._send, daemon=True).start()
        return True

    def add_callback_handler(self, callback: XsCallback) -> None:
        self._callbacks.append(callback)

    def remove_callback_handler(self, callback: XsCallback) -> None:
        self._callbacks.remove(callback)

    def stop(self) -> None:
        self._over.set()

    def _send(self) -> None:
        due = time.monotonic()
        while not self._over.is_set():
            if not _faults.on("imu"):
                for callback in list(self._callbacks):
                    callback.onLiveDataAvailable(self, _Packet())
            due += 1.0 / self._hz
            time.sleep(max(due - time.monotonic(), 0.0))


class XsControl:
    def __init__(self) -> None:
        self._device = _Device()

    def open_port(self, name: str, rate: int) -> bool:
        return True

    def device(self, device_id: _Id) -> _Device:
        return self._device

    def close_port(self, name: str) -> None: ...

    def close(self) -> None:
        self._device.stop()
