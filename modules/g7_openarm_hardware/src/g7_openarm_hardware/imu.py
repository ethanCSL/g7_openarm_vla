"""Xsens MTi access for the hardware interface: open, configure, check delivery, read.

The hardware interface checks IMU delivery before it enables any motor. Run
`g7-imu-probe` (or `python -m g7_openarm_hardware.imu`) to run the same check
without touching the motors.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import threading
import time
from dataclasses import dataclass

import xspublic

DEG_TO_RAD = math.pi / 180.0

# Longest accepted time between two IMU packets. A FTDI USB adapter delivers
# samples in bursts up to its latency timer (16 ms by default), so this is
# deliberately looser than one 100 Hz period.
MAX_GAP = 0.1
RATE_TOLERANCE = 0.1  # measured rate must be within ±10 % of hardware.imu_hz


@dataclass(slots=True)
class ImuSample:
    quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # w, x, y, z
    gyroscope: tuple[float, float, float] = (0.0, 0.0, 0.0)  # rad/s
    accelerometer: tuple[float, float, float] = (0.0, 0.0, 0.0)  # m/s^2
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)  # rad
    received_at: float = 0.0  # time.monotonic() of the newest packet, 0.0 before the first
    packets: int = 0
    invalid_quaternions: int = 0
    max_gap: float = 0.0  # longest time between two packets since reset_stats()


def find_mti_port():
    for port in xspublic.XsScanner.scan_ports():
        device_id = port.device_id()

        if device_id.is_mti() or device_id.is_mtig():
            return port

    raise RuntimeError("No MTi device found.")


def _configure(device, hz: int) -> None:
    if not device.goto_config():
        raise RuntimeError(device.last_result_text())

    device.read_emts_and_device_configuration()

    output_configuration = [
        xspublic.XsOutputConfiguration(xspublic.Acceleration, hz),
        xspublic.XsOutputConfiguration(xspublic.RateOfTurn, hz),
        xspublic.XsOutputConfiguration(xspublic.Quaternion, hz),
    ]

    if not device.set_output_configuration(output_configuration):
        raise RuntimeError(device.last_result_text())

    if not device.goto_measurement():
        raise RuntimeError(device.last_result_text())


class _Callback(xspublic.XsCallback):
    def __init__(self, sink) -> None:
        super().__init__()
        self._sink = sink

    def onLiveDataAvailable(self, dev, packet) -> None:
        self._sink(packet)


class XsensImu:
    def __init__(self, hz: int) -> None:
        self.hz = hz
        self._lock = threading.Lock()
        self._sample = ImuSample()
        self._control = None
        self._device = None
        self._port = None
        self._callback: _Callback | None = None

    def open(self) -> None:
        port = find_mti_port()
        control = xspublic.XsControl()

        if not control.open_port(port.port_name(), port.baud_rate()):
            control.close()
            raise RuntimeError(f"Could not open the MTi on {port.port_name()}.")
        self._control = control
        self._port = port

        device = control.device(port.device_id())
        if device is None:
            raise RuntimeError("Could not get the MTi device.")
        self._device = device

        print(
            f"[imu] MTi on {port.port_name()} at "
            f"{xspublic.baud_rate_to_numeric(port.baud_rate())} baud",
            flush=True,
        )

        self._callback = _Callback(self._ingest)
        device.add_callback_handler(self._callback)
        _configure(device, self.hz)

    def close(self) -> None:
        if self._device is not None and self._callback is not None:
            self._device.remove_callback_handler(self._callback)
        if self._control is not None:
            if self._port is not None:
                self._control.close_port(self._port.port_name())
            self._control.close()
        self._device = None
        self._control = None
        self._port = None

    def _ingest(self, packet) -> None:
        now = time.monotonic()
        quat = packet.orientation_quaternion()
        acc = packet.calibrated_acc()
        gyr = packet.calibrated_gyr()

        q = (quat.w, quat.x, quat.y, quat.z)
        norm = math.sqrt(sum(v * v for v in q))

        with self._lock:
            sample = self._sample
            if sample.received_at > 0.0:
                sample.max_gap = max(sample.max_gap, now - sample.received_at)
            sample.received_at = now
            sample.packets += 1

            if not (math.isfinite(norm) and 0.5 < norm < 1.5):
                sample.invalid_quaternions += 1
                return

            euler = packet.orientation_euler()
            sample.quaternion = (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm)
            sample.accelerometer = (acc[0], acc[1], acc[2])
            sample.gyroscope = (gyr[0], gyr[1], gyr[2])
            sample.rpy = (
                euler.roll * DEG_TO_RAD,
                euler.pitch * DEG_TO_RAD,
                euler.yaw * DEG_TO_RAD,
            )

    def latest(self) -> ImuSample:
        with self._lock:
            return dataclasses.replace(self._sample)

    def reset_stats(self) -> None:
        with self._lock:
            self._sample.max_gap = 0.0

    def check_delivery(self, seconds: float = 1.0) -> tuple[bool, str]:
        """Measure delivery for `seconds`.

        Healthy when the packet rate is within RATE_TOLERANCE of hz, no packet gap
        and no sample age exceeds MAX_GAP, and every quaternion was valid.
        """
        self.reset_stats()
        before = self.latest()
        start = time.monotonic()
        time.sleep(seconds)
        after = self.latest()
        now = time.monotonic()

        rate = (after.packets - before.packets) / (now - start)
        age = now - after.received_at if after.received_at > 0.0 else math.inf
        invalid = after.invalid_quaternions - before.invalid_quaternions

        healthy = (
            abs(rate - self.hz) <= RATE_TOLERANCE * self.hz
            and age < MAX_GAP
            and after.max_gap < MAX_GAP
            and invalid == 0
        )
        report = (
            f"[imu] rate_hz={rate:.1f} (expect {self.hz}) age_ms={1000 * age:.1f} "
            f"max_gap_ms={1000 * after.max_gap:.1f} (limit {1000 * MAX_GAP:.0f}) "
            f"invalid_quaternions={invalid} -> {'PASS' if healthy else 'FAIL'}"
        )
        return healthy, report


def open_checked_imu(hz: int) -> XsensImu:
    """Open the MTi and check its delivery; raise without leaving it open on failure."""
    imu = XsensImu(hz)
    try:
        imu.open()
        time.sleep(0.5)  # let the first packets arrive after goto_measurement
        healthy, report = imu.check_delivery(1.0)
        print(report, flush=True)
        if not healthy:
            raise RuntimeError(
                "IMU delivery check failed (see the [imu] line above); "
                "no motor was enabled"
            )
    except BaseException:
        imu.close()
        raise
    return imu


def main() -> None:
    from .config import config

    parser = argparse.ArgumentParser(
        description="Check Xsens MTi delivery without touching the motors."
    )
    parser.add_argument("--repeat", type=int, default=10, help="number of 1 s checks")
    args = parser.parse_args()

    imu = XsensImu(config.imu_hz)
    imu.open()
    try:
        time.sleep(0.5)
        results = []
        for _ in range(args.repeat):
            healthy, report = imu.check_delivery(1.0)
            print(report, flush=True)
            results.append(healthy)
    finally:
        imu.close()

    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
