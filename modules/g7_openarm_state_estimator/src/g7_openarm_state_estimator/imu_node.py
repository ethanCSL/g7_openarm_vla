from __future__ import annotations

import math
import signal
import threading
import time
from collections import deque
from collections.abc import MutableSequence
from typing import Protocol, cast

import xspublic
from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
)
from unitree_sdk2py.idl.default import (
    unitree_go_msg_dds__IMUState_ as IMUState_default,
)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import IMUState_


IMU_TOPIC = "rt/imustate"
OUTPUT_RATE_HZ = 100


class ReadySignal(Protocol):
    def set(self) -> None: ...


def deg_to_rad(value: float) -> float:
    return float(value) * math.pi / 180.0


class CallbackHandler(xspublic.XsCallback):
    def __init__(self, max_buffer: int = 5) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._buffer: deque[xspublic.XsDataPacket] = deque(
            maxlen=max_buffer
        )

    def packet_available(self) -> bool:
        with self._lock:
            return bool(self._buffer)

    def get_next_packet(self) -> xspublic.XsDataPacket:
        with self._lock:
            return self._buffer.popleft()

    def onLiveDataAvailable(self, _device: object, packet: object) -> None:
        with self._lock:
            self._buffer.append(xspublic.XsDataPacket(packet))


class IMUNode:
    def __init__(self, callback_handler: CallbackHandler) -> None:
        self.publisher = ChannelPublisher(IMU_TOPIC, IMUState_)
        self.publisher.Init()
        self.state = IMUState_default()
        self.callback_handler = callback_handler

    def run(
        self,
        stop: threading.Event,
        ready: ReadySignal | None = None,
    ) -> None:
        first_sample = True
        while not stop.is_set():
            if not self.callback_handler.packet_available():
                stop.wait(0.001)
                continue

            packet = self.callback_handler.get_next_packet()

            if packet.contains_calibrated_acc():
                acceleration = packet.calibrated_acc()
                state = cast(
                    MutableSequence[float],
                    self.state.accelerometer,
                )
                state[:] = [
                    float(acceleration[0]),
                    float(acceleration[1]),
                    float(acceleration[2]),
                ]

            if packet.contains_calibrated_gyr():
                gyroscope = packet.calibrated_gyr()
                state = cast(
                    MutableSequence[float],
                    self.state.gyroscope,
                )
                state[:] = [
                    float(gyroscope[0]),
                    float(gyroscope[1]),
                    float(gyroscope[2]),
                ]

            if packet.contains_orientation():
                quaternion = packet.orientation_quaternion()
                state = cast(
                    MutableSequence[float],
                    self.state.quaternion,
                )
                # Unitree DDS and xspublic both use w, x, y, z here.
                state[:] = [
                    float(quaternion.w),
                    float(quaternion.x),
                    float(quaternion.y),
                    float(quaternion.z),
                ]

                euler = packet.orientation_euler()
                state = cast(MutableSequence[float], self.state.rpy)
                state[:] = [
                    deg_to_rad(euler.roll),
                    deg_to_rad(euler.pitch),
                    deg_to_rad(euler.yaw),
                ]

            self.publisher.Write(self.state)
            if first_sample:
                first_sample = False
                if ready is not None:
                    ready.set()


def is_mti_port(port: object) -> bool:
    device_id = port.device_id()
    return device_id.is_mti() or device_id.is_mtig()


def find_mti_port() -> object | None:
    # The SDK's default scan filters by USB VID/PID before probing. Some MTi
    # devices appear as a generic FT-X serial adapter on Linux, so retry all
    # serial ports when the fast filtered scan does not find one.
    scanned_ports = list(xspublic.XsScanner.scan_ports())
    mt_port = next((port for port in scanned_ports if is_mti_port(port)), None)
    if mt_port is not None:
        return mt_port

    scanned_ports = list(
        xspublic.XsScanner.scan_ports(ignore_non_xsens=False)
    )
    return next((port for port in scanned_ports if is_mti_port(port)), None)


def configure_device(control: xspublic.XsControl) -> object:
    mt_port = find_mti_port()
    if mt_port is None:
        serial_ports = list(
            xspublic.XsScanner.enumerate_serial_ports(
                ignore_non_xsens=False
            )
        )
        serial_names = ", ".join(
            port.port_name() for port in serial_ports
        )
        detail = serial_names or "no serial devices detected"
        raise RuntimeError(
            "No responding Xsens MTi/MTi-G device found "
            f"(serial ports: {detail}). Check permissions and whether "
            "another process is using the port."
        )

    if not control.open_port(mt_port.port_name(), mt_port.baud_rate()):
        raise RuntimeError(
            f"Could not open Xsens port {mt_port.port_name()}"
        )

    device = control.device(mt_port.device_id())
    print(
        f"Xsens device {device.product_code()} "
        f"({device.device_id().to_string()}) opened on "
        f"{mt_port.port_name()}",
        flush=True,
    )

    if not device.goto_config():
        raise RuntimeError("Could not put Xsens device in configuration mode")

    device.read_emts_and_device_configuration()
    config = [
        xspublic.XsOutputConfiguration(xspublic.PacketCounter, 0),
        xspublic.XsOutputConfiguration(xspublic.SampleTimeFine, 0),
        xspublic.XsOutputConfiguration(xspublic.StatusWord, 0),
        xspublic.XsOutputConfiguration(
            xspublic.Acceleration,
            OUTPUT_RATE_HZ,
        ),
        xspublic.XsOutputConfiguration(
            xspublic.FreeAcceleration,
            OUTPUT_RATE_HZ,
        ),
        xspublic.XsOutputConfiguration(
            xspublic.RateOfTurn,
            OUTPUT_RATE_HZ,
        ),
        xspublic.XsOutputConfiguration(
            xspublic.MagneticField,
            OUTPUT_RATE_HZ,
        ),
        xspublic.XsOutputConfiguration(
            xspublic.Quaternion,
            OUTPUT_RATE_HZ,
        ),
    ]
    if not device.set_output_configuration(config):
        raise RuntimeError("Could not configure Xsens output")

    if not device.goto_measurement():
        raise RuntimeError("Could not put Xsens device in measurement mode")

    return device


def main(ready: ReadySignal | None = None) -> None:
    ChannelFactoryInitialize(0, "lo")
    stop = threading.Event()

    def request_stop(_signum: int, _frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    control = xspublic.XsControl()
    device = None
    callback = None
    try:
        device = configure_device(control)
        callback = CallbackHandler()
        device.add_callback_handler(callback)
        IMUNode(callback).run(stop, ready=ready)
    finally:
        if device is not None and callback is not None:
            try:
                device.remove_callback_handler(callback)
            except Exception as error:
                print(
                    f"Failed to remove Xsens callback: {error}",
                    flush=True,
                )
        if device is not None:
            try:
                control.close_port(device.port_info().port_name())
            except Exception as error:
                print(
                    f"Failed to close Xsens port: {error}",
                    flush=True,
                )
        control.close()


if __name__ == "__main__":
    main()
