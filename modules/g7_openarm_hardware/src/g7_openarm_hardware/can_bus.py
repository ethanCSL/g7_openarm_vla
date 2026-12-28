"""CAN bus set-up, bus state and failure reporting for the hardware interface.

A bus fails when its frames cannot be written (the send queue is full because
nothing acknowledges them or the controller is error-passive, the interface is
down, the adapter is gone) or when none of its motors answers (bus-off: the
kernel drops frames without an error while the controller is off the bus). The
motor state read from a failed bus is stale.

BusMonitor tracks which buses are failing, prints at most one line per bus per
second with the kernel's view of the bus, and reports when a bus is back.
"""

from __future__ import annotations

import errno
import json
import os
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import damiao_can as dc

BITRATE = 1_000_000  # arbitration phase [bit/s]
DBITRATE = 5_000_000  # CAN FD data phase [bit/s]

NO_REPLY = "no motor on the bus answered"

_HINTS = (
    (
        errno.ENOBUFS,
        "send queue full: nothing acknowledges the frames (CAN cable, motor power) "
        "or the controller is error-passive / bus-off",
    ),
    (errno.ENETDOWN, "the interface is down"),
    # ENXIO before ENODEV: "No such device" is a prefix of "No such device or address".
    (errno.ENXIO, "the CAN adapter is gone: reconnect it and restart the launcher"),
    (errno.ENODEV, "the CAN adapter is gone: reconnect it and restart the launcher"),
)


def interface_config(*, fd: bool, restart_ms: int) -> dc.CANInterfaceConfig:
    """How the hardware interface sets up each CAN interface.

    Sample points and data SJW are 0, which leaves them to the kernel exactly as
    CANHelper.set_bitrate(BITRATE, DBITRATE, fd) does. restart_ms is always
    written, so 0 also clears a value an earlier run left on the interface.
    """
    setup = dc.CANInterfaceConfig()
    setup.bitrate = BITRATE
    setup.dbitrate = DBITRATE
    setup.fd_enabled = fd
    setup.sample_point = 0.0
    setup.dsample_point = 0.0
    setup.dsjw = 0
    setup.restart_ms = restart_ms
    setup.bring_up = True
    return setup


def failure_reason(exc: BaseException) -> str:
    """The CAN error with a hint at its usual cause."""
    message = str(exc)
    for code, hint in _HINTS:
        if os.strerror(code) in message:
            return f"{message} ({hint})"
    return message


@dataclass(frozen=True, slots=True)
class BusState:
    """What the kernel reports for a CAN interface (`ip -details -statistics link show`)."""

    up: bool  # administratively up
    carrier: bool  # LOWER_UP: off while the controller is bus-off
    state: str | None  # ERROR-ACTIVE, ERROR-WARNING, ERROR-PASSIVE, BUS-OFF, STOPPED
    tx_errors: int | None  # transmit error counter
    rx_errors: int | None  # receive error counter
    restart_ms: int | None
    restarts: int | None  # counted while the adapter stays plugged in
    bus_off: int | None
    error_passive: int | None
    error_warning: int | None

    def __str__(self) -> str:
        if not self.up:
            link = "interface down"
        else:
            link = self.state or "state unknown"
            if not self.carrier:
                link += ", no carrier"
        restart = (
            "restart-ms ?"
            if self.restart_ms is None
            else f"restart-ms {self.restart_ms}"
            + (" (no automatic restart)" if self.restart_ms == 0 else "")
        )
        return (
            f"{link}, tx_err {_count(self.tx_errors)}, rx_err {_count(self.rx_errors)}, "
            f"{restart}; restarts {_count(self.restarts)}, bus-off {_count(self.bus_off)}, "
            f"error-passive {_count(self.error_passive)}, "
            f"error-warning {_count(self.error_warning)}"
        )


def _count(value: int | None) -> str:
    return "?" if value is None else str(value)


def parse_ip_link(text: str) -> BusState:
    """Parse `ip -json -details -statistics link show dev <iface>`."""
    link = json.loads(text)[0]
    info = link.get("linkinfo", {})
    data = info.get("info_data", {})
    stats = info.get("info_xstats", {})
    berr = data.get("berr_counter", {})
    flags = link.get("flags", [])
    return BusState(
        up="UP" in flags,
        carrier="LOWER_UP" in flags,
        state=data.get("state"),
        tx_errors=berr.get("tx"),
        rx_errors=berr.get("rx"),
        restart_ms=data.get("restart_ms"),
        restarts=stats.get("restarts"),
        bus_off=stats.get("bus_off"),
        error_passive=stats.get("error_passive"),
        error_warning=stats.get("error_warning"),
    )


def _ip_executable() -> str:
    for candidate in ("/usr/sbin/ip", "/sbin/ip", "/usr/bin/ip", "/bin/ip"):
        if os.access(candidate, os.X_OK):
            return candidate
    return "ip"


def query_bus_state(iface: str) -> BusState:
    """Ask the kernel for the bus state and error counters (about 1 ms).

    damiao_can's CANHelper.status() reports up/running/bitrates/restart-ms but not
    the bus state or the error counters, so this reads them through iproute2.
    """
    done = subprocess.run(
        [_ip_executable(), "-json", "-details", "-statistics", "link", "show", "dev", iface],
        capture_output=True,
        text=True,
        timeout=0.5,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip() or f"ip exited with {done.returncode}")
    return parse_ip_link(done.stdout)


def describe_bus(iface: str) -> str:
    """The bus state as one line; never raises."""
    try:
        return str(query_bus_state(iface))
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, LookupError) as exc:
        return f"bus state unavailable ({exc})"


@dataclass(slots=True)
class _Bus:
    since: float | None = None  # when the current failure started
    reason: str = ""  # why the bus failed most recently
    failures: int = 0  # failures that started since the last line
    recovered_after: float | None = None  # length of a failure whose end is not printed yet
    next_line: float = float("-inf")  # earliest time of the next line for this bus


class BusMonitor:
    """Which CAN buses are failing, with at most one log line per bus per interval.

    Call failed() or answered() for each bus as the cycle learns about it, then
    report() once per cycle. A bus fails on any failed() call and is back only
    when answered() says it took the frames and every checked motor replied.
    """

    def __init__(
        self,
        interfaces: Iterable[str],
        *,
        describe: Callable[[str], str] = describe_bus,
        log: Callable[[str], None] | None = None,
        interval: float = 1.0,
    ) -> None:
        self._buses = {iface: _Bus() for iface in interfaces}
        self._describe = describe
        self._log = log if log is not None else _print
        self._interval = interval

    @property
    def failing(self) -> tuple[str, ...]:
        return tuple(iface for iface, bus in self._buses.items() if bus.since is not None)

    def failed(self, now: float, iface: str, reason: str) -> None:
        bus = self._buses[iface]
        bus.reason = reason
        if bus.since is None:
            bus.since = now
            bus.failures += 1

    def answered(self, now: float, iface: str) -> None:
        bus = self._buses[iface]
        if bus.since is not None:
            bus.recovered_after = now - bus.since
            bus.since = None

    def report(self, now: float) -> None:
        for iface, bus in self._buses.items():
            if now < bus.next_line:
                continue
            if bus.since is not None:
                line = (
                    f"hardware: CAN {iface} failing for {now - bus.since:.1f}s: {bus.reason}; "
                    f"bus {self._describe(iface)}; rt/lowstate withheld"
                )
            elif bus.recovered_after is not None:
                others = [other for other in self.failing if other != iface]
                line = (
                    f"hardware: CAN {iface} recovered after {bus.recovered_after:.1f}s; "
                    f"bus {self._describe(iface)}; "
                    + (
                        f"rt/lowstate still withheld ({', '.join(others)} failing)"
                        if others
                        else "rt/lowstate published again; rt/lowcmd is applied only once a "
                        "command is close to the measured joints"
                    )
                )
            else:
                continue
            if bus.failures > 1:
                line += f" [{bus.failures} separate failures since the last line]"
            self._log(line)
            bus.next_line = now + self._interval
            bus.failures = 0
            bus.recovered_after = None


def _print(line: str) -> None:
    print(line, flush=True)
