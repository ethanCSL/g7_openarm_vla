import copy
import errno
import json
import os

import damiao_can as dc
import pytest

from g7_openarm_config.loader import load_config_file
from g7_openarm_hardware.can_bus import (
    BITRATE,
    DBITRATE,
    BusMonitor,
    failure_reason,
    interface_config,
    parse_ip_link,
)
from g7_openarm_hardware.config import HardwareConfig

ENOBUFS = f"Socket error: failed to write SocketCAN frame: {os.strerror(errno.ENOBUFS)}"

# `ip -json -details -statistics link show dev can_left` on Thor, trimmed.
IP_LINK = {
    "ifname": "can_left",
    "flags": ["NOARP", "UP", "LOWER_UP", "ECHO"],
    "linkinfo": {
        "info_kind": "can",
        "info_data": {
            "ctrlmode": ["FD"],
            "state": "ERROR-ACTIVE",
            "berr_counter": {"tx": 0, "rx": 0},
            "restart_ms": 0,
            "bittiming": {"bitrate": 1000000, "sample_point": "0.750"},
            "data_bittiming": {"bitrate": 5000000, "sample_point": "0.750"},
        },
        "info_xstats": {
            "restarts": 0,
            "bus_error": 0,
            "arbitration_lost": 0,
            "error_warning": 1,
            "error_passive": 1,
            "bus_off": 0,
        },
    },
}


def ip_link(**changes):
    link = copy.deepcopy(IP_LINK)
    data = link["linkinfo"]["info_data"]
    for key, value in changes.items():
        if key == "flags":
            link["flags"] = value
        elif key in ("tx", "rx"):
            data["berr_counter"][key] = value
        elif key in ("restarts", "bus_off"):
            link["linkinfo"]["info_xstats"][key] = value
        else:
            data[key] = value
    return json.dumps([link])


# --- error classification ------------------------------------------------------------


def test_full_send_queue_names_the_usual_causes():
    reason = failure_reason(dc.CANSocketException(ENOBUFS))
    assert reason.startswith(ENOBUFS)
    assert "nothing acknowledges" in reason
    assert "bus-off" in reason


def test_vanished_adapter_is_told_apart_from_a_down_interface():
    gone = failure_reason(RuntimeError(f"failed to write: {os.strerror(errno.ENXIO)}"))
    down = failure_reason(RuntimeError(f"failed to write: {os.strerror(errno.ENETDOWN)}"))
    assert "adapter is gone" in gone
    assert "interface is down" in down


def test_unknown_errors_pass_through():
    assert failure_reason(RuntimeError("short SocketCAN write")) == "short SocketCAN write"


# --- bus state ----------------------------------------------------------------------


def test_parses_state_counters_and_restart():
    state = parse_ip_link(ip_link(restart_ms=100, tx=8, rx=2, restarts=3))
    assert (state.up, state.carrier, state.state) == (True, True, "ERROR-ACTIVE")
    assert (state.tx_errors, state.rx_errors) == (8, 2)
    assert (state.restart_ms, state.restarts, state.bus_off) == (100, 3, 0)
    assert (state.error_passive, state.error_warning) == (1, 1)
    assert str(state).startswith("ERROR-ACTIVE, tx_err 8, rx_err 2, restart-ms 100;")


def test_bus_off_shows_the_missing_carrier():
    text = str(parse_ip_link(ip_link(state="BUS-OFF", tx=255, flags=["NOARP", "UP", "ECHO"])))
    assert text.startswith("BUS-OFF, no carrier, tx_err 255")
    assert "restart-ms 0 (no automatic restart)" in text


def test_down_interface_and_missing_counters():
    link = json.loads(ip_link(state="STOPPED", flags=["NOARP", "ECHO"]))
    del link[0]["linkinfo"]["info_data"]["berr_counter"]
    text = str(parse_ip_link(json.dumps(link)))
    assert text.startswith("interface down, tx_err ?, rx_err ?")


# --- interface set-up ---------------------------------------------------------------


@pytest.mark.parametrize(("fd", "restart_ms"), [(True, 100), (True, 0), (False, 100)])
def test_interface_config_keeps_the_set_bitrate_timing(fd, restart_ms):
    setup = interface_config(fd=fd, restart_ms=restart_ms)
    assert (setup.bitrate, setup.dbitrate, setup.fd_enabled) == (BITRATE, DBITRATE, fd)
    # 0: left to the kernel, as `ip link set ... bitrate B dbitrate D fd on` does.
    assert (setup.sample_point, setup.dsample_point, setup.dsjw) == (0.0, 0.0, 0)
    assert setup.restart_ms == restart_ms  # written even when 0
    assert setup.bring_up


def hardware_config(**hardware):
    data = copy.deepcopy(load_config_file())
    data["hardware"].pop("can_restart_ms", None)
    data["hardware"].update(hardware)
    return HardwareConfig.from_mapping(data)


def test_restart_ms_defaults_to_no_automatic_restart():
    assert hardware_config().can_restart_ms == 0
    assert hardware_config(can_restart_ms=100).can_restart_ms == 100


@pytest.mark.parametrize("value", [-1, 1.5, True, "100"])
def test_restart_ms_must_be_a_non_negative_integer(value):
    with pytest.raises(ValueError, match="can_restart_ms"):
        hardware_config(can_restart_ms=value)


# --- rate-limited failure log -------------------------------------------------------


class Recorder:
    def __init__(self):
        self.lines: list[str] = []
        self.described: list[str] = []

    def describe(self, iface):
        self.described.append(iface)
        return "ERROR-PASSIVE, tx_err 128"

    def monitor(self, *interfaces):
        return BusMonitor(interfaces, describe=self.describe, log=self.lines.append)


def test_first_failure_is_logged_at_once_with_bus_state():
    rec = Recorder()
    buses = rec.monitor("can_left", "can_right")
    buses.failed(10.0, "can_left", "write failed")
    buses.report(10.0)

    assert buses.failing == ("can_left",)
    assert rec.lines == [
        "hardware: CAN can_left failing for 0.0s: write failed; "
        "bus ERROR-PASSIVE, tx_err 128; rt/lowstate withheld"
    ]


def test_at_most_one_line_per_bus_per_second():
    rec = Recorder()
    buses = rec.monitor("can_left", "can_right")
    t = 10.0
    for _ in range(300):  # 3 s at 100 Hz, both buses failing
        buses.failed(t, "can_left", "write failed")
        buses.failed(t, "can_right", "write failed")
        buses.report(t)
        t += 0.01

    left = [line for line in rec.lines if "can_left" in line]
    right = [line for line in rec.lines if "can_right" in line]
    assert len(left) == len(right) == 3
    assert "failing for 2.0s" in left[-1]
    # The bus state is asked for only when a line is printed.
    assert len(rec.described) == len(rec.lines)


def test_recovery_is_logged_once_the_interval_allows():
    rec = Recorder()
    buses = rec.monitor("can_left")
    buses.failed(10.0, "can_left", "write failed")
    buses.report(10.0)
    buses.answered(10.3, "can_left")
    buses.report(10.3)
    assert buses.failing == ()
    assert len(rec.lines) == 1  # the failure line was 0.3 s ago

    buses.report(11.0)
    assert len(rec.lines) == 2
    assert rec.lines[-1].startswith("hardware: CAN can_left recovered after 0.3s; bus ")
    assert "rt/lowstate published again" in rec.lines[-1]

    buses.report(15.0)  # nothing new to say
    assert len(rec.lines) == 2


def test_recovery_while_another_bus_fails_keeps_lowstate_withheld():
    rec = Recorder()
    buses = rec.monitor("can_left", "can_right")
    buses.failed(10.0, "can_left", "write failed")
    buses.failed(10.0, "can_right", "write failed")
    buses.answered(10.5, "can_left")
    buses.report(10.5)

    assert "rt/lowstate still withheld (can_right failing)" in rec.lines[0]


def test_flapping_bus_is_summarized():
    rec = Recorder()
    buses = rec.monitor("can_left")
    buses.failed(10.0, "can_left", "write failed")
    buses.report(10.0)
    for t in (10.2, 10.4, 10.6):
        buses.answered(t, "can_left")
        buses.failed(t + 0.1, "can_left", "write failed")
        buses.report(t + 0.1)
    buses.report(11.0)

    assert len(rec.lines) == 2
    assert "failing for 0.3s" in rec.lines[-1]
    assert rec.lines[-1].endswith("[3 separate failures since the last line]")
