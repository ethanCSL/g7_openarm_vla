"""Bring up the CAN interfaces the current config needs in CAN FD mode.

By default every interface named in config.toml ([hardware] base_can /
left_arm_can / right_arm_can) is opened, regardless of general.control_mode.
With --enabled-only, only the ones the current control_mode / head_enabled
needs are opened (same rule as hardware_node.get_enable_interfaces()).
Bitrates default to the ones used by hardware_node (1 Mbit/s nominal,
5 Mbit/s data).

Usage: python scripts/open_canfd.py [iface ...] [--enabled-only]
                                    [--bitrate N] [--dbitrate N]
       (explicit interfaces override config.toml)
"""

import argparse
import subprocess
import sys
import tomllib
from pathlib import Path

from g7_openarm_utils.layout import (
    BASE_ENABLED,
    HEAD_ENABLED,
    LEFT_ARM_ENABLED,
    RIGHT_ARM_ENABLED,
)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.toml"


def interfaces_from_config(enabled_only: bool = False) -> list[str]:
    with CONFIG_PATH.open("rb") as f:
        hardware = tomllib.load(f)["hardware"]
    if not enabled_only:
        names = [hardware[k] for k in ("base_can", "left_arm_can", "right_arm_can")]
        return list(dict.fromkeys(names))
    result = []
    if BASE_ENABLED:
        result.append(hardware["base_can"])
    if LEFT_ARM_ENABLED or HEAD_ENABLED:
        result.append(hardware["left_arm_can"])
    if RIGHT_ARM_ENABLED or HEAD_ENABLED:
        result.append(hardware["right_arm_can"])
    return result


def ip(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["sudo", "ip", *args], capture_output=True, text=True)


def open_fd(iface: str, bitrate: int, dbitrate: int) -> bool:
    steps = [
        ("link", "set", iface, "down"),
        (
            "link", "set", iface, "type", "can",
            "bitrate", str(bitrate), "sample-point", "0.75",
            "dbitrate", str(dbitrate), "dsample-point", "0.75",
            "fd", "on",
        ),
        ("link", "set", iface, "up"),
    ]
    for step in steps:
        result = ip(*step)
        if result.returncode != 0:
            print(f"{iface}: 'ip {' '.join(step)}' failed: {result.stderr.strip()}")
            return False
    details = subprocess.run(
        ["ip", "-d", "link", "show", iface], capture_output=True, text=True
    ).stdout
    if "<FD>" not in details:
        print(f"{iface}: brought up but FD flag not reported")
        return False
    print(f"{iface}: CAN FD up ({bitrate} / {dbitrate} bit/s)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ifaces", nargs="*", help="override the interfaces from config.toml")
    parser.add_argument(
        "--enabled-only",
        action="store_true",
        help="only open the interfaces the current control_mode uses",
    )
    parser.add_argument("--bitrate", type=int, default=1_000_000)
    parser.add_argument("--dbitrate", type=int, default=5_000_000)
    args = parser.parse_args()

    ifaces = args.ifaces or interfaces_from_config(args.enabled_only)
    if not ifaces:
        raise SystemExit("No CAN interface is enabled by the current control_mode.")
    print(f"Interfaces: {', '.join(ifaces)}")

    if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode != 0:
        print("Opening CAN interfaces needs sudo:")
        subprocess.run(["sudo", "-v"], check=True)

    results = [open_fd(i, args.bitrate, args.dbitrate) for i in ifaces]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
