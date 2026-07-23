#!/usr/bin/env python3

import subprocess


CAN_INTERFACES = ("can_left", "can_right", "can_base")


def run_ip(*args: str) -> None:
    """Run an `ip` command with root privileges."""
    subprocess.run(["sudo", "ip", *args], check=True)


def configure_can(interface: str) -> None:
    print(f"Configuring {interface}...")
    run_ip("link", "set", interface, "down")
    run_ip(
        "link",
        "set",
        interface,
        "type",
        "can",
        "bitrate",
        "1000000",
        "dbitrate",
        "5000000",
        "fd",
        "on",
    )
    run_ip("link", "set", interface, "up")
    print(f"{interface} is up")


def main() -> None:
    for interface in CAN_INTERFACES:
        configure_can(interface)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(
            f"CAN configuration failed (exit code {error.returncode})."
        ) from error