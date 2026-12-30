"""Run the hardware interface on the robot computer (Thor).

The controllers run on the controller computer with the matching script and
--remote-hardware, e.g. `scripts/real_vr.py --remote-hardware`. Both computers
need the same config.toml (general.control_mode, head_enabled, dds.domain_id)
and the same network.yaml, which names each computer's network card:

    # robot computer
    uv run scripts/real_robot.py
    # controller computer
    uv run scripts/real_vr.py --remote-hardware

--base-only stands in for general.control_mode for one run (as G7_CONTROL_MODE=base-only):
only the base is driven. The arms' motors are left alone and keep holding what they held.

The interface logs to this terminal. Ctrl+C stops it: the wheels stop and the
arm joints keep holding their last target (see HardwareNode.shutdown).
"""

import argparse
import os
import subprocess


def ensure_sudo() -> None:
    """The hardware node's CANHelper configures the CAN interfaces through sudo."""
    if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0:
        return
    print("CAN interface setup needs sudo:")
    subprocess.run(["sudo", "-v"], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--local",
        action="store_true",
        help="DDS on 'lo': the controllers run on this computer too",
    )
    parser.add_argument(
        "--base-only",
        action="store_true",
        help="drive the base and leave the arms' motors alone, whatever config.toml says",
    )
    args = parser.parse_args()
    if args.base_only:  # read when the modules below are imported
        os.environ["G7_CONTROL_MODE"] = "base-only"
    if args.local:
        os.environ.setdefault("G7_DDS_INTERFACE", "lo")

    from g7_openarm_utils.hardware_link import describe_groups, enabled_groups
    from g7_openarm_utils.layout import BASE_ENABLED
    from g7_openarm_utils.process import require_network_interface

    if not args.local:
        require_network_interface()

    if BASE_ENABLED:
        from g7_openarm_hardware.imu import find_mti_port

        try:
            find_mti_port()
        except RuntimeError as exc:
            raise SystemExit(
                f"Cannot start the base: {exc} "
                "Connect the Xsens MTi and check that Ubuntu detects it."
            ) from exc

    print(f"robot computer: hardware interface for [{describe_groups(enabled_groups())}]")
    ensure_sudo()

    from g7_openarm_hardware.hardware_node import main as hardware_main

    hardware_main()


if __name__ == "__main__":
    main()
