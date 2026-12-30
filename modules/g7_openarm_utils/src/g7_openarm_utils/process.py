import argparse
import os
import signal


def force_kill(*args, **kwargs):
    os.kill(os.getpid(), signal.SIGKILL)


def parse_launch_args(description: str, *, controller=False, remote=True) -> argparse.Namespace:
    """Arguments shared by the scripts that drive the real robot."""
    parser = argparse.ArgumentParser(description=description)
    if controller:
        parser.add_argument("--auto", action="store_true", help="use the legacy automatic startup")
    if not remote:
        return parser.parse_args()
    parser.add_argument(
        "--remote-hardware",
        action="store_true",
        help=(
            "the hardware interface runs on the robot computer (scripts/real_robot.py); "
            "start only the controllers here"
        ),
    )
    return parser.parse_args()


def require_network_interface() -> None:
    """Exit when DDS is bound to the loopback, which the other computer cannot reach."""
    from g7_openarm_config import dds_config, find_config_path
    from g7_openarm_config.dds_config import INTERFACE_ENV
    from g7_openarm_config.network import NETWORK_FILENAME, missing_card

    if dds_config.interface == "lo":
        why = missing_card(find_config_path().with_name(NETWORK_FILENAME)) or (
            f"{INTERFACE_ENV} is 'lo': unset it, and {NETWORK_FILENAME} says which card to use"
            if os.environ.get(INTERFACE_ENV)
            else f"write the card that connects the two computers into {NETWORK_FILENAME}"
        )
        raise SystemExit(f"DDS is bound to 'lo', which the other computer cannot reach: {why}.")
    # Whatever is started from here stays on the card, also when it is unplugged for a moment.
    os.environ[INTERFACE_ENV] = dds_config.interface


def prepare_remote_hardware() -> None:
    """Wait until the robot computer's hardware interface answers on DDS."""
    from .hardware_link import GROUPS_SLOT, describe_groups, wait_for_hardware

    require_network_interface()
    try:
        lowstate = wait_for_hardware()
    except RuntimeError as exc:
        raise SystemExit(f"Cannot use the remote hardware: {exc}") from exc
    groups = describe_groups(int(lowstate.reserve[GROUPS_SLOT]))
    print(f"hardware found: driving [{groups}]", flush=True)
