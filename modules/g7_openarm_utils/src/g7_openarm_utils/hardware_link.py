"""What the hardware interface and the controllers agree on in rt/lowstate and rt/lowcmd.

The robot computer (hardware interface) and the controller computer exchange the
stock unitree_hg LowState_/LowCmd_ messages. Fields the G7 stack does not use
otherwise carry the link metadata:

LowState_.tick        hardware cycle counter, +1 every hardware loop (wraps at 2**32)
LowState_.reserve[0]  joint groups the hardware drives (GROUP_* bits), so a controller
                      started with another general.control_mode or head_enabled stops
                      instead of commanding joints the hardware does not drive
LowState_.reserve[1]  hardware status (STATUS_* bits)
LowCmd_.reserve[0]    the LowState_.tick the command was computed from, so the hardware
                      can tell how old a command is without synchronised clocks
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from g7_openarm_config.config import Topics

from .layout import BASE_ENABLED, HEAD_ENABLED, LEFT_ARM_ENABLED, RIGHT_ARM_ENABLED

if TYPE_CHECKING:
    from unitree_sdk2py.idl.default import HGLowCmd_, HGLowState_

GROUPS_SLOT = 0
STATUS_SLOT = 1
CMD_TICK_SLOT = 0

TICK_MASK = 0xFFFFFFFF

GROUP_BASE = 1 << 0
GROUP_LEFT_ARM = 1 << 1
GROUP_RIGHT_ARM = 1 << 2
GROUP_HEAD = 1 << 3

_GROUP_NAMES = (
    (GROUP_BASE, "base"),
    (GROUP_LEFT_ARM, "left arm"),
    (GROUP_RIGHT_ARM, "right arm"),
    (GROUP_HEAD, "head"),
)

STATUS_IMU_OK = 1 << 0  # IMU samples are fresh (an identity IMU counts when the base is off)
STATUS_CMD_ACTIVE = 1 << 1  # rt/lowcmd is being applied
STATUS_CMD_HOLD = 1 << 2  # rt/lowcmd timed out or was refused: wheels stopped, joints hold
STATUS_MOTOR_LOST = 1 << 3  # at least one motor missed its feedback this cycle


def enabled_groups() -> int:
    """Joint groups this computer's config.toml enables."""
    groups = 0
    if BASE_ENABLED:
        groups |= GROUP_BASE
    if LEFT_ARM_ENABLED:
        groups |= GROUP_LEFT_ARM
    if RIGHT_ARM_ENABLED:
        groups |= GROUP_RIGHT_ARM
    if HEAD_ENABLED:
        groups |= GROUP_HEAD
    return groups


def describe_groups(groups: int) -> str:
    names = [name for bit, name in _GROUP_NAMES if groups & bit]
    return ", ".join(names) if names else "none"


def check_hardware_groups(lowstate: HGLowState_) -> None:
    """Raise when the hardware drives other joint groups than this computer expects."""
    theirs = int(lowstate.reserve[GROUPS_SLOT])
    ours = enabled_groups()
    if theirs != ours:
        raise RuntimeError(
            f"the hardware drives [{describe_groups(theirs)}] but this computer's "
            f"config.toml expects [{describe_groups(ours)}]; set the same "
            "general.control_mode (or G7_CONTROL_MODE) and general.head_enabled on both computers"
        )


def stamp_command(lowcmd: HGLowCmd_, lowstate: HGLowState_) -> None:
    """Record which hardware cycle the command was computed from."""
    lowcmd.reserve[CMD_TICK_SLOT] = int(lowstate.tick) & TICK_MASK


def tick_age(current_tick: int, command_tick: int) -> int:
    """Hardware cycles between a command's source state and now."""
    return (current_tick - command_tick) & TICK_MASK


def wait_for_hardware(timeout: float | None = None) -> HGLowState_:
    """Block until the hardware's rt/lowstate arrives, then check its joint groups.

    For launchers on the controller computer. Initializes DDS from config.toml (and
    G7_DDS_INTERFACE) in the calling process.
    """
    import threading

    from unitree_sdk2py.idl.default import HGLowState_

    from g7_openarm_config import dds_config

    from .unitree import ChannelFactoryInitialize, build_sub

    ChannelFactoryInitialize(dds_config.domain_id, dds_config.interface)

    received: list[HGLowState_] = []
    arrived = threading.Event()

    def handle(msg: HGLowState_) -> None:
        if not arrived.is_set():
            received.append(msg)
            arrived.set()

    sub = build_sub(Topics.lowstate, HGLowState_, handle)
    deadline = None if timeout is None else time.monotonic() + timeout
    try:
        while not arrived.wait(1.0):
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError(
                    f"no rt/lowstate from the hardware within {timeout:.0f} s on DDS domain "
                    f"{dds_config.domain_id}, interface {dds_config.interface!r}"
                )
            print(
                f"waiting for the hardware (rt/lowstate) on interface {dds_config.interface!r}...",
                flush=True,
            )
    finally:
        if sub is not None:
            sub.Close()

    lowstate = received[0]
    check_hardware_groups(lowstate)
    return lowstate
