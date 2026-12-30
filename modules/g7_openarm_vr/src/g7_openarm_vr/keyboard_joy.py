"""Drive the base from the keyboard: publishes rt/vrjoy like the Quest joysticks.

Hold a key to move at full stick deflection; release it to stop.
    w / s   forward / backward
    a / d   left / right
    q / e   counterclockwise / clockwise
    space   stop immediately
    Ctrl+C  quit

A terminal reports no key releases, only the key-repeat stream while a key is
held, so a key counts as held until its repeats stop arriving.
"""

from __future__ import annotations

import math
import os
import select
import sys
import termios
import time
import tty
from collections.abc import Iterable

from unitree_sdk2py.core.channel import ChannelPublisher

from g7_openarm_config.config import Topics
from g7_openarm_idl import VRJoy
from g7_openarm_utils import ChannelFactoryInitialize

from .config import config

PUBLISH_HZ = 50.0
# The first repeat follows a press after the keyboard's repeat delay (typically
# 250-600 ms); later repeats come every ~30-40 ms.
FIRST_REPEAT_TIMEOUT_S = 0.65
REPEAT_TIMEOUT_S = 0.12

# key -> (VRJoy axis, value). WBC maps vx = ly, vy = -lx, wz = -rx.
KEY_AXES = {
    "w": ("ly", 1.0),
    "s": ("ly", -1.0),
    "a": ("lx", -1.0),
    "d": ("lx", 1.0),
    "q": ("rx", -1.0),
    "e": ("rx", 1.0),
}
OPPOSITE = {"w": "s", "s": "w", "a": "d", "d": "a", "q": "e", "e": "q"}


def joystick(keys: Iterable[str], share: float = 1.0) -> dict[str, float]:
    """The joystick that all held keys together stand for, at a share of its full way.

    Opposite keys cancel out, and going diagonally is no faster than straight on.
    """
    axes = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0}
    for key in set(keys):
        axis, value = KEY_AXES[key]
        axes[axis] += value
    way = max(1.0, math.hypot(axes["lx"], axes["ly"]))
    axes["lx"], axes["ly"] = axes["lx"] / way, axes["ly"] / way
    return {axis: share * value for axis, value in axes.items()}


class HeldKeys:
    """Which movement keys are held, inferred from the key-repeat stream."""

    def __init__(self) -> None:
        self._expires: dict[str, float] = {}

    def feed(self, text: str, now: float) -> None:
        for key in text.lower():
            if key in KEY_AXES:
                repeating = key in self._expires
                self._expires.pop(OPPOSITE[key], None)
                self._expires[key] = now + (
                    REPEAT_TIMEOUT_S if repeating else FIRST_REPEAT_TIMEOUT_S
                )
            elif key == " ":
                self._expires.clear()

    def axes(self, now: float) -> dict[str, float]:
        self._expires = {k: t for k, t in self._expires.items() if t > now}
        axes = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0}
        for key in self._expires:
            axis, value = KEY_AXES[key]
            axes[axis] = value
        return axes


class KeyboardJoyNode:
    def __init__(self) -> None:
        self.vrjoy_publisher = ChannelPublisher(Topics.vrjoy, VRJoy)
        self.vrjoy_publisher.Init()
        self.keys = HeldKeys()

    def run(self) -> None:
        fd = os.open("/dev/tty", os.O_RDONLY | os.O_NONBLOCK)
        saved = termios.tcgetattr(fd)
        tty.setcbreak(fd)  # no echo or line buffering; Ctrl+C still works
        print(__doc__, flush=True)
        period = 1.0 / PUBLISH_HZ
        try:
            while True:
                ready, _, _ = select.select([fd], [], [], period)
                now = time.monotonic()
                if ready:
                    self.keys.feed(os.read(fd, 64).decode(errors="ignore"), now)
                axes = self.keys.axes(now)
                # Publish continuously: WBC stops the base if samples stop.
                self.vrjoy_publisher.Write(VRJoy(**axes))
                sys.stdout.write(
                    f"\rfwd {axes['ly']:+.0f}  left {-axes['lx']:+.0f}  ccw {-axes['rx']:+.0f}   "
                )
                sys.stdout.flush()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
            os.close(fd)
            print()


def main() -> None:
    ChannelFactoryInitialize(config.dds.domain_id, config.dds.interface)
    try:
        KeyboardJoyNode().run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
