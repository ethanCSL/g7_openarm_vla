"""Drive the real base from the keyboard instead of the Quest joysticks.

Same node set as real_base.py, except that the VR joystick forwarder and the
monitor are replaced by one keyboard process that publishes rt/vrjoy (the
monitor is dropped because it would also read /dev/tty and swallow the keys).

Keys (hold to move; a terminal has no key-up event, so each axis expires
shortly after the last key repeat):
    w / s   forward / backward
    a / d   strafe left / right
    q / e   rotate left / right
    space   stop immediately
    + / -   raise / lower the speed scale
    Ctrl+C  quit
"""

import multiprocessing as mp
import os
import select
import signal
import sys
import termios
import time
import tty

from g7_openarm_config.config import Topics
from g7_openarm_config import general_config
from g7_openarm_utils.layout import ControlMode
from g7_openarm_utils.process import parse_launch_args, prepare_remote_hardware

from real_base import (
    ensure_sudo,
    run_hardware,
    run_lowlevel,
    run_mujoco,
    run_state_estimator,
    run_wbc,
    stop_processes,
)

KEY_HOLD_S = 0.6  # initial key-repeat delay is ~0.5 s, so bridge that gap
PUBLISH_HZ = 50.0
SCALE_STEP = 0.1

# key -> (VRJoy field, value). WBC maps vx=ly, vy=-lx, wz=-rx.
KEY_AXES = {
    "w": ("ly", 1.0),
    "s": ("ly", -1.0),
    "a": ("lx", -1.0),  # strafe left  (vy > 0)
    "d": ("lx", 1.0),  # strafe right
    "q": ("rx", -1.0),  # rotate left  (wz > 0)
    "e": ("rx", 1.0),  # rotate right
}
OPPOSITE = {"w": "s", "s": "w", "a": "d", "d": "a", "q": "e", "e": "q"}


def run_keyboard() -> None:
    """Publish a default arm target plus keyboard-derived rt/vrjoy."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    from unitree_sdk2py.core.channel import ChannelPublisher

    from g7_openarm_idl import Target, VRJoy
    from g7_openarm_mujoco.mujoco_node import load_hand_default_pose
    from g7_openarm_utils import ChannelFactoryInitialize
    from g7_openarm_vr.config import config

    ChannelFactoryInitialize(config.dds.domain_id, config.dds.interface)

    target_pub = ChannelPublisher(Topics.target, Target)
    target_pub.Init()
    vrjoy_pub = ChannelPublisher(Topics.vrjoy, VRJoy)
    vrjoy_pub.Init()

    default_pose = load_hand_default_pose()
    gripper = float(general_config.initial_gripper)
    target = Target(
        default_pose.left_target,
        default_pose.right_target,
        gripper,
        gripper,
        default_pose.look_at_point,
    )

    if not sys.stdout.isatty():
        raise SystemExit("control_base.py needs an interactive terminal for keyboard input.")
    fd = os.open("/dev/tty", os.O_RDONLY | os.O_NONBLOCK)
    saved = termios.tcgetattr(fd)
    tty.setcbreak(fd)  # no echo / line buffering; Ctrl+C still reaches the launcher

    def restore() -> None:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)

    def on_term(_signum: int, _frame: object) -> None:
        restore()
        sys.exit(0)

    signal.signal(signal.SIGTERM, on_term)

    expires: dict[str, float] = {}  # key -> monotonic time its axis goes idle
    scale = 0.5
    period = 1.0 / PUBLISH_HZ
    print(__doc__)

    try:
        while True:
            now = time.monotonic()
            while select.select([fd], [], [], 0)[0]:
                chunk = os.read(fd, 64).decode(errors="ignore").lower()
                if not chunk:
                    break
                for ch in chunk:
                    if ch in KEY_AXES:
                        expires.pop(OPPOSITE[ch], None)
                        expires[ch] = now + KEY_HOLD_S
                    elif ch == " ":
                        expires.clear()
                    elif ch in "+=":
                        scale = min(1.0, scale + SCALE_STEP)
                    elif ch in "-_":
                        scale = max(SCALE_STEP, scale - SCALE_STEP)

            axes = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0}
            for key in [k for k, t in expires.items() if t <= now]:
                del expires[key]
            for key in expires:
                field, value = KEY_AXES[key]
                axes[field] += value * scale

            target_pub.Write(target)
            vrjoy_pub.Write(
                VRJoy(
                    lx=max(-1.0, min(1.0, axes["lx"])),
                    ly=max(-1.0, min(1.0, axes["ly"])),
                    rx=max(-1.0, min(1.0, axes["rx"])),
                    ry=0.0,
                )
            )
            sys.stdout.write(
                f"\rscale={scale:.1f}  fwd={axes['ly']:+.2f} strafe={axes['lx']:+.2f} "
                f"turn={axes['rx']:+.2f}   "
            )
            sys.stdout.flush()
            time.sleep(period)
    finally:
        restore()


def main() -> None:
    args = parse_launch_args("Drive the real base from the keyboard.", controller=True)
    if ControlMode.parse(general_config.control_mode) is not ControlMode.BASE_ONLY:
        raise SystemExit(
            "scripts/control_base.py only runs with general.control_mode = 'base-only' "
            f"(got {general_config.control_mode!r}); "
            "use scripts/real_vr.py for the arms."
        )

    if args.remote_hardware:
        prepare_remote_hardware()
    else:
        from g7_openarm_hardware.imu import find_mti_port

        try:
            find_mti_port()
        except RuntimeError as exc:
            raise SystemExit(
                f"Cannot start the real base: {exc} "
                "Connect the Xsens MTi and check that Ubuntu detects it."
            ) from exc

        ensure_sudo()
    if not args.auto:
        from operator_console import run_console

        return run_console(sim=False, source="keyboard", remote=args.remote_hardware)
    ctx = mp.get_context("spawn")

    processes = [
        ctx.Process(target=run_mujoco, name="g7-mujoco-real"),
        ctx.Process(target=run_lowlevel, name="g7-lowlevel"),
        ctx.Process(target=run_state_estimator, name="g7-state-est"),
        ctx.Process(target=run_wbc, name="g7-wbc"),
        ctx.Process(target=run_keyboard, name="g7-keyboard"),
    ]
    if not args.remote_hardware:
        processes.insert(1, ctx.Process(target=run_hardware, name="g7-hardware"))

    for process in processes:
        process.start()

    try:
        while True:
            for process in processes:
                if not process.is_alive():
                    print(f"\n{process.name} exited with code {process.exitcode}")
                    return

            time.sleep(0.2)

    except KeyboardInterrupt:
        print("\nStopping all processes...")

    finally:
        stop_processes(processes, timeout=3.0)


if __name__ == "__main__":
    main()
