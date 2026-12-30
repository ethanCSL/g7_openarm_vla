"""Drive the real base from the keyboard (g7_openarm_vr.keyboard_joy).

Opens the operator console with the keyboard source (`drive w`, ...); the page of
scripts/task_monitor.py console starts it that way and sends the held keys. With
--auto: the real-robot node set of real_vr.py, with the Quest replaced by held
keys for rt/vrjoy. Nothing publishes rt/target: WBC holds the hands where
they start, relative to the base. The monitor is left out because it would
also read the terminal.

Needs a control_mode with the base enabled (wbc, base-only, left-arm,
right-arm), on both computers. G7_CONTROL_MODE=base-only gives it for one run,
without a change to config.toml.
"""

import multiprocessing as mp
import os
import signal
import sys
import time
from collections.abc import Callable
from datetime import datetime
from multiprocessing.context import SpawnProcess
from pathlib import Path

from g7_openarm_config import general_config
from g7_openarm_utils.layout import BASE_ENABLED
from g7_openarm_utils.process import parse_launch_args, prepare_remote_hardware

LOG_ROOT = Path("logs")


def build_log_path(folder_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return LOG_ROOT / folder_name / f"{timestamp}.log"


def redirect_output_to_file(log_path: Path) -> None:
    if general_config.debugging:
        log_path.parent.mkdir(parents=True, exist_ok=True)

        log_fd = os.open(
            str(log_path),
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o644,
        )

        os.dup2(log_fd, 1)  # stdout
        os.dup2(log_fd, 2)  # stderr

        os.close(log_fd)
    else:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)

        os.dup2(devnull_fd, 1)  # stdout
        os.dup2(devnull_fd, 2)  # stderr

        os.close(devnull_fd)


def run_silently(target: Callable[[], None], folder_name: str) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    log_path = build_log_path(folder_name)
    redirect_output_to_file(log_path)
    target()


def run_mujoco() -> None:
    from g7_openarm_mujoco.mujoco_node import main

    run_silently(lambda: main(is_sim=False, is_vr=True, is_hommi=False), "mujoco")


def run_hardware() -> None:
    from g7_openarm_hardware.hardware_node import main

    run_silently(main, "hardware")


def run_lowlevel() -> None:
    from g7_openarm_lowlevel.lowlevel_node import main

    run_silently(lambda: main(initial=False), "lowlevel")


def run_state_estimator() -> None:
    from g7_openarm_state_estimator.odom_node import main

    run_silently(main, "state-estimator")


def run_wbc() -> None:
    from g7_openarm_wbc.wbc_node import main

    run_silently(lambda: main(is_vr=True, track_target=False), "wbc")


def run_keyboard() -> None:
    # Ctrl+C is handled by the launcher; SIGTERM must still restore the terminal.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(0))

    from g7_openarm_vr.keyboard_joy import main

    main()


def stop_processes(
    processes: list[SpawnProcess],
    timeout: float = 3.0,
) -> None:
    # send SIGTERM
    for process in processes:
        if process.is_alive():
            process.terminate()

    deadline = time.monotonic() + timeout

    # wait for 3 seconds
    for process in processes:
        remaining = deadline - time.monotonic()

        if remaining > 0:
            process.join(timeout=remaining)

    # send SIGKILL
    for process in processes:
        if process.is_alive():
            print(f"Force killing {process.name}...")
            process.kill()

    for process in processes:
        process.join()


def main() -> None:
    args = parse_launch_args("Drive the real base from the keyboard.", controller=True)
    if not BASE_ENABLED:
        raise SystemExit(
            "scripts/control_base.py needs the base enabled in general.control_mode "
            f"(wbc, base-only, left-arm or right-arm; got {general_config.control_mode!r})."
        )
    if args.auto and not sys.stdin.isatty():
        raise SystemExit("scripts/control_base.py --auto needs an interactive terminal.")

    if args.remote_hardware:
        prepare_remote_hardware()
    else:
        from g7_openarm_hardware.imu import find_mti_port
        from real import ensure_sudo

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
        ctx.Process(target=run_keyboard, name="g7-keyboard"),
        ctx.Process(target=run_wbc, name="g7-wbc"),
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
