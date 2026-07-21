import argparse
import faulthandler
import multiprocessing as mp
import os
import signal
import sys
import time
from collections.abc import Callable
from multiprocessing.context import SpawnProcess
from pathlib import Path


FULL_CAN_INTERFACES = ("can0", "can1", "can2")
ARMS_ONLY_CAN_INTERFACES = ("can1", "can0")
ARMS_ONLY_BASE_Z_M = 0.2


def suppress_output() -> None:
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_fd, 1)
    os.dup2(devnull_fd, 2)
    os.close(devnull_fd)


def run_silently(target: Callable[[], None]) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    suppress_output()
    target()


def run_hardware(arms_only: bool = False) -> None:
    faulthandler.enable(all_threads=True)
    from g7_openarm_lowlevel.hardware import main

    # Keep hardware errors visible; CAN/import failures must not be hidden.
    main(arms_only=arms_only)


def run_lowlevel() -> None:
    from g7_openarm_lowlevel.cli import main

    run_silently(main)


def run_state_estimator(
    arms_only: bool = False,
    fixed_base_z: float = ARMS_ONLY_BASE_Z_M,
) -> None:
    from g7_openarm_state_estimator.cli import main

    run_silently(
        lambda: main(arms_only=arms_only, fixed_base_z=fixed_base_z)
    )


def run_imu() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from g7_openarm_state_estimator.imu_node import main

    # Keep device discovery/configuration failures visible.
    main()


def run_wbc(fixed_base: bool = False) -> None:
    from g7_openarm_wbc.cli import main

    run_silently(lambda: main(fixed_base=fixed_base))


def run_hardware_viewer(fixed_base_z: float = ARMS_ONLY_BASE_Z_M) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from g7_openarm_mujoco.cli import hardware_viewer_main

    hardware_viewer_main(fixed_base_z=fixed_base_z)


def run_monitor() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from g7_openarm_monitor.cli import main

    main()


def check_can_interfaces(interfaces: tuple[str, ...]) -> None:
    missing = [
        interface
        for interface in interfaces
        if not Path("/sys/class/net", interface).exists()
    ]
    if missing:
        names = ", ".join(missing)
        raise RuntimeError(
            f"Missing CAN interface(s): {names}. Configure the required CAN "
            "interfaces before running the real-hardware deployment."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the real-hardware stack.")
    parser.add_argument(
        "--arms-only",
        action="store_true",
        help=(
            "use can1 for the left arm and can0 for the right arm; "
            "keep the base fixed at z=0.2 and open the target viewer"
        ),
    )
    return parser.parse_args()


def stop_processes(
    processes: list[SpawnProcess],
    timeout: float = 3.0,
) -> None:
    for process in reversed(processes):
        if process.is_alive():
            process.terminate()

    deadline = time.monotonic() + timeout
    for process in reversed(processes):
        remaining = deadline - time.monotonic()
        if remaining > 0:
            process.join(timeout=remaining)

    for process in reversed(processes):
        if process.is_alive():
            print(f"Force killing {process.name}...")
            process.kill()
        process.join()


def main() -> None:
    args = parse_args()
    # Spawned services inherit the deploy command line. Keep deployment-only
    # flags away from service-specific argparse parsers such as the monitor's.
    sys.argv = sys.argv[:1]
    interfaces = (
        ARMS_ONLY_CAN_INTERFACES if args.arms_only else FULL_CAN_INTERFACES
    )
    check_can_interfaces(interfaces)
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(
            target=run_hardware,
            args=(args.arms_only,),
            name="g7-hardware",
        ),
        ctx.Process(
            target=run_state_estimator,
            args=(args.arms_only, ARMS_ONLY_BASE_Z_M),
            name="g7-state-est",
        ),
        ctx.Process(target=run_lowlevel, name="g7-lowlevel"),
        ctx.Process(
            target=run_wbc,
            args=(args.arms_only,),
            name="g7-wbc",
        ),
        ctx.Process(target=run_monitor, name="g7-monitor"),
    ]
    if args.arms_only:
        processes.insert(
            1,
            ctx.Process(
                target=run_hardware_viewer,
                args=(ARMS_ONLY_BASE_Z_M,),
                name="g7-hardware-viewer",
            ),
        )
    else:
        processes.insert(
            1,
            ctx.Process(target=run_imu, name="g7-imu"),
        )

    for process in processes:
        process.start()

    try:
        while True:
            for process in processes:
                if not process.is_alive():
                    print(
                        f"\n{process.name} exited with code "
                        f"{process.exitcode}"
                    )
                    return
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nStopping real-hardware deployment...")
    finally:
        stop_processes(processes)


if __name__ == "__main__":
    main()
