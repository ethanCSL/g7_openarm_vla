import multiprocessing as mp
import os
import signal
import subprocess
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

    run_silently(lambda: main(is_vr=True, log_tracking=True), "wbc")


def run_vr() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    from g7_openarm_vr.vr_node import main

    main()


def run_monitor() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    from g7_openarm_monitor.monitor_node import main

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


def ensure_sudo() -> None:
    """Ask for the sudo password once, before the monitor takes over the terminal.

    The hardware node's CANHelper configures the CAN interfaces through sudo;
    sudo caches the credential per terminal, so the spawned node reuses it.
    """
    if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0:
        return
    print("CAN interface setup needs sudo:")
    subprocess.run(["sudo", "-v"], check=True)


def main() -> None:
    args = parse_launch_args("Run the real robot with the Quest VR teleoperation.", controller=True)
    if args.remote_hardware:
        prepare_remote_hardware()
    elif BASE_ENABLED:
        from g7_openarm_hardware.imu import find_mti_port

        try:
            find_mti_port()
        except RuntimeError as exc:
            raise SystemExit(
                f"Cannot start real VR with the base enabled: {exc} "
                "Connect the Xsens MTi and check that Ubuntu detects it."
            ) from exc

    if not args.remote_hardware:
        ensure_sudo()
    if not args.auto:
        from operator_console import run_console

        return run_console(sim=False, source="vr", remote=args.remote_hardware)
    ctx = mp.get_context("spawn")

    processes = [
        ctx.Process(target=run_mujoco, name="g7-mujoco-real"),
        ctx.Process(target=run_lowlevel, name="g7-lowlevel"),
        ctx.Process(target=run_state_estimator, name="g7-state-est"),
        ctx.Process(target=run_vr, name="g7-vr"),
        ctx.Process(target=run_monitor, name="g7-monitor"),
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
