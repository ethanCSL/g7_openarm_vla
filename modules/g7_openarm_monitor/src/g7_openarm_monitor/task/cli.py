"""The robot and OptiTrack in a browser: collect data for any task, watch, look at it again.

    uv run scripts/task_monitor.py console               start programs, collect trials
    uv run scripts/task_monitor.py live                  the running robot, only to watch
    uv run scripts/task_monitor.py replay trial.npz      a recording, played back
    uv run scripts/task_monitor.py demo                  made-up trials, no robot needed
    uv run scripts/task_monitor.py export trial.npz      a recording as one HTML file
    uv run scripts/task_monitor.py record                only the recorder, at a terminal

`console` replaces a terminal for each program: the page starts and stops the OptiTrack
driver, the cameras, the recorder and the arms' controller. It is not a safety device: keep
the emergency stop at hand. This program itself sends nothing to the robot.
See modules/g7_openarm_monitor/README.md.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import sys
import threading
import webbrowser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g7_openarm_contact import config, recording
from g7_openarm_optitrack.calibration import Calibration
from g7_openarm_optitrack.config import OptiTrackConfig, enabled_arms
from g7_openarm_optitrack.dataset import DEFAULT_CALIBRATION

from . import demo, settings
from .bodies import Bodies
from .calibrate import Calibrator
from .cameras_cli import cmd_cameras
from .console import Console
from .export import reports, write_page
from .monitor import Monitor
from .programs import ProgramError, Programs
from .recorder import record
from .server import serve
from .settings import DEFAULT_PATH
from .sources import LiveSource, ReplaySource, Streams

LOG_DIR = Path("logs") / "recordings"
STATUS_FILE = "recorder.json"
PORT = 8765


def _arms(path: Path) -> Calibration | None:
    if path.exists():
        return Calibration.load(path)
    print(f"no arm calibration ({path}): OptiTrack and the joint angles cannot be compared")
    return None


def _terminal_closed(number: int, frame: object) -> None:
    """Ends as with Ctrl+C: what this started has sessions of its own and would run on. Nothing
    can be printed any more, and trying to must not keep it from stopping them."""
    sys.stdout = sys.stderr = open(os.devnull, "w")  # noqa: SIM115
    raise KeyboardInterrupt


def _still_stopping(number: int, frame: object) -> None:
    """Asked again while it stops its programs: leaving now would leave the rest running."""
    if number == signal.SIGHUP:
        sys.stdout = sys.stderr = open(os.devnull, "w")  # noqa: SIM115
        return
    with contextlib.suppress(OSError):
        os.write(1, b"\nstill stopping what the page started, please wait\n")


def _run(monitor: Monitor, args: argparse.Namespace, console: Console | None = None) -> None:
    task, server = serve(monitor, args.host, args.port, console)
    print(monitor.source.describe())
    where = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    url = f"http://{where}:{server.server_address[1]}/"
    if console:
        # After the #, so it is not sent, and the page takes it out of the address.
        url += f"#key={console.key}"
        print(f"Open {url}   Ctrl+C: quit, and stop what the page started")
        print("without the key in the address, the page can only be watched")
    else:
        print(f"watching only, nothing is sent to the robot. Open {url}   Ctrl+C: quit")
    if args.host == "0.0.0.0":
        print("other computers on this network can open it too, with this computer's address")
    if args.open:
        webbrowser.open(url)
    if console:  # not before: with the port taken, another console is in use
        threading.Thread(target=console.programs.end_leftover_mocap, daemon=True).start()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, _terminal_closed)
    try:
        task.run()
    except KeyboardInterrupt:
        print()
    finally:
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(number, _still_stopping)
        if console:
            console.close()
        server.shutdown()
        monitor.source.close()


def cmd_live(args: argparse.Namespace) -> None:
    opti = OptiTrackConfig.load().with_overrides(args.opti_domain, args.opti_interface)
    cfg = settings.load(args.settings)
    monitor = Monitor(
        LiveSource(opti, config.load(args.config)),
        _arms(args.arms),
        args.out / STATUS_FILE,
        cfg.mocap.off_mm,
    )
    console = None
    if args.command == "console":
        programs = Programs(cfg, opti.domain_id, Path("logs") / "console")
        moving = enabled_arms()
        bodies = {role: opti.body(role) for role in ("base", *moving)}
        calibrator = Calibrator(programs, monitor.source, moving, bodies, args.arms)
        chosen = Bodies(programs, bodies, monitor.source.forget)
        console = Console(
            cfg, programs, args.out, args.out / STATUS_FILE, calibrator=calibrator, bodies=chosen
        )
        monitor.needed = console.needs
        try:
            programs.start("recorder")  # it only listens
        except ProgramError as e:  # one is left from before; the page shows it
            print(f"recorder: {e}")
        # The robot computer may take a while to answer, or be off.
        threading.Thread(target=programs.find_robot, daemon=True).start()
    _run(monitor, args, console)


def cmd_record(args: argparse.Namespace) -> None:
    opti = OptiTrackConfig.load().with_overrides(args.opti_domain, args.opti_interface)
    cfg = config.load(args.config)
    record(Streams(opti, cfg), cfg, args.out, args.out / STATUS_FILE, args.task)


def cmd_replay(args: argparse.Namespace) -> None:
    source = ReplaySource(recording.load(args.recording, every_body=True), args.speed)
    _run(Monitor(source, _arms(args.arms)), args)


def cmd_demo(args: argparse.Namespace) -> None:
    names = list(demo.TRIALS) if args.out else [args.trial]
    recs, arms = demo.recordings(names, args.seed, args.config, args.jobs)
    if args.out:
        _write(recs, arms, args, demo=True)
    else:
        _run(Monitor(ReplaySource(recs[0], args.speed), arms), args)


def cmd_export(args: argparse.Namespace) -> None:
    args.out = args.out or args.recording[0].with_suffix(".html")
    recs = [recording.load(path, every_body=True) for path in args.recording]
    _write(recs, _arms(args.arms), args)


def _write(
    recs: list[recording.RawRecording],
    arms: Calibration | None,
    args: argparse.Namespace,
    demo: bool = False,
) -> None:
    with ProcessPoolExecutor(args.jobs) as pool:
        write_page(list(pool.map(reports, recs, [arms] * len(recs))), args.out, demo)
    size = args.out.stat().st_size / 1e6
    print(f"{len(recs)} trials, {size:.1f} MB, opens in any browser: {args.out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config", type=Path, default=config.DEFAULT_PATH, help="default: %(default)s"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    page = argparse.ArgumentParser(add_help=False)
    page.add_argument(
        "--host",
        default="127.0.0.1",
        help="0.0.0.0 lets other computers and phones on the network watch (default: %(default)s)",
    )
    page.add_argument("--port", type=int, default=PORT, help="default: %(default)s")
    page.add_argument(
        "--open", action="store_true", help="open the page in this computer's browser"
    )

    calibrated = argparse.ArgumentParser(add_help=False)
    calibrated.add_argument(
        "--arms", type=Path, default=DEFAULT_CALIBRATION, help="default: %(default)s"
    )

    set_up = argparse.ArgumentParser(add_help=False)
    set_up.add_argument("--settings", type=Path, default=DEFAULT_PATH, help="default: %(default)s")
    streams = argparse.ArgumentParser(add_help=False)
    streams.add_argument("--opti-domain", type=int, help="override optitrack.domain_id")
    streams.add_argument("--opti-interface", help="override optitrack.interface")
    streams.add_argument("--out", type=Path, default=LOG_DIR, help="default: %(default)s")

    for name, text in (
        ("console", "start programs, collect trials, watch"),
        ("live", "the running robot and OptiTrack, only to watch"),
    ):
        p = sub.add_parser(name, parents=[page, calibrated, set_up, streams], help=text)
        p.set_defaults(func=cmd_live)

    p = sub.add_parser("record", parents=[streams], help="the recorder; `console` starts this")
    p.add_argument("--task", default="", help="what is done, kept with every trial")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("cameras", parents=[set_up], help="the cameras; `console` starts this")
    p.add_argument("--list", action="store_true", help="what is plugged in, and in which port")
    p.add_argument(
        "--fetch", action="store_true", help="copy the videos that are still on the other computer"
    )
    p.add_argument("--fake", action="store_true", help="test pictures, no camera needed")
    p.add_argument("--serve", action="store_true", help="lend them to a console elsewhere")
    p.add_argument("--once", action="store_true", help="with --serve: until no console needs them")
    p.add_argument("--console", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--out", type=Path, default=LOG_DIR / "video", help="default: %(default)s")
    p.set_defaults(func=cmd_cameras)

    p = sub.add_parser("replay", parents=[page, calibrated], help="a recording, played back")
    p.add_argument("recording", type=Path)
    p.add_argument("--speed", type=float, default=1.0)
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("demo", parents=[page], help="made-up trials, no robot needed")
    p.add_argument("trial", nargs="?", choices=demo.TRIALS, default="together")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--out", type=Path, help="write the console as one HTML file to try out")
    p.add_argument("--jobs", type=int, default=4)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("export", parents=[calibrated], help="recordings as one HTML file")
    p.add_argument("recording", nargs="+", type=Path)
    p.add_argument("--out", type=Path, help="default: next to the first recording")
    p.add_argument("--jobs", type=int, default=4)
    p.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e)) from e


if __name__ == "__main__":
    main(sys.argv[1:])
