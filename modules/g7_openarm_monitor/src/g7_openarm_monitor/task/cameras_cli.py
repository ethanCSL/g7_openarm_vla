"""`task_monitor.py cameras`: which part of the work this computer does."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from g7_openarm_config import cameras as layout
from g7_openarm_config import find_config_path

from . import cameras, remote_cameras, settings
from .programs import CAMERAS_NICE, over_ssh, start_cameras_there
from .video import packer


def cmd_cameras(args: argparse.Namespace) -> None:
    """On the computer that they are plugged into: reads them. Elsewhere: gets them from there."""
    cfg = settings.load(args.settings)
    path = find_config_path().with_name(layout.CAMERAS_FILENAME)
    places = layout.read(path)
    here = args.serve or layout.is_here(places.address)
    if args.list:
        _list_cameras(places, here, cfg.robot)
        return
    if args.fetch:
        _fetch_videos(places, here, args.out)
        return

    def opened(ahead: Callable[[], float] = lambda: 0.0, finished: Any = None) -> cameras.Cameras:
        size, fps = cfg.cameras.size, cfg.cameras.fps
        previews = cameras.PREVIEWS if finished is None else remote_cameras.SERVED
        more = {} if finished is None else {"finished": finished}
        if args.fake:
            return cameras.Cameras(cameras.fakes(size, fps, ahead), args.out, previews, **more)
        placed = cameras.Placed(path, size, fps, ahead)
        return cameras.Cameras(placed.stations() or [], args.out, previews, placed, **more)

    signal.signal(signal.SIGTERM, signal.default_int_handler)
    # Someone else on this computer may have them already, e.g. where both computers are one.
    elsewhere = not here or (args.console and remote_cameras.reachable(places.address))
    try:
        if args.serve or (here and places.address and not args.console and not args.fake):
            _serve_cameras(opened, places, args)
        elif elsewhere and not args.fake:
            start = partial(start_cameras_there, cfg.robot) if cfg.robot.ssh else None
            print(f"the cameras are on {places.address}")
            far = remote_cameras.Remote(places.address, args.out, start_there=start)
            far.run(cameras.read_input())
        else:
            running = opened()
            print("pictures: " + ", ".join(f"{s.name} ({s.kind})" for s in running.stations))
            print("start NAME: record a video of each   stop: end them   Ctrl+D: quit")
            try:
                running.run(cameras.read_input())
            finally:
                running.close()
    except KeyboardInterrupt:
        print()


def _serve_cameras(opened: Any, places: layout.Layout, args: argparse.Namespace) -> None:
    os.nice(CAMERAS_NICE)  # the arms' controller on this computer has to answer within 50 ms
    try:
        service = remote_cameras.Service(opened, args.out, places.address, once=args.once)
    except OSError as e:
        address = f"{places.address}:{remote_cameras.PORT}"
        raise SystemExit(f"cannot listen on {address}: {e.strerror}. Is one running?") from e
    print("\n".join(layout.table(places, [] if args.fake else layout.plugged())))
    print(f"videos are packed by {packer().split()[0]} into {args.out}")
    print(f"waiting for the console at {places.address}:{service.port}   Ctrl+C: quit", flush=True)
    try:
        service.run()
    finally:
        service.close()


def _list_cameras(places: layout.Layout, here: bool, robot: settings.RobotSettings) -> None:
    if here:
        print("\n".join(layout.table(places, layout.plugged())))
        return
    print(f"on {places.address}:")
    try:
        line = remote_cameras.Line(places.address, remote_cameras.PORT)
        print("\n".join(json.loads(line.get("/plugged"))))
    except (OSError, remote_cameras.Refused) as e:
        script = f"cd {robot.directory} && .venv/bin/python scripts/task_monitor.py cameras --list"
        if not robot.ssh or subprocess.run(over_ssh(robot, script)).returncode:
            raise SystemExit(
                f"the camera program does not run there ({e}). On that computer, type\n"
                "  uv run scripts/task_monitor.py cameras --list"
            ) from e


def _fetch_videos(places: layout.Layout, here: bool, out: Path) -> None:
    if here:
        raise SystemExit("the cameras are on this computer, and so are their videos")
    line = remote_cameras.Line(places.address, remote_cameras.PORT)
    try:
        done = remote_cameras.Copying(line, out, lambda: True).round()
    except (OSError, remote_cameras.Refused) as e:
        raise SystemExit(f"cannot copy from {places.address}: {e}") from e
    print(f"{done} trials copied, nothing is left there" if done else "nothing is left there")
