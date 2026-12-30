"""Look through what was collected, in LeRobot's dataset visualizer, on this computer.

    uv run scripts/dataset_viewer.py                       logs/recordings and datasets/
    uv run scripts/dataset_viewer.py datasets/nut/train    one dataset, or one folder
    uv run scripts/dataset_viewer.py --prepare             only build the page, then quit

It reads the console's recordings as they are, nothing has to be converted first. It changes
nothing and sends nothing anywhere. See README.md next to this file.
"""

from __future__ import annotations

import argparse
import os
import signal
import time
import webbrowser
from pathlib import Path

from .library import Library
from .server import HERE, serve
from .site import Site, SiteError, build
from .trials import Reader, tidy

USUAL = [Path("logs") / "recordings", Path("datasets")]
CACHE = Path.home() / ".cache" / "g7_openarm" / "dataset-viewer"
PORT = 8770
KEEP_S = 14 * 86400.0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dataset_viewer.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("paths", nargs="*", type=Path, help="default: logs/recordings and datasets")
    parser.add_argument("--open", action="store_true", help="open the browser")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0: also for other computers")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--cache", type=Path, default=CACHE, help="default: %(default)s")
    parser.add_argument("--prepare", action="store_true", help="only build the page, then quit")
    args = parser.parse_args(argv)
    if lost := [str(path) for path in args.paths if not path.exists()]:
        raise SystemExit(f"not found: {', '.join(lost)}")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    os.nice(10)  # the arms may be running on this computer; ffmpeg and the page inherit it
    try:
        where = build(args.cache)
        if args.prepare:
            print(f"ready: {where}")
            return
        videos = args.cache / "videos"
        tidy(videos, KEEP_S, time.time())
        library = Library(args.paths or USUAL, Reader(videos))
        site = Site(where)
    except SiteError as e:
        raise SystemExit(str(e)) from e
    except KeyboardInterrupt:
        raise SystemExit("stopped") from None
    try:
        server = serve(library, site, args.host, args.port)
    except OSError as e:
        site.close()
        raise SystemExit(f"port {args.port} is taken ({e}); try --port {args.port + 1}") from e
    url = f"http://{'localhost' if args.host in (*HERE, '0.0.0.0') else args.host}:{args.port}/"
    print(f"Open {url}   Ctrl+C: quit")
    if args.host not in HERE:
        print("every computer on this network can look at the recordings, with this one's address")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
        site.close()
