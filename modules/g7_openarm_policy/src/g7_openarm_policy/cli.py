"""Demonstrations to a dataset, and a policy against demonstrations.

uv run scripts/policy.py convert --out datasets/nut
uv run scripts/policy.py check datasets/nut/train
uv run scripts/policy.py evaluate datasets/nut/holdout
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from .layout import CAMERAS


def _recordings(paths: list[Path]) -> list[Path]:
    files = [f for p in paths for f in (sorted(p.glob("*.npz")) if p.is_dir() else [p])]
    if not files:
        raise SystemExit(f"no recordings in {', '.join(map(str, paths))}")
    return files


def convert(args: argparse.Namespace) -> None:
    from g7_openarm_optitrack.kinematics import TcpKinematics

    from .episodes import Unusable, build
    from .lerobot import Writer

    cameras = tuple(args.cameras.split(","))
    if unknown := set(cameras) - set(CAMERAS):
        raise SystemExit(f"unknown cameras: {', '.join(unknown)}; there are {', '.join(CAMERAS)}")
    files = _recordings(args.recordings)
    if args.out.exists():
        if not args.replace:
            raise SystemExit(f"{args.out} is there already; --replace writes it again")
        if any(p.name not in ("train", "holdout") for p in args.out.iterdir()):
            raise SystemExit(f"{args.out} holds something else than a dataset; not touched")
        shutil.rmtree(args.out)
    kinematics = TcpKinematics()
    train, holdout = (
        Writer(args.out / name, cameras, args.fps, args.height) for name in ("train", "holdout")
    )
    used = 0
    for path in files:
        videos = args.videos or path.parent / "video"
        try:
            episode = build(
                path, videos, cameras, args.fps, kinematics, not args.keep_still, args.task
            )
            held = args.holdout > 0 and used % args.holdout == args.holdout - 1
            (holdout if held else train).add(episode)
        except Unusable as e:
            print(f"  left out  {path.stem}: {e}")
            continue
        used += 1
        where = "holdout" if held else "train"
        print(f"  {where:8}  {episode.trial}: {len(episode) / args.fps:.1f} s, {episode.task!r}")
        for note in episode.notes:
            print(f"            {note}")
    for writer in (train, holdout):
        if writer.lengths:
            writer.close()
    print(f"{used} of {len(files)} recordings in {args.out}")
    if not used:
        raise SystemExit(1)


def check(args: argparse.Namespace) -> None:
    from .evaluate import Dataset, describe

    print(describe(Dataset(args.dataset)))


def evaluate(args: argparse.Namespace) -> None:
    from .client import PolicyClient
    from .config import load
    from .evaluate import Dataset
    from .evaluate import evaluate as run

    server = load(args.config).server
    client = PolicyClient(args.host or server.host, args.port or server.port, timeout_s=60.0)
    try:
        print(run(Dataset(args.dataset), client, args.every, args.most))
    finally:
        client.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="policy.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("convert", help="recordings of the console to a LeRobot dataset")
    p.add_argument("recordings", nargs="*", type=Path, default=[Path("logs/recordings")])
    p.add_argument("--out", type=Path, required=True, help="gets train/ and holdout/")
    p.add_argument("--videos", type=Path, help="default: video/ next to the recording")
    p.add_argument("--cameras", default=",".join(CAMERAS), help="default: %(default)s")
    p.add_argument("--task", default="", help="use this text instead of the recorded one")
    p.add_argument("--fps", type=int, default=30, help="steps per second (default: %(default)s)")
    p.add_argument("--height", type=int, default=256, help="of the pictures; 0 = as recorded")
    p.add_argument("--holdout", type=int, default=10, metavar="N", help="every Nth is held out")
    p.add_argument("--keep-still", action="store_true", help="do not cut the still ends")
    p.add_argument("--replace", action="store_true", help="write over an earlier dataset")
    p.set_defaults(run=convert)

    p = commands.add_parser("check", help="what a dataset holds")
    p.add_argument("dataset", type=Path)
    p.set_defaults(run=check)

    p = commands.add_parser("evaluate", help="a running policy server against held-out trials")
    p.add_argument("dataset", type=Path)
    p.add_argument("--config", type=Path, default=Path("policy.toml"))
    p.add_argument("--host", help="default: policy.toml")
    p.add_argument("--port", type=int)
    p.add_argument("--every", type=float, default=0.5, help="seconds between the moments asked")
    p.add_argument("--most", type=int, default=400, help="moments asked at most")
    p.set_defaults(run=evaluate)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
