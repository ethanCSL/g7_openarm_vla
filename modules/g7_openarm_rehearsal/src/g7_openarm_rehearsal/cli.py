"""Rehearse a day in the lab with nothing connected.

    uv run scripts/rehearsal.py setup [--task bolt|peg|connector] [--held-by left|fixture]
    uv run scripts/rehearsal.py run [chain ...]       the whole day, or parts of it, checked
    uv run scripts/rehearsal.py quest                 the person with the Quest
    uv run scripts/rehearsal.py fault untracked bolt  break something; `fault` alone: mend it

To play it by hand, `setup`, then in two terminals

    cd logs/rehearsal/thor        && source ../env.sh && uv run scripts/real_robot.py
    cd logs/rehearsal/controller  && source ../env.sh && uv run scripts/task_monitor.py console

and `quest` in a third. Every command of the lab works in those folders as it does there: the
motors, `ros2`, ssh, the cameras and the Quest are pretended, the rest is the real thing. The
pretended robot has DDS domains of its own and refuses to run on the real ones.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .byhand import SECONDS, begin
from .lab import FAULTS, TASKS, read_faults, set_faults

FOLDER = Path("logs") / "rehearsal"
CHAINS = (
    *("poses", "again", "guided", "sweep", "parts"),
    *("weights", "trials", "data", "faults", "drive"),
)


def cmd_setup(args: argparse.Namespace) -> None:
    from .setup import make

    make(args.folder, args.task, args.held_by, args.seed)
    print(f"{args.folder}: ready. In {args.folder}/thor and /controller: source ../env.sh")


def cmd_run(args: argparse.Namespace) -> None:
    from .chain import run

    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise SystemExit(
            "no screen here, and the arms' controller opens a window: Xvfb :99 & export DISPLAY=:99"
        )
    raise SystemExit(run(args.folder, args.chain, args.trials))


def cmd_quest(args: argparse.Namespace) -> None:
    from .setup import environment

    os.chdir(args.folder / "controller")
    env = environment(args.folder)
    os.execvpe(sys.executable, [sys.executable, "-u", "-m", "g7_openarm_rehearsal.quest"], env)


def cmd_fault(args: argparse.Namespace) -> None:
    faults = read_faults(args.folder) if args.kind else {}
    if args.kind:
        faults[args.kind] = args.what or ["on"]
    set_faults(args.folder, faults)
    for kind, what in faults.items():
        print(f"{kind} {' '.join(what)}: {FAULTS[kind]}")
    if not faults:
        print("nothing is broken")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--folder", type=Path, default=FOLDER, help="default: %(default)s")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("setup", help="make the two computers' folders, afresh")
    p.add_argument("--task", choices=TASKS, default="bolt")
    p.add_argument("--held-by", choices=("left", "fixture"), default="left")
    p.add_argument("--seed", type=int, default=1, help="marker places, joint errors, noise")
    p.set_defaults(func=cmd_setup)

    p = sub.add_parser("run", help="play the day with every program and check what comes out")
    p.add_argument("chain", nargs="*", help=f"default: all, {' '.join(CHAINS)}")
    p.add_argument("--trials", type=int, default=2, help="recorded in `trials`")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("hand", help="put the parts together by hand, for `contact_data.py record`")
    p.add_argument("what", choices=SECONDS)
    p.set_defaults(func=lambda args: print(f"{begin(args.folder, args.what):.0f} s"))

    p = sub.add_parser("quest", help="a pretended Quest: does a trial whenever one is recorded")
    p.set_defaults(func=cmd_quest)

    p = sub.add_parser("fault", help="break something while it runs, or mend everything")
    p.add_argument("kind", nargs="?", choices=FAULTS)
    p.add_argument("what", nargs="*", help="which rigid body, or which camera's serial number")
    p.set_defaults(func=cmd_fault)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
