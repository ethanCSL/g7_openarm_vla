"""Replay recordings in simulation, measure how far off it is, find the parameters.

    rehearse   play made-up trials with parameters that are known  (simulator)
    record     turn them into processed recordings                 (workspace)
    check      which windows of the recordings can be replayed     (nothing)
    replay     errors of the replays with given parameters         (simulator)
    identify   find the parameters, report.md and result.json      (simulator)

With ``--sim isaac`` run it with Isaac Sim's Python; everything else runs in the workspace.
"""

# ruff: noqa: RUF001  notes for the report are in Chinese

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from .identify import Problem, search
from .kinematics import ArmKinematics
from .placement import Placer
from .task import Task, load
from .trials import Trial, Window, choose, cut, load_trials

ASSETS = "~/g7_openarm_isaac"


def _folders(args: argparse.Namespace) -> list[Path]:
    return [Path(f).expanduser() for f in (*args.assets, ".")]


def _find(args: argparse.Namespace, name: str) -> Path:
    for folder in _folders(args):
        if (folder / name).exists():
            return folder
    raise SystemExit(f"{name} is in none of {', '.join(map(str, _folders(args)))}: see --assets")


@contextmanager
def _simulator(args: argparse.Namespace, task: Task, held_by: str) -> Iterator[Any]:
    if args.sim == "mujoco":
        from .mujoco_sim import MujocoSimulator, shape_from

        if held_by != "fixture":
            raise SystemExit("--sim mujoco only knows a fixed part that does not move")
        if not task.mujoco:
            raise SystemExit(f"{args.task} has no [mujoco] section: use --sim isaac")
        sim = MujocoSimulator(task, shape_from(task.mujoco), _folders(args), args.workers)
        try:
            yield sim
        finally:
            sim.close()
        return
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    from .isaac.world import IsaacWorld

    # Leaving without closing the app, or closing it after an error, can hang for good.
    code = 1
    try:
        yield IsaacWorld(task, _find(args, task.parts[task.moving].usd), args.envs, held_by)
        code = 0
    except Exception:
        import traceback

        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        del app
        os._exit(code)


def _values(args: argparse.Namespace, task: Task) -> dict[str, float]:
    """The task file's initial values, then --parameters, then every --set."""
    from .report import load_values

    out = {p.name: p.initial for p in task.space.all}
    given = load_values(args.parameters) if args.parameters else {}
    for text in args.set:
        name, _, value = text.partition("=")
        given[name] = float(value)
    if wrong := sorted(set(given) - set(out)):
        raise SystemExit(f"no such parameters: {wrong}; the task has {sorted(out)}")
    return out | given


def _paths(texts: Sequence[str]) -> list[Path]:
    out: list[Path] = []
    for text in texts:
        path = Path(text)
        out += sorted(path.glob("*.npz")) if path.is_dir() else [path]
    return out


def _held_by(trials: Sequence[Trial]) -> str:
    found = {t.held_by for t in trials}
    if len(found) > 1:
        raise SystemExit(f"recordings with the fixed part in {sorted(found)}: one at a time")
    return found.pop()


def _describe(trials: Sequence[Trial], windows: Sequence[Window]) -> str:
    lines = []
    for k, trial in enumerate(trials):
        mine = [w for w in windows if w.trial == k]
        mated = sum(bool(trial.mated[w.start]) for w in mine)
        lines.append(
            f"{trial.name}: {len(trial) / trial.hz:.1f} s, {len(mine)} windows, "
            f"{mated} of them mated; {100 * trial.seen.mean():.0f}% tracked"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------- commands


def cmd_rehearse(args: argparse.Namespace) -> None:
    from . import rehearsal

    task, out = load(args.task), Path(args.out)
    values = _values(args, task)
    args.envs = args.trials
    kin = ArmKinematics(_find(args, task.robot.urdf) / task.robot.urdf, task.robot.hands["right"])
    motions = args.motions or list(task.motions) or list(rehearsal.SCRIPTS)
    scripts = [motions[i % len(motions)] for i in range(args.trials)]
    programmes = rehearsal.session(kin, task, scripts, args.seed)
    rng = np.random.default_rng([args.seed, 1])
    spin = rng.uniform(*args.spin, args.trials)
    # Friction is not the same all along a joint, nor from one trial to the next.
    uneven = np.exp(rng.normal(0.0, args.uneven, (args.trials, 14)))
    with _simulator(args, task, "fixture") as sim:
        began = time.monotonic()
        same = {k: np.full(args.trials, v) for k, v in values.items()}
        played = sim.play(programmes, same, rehearsal.hole_in_base(kin, task), spin, uneven)
        out.mkdir(parents=True, exist_ok=True)
        played.save(out / "played.npz")
        names = [f"{name}{i:02d}" for i, name in enumerate(scripts)]
        (out / "truth.json").write_text(json.dumps(values, indent=2) + "\n")
        (out / "names.json").write_text(json.dumps(names) + "\n")
        print(f"{args.trials} trials in {time.monotonic() - began:.0f} s: {out / 'played.npz'}")


def cmd_record(args: argparse.Namespace) -> None:
    from .rehearsal import Played, recordings

    task, folder = load(args.task), Path(args.folder)
    names = json.loads((folder / "names.json").read_text())
    out = Path(args.out) if args.out else folder / "trials"
    out.mkdir(parents=True, exist_ok=True)
    played = Played.load(folder / "played.npz")
    for path in recordings(played, names, task, out, args.seed, args.noise):
        print(path)


def cmd_check(args: argparse.Namespace) -> None:
    task = load(args.task)
    trials = load_trials(_paths(args.trials), task)
    print(_describe(trials, cut(trials, task)))


def _error_lines(problem: Problem, points: np.ndarray, names: Sequence[str]) -> str:
    lines, costs = [], problem.cost(points)
    for name, point, cost in zip(names, points, costs, strict=True):
        errors = problem.loss.errors(problem.replay(point[None]))
        each = "  ".join(f"{k} {np.median(v):.3f}" for k, v in errors.items())
        lines.append(f"{name}: cost {cost:.2f}, median rms {each}")
    return "\n".join(lines)


def cmd_replay(args: argparse.Namespace) -> None:
    task = load(args.task)
    values = _values(args, task)
    trials = load_trials(_paths(args.trials), task)
    windows = choose(cut(trials, task), trials, args.windows, args.seed)
    print(_describe(trials, windows))
    placer = Placer(task, str(_find(args, task.robot.urdf)))
    with _simulator(args, task, _held_by(trials)) as sim:
        problem = Problem(task, sim, trials, windows, placer)
        print(_error_lines(problem, task.space.to_unit(values)[None], ["these parameters"]))


def cmd_identify(args: argparse.Namespace) -> None:
    from .report import Result, load_values
    from .sensitivity import analyse, most_telling

    task, out = load(args.task), Path(args.out)
    trials = load_trials(_paths(args.trials), task)
    windows = cut(trials, task)
    print(_describe(trials, windows))
    if len(trials) <= args.held_out:
        raise SystemExit(f"{len(trials)} recordings, none left with {args.held_out} held out")
    # Spread over the session, so that both halves have every kind of motion.
    order = np.random.default_rng(args.seed).permutation(len(trials))
    unseen = set(order[: args.held_out].tolist())
    parts = [[w for w in windows if (w.trial in unseen) == held] for held in (False, True)]
    # Every search gets recordings of its own. What the model cannot describe is the same in all
    # windows of a recording, so only other recordings show how much an answer is worth.
    use = [k for k in range(len(trials)) if k not in unseen]
    apart = args.searches if len(use) >= 2 * args.searches else 1
    subsets = [set(use[k % apart :: apart]) for k in range(args.searches)]
    test = choose(parts[1], trials, args.windows, args.seed)
    placer = Placer(task, str(_find(args, task.robot.urdf)))
    space, start = task.space, task.space.to_unit(_values(args, task))
    truth = load_values(args.truth) if args.truth else None
    began = time.monotonic()

    def say(text: str) -> None:
        print(f"[{time.monotonic() - began:5.0f} s] {text}", flush=True)

    with _simulator(args, task, _held_by(trials)) as sim:
        searches, fit = [], []
        for k, subset in enumerate(subsets):
            mine = [w for w in parts[0] if w.trial in subset]
            mine = choose(mine, trials, args.windows * args.pick_from, args.seed + k)
            problem = Problem(task, sim, trials, mine, placer)
            if len(mine) > args.windows:
                problem = problem.only(most_telling(problem, start, args.windows))
            fit += [w for w in problem.windows if w not in fit]
            say(
                f"search {k + 1} of {args.searches}: {len(problem.windows)} of {len(mine)} windows "
                f"from {', '.join(trials[i].name for i in sorted(subset))}"
            )
            rng = np.random.default_rng([args.seed, k])
            at = start if k == 0 else rng.uniform(0.2, 0.8, len(space))
            searches.append(
                search(problem, args.generations, args.population, seed=k, start=at, report=say)
            )
        problem = Problem(task, sim, trials, fit, placer)
        costs = problem.cost(np.stack([s.best for s in searches]))
        # A search that ended somewhere worse does not count as a second opinion.
        good = [s for s, c in zip(searches, costs, strict=True) if c < 1.3 * costs.min() + 0.05]
        middle = np.mean([s.best for s in good], axis=0)
        together = float(problem.cost(middle[None])[0])
        best = middle if together < costs.min() else searches[int(np.argmin(costs))].best
        say(f"costs {np.round(costs, 3).tolist()}; what can be told apart")
        sensitivity = analyse(problem, best)
        held = Problem(task, sim, trials, test, placer) if test else problem
        points = np.stack([start, best])
        before_after = held.cost(points)
        errors = {
            when: held.loss.errors(held.replay(p[None]))
            for when, p in zip(("before", "after"), points, strict=True)
        }
        result = Result(
            space=space,
            task=task.name,
            simulator=args.sim,
            searches=good,
            costs=costs.tolist(),
            best=best,
            sensitivity=sensitivity,
            fitted=[t.name for k, t in enumerate(trials) if k not in unseen],
            held_out=[t.name for k, t in enumerate(trials) if k in unseen],
            windows=(len(fit), len(test)),
            errors=errors,
            cost={"before": float(before_after[0]), "after": float(before_after[1])},
            truth=truth,
        )
        if truth:
            result.notes.append(
                "在辨識用的短窗上，真值的正規化誤差是 "
                f"{float(problem.cost(space.to_unit(truth)[None])[0]):.3f}，"
                f"找到的值是 {float(problem.cost(best[None])[0]):.3f}。"
            )
        say(str(result.save(out)))


# ---------------------------------------------------------------- arguments


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(required=True, metavar="COMMAND")

    def add(name: str, run: Any, simulates: bool, parameters: bool) -> argparse.ArgumentParser:
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        p.add_argument("--task", default="real2sim/m16_nut.toml", help="task file")
        p.add_argument("--seed", type=int, default=0)
        if simulates:
            p.add_argument("--sim", choices=("isaac", "mujoco"), default="isaac")
            p.add_argument("--assets", nargs="+", default=[ASSETS], help="folders with the models")
            p.add_argument("--envs", type=int, default=256, help="replays at once in Isaac Sim")
            cores = max((os.cpu_count() or 2) - 2, 1)
            p.add_argument("--workers", type=int, default=cores, help="processes for MuJoCo")
        if parameters:
            p.add_argument("--parameters", help="result.json, or a JSON file with name: value")
            p.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE")
        return p

    p = add("rehearse", cmd_rehearse, True, True)
    p.add_argument("out")
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--motions", nargs="+", help="default: all of the task file, or the nut's")
    p.add_argument(
        "--spin",
        type=float,
        nargs=2,
        default=(-70.0, 0.0),
        help="deg the fixed part is turned, from .. to; with these the first turn finds the thread",
    )
    p.add_argument("--uneven", type=float, default=0.15, help="scatter of the joint friction")
    p = add("record", cmd_record, False, False)
    p.add_argument("folder", help="what rehearse wrote")
    p.add_argument("--out")
    p.add_argument("--noise", type=float, default=1.0, help="factor on the OptiTrack noise")
    p = add("check", cmd_check, False, False)
    p.add_argument("trials", nargs="+", help="processed recordings or folders of them")
    p = add("replay", cmd_replay, True, True)
    p.add_argument("trials", nargs="+")
    p.add_argument("--windows", type=int, default=64)
    p = add("identify", cmd_identify, True, True)
    p.add_argument("trials", nargs="+")
    p.add_argument("--out", default="artifacts/real2sim")
    p.add_argument("--truth", help="truth.json of a rehearsal, to compare with")
    p.add_argument("--held-out", type=int, default=2, help="recordings kept for the acceptance")
    p.add_argument("--windows", type=int, default=64, help="of every search, and as many to test")
    p.add_argument("--pick-from", type=int, default=4, help="times as many to pick them from")
    p.add_argument("--searches", type=int, default=3, help="each with its own recordings")
    p.add_argument("--generations", type=int, default=40)
    p.add_argument("--population", type=int, default=16)
    args = parser.parse_args(argv)
    args.run(args)
