"""Replay recordings in simulation, measure how far off it is, find the parameters.

    rehearse   play made-up trials with parameters that are known  (simulator)
    record     turn them into processed recordings                 (workspace)
    check      which windows of the recordings can be replayed     (nothing)
    replay     errors of the replays with given parameters         (simulator)
    identify   find the parameters, report.md and result.json      (simulator)
    learn      train a network for the contact force they leave out (simulator, torch)
    judge      is it worth anything on recordings nobody has seen  (simulator)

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
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .identify import Problem, search
from .kinematics import ArmKinematics
from .placement import Placer
from .poses import mating
from .task import Task, load
from .trials import Trial, Window, choose, cut, load_trials
from .unmodelled import Unmodelled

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
        if path.is_dir():  # contact_data.py process makes a sub-folder for every calibration
            out += sorted(path.glob("*.npz")) or sorted(path.glob("*/*.npz"))
        else:
            out.append(path)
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
    spin = rng.uniform(*(args.spin or rehearsal.first_turn_finds(task)), args.trials)
    # Friction is not the same all along a joint, nor from one trial to the next.
    uneven = np.exp(rng.normal(0.0, args.uneven, (args.trials, 14)))
    beyond = Unmodelled.parse(args.beyond) if args.beyond else None
    with _simulator(args, task, "fixture") as sim:
        if beyond is not None:
            if not hasattr(sim, "beyond"):
                raise SystemExit("--beyond needs --sim mujoco")
            sim.beyond = beyond
        began = time.monotonic()
        same = {k: np.full(args.trials, v) for k, v in values.items()}
        played = sim.play(programmes, same, rehearsal.hole_in_base(kin, task), spin, uneven)
        out.mkdir(parents=True, exist_ok=True)
        played.save(out / "played.npz")
        names = [f"{name}{i:02d}" for i, name in enumerate(scripts)]
        (out / "truth.json").write_text(json.dumps(values, indent=2) + "\n")
        (out / "names.json").write_text(json.dumps(names) + "\n")
        if beyond is not None:
            (out / "beyond.json").write_text(json.dumps(asdict(beyond), indent=2) + "\n")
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
    without = [t for t in trials if not t.offset_given]
    if without:
        # Before it touches the other part: afterwards it slides in the fingers.
        deep = [mating(t.in_hand)[t.grasped & t.seen & _clear(t), 0] for t in without]
        found = np.concatenate(deep)
        recorded = f"{np.median(found):.1f} mm" if len(found) else "unknown"
        print(
            f"{len(without)} without a measured mark_offset: the {task.moving} may sit 10 mm or "
            f"more too deep in the simulated hand. Recorded depth in the hand: {recorded}. Measure "
            f"the distance from the TCP to its leading face; [parts.{task.moving}] mark_offset of "
            f"{args.task} is that distance minus the recorded depth, in metres."
        )


def _clear(trial: Trial) -> np.ndarray:
    """The samples in which the moving part is still 5 mm and more in front of the other."""
    return np.nan_to_num(trial.relative[:, 2, 3], nan=1.0) < -5e-3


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


def _split(
    args: argparse.Namespace, trials: Sequence[Trial], found: dict, chosen_on: Sequence[str] = ()
) -> dict[str, set[int]]:
    """Recordings by what they are for. The ones the parameters were found on are for training;
    of the ones held out then some choose the round (``chosen_on``, once that is done). The rest,
    and whatever was recorded since, is for the verdict alone."""
    names = [t.name for t in trials]
    if missing := set(found["fitted"] + found["held_out"]) - set(names):
        raise SystemExit(f"{args.found} was made with other recordings: {sorted(missing)}")
    held = [n for n in names if n in found["held_out"]]
    if len(set(names) - set(found["fitted"])) <= args.check or len(held) < args.check:
        raise SystemExit(
            f"{len(held)} recordings held out of the identification, {args.check} of them to "
            "choose the round: none left to judge by, see identify --held-out"
        )
    order = np.random.default_rng([args.seed, 2]).permutation(len(held))
    check = set(chosen_on) or {held[i] for i in order[: args.check]}
    fitted = set(found["fitted"])
    parts = {"train": fitted, "check": check, "unseen": set(names) - fitted - check}
    if not parts["unseen"]:
        raise SystemExit("every recording was used for the training: none left to judge by")
    return {k: {i for i, n in enumerate(names) if n in v} for k, v in parts.items()}


def _found(args: argparse.Namespace) -> tuple[Path, dict]:
    path = Path(args.found)
    path = path / "result.json" if path.is_dir() else path
    return path, json.loads(path.read_text(encoding="utf-8"))


def _problems(
    args: argparse.Namespace, task: Task, sim: Any, found: dict, chosen_on: Sequence[str] = ()
) -> dict[str, Problem]:
    trials = load_trials(_paths(args.trials), task)
    windows, parts = cut(trials, task), _split(args, trials, found, chosen_on)
    placer = Placer(task, str(_find(args, task.robot.urdf)))
    out = {}
    for name, some in parts.items():
        mine = [w for w in windows if w.trial in some]
        if name == "check":
            mine = choose(mine, trials, args.windows, args.seed)
        out[name] = Problem(task, sim, trials, mine, placer)
        listed = ", ".join(trials[i].name for i in sorted(some))
        print(f"{name}: {len(mine)} windows from {listed}", flush=True)
    return out


def cmd_learn(args: argparse.Namespace) -> None:
    from .learn import Settings, learn
    from .report import load_values
    from .residual import Residual

    task, out = load(args.task), Path(args.out)
    if task.residual is None:
        raise SystemExit(f"{args.task} has no [residual] section")
    path, found = _found(args)
    point = task.space.to_unit(load_values(path))
    blank = Residual.blank(task.residual, task.coupling.kind, args.seed)
    blank.about = {"task": task.name, "simulator": args.sim, "parameters": load_values(path)}
    cfg = Settings(rounds=args.rounds, seed=args.seed)
    began = time.monotonic()

    def say(text: str) -> None:
        print(f"[{time.monotonic() - began:5.0f} s] {text}", flush=True)

    held_by = _held_by(load_trials(_paths(args.trials), task))
    with _simulator(args, task, held_by) as sim:
        parts = _problems(args, task, sim, found)
        for what, part in (("trained_on", "train"), ("chosen_on", "check")):
            used = sorted({w.trial for w in parts[part].windows})
            blank.about[what] = [parts[part].trials[k].name for k in used]
        learned = learn(parts["train"], parts["check"], point, blank, cfg, say)
        out.mkdir(parents=True, exist_ok=True)
        learned.residual.save(out / "residual.npz")
        if learned.steady is not blank:
            learned.steady.save(out / "steady.npz")
        log = {"costs": learned.costs, "history": learned.history, "settings": asdict(cfg)}
        (out / "learning.json").write_text(json.dumps(log, indent=2) + "\n")
        say(str(out / "residual.npz"))


def cmd_judge(args: argparse.Namespace) -> None:
    from .report import load_values
    from .residual import Residual
    from .verdict import Variant, judge
    from .verdict_report import save

    task, out = load(args.task), Path(args.out)
    path, found = _found(args)
    space, began = task.space, time.monotonic()
    residual = Residual.load(args.residual)
    point = space.to_unit(load_values(path))
    truth = space.to_unit(load_values(args.truth)) if args.truth else None
    beyond = None
    if args.beyond:
        beyond = Unmodelled(**json.loads(Path(args.beyond).read_text()))

    def say(text: str) -> None:
        print(f"[{time.monotonic() - began:5.0f} s] {text}", flush=True)

    held_by = _held_by(load_trials(_paths(args.trials), task))
    with _simulator(args, task, held_by) as sim:
        parts = _problems(args, task, sim, found, residual.about.get("chosen_on", ()))
        variants = [
            Variant("initial", space.initial()),
            Variant("identified", point),
            Variant("identified + residual", point, residual),
        ]
        if (steady := Path(args.residual).with_name("steady.npz")).is_file():
            variants.insert(2, Variant("identified + steady brake", point, Residual.load(steady)))
        if args.refit:
            some = choose(parts["train"].windows, parts["train"].trials, args.refit, args.seed)
            train = Problem(task, sim, parts["train"].trials, some, parts["train"].placer)
            again = search(train, 20, 14, sigma=0.1, seed=args.seed, start=point, report=say)
            variants.append(Variant("refit", again.best))
        if truth is not None:
            variants += [Variant("truth", truth), Variant("truth + residual", truth, residual)]
        if beyond is not None and truth is not None and hasattr(sim, "beyond"):
            variants.append(Variant("truth + what is missing", truth, None, beyond))
        verdict = judge(
            parts["unseen"], variants, "identified", "identified + residual", beyond, args.seed
        )
        say(str(save(verdict, task, residual, out, args.sim)))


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
        help="deg the fixed part is turned, from .. to; default: the first turn finds the thread",
    )
    p.add_argument("--uneven", type=float, default=0.15, help="scatter of the joint friction")
    p.add_argument(
        "--beyond",
        nargs="+",
        metavar="EFFECT=VALUE",
        help="contact effects that no parameter describes: unmodelled.py, only --sim mujoco",
    )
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
    for name, run in (("learn", cmd_learn), ("judge", cmd_judge)):
        p = add(name, run, True, False)
        p.add_argument("trials", nargs="+", help="what identify was given, for judge also new ones")
        p.add_argument("--found", required=True, help="folder that identify wrote")
        p.add_argument("--out", default="artifacts/real2sim")
        p.add_argument("--check", type=int, default=3, help="held-out trials choosing the round")
        p.add_argument("--windows", type=int, default=96, help="of those trials")
        if name == "learn":
            p.add_argument("--rounds", type=int, default=6, help="of measuring and training")
        else:
            p.add_argument("--residual", required=True, help="residual.npz that learn wrote")
            p.add_argument("--truth", help="truth.json of a rehearsal")
            p.add_argument("--beyond", help="beyond.json of a rehearsal")
            p.add_argument(
                "--refit",
                type=int,
                default=0,
                metavar="WINDOWS",
                help="also search the parameters again, on so many windows of the training",
            )
    args = parser.parse_args(argv)
    args.run(args)
