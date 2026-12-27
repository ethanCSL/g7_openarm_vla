"""Make, tune and judge fast contact models.

    simulate   trials of the identified simulation, with what item 2 learned   (CPU, MuJoCo)
    convert    recordings of the robot, into the same format                   (needs OptiTrack)
    train      a model from simulated trials                                   (GPU helps)
    tune       go on from a model, half of every batch from the robot
    examine    how good is it on trials it has not seen: report.md
    info       what a model file is

One file in contact_model/ describes a model; --help of a command tells what else it takes.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from . import examine as judge
from . import report
from .frames import Arms
from .model import About, ContactModel
from .pool import Pool
from .rollout import Rollout, load_folder
from .settings import Recipe, load
from .train import fit, split

ASSETS = "~/g7_openarm_isaac"


def _folders(args: argparse.Namespace) -> list[Path]:
    return [Path(f).expanduser() for f in (*args.assets, ".")]


def _find(args: argparse.Namespace, name: str) -> Path:
    for folder in _folders(args):
        if (folder / name).exists():
            return folder / name
    raise SystemExit(f"{name} is in none of {', '.join(map(str, _folders(args)))}: see --assets")


def _device(args: argparse.Namespace) -> str:
    return args.device or ("cuda" if torch.cuda.is_available() else "cpu")


def _fitting(rollouts: Sequence[Rollout], recipe: Recipe, where: str) -> list[Rollout]:
    """Those of the same kind of task as the recipe; anything else is a mistake to stop at."""
    for r in rollouts:
        holder, moving = r.info.get("holder", "fixture"), int(r.info.get("moving", 1))
        if holder == "hand":  # whichever does not move the part
            holder = recipe.task.other_hand
        if (holder, moving) != (recipe.setup.holder, recipe.setup.moving):
            raise SystemExit(
                f"{where}: {r.info.get('trial', r.info.get('seed', '?'))} has the fixed part in "
                f"{holder!r} and moves hand {moving}, {recipe.name} is for {recipe.setup}"
            )
    return list(rollouts)


# ---------------------------------------------------------------- commands


def cmd_simulate(args: argparse.Namespace) -> None:
    from g7_openarm_real2sim.residual import Residual
    from g7_openarm_real2sim.unmodelled import Unmodelled

    from .simulate import Belief, Source, simulate

    recipe = load(args.model)
    residual = None if args.residual is None else Residual.load(args.residual)
    name = args.name or ("identified" if residual is None else "residual")
    if args.truth:
        values = json.loads(Path(args.truth).read_text(encoding="utf-8"))
        beyond = None
        if args.beyond:
            beyond = Unmodelled(**json.loads(Path(args.beyond).read_text(encoding="utf-8")))
        source = Source(values=values, residual=residual, beyond=beyond, name=args.name or "truth")
    elif args.found:
        belief = Belief.load(args.found, recipe.task.space)
        source = Source(belief=belief, residual=residual, name=name)
    else:
        raise SystemExit("--found result.json of an identification, or --truth of a rehearsal")
    begin, out = time.time(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    made = simulate(
        recipe.task,
        _folders(args),
        source,
        recipe.plan,
        args.trials,
        args.seed,
        args.workers,
        out,
        recipe.limits,
    )
    print(f"{out}: {made}, {time.time() - begin:.0f} s")


def cmd_convert(args: argparse.Namespace) -> None:
    from .recorded import kinematics, rollouts

    recipe = load(args.model)
    paths: list[Path] = []
    for p in map(Path, args.trials):
        paths += sorted(p.glob("*.npz")) if p.is_dir() else [p]
    found = rollouts(paths, recipe.task, kinematics(recipe.task, _folders(args)))
    for path, r in zip(paths, found, strict=True):
        if (holder := r.info["holder"]) != recipe.setup.holder:  # one session may have both
            print(f"{path.name}: left out, held by {holder}, not by {recipe.setup.holder}")
            continue
        r.save(Path(args.out) / path.name)
        known = (r.mode >= 0).mean()
        print(f"{path.name}: {len(r) / 100:.1f} s, contact mode known for {100 * known:.0f} %")


def _pools(
    rollouts: Sequence[Rollout], share: float, recipe: Recipe, device: str, seed: int
) -> tuple[Pool, Pool]:
    a, b = split([str(i) for i in range(len(rollouts))], share, seed)
    n = recipe.network
    if not a:
        raise SystemExit(f"{len(rollouts)} trials are too few to learn from some and check others")
    return tuple(  # type: ignore[return-value]
        Pool([rollouts[i] for i in some], n.history, n.horizon, device) for some in (a, b)
    )


def cmd_train(args: argparse.Namespace) -> None:
    recipe, device = load(args.model), _device(args)
    rollouts = _fitting(load_folder([*args.data, *args.add]), recipe, "--data, --add")
    train, check = _pools(rollouts, args.check, recipe, device, args.seed)
    tips = recipe.task.robot.hands
    arms = Arms.from_urdf(_find(args, recipe.task.robot.urdf), (tips["left"], tips["right"]))
    cfg = replace(recipe.training, seed=args.seed, **({"steps": args.steps} if args.steps else {}))
    about = About(
        recipe.task.name,
        {
            "from": [str(p) for p in (*args.data, *args.add)],
            "trials": len(rollouts),
            "sources": sorted({str(r.info.get("source", "?")) for r in rollouts}),
        },
    )
    print(
        f"{train.trials} trials, {len(train)} windows to learn from; {check.trials} to check with"
    )
    model = fit(
        arms.to(device), train, check, recipe.setup, recipe.network, cfg, recipe.errors, about
    )
    model.save(args.out)
    print(f"{args.out}: {model.about.training['seconds']} s")


def cmd_tune(args: argparse.Namespace) -> None:
    recipe, device = load(args.model), _device(args)
    start = ContactModel.load(args.start, device)
    recipe = replace(recipe, network=start.settings, setup=start.setup)
    real = _fitting(load_folder(args.real), recipe, "--real")
    sim = _fitting(load_folder(args.data), recipe, "--data")
    learn, check = _pools(real, args.check, recipe, device, args.seed)
    whole = Pool(sim, start.history, start.horizon, device)
    steps = args.steps or max(recipe.training.steps // 4, 1)
    cfg = replace(
        recipe.training, steps=steps, rate=args.rate, real=args.share, seed=args.seed, hide=0.0
    )
    before = judge.examine(start, check, recipe.errors, 8000)
    start.about.data = start.about.data | {"tuned on": [str(p) for p in args.real]}
    model = fit(
        start.arms,
        whole,
        check,
        start.setup,
        start.settings,
        cfg,
        recipe.errors,
        start.about,
        start=start,
        real=learn,
    )
    after = judge.examine(model, check, recipe.errors, 8000)
    model.save(args.out)
    print(f"{learn.trials} recordings learned from, {check.trials} never shown, 100 ms ahead:")
    for group, row in after["way"].items():
        was = before["way"][group]["model"][-1]
        print(f"  {group}: {was:.2f} before, {row['model'][-1]:.2f} after")


def cmd_examine(args: argparse.Namespace) -> None:
    recipe, device = load(args.model), _device(args)
    model = ContactModel.load(args.start, device)
    recipe = replace(recipe, setup=model.setup)
    sets: dict[str, Any] = {}
    for path in args.data:
        rollouts = _fitting(load_folder([path]), recipe, path)
        pool = Pool(rollouts, model.history, model.horizon, device)
        name = Path(path).name
        sets[name] = judge.examine(model, pool, recipe.errors, args.windows)
        sets[name]["noticed"] = judge.noticed(model, pool, recipe.errors)
        sets[name]["long"] = judge.long(model, pool, recipe.errors)
        print(f"{name}: {pool.trials} trials, {len(pool)} windows")
    speeds = {}
    for d in dict.fromkeys((device, "cpu")):
        sizes = (1, 256, 4096) if d != "cpu" else (1, 64)
        speeds[d] = judge.speed(model, d, sizes)
    print(report.write(args.out, model.to(device), sets, speeds))


def cmd_info(args: argparse.Namespace) -> None:
    m = ContactModel.load(args.start)
    print(
        json.dumps(
            {
                "task": m.task,
                "setup": asdict(m.setup),
                "network": asdict(m.settings),
                "numbers": sum(p.numel() for p in m.net.parameters()),
                "data": m.about.data,
                "training": m.about.training,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


# ---------------------------------------------------------------- arguments


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(required=True)

    def add(name: str, run: Any, recipe: bool = True) -> argparse.ArgumentParser:
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        if recipe:
            p.add_argument(
                "--model", default="contact_model/peg.toml", help="file in contact_model/"
            )
            p.add_argument("--assets", nargs="+", default=[ASSETS], help="folders with the URDF")
            p.add_argument("--device", help="cuda or cpu; default: cuda when there is one")
            p.add_argument("--seed", type=int, default=0)
        return p

    p = add("simulate", cmd_simulate)
    p.add_argument("out", help="folder for one .npz per trial")
    p.add_argument("--trials", type=int, default=600)
    p.add_argument("--found", help="result.json of real2sim's identify")
    p.add_argument("--residual", help="residual.npz or steady.npz of real2sim's learn")
    p.add_argument("--truth", help="truth.json of a rehearsal: exactly these parameters")
    p.add_argument("--beyond", help="beyond.json of a rehearsal: its hidden effects")
    p.add_argument("--name", help="what the trials call their source")
    p.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) // 2, 1))
    p = add("convert", cmd_convert)
    p.add_argument(
        "trials", nargs="+", help="processed recordings of g7_openarm_contact, or folders"
    )
    p.add_argument("--out", required=True)
    p = add("train", cmd_train)
    p.add_argument("--data", nargs="+", required=True, help="folders that simulate wrote")
    p.add_argument("--add", nargs="+", default=[], help="rollouts of a policy, see rollout.py")
    p.add_argument("--check", type=float, default=0.08, help="share of the trials to check with")
    p.add_argument("--steps", type=int)
    p.add_argument("--out", default="artifacts/contact_model/m_theta.pt")
    p = add("tune", cmd_tune)
    p.add_argument("start", help="model file to go on from")
    p.add_argument("--real", nargs="+", required=True, help="folders that convert wrote")
    p.add_argument("--data", nargs="+", required=True, help="simulated trials for the other half")
    p.add_argument("--share", type=float, default=0.5, help="of every batch from the recordings")
    p.add_argument("--check", type=float, default=0.25, help="share of the recordings kept back")
    p.add_argument("--steps", type=int, help="default: a quarter of training's")
    p.add_argument("--rate", type=float, default=3e-4)
    p.add_argument("--out", default="artifacts/contact_model/m_theta_tuned.pt")
    p = add("examine", cmd_examine)
    p.add_argument("start", help="model file")
    p.add_argument("--data", nargs="+", required=True, help="folders of trials it has not seen")
    p.add_argument("--windows", type=int, default=20000)
    p.add_argument("--out", default="artifacts/contact_model/report")
    p = add("info", cmd_info, recipe=False)
    p.add_argument("start", help="model file")
    args = parser.parse_args(argv)
    args.run(args)
