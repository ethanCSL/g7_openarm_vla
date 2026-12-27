"""Learn a small correction on top of a frozen policy, and run it on the robot.

in simulation
    train      stage 1: PPO                                        (torch, mujoco)
    evaluate   methods against each other on the same episodes     (mujoco)
    record     episodes as files, to train M_theta on              (mujoco)
    rehearse   the robot's node at real speed on loopback DDS      (Linux, the workspace)
    pretend    stage 2 on a simulated robot that differs from the training
on the robot's computer; none of these moves anything
    check      what the robot says: messages, joint limits, gravity against the motors' torque
    teach      where the fixed part is, with the parts put together by hand
    look       what a log of the node says
    adapt      stage 2: move the taught axis to where the parts went together, train on if asked
    finetune   another stage 2: learn from every run the operator called a success or a failure
To run the correction on the robot, `residual ...` in scripts/operator_console.py.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from g7_openarm_real2sim import poses

from . import settings
from .settings import AXES

ASSETS = "~/g7_openarm_isaac"
ELSEWHERE = (10.0, 10.0, 10.0, 5.0, 5.0)  # mm, deg: more than anybody teaches wrong
KEPT: list[Any] = []  # DDS crashes if a reader is thrown away while it still hears something
NEAR = (80.0, 30.0)  # mm, deg: the fixed part was moved by this much without harm in simulation
TEACHINGS = 5  # half the error of one gives 64 % instead of 50 % in simulation
FAR = "FAR FROM IT: put it closer, or train there (adapt does, with this file as --axis)\n"


def _folders(args: argparse.Namespace) -> list[Path]:
    return [*(Path(f).expanduser() for f in args.assets), Path(".")]


def _setup(args: argparse.Namespace) -> settings.Setup:
    """--set section.key=value on top of the file; the value is JSON."""
    changes: dict[str, dict[str, Any]] = {}
    for one in args.set:
        name, _, value = one.partition("=")
        section, _, key = name.partition(".")
        if not key or not value:
            raise SystemExit(f"--set section.key=value, not {one!r}")
        changes.setdefault(section, {})[key] = json.loads(value)
    return settings.load(args.setup, **changes)


def _nets(words: Sequence[str]) -> dict[str, Path]:
    out = {}
    for word in words:
        name, _, path = word.rpartition("=")
        out[name or Path(path).parent.name or Path(path).stem] = Path(path)
        if not Path(path).is_file():
            raise SystemExit(f"no such file: {path}")
    return out


def _train(args: argparse.Namespace) -> None:
    from . import ppo

    setup = _setup(args)
    path = ppo.train(setup, args.out, _folders(args), args.seed, args.threads, args.start)
    print(f"wrote {path}")


def _evaluate(args: argparse.Namespace) -> None:
    from g7_openarm_real2sim.unmodelled import Unmodelled

    from . import evaluate

    setup = _setup(args)
    if args.dt:
        setup = replace(setup, shape=replace(setup.shape, dt=args.dt))
    beyond = Unmodelled(**json.loads(args.beyond)) if args.beyond else None
    rows = evaluate.compare(
        setup,
        _nets(args.nets),
        _folders(args),
        args.episodes,
        args.seed,
        args.workers,
        size=args.size,
        beyond=beyond,
        real=args.real_programs,
    )
    print(evaluate.table(rows))
    if args.out:
        evaluate.write(args.out, rows, setup=setup.name, size=args.size, episodes=args.episodes)
        print(f"wrote {args.out}")


def _record(args: argparse.Namespace) -> None:
    """In the form that g7_openarm_dynamics trains on: a Window's signals and the truth."""
    from .env import reach_of
    from .evaluate import nothing
    from .fleet import Fleet, Noisy
    from .network import load

    setup = _setup(args)
    quick = replace(setup, shape=replace(setup.shape, dt=args.dt or 0.001))
    brain = load(args.net)[0].brain(setup.size > 0) if args.net else None
    fleet = Fleet(quick, args.workers, 8, _folders(args), seed=args.seed)
    fleet.keep_log()
    draws = reach_of(quick, _folders(args)).draws(args.episodes, args.seed, args.size)
    reports = fleet.play(draws, Noisy(brain, args.seed) if brain else nothing)
    fleet.close()
    args.out.mkdir(parents=True, exist_ok=True)
    task = setup.task
    for r in reports:
        log = r.pop("log")
        info = {
            "task": task.name,
            "holder": task.other_hand if setup.holder == "hand" else setup.holder,
            "moving": 1 if task.moving_hand == "right" else 0,
            "hz": 100.0,
            "kind": task.coupling.kind,
            "policy": str(args.net or "scripted"),
            **r,
        }
        log["mated"] = log.pop("truth_mated")
        path = args.out / f"{setup.name}_{r['seed']}.npz"
        np.savez_compressed(path, info=np.array(json.dumps(info)), **log)
    good = sum(r["success"] for r in reports)
    print(f"wrote {len(reports)} episodes to {args.out}, {good} of them assembled")


def _rehearse(args: argparse.Namespace) -> None:
    from . import rehearse

    setup = _setup(args)
    setup = replace(setup, shape=replace(setup.shape, dt=args.dt or 0.002))
    reports = rehearse.rehearse(
        setup, args.setup, args.net, _folders(args), args.out, args.mode, args.scale,
        args.episodes, args.size, trouble=args.trouble,
    )  # fmt: skip
    for r in reports:
        print(
            f"{r['why']:<10} {r['seconds']:5.1f} s   target {r['target_age_ms'][0]} ms old, at "
            f"most {r['target_age_ms'][2]}   peak {r['peak'][0]:.0f} N   push at the end "
            f"{r['last_push'][0]} N"
        )
    if not args.trouble:
        print(f"{sum(r['success'] for r in reports)} of {len(reports)} assembled")


def _pretend(args: argparse.Namespace) -> None:
    from . import adapt, finetune

    if args.rounds:
        if args.start is None:
            raise SystemExit("--rounds goes on from a network of stage 1: --start")
        adapt.pretend(
            _setup(args), settings.load(args.robot), args.start, _folders(args), args.out,
            rounds=args.rounds, steps=args.steps, workers=args.workers, seed=args.seed,
        )  # fmt: skip
        return
    finetune.pretend(
        _setup(args), settings.load(args.robot), args.start, _folders(args), args.out,
        finetune.Settings(**json.loads(args.how)), args.minutes, workers=args.workers,
        seed=args.seed,
    )  # fmt: skip


# ---------------------------------------------------------------- on the robot's computer


def _listen(args: argparse.Namespace, seconds: float) -> list[Any]:
    """States of the robot, 100 a second. Only listens."""
    from g7_openarm_config import dds_config
    from g7_openarm_utils import ChannelFactoryInitialize

    from .node import Listener

    domain = dds_config.domain_id if args.domain is None else args.domain
    ChannelFactoryInitialize(domain, args.interface or dds_config.interface)
    listener, began = Listener(None), time.monotonic()
    KEPT.append(listener)
    out: list[Any] = []
    while len(out) < seconds * 100:
        if last := listener.now():
            out.append(listener.state(last))
        elif time.monotonic() - began > 10.0:
            raise SystemExit(f"nothing on {', '.join(listener.missing)}: is the console running?")
        time.sleep(0.01)
    return out


def _check(args: argparse.Namespace) -> None:
    from .node import kinematics_of
    from .robot import hands, near_limits

    setup = _setup(args)
    states = _listen(args, args.seconds)
    now = states[-1]
    q = np.stack([s.q for s in states])
    arrived = np.unique([s.at for s in states])
    print(f"state messages: {len(arrived) / args.seconds:.0f} a second or more")
    print(f"joints move {np.degrees(np.ptp(q, axis=0)).max():.2f} deg at most")
    print("close to a limit:", ", ".join(near_limits(now.q)) or "none")
    # With the arms holding still the motors carry gravity, friction and nothing else.
    left = np.mean([s.tau - s.gravity for s in states], axis=0)
    print("motor torque less gravity [N m], joints 1 to 7:")
    for side, row in zip(("left", "right"), left.reshape(2, 7), strict=True):
        print(f"  {side:<6}" + "".join(f"{x:7.2f}" for x in row))
    _, J = hands(kinematics_of(setup, _folders(args)), now.q)
    for side, Jh, row in zip(("left", "right"), J, left.reshape(2, 7), strict=True):
        force = np.linalg.lstsq(Jh[:3].T, row, rcond=None)[0]
        print(f"  that is {np.linalg.norm(force):.1f} N at the {side} hand; friction hides some N")
    big = np.abs(left) > np.tile([2.5, 2.5, 2.0, 2.0, 0.8, 0.8, 0.8], 2)
    print("looks sound" if not big.any() else "MORE THAN FRICTION EXPLAINS: check the zeros first")


def _teach(args: argparse.Namespace) -> None:
    from .env import OutOfReach, stands_at
    from .node import kinematics_of
    from .robot import save_axis, taught_axis, together

    setup = _setup(args)
    kin = kinematics_of(setup, _folders(args))
    poses_q = np.stack([s.q for s in _listen(args, args.seconds)])
    axis = taught_axis(setup, kin, poses_q, args.depth, args.turn)
    about = {"depth": args.depth, "turn": args.turn, "taught": time.strftime("%F %T")}
    try:
        about["pose"], far, turned = stands_at(
            setup, _folders(args), axis, np.median(poses_q, axis=0)
        )
        print(f"{far:.0f} mm and {turned:.0f} deg from where the network was trained")
        print("" if far < NEAR[0] and turned < NEAR[1] else FAR, end="")
    except OutOfReach as error:
        print(f"PUT IT SOMEWHERE ELSE: from here the arm cannot reach the starts ({error})")
    before = []
    if args.again:
        there = json.loads(args.out.read_text(encoding="utf-8"))
        if (there["setup"], there["holder"]) != (setup.name, setup.holder):
            raise SystemExit(f"{args.out} is for {there['setup']}")
        if "taught_pose" in there:
            raise SystemExit(f"{args.out} was written by adapt: teach into another file")
        before = there["each"]
    each = [*before, [round(float(x), 7) for x in poses.to_pose(axis)]]
    axis, off = together(each)
    save_axis(args.out, setup, axis, each=each, **about)
    where = "left hand" if setup.holder == "hand" else "base"
    print(f"wrote {args.out}: {np.round(1e3 * axis[:3, 3], 1)} mm, axis {np.round(axis[:3, 2], 3)}")
    print(f"in the {where}, the mean of {len(each)}. This far from it along s, y, z, a, b:")
    for k, row in enumerate(off):
        print(f"  {k + 1}: " + "".join(f"{x:6.2f}" for x in row[:5]) + "   mm, deg")
    if len(each) < TEACHINGS:
        print(f"Take the parts apart and do it again with --again, {TEACHINGS} times in all.")


def _adapt(args: argparse.Namespace) -> None:
    from . import adapt, robot
    from .finetune import episode_of

    setup = _setup(args)
    paths = sorted(p for folder in args.logs for p in Path(folder).glob("*.npz"))
    axis = robot.load_axis(args.axis, setup, taught=True)
    runs, moves, misses = [], [], []
    for path in paths:
        if (episode := episode_of(path, live=False)) is not None:
            moved, miss = adapt.known_then(path, axis)  # not the axis of today, perhaps
            if np.any(np.abs(poses.mating(moved[None])[0, :5]) > ELSEWHERE):
                print(f"{path.name} left out: the fixed part stood somewhere else")
                continue
            runs.append(episode)
            moves.append(moved)
            misses.append(miss)
    setup = robot.taught_at(args.axis, setup)
    each = json.loads(args.axis.read_text(encoding="utf-8")).get("each", [])
    try:
        aims = adapt.aims_of(setup, runs, moves, misses, max(len(each), 1))
    except ValueError as error:
        raise SystemExit(str(error)) from None
    errors = adapt.errors_of(setup, aims)
    print("\n".join(aims.lines()))
    print("[errors]", ", ".join(f"{k} = {v}" for k, v in errors.items()))
    args.out.mkdir(parents=True, exist_ok=True)
    better, about = adapt.better_axis(axis, aims), {"runs": aims.runs, "pose": setup.pose}
    about["each"], about["taught_pose"] = each, [float(x) for x in poses.to_pose(axis)]
    about["miss"] = [round(float(x), 3) for x in adapt.miss_of(aims)]
    robot.save_axis(args.out / "axis.json", setup, better, **about)
    print(f"wrote {args.out / 'axis.json'}")
    net = args.start
    if args.steps:
        net = adapt.go_on(setup, errors, net, args.out, _folders(args), args.steps, args.seed)
    print(f"use this axis with {net}, in shadow first")


def _finetune(args: argparse.Namespace) -> None:
    import torch

    from . import finetune, network
    from .env import reach_of
    from .fleet import Fleet

    torch.set_num_threads(args.threads)
    setup = _setup(args)
    actor, about, _ = network.load(args.start)
    if about.get("setup") != setup.name:
        raise SystemExit(f"{args.start} was trained for {about.get('setup')}, not {setup.name}")
    learner = finetune.Learner(setup, actor, finetune.Settings(**json.loads(args.how)))
    if args.prior:
        quick = replace(setup, shape=replace(setup.shape, dt=setup.training.dt))
        print(f"{args.prior} simulated runs first; the robot can wait switched off", flush=True)
        fleet = Fleet(quick, args.workers, 8, _folders(args))
        draws = reach_of(quick, _folders(args)).draws(args.prior, 500_000)
        for episode in fleet.rollouts(draws, learner.actor.brain(setup.size > 0)):
            learner.prior.add(episode)
        fleet.close()
        learner.warm()
    print(f"ready: load {args.out} in the console and start", flush=True)
    try:
        finetune.follow(learner, args.logs, args.out)
    except KeyboardInterrupt:
        done = args.out.with_name(args.out.stem + "_final.pt")
        learner.write(done, explore=False)
        print(f"wrote {done}: the same network without exploration")


def _plan(args: argparse.Namespace) -> None:
    from . import trials

    rows = trials.plan(args.starts, args.methods, args.seed)
    trials.write_plan(args.out, rows)
    print(f"wrote {args.out}: {len(rows)} runs, {len(args.methods)} from each start")


def _tally(args: argparse.Namespace) -> None:
    from . import evaluate, trials

    found = [trials.report_of(p) for p in sorted(args.logs, key=lambda p: p.name)]
    reports = [r for r in found if r is not None]
    print(f"{len(reports)} runs with an outcome, {len(found) - len(reports)} without left out")
    print(evaluate.table(trials.tally(reports, trials.read_plan(args.plan) if args.plan else None)))


def _look(args: argparse.Namespace) -> None:
    for path in args.logs:
        data = np.load(path)
        about = json.loads(str(data["about"]))
        t = data["t"] - data["t"][0]
        step = np.diff(t)
        print(f"{path}\n  {about.get('mode')}, scale {about.get('scale')}, {t[-1]:.1f} s")
        print(f"  every {1e3 * np.median(step):.1f} ms, at worst {1e3 * step.max():.0f} ms")
        print(f"  policy at most {1e3 * data['policy_age'].max():.0f} ms old")
        if about.get("stopped"):
            print(f"  stopped: {about['stopped']}")
        print(f"  {'':<8}{'deepest':>9}{'push max':>10}{'offset max':>12}{'lead max':>10}")
        lead = data["coords"] - data["measured"]
        for k, name in enumerate(AXES):
            values = (np.abs(data[x][:, k]).max() for x in ("push", "offset"))
            print(
                f"  {name:<8}{data['measured'][:, k].max():>9.1f}"
                + "".join(f"{v:>{w}.1f}" for v, w in zip(values, (10, 12), strict=True))
                + f"{np.abs(lead[:, k]).max():>10.1f}"
            )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, run: Any, note: str, setup: bool = True) -> argparse.ArgumentParser:
        p = commands.add_parser(name, help=note, description=note)
        p.set_defaults(run=run)
        if setup:
            p.add_argument("setup", type=Path, help="residual_rl/*.toml")
            p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=JSON")
            p.add_argument("--assets", action="append", default=[ASSETS], help="robot models")
        return p

    p = command("train", _train, "stage 1: PPO in simulation")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2, help="of torch, next to the workers")
    p.add_argument("--start", type=Path, help="go on from this network")

    p = command("evaluate", _evaluate, "methods against each other on the same episodes")
    p.add_argument("nets", nargs="*", metavar="NAME=FILE.pt")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument("--size", type=float, default=1.0, help="of the policy's errors")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--dt", type=float, help="time step of the simulation instead of the file's")
    p.add_argument("--beyond", help="JSON: contact effects the training did not have")
    p.add_argument("--real-programs", action="store_true", help="the WBC and lowlevel of the robot")
    p.add_argument("--out", type=Path, help="JSON with everything")

    p = command("record", _record, "episodes as files, to train M_theta on")
    p.add_argument("--net", type=Path, help="with its exploration; without: the policy alone")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=700_000)
    p.add_argument("--size", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--dt", type=float)
    p.add_argument("--out", type=Path, required=True)

    p = command("rehearse", _rehearse, "the robot's node at real speed on loopback DDS")
    p.add_argument("--net", type=Path)
    p.add_argument("--mode", default="live", choices=("shadow", "guard", "live"))
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--size", type=float, default=0.5)
    p.add_argument("--dt", type=float)
    p.add_argument("--trouble", default="", choices=("", "policy", "state"))
    p.add_argument("--out", type=Path, default=Path("logs/rehearsal"))

    def how(p: argparse.ArgumentParser) -> None:
        p.add_argument("--how", default="{}", help="JSON: finetune.Settings")
        p.add_argument("--workers", type=int, default=3, help="for the simulated runs")

    p = command("pretend", _pretend, "stage 2 on a simulated robot that differs from the training")
    p.add_argument("--robot", type=Path, required=True, help="residual_rl/*_pretend.toml")
    p.add_argument("--start", type=Path, help="network of stage 1; without: from nothing")
    p.add_argument("--minutes", type=float, default=30.0, help="of the robot, resets included")
    p.add_argument(
        "--rounds", type=float, nargs="+", help="adapt after so many minutes, instead of finetune"
    )
    p.add_argument("--steps", type=int, default=1_000_000, help="of training in every round")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    how(p)

    p = command("adapt", _adapt, "stage 2: move the axis by the node's logs, go on in simulation")
    p.add_argument("--start", type=Path, required=True, help="network of stage 1")
    p.add_argument("--logs", type=Path, required=True, nargs="+", help="folders of the node's logs")
    p.add_argument("--axis", type=Path, required=True, help="the taught axis; a better one comes")
    p.add_argument("--steps", type=int, default=0, help="of training after that; try 1000000")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True, help="folder")

    p = command("finetune", _finetune, "stage 2 from the logs alone, as they come in")
    p.add_argument("--start", type=Path, required=True, help="network of stage 1")
    p.add_argument("--logs", type=Path, required=True, help="where the node writes")
    p.add_argument("--out", type=Path, required=True, help="what the console loads")
    p.add_argument("--prior", type=int, default=400, help="simulated runs to learn from as well")
    p.add_argument("--threads", type=int, default=4)
    how(p)

    for name, run, note in (
        ("check", _check, "listen to the robot: is what the correction relies on there and sound?"),
        ("teach", _teach, "read where the fixed part is, the parts put together by hand"),
    ):
        p = command(name, run, note)
        p.add_argument("--seconds", type=float, default=2.0)
        p.add_argument("--domain", type=int, help="DDS domain instead of config.toml's")
        p.add_argument("--interface")
        if name == "teach":
            p.add_argument("--depth", type=float, required=True, help="mm the parts are together")
            p.add_argument("--turn", type=float, default=0.0, help="deg, of the moving part")
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--again", action="store_true", help="take the mean with what is there")

    p = command("plan", _plan, "in which order to compare methods on the robot", setup=False)
    p.add_argument("--starts", type=int, default=30)
    p.add_argument("--methods", nargs="+", default=["shadow", "live"], help="shadow, guard, live")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True, help=".csv")

    p = command("tally", _tally, "success rates out of the node's logs", setup=False)
    p.add_argument("logs", type=Path, nargs="+", help="logs of one session")
    p.add_argument("--plan", type=Path, help="that the runs followed: compare start by start")

    p = command("look", _look, "what logs of the node say", setup=False)
    p.add_argument("logs", nargs="+", type=Path)

    args = parser.parse_args(argv)
    args.run(args)
