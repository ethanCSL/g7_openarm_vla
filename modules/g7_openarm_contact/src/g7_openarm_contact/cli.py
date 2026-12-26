"""OptiTrack recordings of bolt and nut assembly -> contact-model training data.

    uv run scripts/contact_data.py demo                     everything, on made-up recordings
    uv run scripts/contact_data.py record threaded          nut turned on by hand (then: touch)
    uv run scripts/contact_data.py record                   trials with the robot (or: free)
    uv run scripts/contact_data.py calibrate threaded.npz --touch touch.npz
    uv run scripts/contact_data.py free-motion free-*.npz
    uv run scripts/contact_data.py delay sync.npz
    uv run scripts/contact_data.py process raw/*.npz --delay-ms 12.3
    uv run scripts/contact_data.py dataset
    uv run scripts/contact_data.py plot logs/contact/processed/<trial>.npz

`record` listens to the robot and to OptiTrack and never sends anything. The rest
reads and writes files only: no robot, no DDS, no OptiTrack needed.
See modules/g7_openarm_contact/README.md.
"""

from __future__ import annotations

import argparse
import select
import shutil
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.calibration import Calibration
from g7_openarm_optitrack.dataset import DEFAULT_CALIBRATION
from g7_openarm_optitrack.kinematics import TcpKinematics

from . import config, recording, synthetic
from .holding import HOLDERS, seen_holder
from .pipeline import Calibrations, Processed, process
from .signals import FreeMotionModel
from .sync import estimate_delay, resample_command
from .thread import ThreadCalibration, ThreadCalibrationError, calibrate, paired_poses
from .windows import build

LOG_DIR = Path("logs") / "contact"
THREAD_FILE, FREE_FILE = "thread.json", "free_motion.json"


def _calibrations(args: argparse.Namespace) -> Calibrations:
    arms = free = None
    if args.arms.exists():
        arms = Calibration.load(args.arms)
    else:
        print(f"no arm calibration ({args.arms}): no press, wind-up or yield, so no jam labels")
    if args.free.exists():
        free = FreeMotionModel.load(args.free)
    else:
        print(
            f"no free-motion model ({args.free}): press and wind-up include joint friction; "
            "64 input features instead of 78"
        )
    if not args.thread.exists():
        raise SystemExit(f"{args.thread} is missing: run `calibrate` first")
    delay = None if args.delay_ms is None else args.delay_ms / 1e3
    return Calibrations(ThreadCalibration.load(args.thread), arms, free, delay)


def _summary(trial: Processed) -> str:
    i = trial.info
    line = (
        f"{trial.trial:>18}: {i['outcome']:<13} {i['turns']:5.2f} turns, "
        f"tracked {i['tracked']:.0%}, delay {i['delay_ms']:+.1f} ms, doubtful {i['doubtful']:.0%}"
    )
    return line + "".join(f"\n{'':>20}WARNING {w}" for w in i["warnings"])


def _process_one(job: tuple[Path, argparse.Namespace]) -> str:
    path, args = job
    trial = process(recording.load(path), args.cals, args.cfg, TcpKinematics())
    trial.save(args.out / f"{trial.trial}.npz")
    if args.plots:
        from .plots import plot_trial

        plot_trial(trial, args.out / "plots" / f"{trial.trial}.png")
    return _summary(trial)


def cmd_process(args: argparse.Namespace) -> None:
    args.cals = _calibrations(args)
    with ProcessPoolExecutor(args.jobs) as pool:
        for line in pool.map(_process_one, [(path, args) for path in args.raw]):
            print(line)
    print(f"processed trials: {args.out}")


def cmd_calibrate(args: argparse.Namespace) -> None:
    touch = recording.load(args.touch) if args.touch else None
    cfg = args.cfg
    try:
        cal = calibrate(recording.load(args.threaded), cfg.thread, cfg.clean, cfg.sync.hz, touch)
    except ThreadCalibrationError as e:
        raise SystemExit(f"calibration failed: {e}") from e
    print("\n".join(cal.describe()))
    cal.save(args.out)
    print(f"thread calibration saved: {args.out}")


def cmd_delay(args: argparse.Namespace) -> None:
    kin, found = TcpKinematics(), []
    for path in args.raw:
        delay = estimate_delay(recording.load(path), kin, args.cfg.clean, args.cfg.sync)
        print(f"{path.stem}: {delay.describe() if delay else 'no usable arm motion'}")
        if delay and delay.std <= args.cfg.sync.max_delay_std:
            found.append(delay)
    if not found:
        raise SystemExit("no recording fixes the delay: turn the wrists to and fro quickly for 3 s")
    values = np.array([d.seconds for d in found]) * 1e3
    print(f"use: --delay-ms {np.median(values):.1f}  (spread {np.ptp(values):.1f} ms)")


def _free_motion(raws: list[recording.RawRecording], cfg: config.ContactConfig) -> FreeMotionModel:
    runs = [
        (raw.state.data, resample_command(raw.cmd, raw.state.t, cfg.clean.max_gap))
        for raw in raws
        if raw.state is not None and raw.cmd is not None
    ]
    if not runs:
        raise SystemExit("the recordings hold no robot streams")
    return FreeMotionModel.fit(runs)


def cmd_free_motion(args: argparse.Namespace) -> None:
    model = _free_motion([recording.load(path) for path in args.raw], args.cfg)
    for name, values in (
        ("Coulomb friction", np.abs(model.pull[:, 2])),
        ("left over, position error", model.pull_sigma),
        ("left over, torque feedback", model.torque_sigma),
    ):
        print(f"{name:>27} [Nm]: " + " ".join(f"{v:.2f}" for v in values))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print(f"free-motion model saved: {args.out}")


# ------------------------------------------------------------------- record

HOW = {
    "trial": "hands apart: turn both wrists to and fro quickly for 3 s, hold still for 1 s, "
    "then assemble",
    "free": "both arms move without touching anything: many poses, slow and fast, gripper too",
    "threaded": "start with the nut's outer face flush with the bolt's end face, still for "
    "1 s; then turn the nut on by hand, two turns or more",
    "touch": "hold the nut on the bolt's end and turn it backwards by hand, two turns or more, "
    "never catching",
}
WITH_ROBOT = ("trial", "free")
HELD = {
    "left": "the left gripper (a fixture: --bolt fixture)",
    "fixture": "a fixture (the left gripper: --bolt left)",
}
SHIFT_MM, SHIFT_DEG = 1.5, 3.0  # the bolt's markers against the left gripper's


def _typed(timeout: float) -> str | None:
    """A line from the terminal, None when nothing was typed in time."""
    if not select.select([sys.stdin], [], [], timeout)[0]:
        return None
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    return line.strip().lower()


def _show(text: str) -> None:
    width = shutil.get_terminal_size().columns - 1
    print(f"\r{text[:width]:<{width}}", end="", flush=True)


def check_recording(rec: recording.RawRecording, kind: str, cfg: config.ContactConfig) -> list[str]:
    """What a recording tells right away, problems first."""
    from .recorder import inspect

    robot = kind in WITH_ROBOT
    lines = [f"WARNING {text}" for text in inspect(rec, cfg, robot, robot)]
    if robot:
        delay = estimate_delay(rec, TcpKinematics(), cfg.clean, cfg.sync)
        if delay is None or delay.std > cfg.sync.max_delay_std:
            lines.append("WARNING too little motion for the OptiTrack delay: turn the wrists first")
        else:
            lines.append(delay.describe())
        lines += bolt_report(rec, cfg)
    elif kind == "threaded" and {"bolt", "nut"} <= set(rec.mocap):
        try:
            lines += calibrate(rec, cfg.thread, cfg.clean, cfg.sync.hz).describe()[:2]
        except ThreadCalibrationError as e:
            lines.append(f"WARNING no calibration from this: {e}")
    return lines


def bolt_report(rec: recording.RawRecording, cfg: config.ContactConfig) -> list[str]:
    """Whether the bolt was held as the recording says, and how far it shifted in the gripper."""
    said, hz = rec.meta["bolt_held_by"], cfg.sync.hz
    if not {"left", "bolt"} <= set(rec.mocap):
        return []
    left, bolt = paired_poses(rec, cfg.clean, hz, ("left", "bolt"))
    seen = seen_holder(left, bolt, hz)
    if seen and seen != said:
        found = {"left": "went with the left hand", "fixture": "stood still"}[seen]
        return [f"WARNING recorded with --bolt {said}, but the bolt {found}"]
    if said == "fixture" or len(bolt) < hz:
        return []
    held = se3.inv(left) @ bolt
    start = held[: int(hz / 2)]
    shift = se3.inv(se3.mean_pose(start)) @ held
    mm = float(np.percentile(np.linalg.norm(shift[:, :3, 3], axis=1) * 1e3, 98))
    deg = float(np.percentile(se3.angle_deg(shift), 98))
    if mm < SHIFT_MM and deg < SHIFT_DEG:
        return ["the bolt stayed where it was in the left gripper"]
    return [f"the bolt shifted in the left gripper: up to {mm:.1f} mm, {deg:.0f} deg"]


def _keep(streams, args: argparse.Namespace) -> Path | None:
    seconds = streams.seconds()
    meta = {
        "trial": f"{args.kind}-{time.strftime('%Y%m%d-%H%M%S')}",
        "kind": args.kind,
        "session": args.session,
        "batch": args.batch or ("A" if args.kind == "free" else None),
        "note": args.note,
        "conditions": dict(args.set or []),
        "seconds": round(seconds, 2),
        "bodies": streams.bodies,
        "bolt_held_by": args.bolt,
        "thread": {"major": args.cfg.thread.major, "pitch": args.cfg.thread.pitch},
    }
    rec = streams.stop(meta)
    if not {"bolt", "nut"} <= set(rec.mocap):
        print("\nnot saved: no frames of the bolt or the nut")
        return None
    path = args.out / f"{rec.trial}.npz"
    rec.save(path)
    print(f"\nsaved {seconds:.1f} s: {path}")
    print("\n".join(f"  {line}" for line in check_recording(rec, args.kind, args.cfg)))
    return path


def record_loop(streams, args: argparse.Namespace, typed=_typed) -> None:
    last: Path | None = None
    recording_now = False
    try:
        while True:
            line = typed(0.5)
            if recording_now:
                _show(f"RECORDING {streams.seconds():5.1f} s  {streams.status_line()}")
                if line is not None or (args.seconds and streams.seconds() >= args.seconds):
                    recording_now, last = False, _keep(streams, args)
            elif line is None:
                _show(streams.status_line())
            elif line == "q":
                return
            elif line == "d":
                if last is None:
                    print("nothing to discard")
                else:
                    away = last.parent / "discarded" / last.name
                    away.parent.mkdir(exist_ok=True)
                    last.replace(away)
                    print(f"discarded: {away}")
                    last = None
            elif line:
                print("Enter: start or stop   d: discard the last recording   q: quit")
            else:
                missing = [f"{name}: {why}" for name, why in streams.status().items() if why]
                if missing:
                    print("not started, " + "; ".join(missing))
                    continue
                streams.start()
                recording_now = True
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        if recording_now:
            _keep(streams, args)


def cmd_record(args: argparse.Namespace) -> None:
    from g7_openarm_optitrack.config import OptiTrackConfig

    from .recorder import TrialStreams

    robot = args.kind in WITH_ROBOT
    # Batch C of the plan is the fixed bolt.
    args.bolt = args.bolt or ("fixture" if args.batch == "C" else args.cfg.record.bolt_held_by)
    args.out = args.out or LOG_DIR / ("raw" if robot else "calibration")
    opti = OptiTrackConfig.load().with_overrides(args.opti_domain, args.opti_interface)
    streams = TrialStreams(opti, args.cfg, robot=robot, hands=robot)
    print(streams.describe())
    print(f"{args.kind}: {HOW[args.kind]}")
    if args.kind == "trial":
        print(f"the bolt is held by: {HELD[args.bolt]}")
    print("Enter: start and stop   d+Enter: discard the last recording   q+Enter: quit")
    # SIGTERM stops like Ctrl+C, so a running recording is still saved.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        record_loop(streams, args)
    finally:
        streams.close()
        print()


def _condition(text: str) -> tuple[str, str]:
    key, found, value = text.partition("=")
    if not found or not key:
        raise argparse.ArgumentTypeError(f"expected name=value, got {text!r}")
    return key, value


def cmd_dataset(args: argparse.Namespace) -> None:
    paths = sorted(args.processed.glob("*.npz"))
    if not paths:
        raise SystemExit(f"no processed trials in {args.processed}")
    _report_dataset(build([Processed.load(p) for p in paths], args.out, args.cfg), args.out)


def _report_dataset(meta: dict, out: Path) -> None:
    for part, count in meta["counts"].items():
        modes = ", ".join(f"{k} {v}" for k, v in count.get("modes", {}).items())
        print(f"{part:>5}: {count['trials']} trials, {count['windows']} windows ({modes})")
    print(f"{len(meta['features'])} features, {meta['real2sim_segments']} real2sim segments")
    for trial, why in meta["skipped"].items():
        print(f"skipped {trial}: {why}")
    print(f"data sets: {out}")


def cmd_plot(args: argparse.Namespace) -> None:
    from .plots import plot_trial

    for path in args.trial:
        print(plot_trial(Processed.load(path), path.parent / "plots" / f"{path.stem}.png"))


def _synthesise(job: tuple[tuple[str, str], int, synthetic.World, config.ContactConfig, Path]):
    (scenario, support), seed, world, cfg, out = job
    rec = synthetic.make_trial(scenario, seed, world, TcpKinematics(), cfg.thread, support=support)
    path = out / f"{rec.trial}.npz"
    rec.save(path)
    return path


def cmd_demo(args: argparse.Namespace) -> None:
    """Made-up recordings through every step, scored against their truth."""
    cfg, out = args.cfg, args.out
    rng = np.random.default_rng(args.seed)
    world = synthetic.make_world(rng, TcpKinematics(), cfg.thread)
    raw = out / "raw"
    for name, rec in zip(
        ("threaded", "touch"),
        synthetic.make_hand_turned(world, cfg.thread, rng, synthetic.Noise()),
        strict=True,
    ):
        rec.save(out / "calibration" / f"{name}.npz")
    synthetic.arm_calibration(world).save(out / "calibration" / "arms.json")
    trials = synthetic.programme(args.trials)
    jobs = [(trial, args.seed * 1000 + i, world, cfg, raw) for i, trial in enumerate(trials)]
    jobs.append((("free", "travel"), args.seed * 1000, world, cfg, raw))
    with ProcessPoolExecutor(args.jobs) as pool:
        paths = list(pool.map(_synthesise, jobs))
    print(f"{len(paths)} synthetic recordings: {raw}\n")

    where = out / "calibration"
    args.threaded, args.touch, args.out = (
        where / "threaded.npz",
        where / "touch.npz",
        where / THREAD_FILE,
    )
    cmd_calibrate(args)
    args.raw, args.out = [paths[-1]], where / FREE_FILE
    cmd_free_motion(args)
    print()
    args.thread, args.free, args.arms = (
        where / THREAD_FILE,
        where / FREE_FILE,
        where / "arms.json",
    )
    args.raw, args.out, args.delay_ms = paths, out / "processed", None
    cmd_process(args)
    print()
    trials = [Processed.load(out / "processed" / f"{p.stem}.npz") for p in paths]
    _report_dataset(build(trials, out / "dataset", cfg), out / "dataset")
    score = synthetic.Score.empty()
    for path, trial in zip(paths, trials, strict=True):
        score.add(recording.load(path), trial)
    print("\nagainst the truth (synthetic data: says that the program works, not how well it will")
    print("do on the robot):")
    print("\n".join(score.describe()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config", type=Path, default=config.DEFAULT_PATH, help="default: %(default)s"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="synthetic recordings through every step, with scores")
    p.add_argument("--trials", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=LOG_DIR / "demo")
    p.add_argument("--plots", action="store_true", help="also draw every trial")
    p.add_argument("--jobs", type=int, default=4)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("record", help="record from the robot and OptiTrack (only listens)")
    p.add_argument("kind", nargs="?", choices=HOW, default="trial", help="default: %(default)s")
    p.add_argument("--session", default=time.strftime("%Y-%m-%d"), help="default: today")
    p.add_argument("--batch", choices="ABCDE", help="batch of the plan (default: A for free)")
    p.add_argument(
        "--bolt",
        choices=HOLDERS,
        help="what holds the bolt (default: fixture for batch C, else record.bolt_held_by)",
    )
    p.add_argument("--note", default="")
    p.add_argument(
        "--set",
        action="append",
        type=_condition,
        metavar="NAME=VALUE",
        help="a condition of these trials, such as tilt_deg=2; repeatable",
    )
    p.add_argument("--seconds", type=float, help="stop by itself after this long")
    p.add_argument("--out", type=Path, help=f"default: {LOG_DIR}/raw or {LOG_DIR}/calibration")
    p.add_argument("--opti-domain", type=int, help="override optitrack.domain_id")
    p.add_argument("--opti-interface", help="override optitrack.interface")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("calibrate", help="bolt and nut axes, helix and touch depth, turned by hand")
    p.add_argument("threaded", type=Path, help="starts still and flush, then the nut is turned on")
    p.add_argument("--touch", type=Path, help="the nut on the bolt's end, turned backwards")
    p.add_argument("--out", type=Path, default=LOG_DIR / THREAD_FILE)
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser(
        "free-motion", help="joint friction and torque without contact, from batch A"
    )
    p.add_argument("raw", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=LOG_DIR / FREE_FILE)
    p.set_defaults(func=cmd_free_motion)

    p = sub.add_parser("delay", help="the OptiTrack delay from recordings with quick wrist motion")
    p.add_argument("raw", nargs="+", type=Path)
    p.set_defaults(func=cmd_delay)

    p = sub.add_parser("process", help="raw recordings to labelled trials")
    p.add_argument("raw", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=LOG_DIR / "processed")
    p.add_argument("--thread", type=Path, default=LOG_DIR / THREAD_FILE)
    p.add_argument("--free", type=Path, default=LOG_DIR / FREE_FILE)
    p.add_argument("--arms", type=Path, default=DEFAULT_CALIBRATION, help="default: %(default)s")
    p.add_argument(
        "--delay-ms", type=float, help="the session's delay (default: from each recording)"
    )
    p.add_argument("--plots", action="store_true", help="also draw every trial")
    p.add_argument("--jobs", type=int, default=4)
    p.set_defaults(func=cmd_process)

    p = sub.add_parser("dataset", help="split by trial and cut the training windows")
    p.add_argument("processed", nargs="?", type=Path, default=LOG_DIR / "processed")
    p.add_argument("--out", type=Path, default=LOG_DIR / "dataset")
    p.set_defaults(func=cmd_dataset)

    p = sub.add_parser("plot", help="figure of processed trials")
    p.add_argument("trial", nargs="+", type=Path)
    p.set_defaults(func=cmd_plot)

    args = parser.parse_args(argv)
    args.cfg = config.load(args.config)
    try:
        args.func(args)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e)) from e


if __name__ == "__main__":
    main(sys.argv[1:])
