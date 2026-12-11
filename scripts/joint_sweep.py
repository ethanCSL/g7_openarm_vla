"""Sweep the arm joints one at a time at constant speed and check them against the URDF.

    uv run scripts/joint_sweep.py plan                       # check the plan, no robot
    uv run scripts/joint_sweep.py run --sim                  # watch it in MuJoCo first
    G7_DDS_INTERFACE=$NIC uv run scripts/joint_sweep.py run --remote-hardware
    uv run scripts/joint_sweep.py analyze [recording.csv]    # analyse again, offline

`run` starts the controllers like real.py / sim.py (with --remote-hardware the
hardware interface runs on Thor: scripts/real_robot.py), homes the arms to
initial_pos, and moves them through the sweeps of joint_sweep.toml with the
lowlevel's `pose` moves: every move turns one joint at constant speed (see
g7_openarm_optitrack/sweep.py). Each move must end in "reached"; anything else
(a joint lagging behind, lost feedback, Ctrl+C) holds the arms and stops the
run. At the end the arms go back to initial_pos (--stay: they stay at the base
pose).

Meanwhile the joint angles and the OptiTrack rigid bodies are recorded into
logs/optitrack/<time>-sweep.csv, the format of `optitrack.py dynamic`, so
`optitrack.py solve` / `plot` read it too. The poses the lowlevel was given go
next to it (<time>-sweep.poses.toml). The analysis then prints, per joint:
scale (rigid body turn per reported degree), hysteresis (up minus down),
how well one fixed axis fits, and the angle / distance between the measured
axis and the URDF's, without and with the joint zero offsets fitted on the same
recording (calibration.solve, FK at q_measured + offset). Results:
<time>-sweep.report.json and <time>-sweep.calib.json (calibration.json is left
alone unless --update-calibration).

OptiTrack must be set up as for `optitrack.py dynamic` (Motive streaming, the
mocap4ros2 driver on the controller PC, the rigid bodies of [optitrack]).
"""

from __future__ import annotations

import argparse
import json
import shutil
import signal
import sys
import time
from itertools import pairwise
from pathlib import Path

import numpy as np

POLL_S = 0.2
STATUS_EVERY_S = 5.0
STREAMS_TIMEOUT_S = 10.0
READY_TIMEOUT_S = 15.0
HOME_TIMEOUT_S = 60.0
MOVE_TIMEOUT_MARGIN_S = 15.0  # beyond the move's own duration and settle timeout
# The table is not in the model: hands may not go lower or further forward than
# along the wide pose list (optitrack_poses.toml, run on the robot), by more than this.
TABLE_TOLERANCE_M = 0.0
PATH_POINTS = 9  # samples per move for the table check


# ------------------------------------------------------------------ helpers


def _enabled_arms() -> tuple[str, ...]:
    from g7_openarm_utils.layout import LEFT_ARM_ENABLED, RIGHT_ARM_ENABLED

    return tuple(a for a, on in (("left", LEFT_ARM_ENABLED), ("right", RIGHT_ARM_ENABLED)) if on)


def _parse_list(value: str, kind=int) -> tuple:
    try:
        return tuple(kind(v) for v in value.replace(" ", "").split(",") if v)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _load_spec(args: argparse.Namespace):
    from g7_openarm_optitrack.sweep import default_spec_file, load_spec

    path = args.spec or default_spec_file()
    try:
        spec = load_spec(path)
        spec = spec.replace(
            joints=args.joints, arms=args.arms, cycles=args.cycles, speed=args.speed
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot use {path}: {exc}") from exc
    enabled = _enabled_arms()
    if not enabled:
        raise SystemExit("general.control_mode drives no arm")
    arms = tuple(a for a in spec.arms if a in enabled)
    if arms != spec.arms:
        dropped = ", ".join(a for a in spec.arms if a not in enabled)
        print(f"general.control_mode does not drive the {dropped} arm: not swept")
        if not arms:
            raise SystemExit("no arm left to sweep")
        spec = spec.replace(arms=arms)
    return path, spec


def _speed(spec) -> float:
    from g7_openarm_lowlevel.config import MAX_POSE_SPEED, config

    speed = spec.speed if spec.speed is not None else config.pose_max_speed
    if not 0.0 < speed <= MAX_POSE_SPEED:
        raise SystemExit(f"speed {speed} rad/s: the lowlevel allows (0, {MAX_POSE_SPEED}]")
    return speed


def _make_plan(spec):
    from g7_openarm_lowlevel.poses import allowed_range
    from g7_openarm_optitrack.sweep import make_plan

    try:
        return make_plan(spec, *allowed_range())
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _print_plan(path: Path, plan, speed: float) -> None:
    from g7_openarm_lowlevel.initializer import initial_arm_positions

    spec = plan.spec
    print(
        f"{path}: joints {', '.join(f'J{j}' for j in spec.joints)} of the "
        f"{' and '.join(spec.arms)} arm, {spec.cycles} cycle(s), {speed:g} rad/s"
    )
    minutes = plan.duration(initial_arm_positions(), speed) / 60.0
    print(f"  {len(plan.poses)} moves, about {minutes:.1f} min")
    for arm_i, arm in enumerate(("left", "right")):
        sl = slice(7 * arm_i, 7 * arm_i + 7)
        base = np.degrees(plan.spec.base[sl])
        print(f"  {arm:5s} base  " + " ".join(f"{v:7.1f}" for v in base))
        if arm in spec.arms:
            low, high = np.degrees(plan.low[sl]), np.degrees(plan.high[sl])
            for name, values in (("sweep", low), ("to", high)):
                cells = (
                    f"{v:7.1f}" if j + 1 in spec.joints else "      -" for j, v in enumerate(values)
                )
                print(f"        {name:>5} " + " ".join(cells))


def _hand_envelope(hands, points) -> tuple[float, float, float]:
    """(lowest hand z, furthest forward x below the band, band z) over joint poses."""
    from check_optitrack_poses import TABLE_HEIGHT_BAND_M, lowest_and_forward

    from g7_openarm_lowlevel.initializer import initial_arm_positions

    band = hands.tcp_z(initial_arm_positions()) + TABLE_HEIGHT_BAND_M
    values = [lowest_and_forward(hands, q, band) for q in points]
    return min(v[0] for v in values), max(v[1] for v in values), band


def _path_points(a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
    return [a + s * (b - a) for s in np.linspace(0.0, 1.0, PATH_POINTS)]


def check_plan(plan) -> tuple[list[str], list[str]]:
    """(problems, looks). Problems (self-collision) refuse the plan; looks are moves
    whose hands go lower or further forward than the wide pose list's ever did."""
    from check_optitrack_poses import Hands, _clearance_text

    from g7_openarm_lowlevel.initializer import initial_arm_positions
    from g7_openarm_lowlevel.poses import default_pose_file, load_poses
    from g7_openarm_mujoco.self_collision import SelfCollision

    home = initial_arm_positions()
    names = ["initial_pos -> 1"] + [
        f"{k} -> {k + 1} ({step.describe(plan.spec.arms)})"
        for k, step in enumerate(plan.steps[1:], start=1)
    ]
    moves = plan.moves(home)
    # An interrupted run is recovered with `home`: every pose -> initial_pos too.
    home_moves = [(f"{k} -> initial_pos", (q, home)) for k, q in enumerate(plan.poses, start=1)]
    sc = SelfCollision()
    problems: list[str] = []
    worst: dict[str, tuple[float, str, object]] = {}
    print("\nself-collision clearance along every move (and every pose back to initial_pos)")
    for name, (a, b) in [*zip(names, moves, strict=True), *home_moves]:
        for group, c in sc.path_clearances(a, b).items():
            margin = c.distance - c.required
            if group not in worst or margin < worst[group][0]:
                worst[group] = (margin, name, c)
            if not c.ok:
                problems.append(f"move {name}: {group} {_clearance_text(c)}")
    for group, (_, name, c) in worst.items():
        flag = "" if c.ok else "  TOO CLOSE"
        print(f"  {group:>17}: {_clearance_text(c)} on {name}{flag}")

    looks: list[str] = []
    hands = Hands(sc)
    wide = default_pose_file()
    if not wide.exists():
        print(
            f"\ntable (not in the model): no {wide.name} to compare with; check every move by eye"
        )
        return problems, [f"no {wide.name}: check every move in sim / by eye"]
    reference = [home, *load_poses(wide)]
    ref_points = [p for a, b in pairwise(reference) for p in _path_points(a, b)]
    ref_low, ref_x, band = _hand_envelope(hands, ref_points)
    print(
        f"\ntable (not in the model): along {wide.name} the hands stayed above {ref_low:.3f} m "
        f"and, below {band:.2f} m, behind x = {ref_x:.3f} m (world)"
    )
    for name, (a, b) in zip(names, moves, strict=True):
        low, x, _ = _hand_envelope(hands, _path_points(a, b))
        why = []
        if low < ref_low - TABLE_TOLERANCE_M:
            why.append(f"a hand down to {low:.3f} m")
        if x > ref_x + TABLE_TOLERANCE_M:
            why.append(f"a hand forward to x = {x:.3f} m")
        if why:
            looks.append(f"move {name}: " + ", ".join(why))
    if looks:
        print("  look in sim / by eye that these clear the table:")
        for line in looks:
            print(f"    {line}")
    else:
        print(f"  no move takes a hand lower or further forward than {wide.name} did")
    return problems, looks


def _write_poses(plan, path: Path, spec_path: Path, speed: float) -> None:
    from g7_openarm_lowlevel.poses import load_poses

    header = (
        f"Joint sweep poses for the lowlevel (scripts/joint_sweep.py), from {spec_path},\n"
        f"{speed:g} rad/s. Pose k is reached from pose k-1 by one joint turning alone."
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plan.to_toml(header))
    written = load_poses(path)  # what the lowlevel will read
    if written.shape != plan.poses.shape or np.max(np.abs(written - plan.poses)) > 1e-6:
        raise SystemExit(f"{path} does not read back as the plan")


# ---------------------------------------------------------------------- plan


def cmd_plan(args: argparse.Namespace) -> int:
    spec_path, spec = _load_spec(args)
    speed = _speed(spec)
    plan = _make_plan(spec)
    _print_plan(spec_path, plan, speed)
    problems, looks = check_plan(plan)
    if args.out:
        _write_poses(plan, args.out, spec_path, speed)
        print(f"\nposes written to {args.out}")
    if problems:
        print("\nREFUSED, the arms would come too close:")
        for line in problems:
            print(f"  {line}")
        return 1
    print("\nOK" + (": watch the moves listed above in `run --sim` first" if looks else ""))
    return 0


# ----------------------------------------------------------------------- run


class Aborted(RuntimeError):
    pass


def _open_streams(args: argparse.Namespace, arms: tuple[str, ...]):
    from g7_openarm_optitrack.config import OptiTrackConfig
    from g7_openarm_optitrack.stream import LiveStreams

    cfg = OptiTrackConfig.load().with_overrides(
        args.opti_domain, args.opti_interface, args.topic_prefix
    )
    streams = LiveStreams(cfg, arms, use_stamp=not args.arrival_time)
    print(streams.describe())
    deadline = time.monotonic() + STREAMS_TIMEOUT_S
    while True:
        time.sleep(0.5)
        status = streams.status()
        if all(age is not None and age < 0.5 for _, _, age in status):
            print(f"streams: {streams.status_line()}")
            return streams
        if time.monotonic() > deadline:
            raise Aborted(
                f"OptiTrack or the robot is not streaming: {streams.status_line()} "
                "(optitrack.py dynamic needs the same; --no-optitrack moves without recording)"
            )


def _wait(console, busy: str, timeout: float, streams=None, label: str = "") -> tuple[str, str]:
    """Poll the lowlevel until it leaves mode ``busy``; hold it after ``timeout`` s."""
    start = last = time.monotonic()
    while True:
        time.sleep(POLL_S)
        console.check_core()
        mode, reason, *_ = console.request("status")
        if mode != busy:
            return mode, reason
        now = time.monotonic()
        if now - start > timeout:
            console.halt(f"{busy} took longer than {timeout:.0f} s")
            return "HOLD", f"{busy} took longer than {timeout:.0f} s"
        if now - last >= STATUS_EVERY_S:
            last = now
            line = f"  {label}{reason}"
            if streams is not None:
                line += f"  [{streams.status_line()}]"
            print(line, flush=True)


def _wait_ready(console) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_S
    while True:
        console.check_core()
        mode, reason, _, _, ready = console.request("status")
        if ready:
            return
        if time.monotonic() > deadline:
            raise Aborted(
                f"no fresh robot feedback after {READY_TIMEOUT_S:.0f} s ({mode}: {reason})"
            )
        time.sleep(POLL_S)


def _move_timeout(a: np.ndarray, b: np.ndarray, speed: float) -> float:
    from g7_openarm_lowlevel.pose_mode import SETTLE_TIMEOUT
    from g7_openarm_optitrack.sweep import MOVE_MIN_S

    return (
        max(MOVE_MIN_S, float(np.max(np.abs(b - a))) / speed)
        + SETTLE_TIMEOUT
        + MOVE_TIMEOUT_MARGIN_S
    )


def drive(console, plan, speed: float, *, streams=None, stay: bool = False) -> None:
    """home, poses 1..N, then pose 0 (initial_pos) unless ``stay``. Raises Aborted."""
    from g7_openarm_lowlevel.initializer import initial_arm_positions

    home = initial_arm_positions()
    print("home: moving to initial_pos", flush=True)
    _, _, _, error, _ = console.request("home")
    if error:
        raise Aborted(f"home: {error}")
    mode, reason = _wait(console, "HOME", HOME_TIMEOUT_S, streams, "home: ")
    if reason != "default pose reached":
        raise Aborted(f"home: {mode} ({reason})")
    print("home: initial_pos reached", flush=True)
    targets = list(range(1, len(plan.poses) + 1)) + ([] if stay else [0])
    q_from = home
    for k in targets:
        q_to = home if k == 0 else plan.poses[k - 1]
        what = "back to initial_pos" if k == 0 else plan.steps[k - 1].describe(plan.spec.arms)
        label = f"[{k}/{len(plan.poses)}] " if k else "[end] "
        print(f"{label}{what}", flush=True)
        _, _, _, error, _ = console.request("pose", k)
        if error:
            raise Aborted(f"pose {k}: {error}")
        mode, reason = _wait(console, "POSE", _move_timeout(q_from, q_to, speed), streams, label)
        if not reason.startswith("reached"):
            raise Aborted(f"pose {k} ({what}): {mode}, {reason}")
        print(f"{label}{reason}", flush=True)
        q_from = q_to


def cmd_run(args: argparse.Namespace) -> int:
    from g7_openarm_optitrack.dataset import CsvLog, new_path

    spec_path, spec = _load_spec(args)
    speed = _speed(spec)
    plan = _make_plan(spec)
    _print_plan(spec_path, plan, speed)
    problems, looks = check_plan(plan)
    if problems:
        print("\nREFUSED, the arms would come too close:")
        for line in problems:
            print(f"  {line}")
        return 1
    if looks and not args.sim:
        print(
            "\nThe moves above were not checked against the table: watch them in `run --sim` first."
        )
    record = not (args.sim or args.no_optitrack)
    csv_path = new_path("sweep")
    pose_path = csv_path.with_suffix(".poses.toml")
    _write_poses(plan, pose_path, spec_path, speed)
    print(f"\nposes for the lowlevel: {pose_path}")
    if not record:
        print("not recording" + (" (sim)" if args.sim else " (--no-optitrack)"))
    if not args.yes:
        where = "in MuJoCo" if args.sim else "THE REAL ARMS"
        try:
            input(f"Press Enter to move {where} (Ctrl+C cancels) ")
        except (KeyboardInterrupt, EOFError):
            print("\ncancelled")
            return 1

    if args.remote_hardware:
        from g7_openarm_utils.process import prepare_remote_hardware

        prepare_remote_hardware()
    elif not args.sim:
        from real import ensure_sudo

        ensure_sudo()

    from operator_console import Console

    from g7_openarm_optitrack.stream import Sampler

    def terminate(_signal, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, terminate)
    console = Console(
        args.sim, args.remote_hardware, None, pose_file=str(pose_path), pose_speed=speed
    )
    print(f"controller logs: {console.logdir}")
    streams = sampler = log = None
    failure = ""
    try:
        try:
            console.boot()  # with the hardware here, rt/lowstate starts only now
            _wait_ready(console)
            if record:
                streams = _open_streams(args, spec.arms)
                log = CsvLog(csv_path)
                sampler = Sampler(streams, args.hz, log.write)
                sampler.start()
                print(f"recording to {csv_path}")
            drive(console, plan, speed, streams=streams, stay=args.stay)
        except KeyboardInterrupt:
            failure = "interrupted (Ctrl+C)"
        except (Aborted, RuntimeError) as exc:
            failure = str(exc)
        finally:
            try:
                console.close()  # holds the arms, stops the controllers
            except Exception as exc:
                print(f"closing the controllers: {exc}")
    finally:
        signal.signal(signal.SIGTERM, previous)
        if sampler is not None:
            sampler.stop()
        if log is not None:
            log.close()
    if failure:
        print(
            f"\nSTOPPED: {failure}\nThe arms hold where they are. Controller logs: {console.logdir}"
        )
    else:
        print("\nall sweeps done")
    if log is None:
        if not record:
            pose_path.unlink(missing_ok=True)  # nothing recorded: no orphan pose file
        return 1 if failure else 0
    print(f"{log.rows} samples -> {csv_path}")
    if log.rows < 2 or args.no_analyze:
        return 1 if failure else 0
    analyze([csv_path], args.offset_joints, update_calibration=args.update_calibration)
    return 1 if failure else 0


# ------------------------------------------------------------------- analyze


def analyze(
    paths: list[Path],
    offset_joints: tuple[int, ...],
    *,
    update_calibration: bool = False,
) -> list:
    from g7_openarm_optitrack.calibration import OFFSET_CONVENTION
    from g7_openarm_optitrack.cli import _fit, _groups, _merge
    from g7_openarm_optitrack.dataset import DEFAULT_CALIBRATION, load
    from g7_openarm_optitrack.kinematics import ARMS, TcpKinematics
    from g7_openarm_optitrack.sweep import JointResult, compare_axis, fit_recording, report_lines

    recs = [load(p) for p in paths]
    rec = recs[0] if len(recs) == 1 else _merge(recs)
    finite = np.ones(len(rec), dtype=bool)
    for arm in ARMS:
        if np.isfinite(rec.q[arm]).any():
            finite &= np.all(np.isfinite(rec.q[arm]), axis=1) & np.all(
                np.isfinite(rec.mocap[arm]), axis=1
            )
    finite &= np.all(np.isfinite(rec.mocap["base"]), axis=1)
    if not finite.all():
        print(f"{int((~finite).sum())} of {len(rec)} samples without data dropped")
        rec = rec.take(np.flatnonzero(finite))
    arms = rec.arms()
    if not arms or len(rec) < 10:
        raise SystemExit(
            f"{', '.join(map(str, paths))}: no arm with joint angles and OptiTrack data"
        )
    print(
        f"\nanalysing {len(rec)} samples ({', '.join(arms)}) of {', '.join(p.name for p in paths)}"
    )

    q = {arm: rec.q[arm] for arm in arms}
    marker = {arm: rec.marker_in_base_marker(arm) for arm in arms}
    sweeps, fits = fit_recording(rec.t, q, marker)
    if not fits:
        raise SystemExit("no single-joint sweep found in the recording")
    seen = sorted({(s.arm, s.joint + 1) for s in sweeps})
    print(f"{len(sweeps)} single-joint sweeps: " + ", ".join(f"{a} J{j}" for a, j in seen))

    groups = _groups(rec)
    print("\n-- calibration without joint offsets (the URDF as it is)")
    plain = _fit(rec, groups)
    fitted = None
    if offset_joints:
        print("\n-- calibration with joint zero offsets")
        fitted = _fit(rec, groups, offset_joints, validate=True)

    kin = TcpKinematics()
    results = []
    for f in fits:
        r = JointResult(f)
        if plain is not None:
            r.model = compare_axis(f, plain.base_link_in_base_marker, kin)
        if fitted is not None:
            r.corrected = compare_axis(
                f, fitted.base_link_in_base_marker, kin, fitted.offsets(f.arm)
            )
        r.judge()
        results.append(r)

    print("\n-- every joint's axis from its sweeps")
    print(
        "scale: rigid body turn per reported degree (1.000). hyst: up minus down [deg].\n"
        "fit: how well one fixed axis explains the sweep [deg|mm]. axis err / line: measured\n"
        "axis vs the URDF's in base_link, as is / with the fitted joint offsets."
    )
    for line in report_lines(results):
        print(line)

    base = paths[0].with_suffix("")
    report = {
        "recordings": [str(p) for p in paths],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "joints": [r.to_dict() for r in results],
    }
    if fitted is not None:
        print(
            "\n-- joint zero offsets fitted on the sweeps [deg] ("
            + OFFSET_CONVENTION.split(":")[0]
            + ")"
        )
        report["offset_convention"] = OFFSET_CONVENTION
        report["joint_offsets_deg"] = {}
        for arm in fitted.arms:
            d = np.degrees(fitted.offsets(arm))
            std = np.degrees(fitted.offset_std.get(arm, np.full(7, np.nan)))
            print(
                f"  {arm:5s} "
                + "  ".join(
                    f"J{j + 1} {d[j]:+6.2f}" + (f"+-{std[j]:.2f}" if np.isfinite(std[j]) else "")
                    for j in range(7)
                    if j + 1 in fitted.offset_joints
                )
            )
            report["joint_offsets_deg"][arm] = d.tolist()
        calib_path = Path(f"{base}.calib.json")
        fitted.save(calib_path)
        print(f"calibration with these offsets: {calib_path}")
        if update_calibration:
            shutil.copyfile(calib_path, DEFAULT_CALIBRATION)
            print(f"  and copied to {DEFAULT_CALIBRATION}")
        print("  not applied to the robot: check the sign convention before changing config.toml")
    flagged = [r for r in results if r.notes]
    print(
        "\n"
        + (
            f"{len(flagged)} joint(s) flagged (!) above"
            if flagged
            else "no joint flagged: every axis matches the URDF within the tolerances"
        )
    )
    report_path = Path(f"{base}.report.json")
    report_path.write_text(json.dumps(report, indent=2, default=float))
    print(f"report: {report_path}")
    return results


def cmd_analyze(args: argparse.Namespace) -> int:
    from g7_openarm_optitrack.dataset import latest

    paths = args.csv or [latest("sweep")]
    analyze(paths, args.offset_joints, update_calibration=args.update_calibration)
    return 0


# ---------------------------------------------------------------------- main


def _add_spec_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--spec", type=Path, help="sweep file (default: joint_sweep.toml next to config.toml)"
    )
    p.add_argument("--joints", type=_parse_list, help="override: joints to sweep, e.g. 2,4,5")
    p.add_argument(
        "--arms",
        type=lambda v: _parse_list(v, str),
        help="override: left,right (default: the file's)",
    )
    p.add_argument("--cycles", type=int, help="override: low -> high -> low per joint")
    p.add_argument("--speed", type=float, help="override: joint speed [rad/s], at most 0.3")


def _add_analysis_args(p: argparse.ArgumentParser) -> None:
    from g7_openarm_optitrack.calibration import DEFAULT_OFFSET_JOINTS

    def joints(value: str) -> tuple[int, ...]:
        return () if value.lower() in ("", "none") else _parse_list(value)

    p.add_argument(
        "--offset-joints",
        type=joints,
        default=DEFAULT_OFFSET_JOINTS,
        help="joints whose zero offsets are fitted, 1-based (default 2,3,4,5,6; none: skip)",
    )
    p.add_argument(
        "--update-calibration",
        action="store_true",
        help="also copy the fitted calibration to logs/optitrack/calibration.json",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="show and check the sweep plan (no robot)")
    _add_spec_args(p)
    p.add_argument("--out", type=Path, help="also write the poses the lowlevel would get")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("run", help="sweep the joints, record, analyse")
    _add_spec_args(p)
    where = p.add_mutually_exclusive_group()
    where.add_argument(
        "--sim", action="store_true", help="MuJoCo instead of the robot (no recording)"
    )
    where.add_argument(
        "--remote-hardware",
        action="store_true",
        help="the hardware interface runs on Thor (scripts/real_robot.py); set G7_DDS_INTERFACE",
    )
    p.add_argument("--no-optitrack", action="store_true", help="move without recording")
    p.add_argument("--stay", action="store_true", help="stay at the base pose at the end")
    p.add_argument("--yes", action="store_true", help="start without asking")
    p.add_argument("--no-analyze", action="store_true", help="only record")
    p.add_argument("--opti-domain", type=int, help="override optitrack.domain_id")
    p.add_argument("--opti-interface", help="override optitrack.interface")
    p.add_argument("--topic-prefix", help="override optitrack.topic_prefix")
    p.add_argument("--arrival-time", action="store_true", help="time OptiTrack frames by arrival")
    p.add_argument("--hz", type=float, default=100.0, help="recording rate [Hz] (default 100)")
    _add_analysis_args(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("analyze", help="analyse sweep recordings again")
    p.add_argument("csv", nargs="*", type=Path, help="recordings (default: the newest *-sweep.csv)")
    _add_analysis_args(p)
    p.set_defaults(func=cmd_analyze)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
