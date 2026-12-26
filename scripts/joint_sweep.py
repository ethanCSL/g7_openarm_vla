"""Sweep the arm joints one at a time at constant speed and fit their zeros from gravity.

    uv run scripts/joint_sweep.py plan                       # check the plan, no robot
    uv run scripts/joint_sweep.py run --sim                  # the whole thing in MuJoCo
    G7_DDS_INTERFACE=$NIC uv run scripts/joint_sweep.py run --remote-hardware
    uv run scripts/joint_sweep.py analyze [recording.csv]    # fit again, offline
    ... run --remote-hardware --tilt 0.8 -1.2                # base roll, pitch [deg]

`run` starts the controllers like real.py / sim.py (with --remote-hardware the
hardware interface runs on Thor: scripts/real_robot.py), homes the arms to
initial_pos, and moves them through the sweeps of joint_sweep.toml with the
lowlevel's `pose` moves: every move turns one joint at constant speed over its
range, down and up (g7_openarm_optitrack/sweep.py). Each move must end in
"reached"; anything else (a joint lagging behind, lost feedback, Ctrl+C) holds
the arms and stops the run. At the end the arms go back to initial_pos
(--stay: they stay at the base pose).

Meanwhile every rt/lowstate is recorded: joint angle, velocity and torque
(motor feedback, and the torque rt/lowcmd asks for), gripper openness and the
base orientation from rt/odom, to logs/joint_sweep/<time>-sweep.csv
(logs/joint_sweep/sim/ for --sim). The fit (g7_openarm_optitrack/gravity.py)
then takes, per arm, the moving joint's torque in every sweep and solves by
least squares

    tau_j = k_j * G_j(q + offset) + f_j * sign(dq_j)

for the zero offsets of all joints at once (G: the URDF's gravity torque), with
a torque scale k_j and friction f_j per joint. It prints the offsets with their
jackknife standard deviations, how strongly gravity turned each joint, and the
change to Thor's config.toml; <time>-sweep.gravity.json and .gravity.png go
next to the recording. Nothing is changed on the robot.

--tilt ROLL PITCH (degrees, the convention of g7-sysid-fit) gives the fit the
base tilt read off a spirit level. Without it the fit uses rt/odom, which is
level whenever the base is not driven (arm-only); a base pitch then shows up as
a J1 offset of the same size (opposite sign) on both arms, a roll mostly as J2.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
import tomllib
from itertools import pairwise
from pathlib import Path

import numpy as np

POLL_S = 0.2
STATUS_EVERY_S = 5.0
RECORDER_TIMEOUT_S = 10.0
READY_TIMEOUT_S = 15.0
HOME_TIMEOUT_S = 60.0
MOVE_TIMEOUT_MARGIN_S = 15.0  # beyond the move's own duration and settle timeout
# The table is not in the model: hands may not go lower or further forward than
# along the wide pose list (optitrack_poses.toml, run on the robot), by more than this.
TABLE_TOLERANCE_M = 0.0
PATH_POINTS = 9  # samples per move for the table check
GAP_S = 10.0  # between recordings analysed together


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
    from g7_openarm_optitrack.gravity import WEAK_SLOPE_NM_PER_DEG, planned_slopes
    from g7_openarm_optitrack.sweep import hold_text

    spec = plan.spec
    print(
        f"{path}: joints {', '.join(f'J{j}' for j in spec.joints)} of the "
        f"{' and '.join(spec.arms)} arm, {spec.cycles} cycle(s), {speed:g} rad/s"
    )
    minutes = plan.duration(initial_arm_positions(), speed) / 60.0
    print(f"  {len(plan.poses)} moves, about {minutes:.1f} min")
    slopes = planned_slopes(plan)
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
            cells = (f"{v:7.3f}" if np.isfinite(v) else "      -" for v in slopes[sl])
            print("        slope " + " ".join(cells) + "  Nm/deg of gravity along the sweep")
    for joint in spec.joints:
        if spec.hold.get(joint):
            print(f"  while J{joint} sweeps: {hold_text(spec.hold[joint])}")
    weak = [
        f"{'LR'[i // 7]}{i % 7 + 1}"
        for i in range(14)
        if np.isfinite(slopes[i]) and slopes[i] < WEAK_SLOPE_NM_PER_DEG
    ]
    if weak:
        print(
            f"  gravity turns {', '.join(weak)} by less than {WEAK_SLOPE_NM_PER_DEG} Nm/deg: their "
            "offsets depend on the URDF's centre of mass as much as on the data"
        )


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
        f"{speed:g} rad/s. Within a sweep, pose k is reached from pose k-1 by one joint "
        "turning alone."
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


def _start_recorder(path: Path):
    from g7_openarm_optitrack.torque_log import TorqueRecorder

    recorder = TorqueRecorder(path)
    deadline = time.monotonic() + RECORDER_TIMEOUT_S
    while True:
        time.sleep(0.5)
        age = recorder.age()
        if age is not None and age < 0.5:
            print(f"recording to {path} ({recorder.status_line()})")
            return recorder
        if time.monotonic() > deadline:
            line = recorder.status_line()
            recorder.stop()
            raise Aborted(f"no rt/lowstate to record after {RECORDER_TIMEOUT_S:.0f} s ({line})")


def _wait(console, busy: str, timeout: float, monitor=None, label: str = "") -> tuple[str, str]:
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
            if monitor is not None:
                line += f"  [{monitor.status_line()}]"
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


def drive(console, plan, speed: float, *, monitor=None, stay: bool = False) -> None:
    """home, poses 1..N, then pose 0 (initial_pos) unless ``stay``. Raises Aborted."""
    from g7_openarm_lowlevel.initializer import initial_arm_positions

    home = initial_arm_positions()
    print("home: moving to initial_pos", flush=True)
    _, _, _, error, _ = console.request("home")
    if error:
        raise Aborted(f"home: {error}")
    mode, reason = _wait(console, "HOME", HOME_TIMEOUT_S, monitor, "home: ")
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
        mode, reason = _wait(console, "POSE", _move_timeout(q_from, q_to, speed), monitor, label)
        if not reason.startswith("reached"):
            raise Aborted(f"pose {k} ({what}): {mode}, {reason}")
        print(f"{label}{reason}", flush=True)
        q_from = q_to


def _recording_path(sim: bool) -> Path:
    from g7_openarm_optitrack.torque_log import LOG_DIR

    folder = LOG_DIR / "sim" if sim else LOG_DIR
    return folder / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}-sweep.csv"


def cmd_run(args: argparse.Namespace) -> int:
    if args.sim and args.tilt is not None:
        raise SystemExit("--tilt is the real base's: the simulated base stands level")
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
    record = not args.no_record
    csv_path = _recording_path(args.sim)
    pose_path = csv_path.with_suffix(".poses.toml")
    _write_poses(plan, pose_path, spec_path, speed)
    print(f"\nposes for the lowlevel: {pose_path}")
    if not record:
        print("not recording (--no-record)")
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

    def terminate(_signal, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, terminate)
    console = Console(
        args.sim, args.remote_hardware, None, pose_file=str(pose_path), pose_speed=speed
    )
    print(f"controller logs: {console.logdir}")
    recorder = None
    failure = ""
    try:
        try:
            console.boot()  # with the hardware here, rt/lowstate starts only now
            _wait_ready(console)
            if record:
                recorder = _start_recorder(csv_path)
            drive(console, plan, speed, monitor=recorder, stay=args.stay)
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
        if recorder is not None:
            recorder.stop()
    if failure:
        print(
            f"\nSTOPPED: {failure}\nThe arms hold where they are. Controller logs: {console.logdir}"
        )
    else:
        print("\nall sweeps done")
    if recorder is None:
        pose_path.unlink(missing_ok=True)  # nothing recorded: no orphan pose file
        return 1 if failure else 0
    print(f"{recorder.rows} samples -> {csv_path}")
    if recorder.rows < 2 or args.no_analyze:
        return 1 if failure else 0
    try:
        analyze([csv_path], args)
    except (ValueError, SystemExit) as exc:
        print(f"no fit: {exc}")
        return 1
    return 1 if failure else 0


# ------------------------------------------------------------------- analyze


def _concat(recs):
    from g7_openarm_optitrack.torque_log import TorqueRecording

    if len(recs) == 1:
        return recs[0]
    parts, shift = [], 0.0
    for rec in recs:
        parts.append(rec.t - rec.t[0] + shift)
        shift = parts[-1][-1] + GAP_S
    fields = {
        name: np.concatenate([getattr(r, name) for r in recs])
        for name in TorqueRecording.__dataclass_fields__
        if name != "t"
    }
    return TorqueRecording(t=np.concatenate(parts), **fields)


def _hardware_config() -> tuple[Path | None, dict]:
    from g7_openarm_config.loader import find_config_path

    try:
        path = find_config_path()
        with path.open("rb") as file:
            return path, tomllib.load(file).get("hardware", {})
    except Exception:
        return None, {}


def _print_hardware_offsets(fits) -> dict:
    from g7_openarm_optitrack.gravity import hardware_offsets

    path, hardware = _hardware_config()
    rows = hardware_offsets(fits, hardware)
    if not rows:
        print("\n(no [hardware] arm directions in config.toml: no change for the robot printed)")
        return {}
    print(
        "\n-- for the hardware interface (Thor's config.toml, [hardware]):\n"
        "   <arm>_arm_offset[i] += <arm>_arm_direction[i] * offset_i   [rad]\n"
        f"   directions and the old values below are this computer's ({path});\n"
        "   if Thor's offsets differ, add the change there instead. Not applied."
    )
    out = {}
    for arm, row in rows.items():
        print(f"  {arm}: change " + "[" + ", ".join(f"{v:+.4f}" for v in row["change"]) + " ]")
        print(f"  {arm}_arm_offset = [ " + ", ".join(f"{v:.6f}" for v in row["new"]) + " ]")
        out[arm] = {
            "direction_times_offset_rad": [float(v) for v in row["change"]],
            "old": row["old"],
            "new": row["new"],
        }
    return out


def _base_tilt(rec, tilt: tuple[float, float] | None) -> dict:
    """Print and return the base tilt the fit uses and where it comes from."""
    from g7_openarm_optitrack.gravity import quat_tilt

    ok = np.all(np.isfinite(rec.quat), axis=1)
    odom = quat_tilt(np.median(rec.quat[ok], axis=0)) if ok.any() else None
    if tilt is not None:
        roll, pitch = tilt
        source = "--tilt"
        print(f"  base tilt from --tilt: roll {roll:+.2f}, pitch {pitch:+.2f} deg", end="")
        print("" if odom is None else f" (rt/odom said {odom[0]:+.2f}, {odom[1]:+.2f}: not used)")
    elif odom is None or max(map(abs, odom)) < 1e-3:
        roll = pitch = 0.0
        source = "assumed level"
        print(
            "  base taken as LEVEL (rt/odom carries no tilt). If a spirit level says otherwise,\n"
            "  fit again with --tilt ROLL PITCH: a base pitch looks like a J1 offset on both arms"
        )
    else:
        roll, pitch = odom
        source = "rt/odom"
        print(f"  base tilt from rt/odom: roll {roll:+.2f}, pitch {pitch:+.2f} deg (median)")
        if not ok.all():
            print(f"  {int((~ok).sum())} samples without rt/odom: base taken as level there")
    return {"source": source, "roll_deg": roll, "pitch_deg": pitch}


def analyze(paths: list[Path], args: argparse.Namespace) -> dict:
    from g7_openarm_optitrack.gravity import (
        REPORT_LEGEND,
        common_j1,
        fit,
        plot,
        report_lines,
    )
    from g7_openarm_optitrack.torque_log import load

    recs = []
    for path in paths:
        try:
            recs.append(load(path))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"cannot read {path}: {exc}") from exc
    rec = _concat(recs)
    if len(rec) < 10:
        raise SystemExit(f"{', '.join(map(str, paths))}: too few samples ({len(rec)})")
    print(
        f"\nfitting {len(rec)} samples of {', '.join(p.name for p in paths)}, torque "
        f"{'motor feedback (tau_est)' if args.torque == 'est' else 'commanded (rt/lowcmd)'}"
    )
    tilt = tuple(args.tilt) if args.tilt is not None else None
    base_tilt = _base_tilt(rec, tilt)
    started = time.monotonic()
    fits, samples = fit(
        rec,
        offset_joints=args.offset_joints,
        bias=args.bias,
        torque=args.torque,
        fit_hz=args.fit_hz,
        tilt_deg=tilt,
    )
    for arm, s in samples.arms.items():
        print(f"  {arm}: {len(s.pos)} samples in {len(s.sweeps)} single-joint sweeps")
    print(f"  solved in {time.monotonic() - started:.1f} s")

    print("\n-- tau = scale * G(q + offset) + fric * sign(dq), least squares per arm")
    print(REPORT_LEGEND)
    for line in report_lines(fits):
        print(line)
    j1 = common_j1(fits)
    if j1 is not None:
        print(
            "\nJ1 of both arms turns about base_link y: their mean offset "
            f"{np.degrees(j1):+.2f} deg is also what an error of that size in the base pitch\n"
            f"({base_tilt['source']}) gives (opposite sign); it does not change their difference."
        )
    hardware = _print_hardware_offsets(fits) if args.offset_joints else {}
    flagged = sum(len(f.notes) for f in fits.values())
    print(f"\n{flagged} joint(s) flagged (!) above" if flagged else "\nno joint flagged")

    stem = paths[0].with_suffix("")
    report = {
        "recordings": [str(p) for p in paths],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "tau = scale * G_urdf(q + offset) + friction * sign(dq)"
        + (" + bias" if args.bias else ""),
        "torque": args.torque,
        "base_tilt": base_tilt,
        "offset_convention": "true joint angle = reported angle + offset",
        "arms": {arm: f.to_dict() for arm, f in fits.items()},
        "common_j1_offset_deg": None if j1 is None else float(np.degrees(j1)),
        "hardware_offsets": hardware,
    }
    json_path = Path(f"{stem}.gravity.json")
    json_path.write_text(json.dumps(report, indent=2))
    png = plot(fits, Path(f"{stem}.gravity.png"), f"{paths[0].name}: gravity torque vs joint angle")
    print(f"report: {json_path}\nplot:   {png}")
    return fits


def cmd_analyze(args: argparse.Namespace) -> int:
    from g7_openarm_optitrack.torque_log import latest

    paths = args.csv or [latest("sweep")]
    try:
        analyze(paths, args)
    except ValueError as exc:
        raise SystemExit(f"no fit: {exc}") from exc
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
    def joints(value: str) -> tuple[int, ...]:
        if value.lower() in ("", "none"):
            return ()
        out = _parse_list(value)
        if any(not 1 <= j <= 7 for j in out):
            raise argparse.ArgumentTypeError("joints are numbered 1-7")
        return out

    p.add_argument(
        "--offset-joints",
        type=joints,
        default=(1, 2, 3, 4, 5, 6, 7),
        help="joints whose zero offsets are fitted (default all; none: scale and friction only)",
    )
    p.add_argument(
        "--bias", action="store_true", help="also fit a torque bias per joint (weakens the offsets)"
    )
    p.add_argument(
        "--torque",
        choices=("est", "cmd"),
        default="est",
        help="est: the motors' torque feedback (default); cmd: the torque rt/lowcmd asked for",
    )
    p.add_argument(
        "--tilt",
        type=float,
        nargs=2,
        metavar=("ROLL", "PITCH"),
        help="base tilt [deg] from a spirit level, instead of rt/odom: roll > 0 left side up, "
        "pitch > 0 front down",
    )
    p.add_argument(
        "--fit-hz", type=float, default=25.0, help="samples per second of sweep used (default 25)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="show and check the sweep plan (no robot)")
    _add_spec_args(p)
    p.add_argument("--out", type=Path, help="also write the poses the lowlevel would get")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("run", help="sweep the joints, record, fit")
    _add_spec_args(p)
    where = p.add_mutually_exclusive_group()
    where.add_argument("--sim", action="store_true", help="MuJoCo instead of the robot")
    where.add_argument(
        "--remote-hardware",
        action="store_true",
        help="the hardware interface runs on Thor (scripts/real_robot.py); set G7_DDS_INTERFACE",
    )
    p.add_argument("--no-record", action="store_true", help="only move")
    p.add_argument("--stay", action="store_true", help="stay at the base pose at the end")
    p.add_argument("--yes", action="store_true", help="start without asking")
    p.add_argument("--no-analyze", action="store_true", help="only record")
    _add_analysis_args(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("analyze", help="fit sweep recordings again")
    p.add_argument(
        "csv",
        nargs="*",
        type=Path,
        help="recordings (default: the newest logs/joint_sweep/*-sweep.csv)",
    )
    _add_analysis_args(p)
    p.set_defaults(func=cmd_analyze)

    args = parser.parse_args(argv)
    if getattr(args, "tilt", None) is not None:
        from g7_openarm_optitrack.gravity import tilt_quat

        try:
            tilt_quat(*args.tilt)  # refuse a bad value before the arms move
        except ValueError as exc:
            parser.error(str(exc))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
