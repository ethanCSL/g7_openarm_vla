"""Compare the arm TCPs measured by OptiTrack with forward kinematics.

    auto     everything by itself: the arms move through the calibration poses,
             the fit finds the joint zero offsets, a check run on other poses
             shows the error with and without them, and a report lists what to
             correct (only Thor's hardware interface needs to run)
    static   hold poses and capture them; fits where the rigid bodies sit
             (writes logs/optitrack/calibration.json)
    dynamic  record while the arms move, live plot of OptiTrack vs FK
             (--drive: the arms move through the check poses by themselves)
    solve    fit the calibration again from recorded CSVs
    plot     figures of a recording (static or dynamic)

Automatic:

    uv run scripts/optitrack.py auto             # calibrate, check, report
    uv run scripts/optitrack.py dynamic --drive  # check the calibration again, live
    G7_DDS_INTERFACE=lo uv run scripts/optitrack.py auto --sim   # try it in simulation

By hand (the robot and the OptiTrack driver already running):

    uv run scripts/optitrack.py static     # 15-30 varied poses, then q
    uv run scripts/optitrack.py static --auto   # captures by itself (console: pose next)
    uv run scripts/optitrack.py dynamic    # move the arms, then q
    uv run scripts/optitrack.py plot       # newest recording again
"""

from __future__ import annotations

import argparse
import select
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np

from .calibration import (
    DEFAULT_OFFSET_JOINTS,
    MAX_OFFSET_DEG,
    Calibration,
    CalibrationError,
    joint_range,
    solve,
)
from .dataset import DEFAULT_CALIBRATION, CsvLog, Recording, latest, load, new_path
from .kinematics import ARMS

MAX_SOLVE_SAMPLES = 600  # dynamic recordings are thinned to this many samples before a fit


def _default_arms() -> tuple[str, ...]:
    from g7_openarm_utils.layout import LEFT_ARM_ENABLED, RIGHT_ARM_ENABLED

    arms = tuple(
        arm for arm, on in (("left", LEFT_ARM_ENABLED), ("right", RIGHT_ARM_ENABLED)) if on
    )
    return arms or ARMS


def _parse_joints(value: str) -> tuple[int, ...]:
    try:
        joints = tuple(sorted({int(v) for v in value.split(",") if v.strip()}))
    except ValueError:
        joints = ()
    if not joints or not all(1 <= j <= 7 for j in joints):
        raise argparse.ArgumentTypeError(f"joints must be numbers 1..7, got {value!r}")
    return joints


def _parse_arms(value: str) -> tuple[str, ...]:
    arms = tuple(a.strip() for a in value.split(",") if a.strip())
    bad = [a for a in arms if a not in ARMS]
    if bad or not arms:
        raise argparse.ArgumentTypeError(f"arms must be left and/or right, got {value!r}")
    return arms


def _add_stream_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--arms", type=_parse_arms, help="left,right (default: from control_mode)")
    p.add_argument("--no-live", action="store_true", help="terminal only, no plot window")
    p.add_argument("--opti-domain", type=int, help="override optitrack.domain_id")
    p.add_argument("--opti-interface", help="override optitrack.interface")
    p.add_argument("--topic-prefix", help="override optitrack.topic_prefix")
    p.add_argument(
        "--arrival-time",
        action="store_true",
        help="time OptiTrack frames by arrival instead of the driver's stamp",
    )
    p.add_argument("--hz", type=float, default=100.0, help="resample rate [Hz] (default 100)")


def _add_robot_args(p: argparse.ArgumentParser) -> None:
    """Options of the commands that move the arms themselves (auto, dynamic --drive)."""
    p.add_argument(
        "--check-poses",
        type=Path,
        help="poses of the check run, none used in the fit (default: optitrack_check_poses.toml "
        "next to config.toml)",
    )
    p.add_argument(
        "--sim",
        action="store_true",
        help="MuJoCo simulation with made-up OptiTrack (G7_DDS_INTERFACE=lo): try the whole "
        "run without the robot",
    )
    p.add_argument(
        "--no-driver", action="store_true", help="never start the OptiTrack driver by itself"
    )
    p.add_argument("--yes", action="store_true", help="start without asking")


def _pose_files(args: argparse.Namespace) -> None:
    from g7_openarm_lowlevel.poses import default_pose_file

    from .auto import CHECK_POSE_FILE

    if getattr(args, "poses", None) is None:
        args.poses = default_pose_file()
    if args.check_poses is None:
        args.check_poses = default_pose_file().with_name(CHECK_POSE_FILE)
    for path in (getattr(args, "poses", None), args.check_poses):
        if not path.exists():
            raise SystemExit(f"no pose file {path} (scripts/make_optitrack_poses.py makes one)")


def _open_streams(args: argparse.Namespace):
    from .config import OptiTrackConfig
    from .stream import LiveStreams

    cfg = OptiTrackConfig.load().with_overrides(
        args.opti_domain, args.opti_interface, args.topic_prefix
    )
    arms = args.arms or _default_arms()
    streams = LiveStreams(cfg, arms, use_stamp=not args.arrival_time)
    print(streams.describe())
    bodies = {role: cfg.body(role) for role in ("base", *arms)}
    return streams, arms, bodies


def _use_gui(args: argparse.Namespace) -> bool:
    if args.no_live:
        return False
    import matplotlib

    try:
        import matplotlib.pyplot as plt

        plt.switch_backend("TkAgg")
    except Exception as e:  # no display or no Tk
        print(f"no plot window ({e}); continuing in the terminal")
        matplotlib.use("Agg", force=True)
        return False
    return True


FIGURES_SKIPPED = "figures skipped; draw them later with: uv run scripts/optitrack.py plot {}"


def _finish_static(session) -> None:
    session.log.close()
    print(f"\nposes: {len(session.captures)} -> {session.log.path}")
    if session.cal is None:
        print(f"no calibration: {session.cal_error}")
        return
    print(_save_calibration(session.cal, session.log.path))
    try:
        _report(load(session.log.path), session.cal, show=False)
    except KeyboardInterrupt:
        print(FIGURES_SKIPPED.format(session.log.path))


def _save_calibration(cal: Calibration, csv_path: Path) -> str:
    path = csv_path.with_suffix(".calib.json")
    cal.save(path)
    shutil.copyfile(path, DEFAULT_CALIBRATION)
    return f"calibration saved: {path} (and {DEFAULT_CALIBRATION})"


def _fit_lines(session) -> str:
    lines = session.cal.describe() if session.cal else [session.cal_error]
    return "  " + "\n  ".join(lines)


def _static_terminal(session, streams, save, auto) -> None:
    """--no-live: commands on stdin; with --auto the captures happen in between."""
    print("enter: capture   u+enter: remove last   s+enter: save   q+enter: quit")
    commands = {"": session.capture, "u": session.undo, "s": save}
    if auto is None:
        while True:
            still, _ = session.stillness()
            print(f"[{streams.status_line()}]\n{still.text}")
            cmd = input("> ").strip().lower()
            if cmd == "q":
                return
            msg = commands.get(cmd)
            print(msg() if msg else "unknown command")
            if cmd in ("", "u"):
                print(_fit_lines(session))
    phase = ""
    next_status = 0.0
    while True:
        if select.select([sys.stdin], [], [], 0.1)[0]:
            line = sys.stdin.readline()
            if not line:
                raise EOFError
            cmd = line.strip().lower()
            if cmd == "q":
                return
            msg = commands.get(cmd)
            print(msg() if msg else "unknown command")
            if cmd in ("", "u"):
                print(_fit_lines(session))
        now = time.monotonic()
        captured = auto.poll(now)
        if captured is not None:
            print(captured)
            print(_fit_lines(session))
        elif auto.phase != phase or now >= next_status:
            still, _ = session.stillness()
            print(f"[{streams.status_line()}] {auto.status}\n  {still.text}")
            next_status = now + 5.0
        phase = auto.phase


def cmd_static(args: argparse.Namespace) -> None:
    from .kinematics import TcpKinematics
    from .session import AutoCapture, StaticSession
    from .stream import Sampler

    gui = _use_gui(args)
    streams, arms, bodies = _open_streams(args)
    log = CsvLog(new_path("static"))
    session = StaticSession(TcpKinematics(), arms, log, args.hold, args.hz, bodies)
    auto = AutoCapture(session) if args.auto else None
    sampler = Sampler(streams, args.hz, session.on_sample)
    sampler.start()

    def save() -> str:
        if session.cal is None:
            return f"nothing to save: {session.cal_error}"
        return _save_calibration(session.cal, log.path)

    print(f"logging to {log.path}")
    if auto is not None:
        print(
            f"auto capture: a pose is captured once after any joint moved more than "
            f"{auto.move_deg:.0f} deg from the last capture and the arms then stayed STILL "
            f"for {auto.still_s:.0f} s; this tool still sends nothing to the robot"
        )
    try:
        if gui:
            from .live import StaticView

            StaticView(session, streams, save, auto).run()
        else:
            _static_terminal(session, streams, save, auto)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        sampler.stop()
        _finish_static(session)


def _load_calibration(path: Path | None, required: bool) -> Calibration | None:
    path = path or (DEFAULT_CALIBRATION if DEFAULT_CALIBRATION.exists() else None)
    if path is None:
        if required:
            raise SystemExit(f"no calibration ({DEFAULT_CALIBRATION}); run `static` first")
        return None
    print(f"calibration: {path}")
    cal = Calibration.load(path)
    if cal.offset_joints:
        print("\n".join(cal.offset_lines()))
    if cal.report:
        from .live import corrections_text

        print(corrections_text(cal))
    if not cal.joint_range:
        _range_from_sources(cal)
    return cal


def _range_from_sources(cal: Calibration) -> None:
    """Older calibration files do not store their joint range: take it from the
    recordings they were fitted on, when those are still there."""
    paths = [Path(s) for s in cal.sources if Path(s).exists()]
    if not paths:
        return
    q: dict[str, list[np.ndarray]] = {}
    for p in paths:
        rec = load(p)
        for arm in rec.arms():
            q.setdefault(arm, []).append(rec.q[arm])
    cal.joint_range = joint_range({arm: np.concatenate(v) for arm, v in q.items()})
    print(f"joint range not in the calibration file; taken from {', '.join(map(str, paths))}")


def cmd_dynamic(args: argparse.Namespace) -> None:
    from .auto import load_baseline
    from .kinematics import TcpKinematics
    from .session import DynamicSession
    from .stream import Sampler

    if args.drive:
        from .auto import SIM_DIR, cmd_drive

        _pose_files(args)
        if args.sim and args.calib is None:  # the newest simulated calibration, not the real one
            found = sorted(SIM_DIR.glob("*-auto.calib.json"), key=lambda p: p.stat().st_mtime)
            if not found:
                raise SystemExit(f"no simulated calibration in {SIM_DIR}: run auto --sim first")
            args.calib = found[-1]
        cmd_drive(args, _load_calibration(args.calib, required=True))
        return
    cal = _load_calibration(args.calib, required=False)
    if cal is None:
        print("no calibration yet: the live plot shows the raw marker; run `static` first")
    baseline = Calibration.load(args.baseline) if args.baseline else load_baseline(cal)
    if baseline is not None:
        print("the live plot also shows the error without the corrections")
    gui = _use_gui(args)
    streams, arms, _ = _open_streams(args)
    log = CsvLog(new_path("dynamic"))
    session = DynamicSession(TcpKinematics(), arms, log, cal, args.window, baseline=baseline)
    sampler = Sampler(streams, args.hz, session.on_sample)
    sampler.start()
    print(
        f"recording to {log.path}; " + ("press q in the window" if gui else "Ctrl+C") + " to stop"
    )
    try:
        if gui:
            from .live import DynamicView

            DynamicView(session, streams).run()
        else:
            while True:
                time.sleep(1.0)
                points = session.points()
                err = ""
                if points and cal is not None:
                    err = "  " + "  ".join(
                        f"{arm} {points[-1].pos_mm[arm]:.1f} mm/{points[-1].rot_deg[arm]:.2f} deg"
                        for arm in arms
                    )
                print(f"[{streams.status_line()}] {log.rows} samples{err}")
    except KeyboardInterrupt:
        pass
    finally:
        sampler.stop()
        log.close()
    print(f"\n{log.rows} samples -> {log.path}")
    if log.rows < 2:
        return
    try:
        rec = load(log.path)
        if cal is None:
            cal = _fit(rec)
            if cal is None:
                return
        _report(rec, cal, show=False)
    except KeyboardInterrupt:
        print(FIGURES_SKIPPED.format(log.path))


def _thin_index(n: int) -> np.ndarray:
    if n <= MAX_SOLVE_SAMPLES:
        return np.arange(n)
    return np.linspace(0, n - 1, MAX_SOLVE_SAMPLES).astype(int)


def _thin(rec: Recording) -> Recording:
    return rec.take(_thin_index(len(rec)))


def _fit(
    rec: Recording,
    groups: np.ndarray | None = None,
    offset_joints: tuple[int, ...] = (),
    validate: bool = False,
) -> Calibration | None:
    """Fit on (at most MAX_SOLVE_SAMPLES of) ``rec``. ``groups`` labels samples that
    belong together (one pose, one still stretch) for the validation."""
    from .calibration import cross_validate
    from .kinematics import TcpKinematics

    kin = TcpKinematics()
    index = _thin_index(len(rec))
    used = rec.take(index)
    arms = used.arms()
    print(f"fitting a calibration on {len(used)} samples of {rec.path.name} ({', '.join(arms)})")
    if offset_joints:
        print(
            "with joint zero offsets of "
            + ", ".join(f"J{j}" for j in offset_joints)
            + " per arm: FK at q_measured + offset"
        )
    q = {arm: used.q[arm] for arm in arms}
    marker = {arm: used.marker_in_base_marker(arm) for arm in arms}
    screws = {arm: kin.screws(arm, q[arm]) for arm in arms} if offset_joints else None
    fk = {arm: screws[arm].fk for arm in arms} if screws else {a: kin.tcp(a, q[a]) for a in arms}
    try:
        cal = solve(fk, marker, screws, offset_joints, q=q)
    except CalibrationError as e:
        print(f"no calibration: {e}")
        return None
    cal.sources = [str(rec.path)]
    print("  " + "\n  ".join(cal.describe()))
    if offset_joints:
        info = cal.offset_fit
        print(
            f"  conditioning: whole fit {info['condition_number']:.0f}, offsets once X and Y are "
            f"fitted {info['offset_condition_number']:.1f}; residual sigma "
            f"{info['residual_sigma_mm']:.2f} mm (samples taken as independent)"
        )
        left = "; ".join(
            f"{arm} " + " ".join(f"{j} {v:.2f}" for j, v in shares.items())
            for arm, shares in info["offset_signal_left"].items()
        )
        print(f"  share of each offset's effect that X and Y cannot imitate: {left}")
        for w in info["warnings"]:
            print(f"WARNING {w}")
    if validate and groups is not None:
        cal.validation = cross_validate(
            fk, marker, np.asarray(groups)[index], screws, offset_joints
        )
        _print_validation(cal.validation)
    return cal


def _print_validation(v: dict) -> None:
    print(f"validation on held-out samples, {v['scheme']}:")
    for model in ("without_offsets", "with_offsets"):
        if model not in v:
            continue
        parts = ", ".join(
            f"{arm} rms {r['rms_mm']:.1f} mm (p95 {r['p95_mm']:.1f}) / {r['rms_deg']:.2f} deg"
            for arm, r in v[model].items()
        )
        print(f"  {model.replace('_', ' '):>15}: {parts}")
    for arm, r in v.get("with_offsets", {}).items():
        jack = r.get("offset_jackknife_std_deg")
        if jack:
            print(
                f"  {arm} offsets' jackknife std over the folds [deg]: "
                + " ".join(f"{j} {s:.2f}" for j, s in jack.items())
            )


def _report(
    rec: Recording, cal: Calibration, show: bool, out: Path | None = None, plots: bool = True
) -> None:
    from .kinematics import TcpKinematics
    from .plots import evaluate, plot_dynamic, plot_static, print_summary

    errors = evaluate(rec, cal, TcpKinematics())
    print(f"{rec.path.name}:")
    print_summary(errors)
    if cal.alone and rec.kind == "static":
        print(cal.describe()[-1])
    if not plots:
        return
    out_base = out or rec.path.with_suffix("")
    plot = plot_static if rec.kind == "static" else plot_dynamic
    for path in plot(rec, errors, out_base, show=show):
        print(f"wrote {path}")
    if show:
        import matplotlib.pyplot as plt

        plt.show()


def _merge(recs: list[Recording]) -> Recording:
    if len(recs) == 1:
        return recs[0]
    return Recording(
        path=recs[0].path,
        t=np.concatenate([r.t for r in recs]),
        q={arm: np.concatenate([r.q[arm] for r in recs]) for arm in ARMS},
        mocap={role: np.concatenate([r.mocap[role] for r in recs]) for role in recs[0].mocap},
    )


def _offline_backend(show: bool) -> None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")


# A moving recording is validated in blocks of this length: neighbouring samples
# are nearly the same pose, so shorter blocks would validate on what was fitted.
GROUP_SECONDS = 10.0


def _groups(rec: Recording) -> np.ndarray:
    """Samples that belong together: every static pose alone, else GROUP_SECONDS blocks."""
    if rec.kind == "static":
        return np.arange(len(rec))
    return np.floor((rec.t - rec.t[0]) / GROUP_SECONDS).astype(int)


def _still_part(path: Path) -> tuple[Recording, np.ndarray]:
    """The samples of a recording where both arms were still (session.still_samples,
    the test `static` uses before a capture), labelled by still stretch."""
    from .session import runs, still_samples

    rec = load(path)
    arms = tuple(
        arm for arm in ARMS if np.isfinite(rec.q[arm]).any() and np.isfinite(rec.mocap[arm]).any()
    )
    marker = {arm: rec.marker_in_base_marker(arm) for arm in arms}
    still = still_samples(rec.t, {arm: rec.q[arm] for arm in arms}, marker)
    labels = runs(still)
    if not still.any():
        raise SystemExit(f"{path}: no still samples")
    hz = (len(rec) - 1) / max(float(rec.t[-1] - rec.t[0]), 1e-9)
    seconds = np.bincount(labels[still]) / hz
    print(
        f"{path.name}: {int(still.sum())} of {len(rec)} samples still ({', '.join(arms)}), "
        f"in {len(seconds)} stretches (median {np.median(seconds):.1f} s)"
    )
    return rec.take(still), labels[still]


def cmd_solve(args: argparse.Namespace) -> None:
    _offline_backend(args.show)
    still_paths = args.still_from or []
    paths = args.csv or ([] if still_paths else [latest("static")])
    parts: list[tuple[Recording, np.ndarray]] = []
    for p in paths:
        rec = load(p)
        index = _thin_index(len(rec))
        parts.append((rec.take(index), _groups(rec)[index]))
    parts += [_still_part(p) for p in still_paths]
    # Labels unique across recordings.
    groups, next_label = [], 0
    for _, g in parts:
        groups.append(g + next_label)
        next_label += int(g.max()) + 1 if len(g) else 0
    rec = _merge([r for r, _ in parts])
    offset_joints = args.offset_joints if args.joint_offsets else ()
    cal = _fit(rec, np.concatenate(groups), offset_joints, validate=not args.no_validate)
    if cal is None:
        raise SystemExit(1)
    cal.sources = [str(p) for p in [*paths, *still_paths]]
    out = args.out or [*paths, *still_paths][0].with_suffix(".calib.json")
    cal.save(out)
    if not args.no_default:
        shutil.copyfile(out, DEFAULT_CALIBRATION)
    print(
        f"calibration saved: {out}" + ("" if args.no_default else f" (and {DEFAULT_CALIBRATION})")
    )
    for path in [*paths, *still_paths]:
        out_base = args.plot_dir / path.stem if args.plot_dir else None
        _report(load(path), cal, show=args.show, out=out_base, plots=not args.no_plots)


def cmd_plot(args: argparse.Namespace) -> None:
    _offline_backend(args.show)
    path = args.csv or latest()
    rec = load(path)
    print(f"recording: {path} ({rec.kind}, {len(rec)} samples, arms: {', '.join(rec.arms())})")
    cal = _load_calibration(args.calib, required=False)
    if cal is None:
        cal = _fit(rec)
        if cal is None:
            raise SystemExit(1)
    _report(rec, cal, show=args.show, out=args.out)


def cmd_auto(args: argparse.Namespace) -> None:
    from .auto import cmd_auto as run

    _pose_files(args)
    run(args)


def _raise_keyboard_interrupt(*_: object) -> None:
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("static", help="capture still poses and fit the calibration")
    _add_stream_args(p)
    p.add_argument("--hold", type=float, default=0.5, help="seconds averaged per pose")
    p.add_argument(
        "--auto",
        action="store_true",
        help="capture each new pose by itself: after any joint moved more than 5 deg, "
        "once the status stayed STILL for 1 s (keys still work)",
    )
    p.set_defaults(func=cmd_static)

    p = sub.add_parser("dynamic", help="record while moving, live OptiTrack vs FK")
    _add_stream_args(p)
    p.add_argument("--calib", type=Path, help=f"calibration (default: {DEFAULT_CALIBRATION})")
    p.add_argument("--window", type=float, default=10.0, help="live plot span [s]")
    p.add_argument(
        "--drive",
        action="store_true",
        help="move the arms through the check poses by itself (starts its own controller; "
        "no real.py), then report with and without the corrections",
    )
    p.add_argument(
        "--baseline",
        type=Path,
        help="calibration without the corrections, for the comparison (default: the one auto "
        "saved with the calibration)",
    )
    _add_robot_args(p)
    p.set_defaults(func=cmd_dynamic)

    p = sub.add_parser(
        "auto",
        help="the whole calibration by itself: move through the poses, capture, fit, check, report",
    )
    _add_stream_args(p)
    p.add_argument(
        "--poses",
        type=Path,
        help="calibration poses (default: optitrack_poses.toml next to config.toml)",
    )
    p.add_argument("--skip-check", action="store_true", help="no check run after the fit")
    _add_robot_args(p)
    p.set_defaults(func=cmd_auto)

    p = sub.add_parser("solve", help="fit the calibration from recordings")
    p.add_argument("csv", nargs="*", type=Path, help="recordings (default: newest static)")
    p.add_argument(
        "--still-from",
        action="append",
        type=Path,
        metavar="CSV",
        help="also fit on the samples of this (dynamic) recording where both arms were still "
        "(the STILL test of `static`); repeatable",
    )
    p.add_argument(
        "--joint-offsets",
        action="store_true",
        help="also fit joint zero offsets per arm, FK at q_measured + offset (default J2-J6; "
        "J7 is indistinguishable from the marker placement, J1 from the base), each within "
        f"+-{MAX_OFFSET_DEG:.0f} deg, with standard deviations and a validation with and "
        "without them",
    )
    p.add_argument(
        "--offset-joints",
        type=_parse_joints,
        default=DEFAULT_OFFSET_JOINTS,
        metavar="2,3,4,5,6",
        help="joints whose offsets --joint-offsets fits",
    )
    p.add_argument(
        "--no-validate", action="store_true", help="skip the validation on held-out poses"
    )
    p.add_argument("--out", type=Path, help="calibration file (default: next to the first CSV)")
    p.add_argument("--no-default", action="store_true", help=f"do not update {DEFAULT_CALIBRATION}")
    p.add_argument(
        "--plot-dir", type=Path, help="write the figures there (default: next to the CSV)"
    )
    p.add_argument("--no-plots", action="store_true", help="no figures")
    p.add_argument("--show", action="store_true", help="also open the figures")
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("plot", help="figures of a recording")
    p.add_argument("csv", nargs="?", type=Path, help="recording (default: newest)")
    p.add_argument("--calib", type=Path, help=f"calibration (default: {DEFAULT_CALIBRATION})")
    p.add_argument("--out", type=Path, help="output base name (default: next to the CSV)")
    p.add_argument("--show", action="store_true", help="also open the figures")
    p.set_defaults(func=cmd_plot)

    args = parser.parse_args(argv)
    # Stop on SIGTERM like on Ctrl+C, so recordings are still closed and plotted.
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
