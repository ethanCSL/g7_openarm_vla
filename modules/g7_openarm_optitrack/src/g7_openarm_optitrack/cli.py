"""Compare the arm TCPs measured by OptiTrack with forward kinematics.

    static   hold poses and capture them; fits where the rigid bodies sit
             (writes logs/optitrack/calibration.json)
    dynamic  record while the arms move, live plot of OptiTrack vs FK
    solve    fit the calibration again from recorded CSVs
    plot     figures of a recording (static or dynamic)

Typical session (the robot and the OptiTrack driver already running):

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

from .calibration import Calibration, CalibrationError, solve
from .dataset import DEFAULT_CALIBRATION, CsvLog, Recording, latest, load, new_path
from .kinematics import ARMS

MAX_SOLVE_SAMPLES = 600  # dynamic recordings are thinned to this many samples before a fit


def _default_arms() -> tuple[str, ...]:
    from g7_openarm_utils.layout import LEFT_ARM_ENABLED, RIGHT_ARM_ENABLED

    arms = tuple(
        arm for arm, on in (("left", LEFT_ARM_ENABLED), ("right", RIGHT_ARM_ENABLED)) if on
    )
    return arms or ARMS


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
    return Calibration.load(path)


def cmd_dynamic(args: argparse.Namespace) -> None:
    from .kinematics import TcpKinematics
    from .session import DynamicSession
    from .stream import Sampler

    cal = _load_calibration(args.calib, required=False)
    if cal is None:
        print("no calibration yet: the live plot shows the raw marker; run `static` first")
    gui = _use_gui(args)
    streams, arms, _ = _open_streams(args)
    log = CsvLog(new_path("dynamic"))
    session = DynamicSession(TcpKinematics(), arms, log, cal, args.window)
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


def _thin(rec: Recording) -> Recording:
    if len(rec) <= MAX_SOLVE_SAMPLES:
        return rec
    return rec.take(np.linspace(0, len(rec) - 1, MAX_SOLVE_SAMPLES).astype(int))


def _fit(rec: Recording) -> Calibration | None:
    from .kinematics import TcpKinematics

    kin = TcpKinematics()
    used = _thin(rec)
    arms = used.arms()
    print(f"fitting a calibration on {len(used)} samples of {rec.path.name} ({', '.join(arms)})")
    try:
        cal = solve(
            {arm: kin.tcp(arm, used.q[arm]) for arm in arms},
            {arm: used.marker_in_base_marker(arm) for arm in arms},
        )
    except CalibrationError as e:
        print(f"no calibration: {e}")
        return None
    cal.sources = [str(rec.path)]
    return cal


def _report(rec: Recording, cal: Calibration, show: bool, out: Path | None = None) -> None:
    from .kinematics import TcpKinematics
    from .plots import evaluate, plot_dynamic, plot_static, print_summary

    errors = evaluate(rec, cal, TcpKinematics())
    print(f"{rec.path.name}:")
    print_summary(errors)
    if cal.alone and rec.kind == "static":
        print(cal.describe()[-1])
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


def cmd_solve(args: argparse.Namespace) -> None:
    _offline_backend(args.show)
    paths = args.csv or [latest("static")]
    rec = _merge([_thin(load(p)) for p in paths])
    cal = _fit(rec)
    if cal is None:
        raise SystemExit(1)
    cal.sources = [str(p) for p in paths]
    out = args.out or paths[0].with_suffix(".calib.json")
    cal.save(out)
    if not args.no_default:
        shutil.copyfile(out, DEFAULT_CALIBRATION)
    print(
        f"calibration saved: {out}" + ("" if args.no_default else f" (and {DEFAULT_CALIBRATION})")
    )
    for path in paths:
        _report(load(path), cal, show=args.show)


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
    p.set_defaults(func=cmd_dynamic)

    p = sub.add_parser("solve", help="fit the calibration from recordings")
    p.add_argument("csv", nargs="*", type=Path, help="recordings (default: newest static)")
    p.add_argument("--out", type=Path, help="calibration file (default: next to the first CSV)")
    p.add_argument("--no-default", action="store_true", help=f"do not update {DEFAULT_CALIBRATION}")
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
