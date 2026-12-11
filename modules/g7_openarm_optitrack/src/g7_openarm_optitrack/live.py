"""Live matplotlib windows for the static and dynamic sessions."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from .plots import AXIS_COLORS, FK_STYLE, MOCAP_STYLE
from .session import AutoCapture, DynamicSession, StaticSession
from .stream import LiveStreams

ARM_COLORS = {"left": "#7048e8", "right": "#0ca678"}
REFRESH_MS = 100


def _pyplot():
    import matplotlib.pyplot as plt

    # Free the keys the sessions use from matplotlib's default shortcuts.
    for name, keys in (("keymap.save", ("s",)), ("keymap.back", ("backspace",))):
        plt.rcParams[name] = [k for k in plt.rcParams[name] if k not in keys]
    return plt


class StaticView:
    HELP = "space/enter: capture pose   u/backspace: remove last   s: save calibration   q: quit"

    def __init__(
        self,
        session: StaticSession,
        streams: LiveStreams,
        save: Callable[[], str],
        auto: AutoCapture | None = None,
    ) -> None:
        self.session = session
        self.streams = streams
        self.save = save
        self.auto = auto
        self.message = (
            "auto capture: move the arms to the next pose"
            if auto
            else "hold the arms still, then press space"
        )
        self._drawn_version = -1

        plt = self.plt = _pyplot()
        self.fig = plt.figure(figsize=(14, 10))
        self.fig.canvas.manager.set_window_title("OptiTrack static calibration")
        fig = self.fig
        self.txt_streams = fig.text(0.02, 0.985, "", va="top", family="monospace", fontsize=9)
        self.txt_still = fig.text(0.02, 0.935, "", va="top", fontsize=13, weight="bold")
        self.txt_fit = fig.text(0.02, 0.855, "", va="top", family="monospace", fontsize=9)
        fig.text(0.5, 0.008, self.HELP, ha="center", va="bottom", fontsize=10, weight="bold")
        gs = fig.add_gridspec(
            2, 2, top=0.74, bottom=0.07, left=0.06, right=0.94, hspace=0.35, wspace=0.25
        )
        self.ax_err = {arm: fig.add_subplot(gs[0, k]) for k, arm in enumerate(session.arms)}
        self.ax_rot = {arm: ax.twinx() for arm, ax in self.ax_err.items()}
        self.ax_3d = fig.add_subplot(gs[1, 0], projection="3d")
        self.ax_axis = fig.add_subplot(gs[1, 1])
        self.current = {
            arm: self.ax_3d.plot([], [], [], "x", color=ARM_COLORS[arm], ms=12, mew=2)[0]
            for arm in session.arms
        }
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._redraw_fit()

    def _on_key(self, event) -> None:
        if event.key in (" ", "enter"):
            self.message = self.session.capture()
        elif event.key in ("u", "backspace"):
            self.message = self.session.undo()
        elif event.key == "s":
            self.message = self.save()
        else:
            return
        self._print_fit()

    def _print_fit(self) -> None:
        print(self.message)
        cal = self.session.cal
        print("  " + "\n  ".join(cal.describe() if cal else [self.session.cal_error]))

    def _redraw_fit(self) -> None:
        s = self.session
        self._drawn_version = s.version
        spread = s.spread_deg()
        spread_txt = ", ".join(f"{arm} {v:.0f} deg" for arm, v in spread.items())
        if s.cal is None:
            fit = f"fit: {s.cal_error}"
        else:
            fit = "fit:  " + "\n      ".join(
                f"{arm}: rms {st.rms_mm:.1f} mm, max {st.max_mm:.1f} mm, "
                f"orientation rms {st.rms_deg:.2f} deg"
                for arm, st in s.cal.stats.items()
            )
            if s.cal.alone:
                fit += "\n      " + s.cal.describe()[-1]
        self.txt_fit.set_text(
            f"poses: {len(s.captures)}   TCP orientation spread: {spread_txt}\n{fit}"
        )

        for arm, ax in self.ax_err.items():
            ax.clear()
            rot = self.ax_rot[arm]
            rot.clear()  # also resets a twin axis to the left side
            rot.yaxis.tick_right()
            rot.yaxis.set_label_position("right")
            ax.set_title(f"{arm}: OptiTrack - FK after fit, per pose")
            ax.set_xlabel("pose #")
            ax.set_ylabel("position error [mm] (bars)", color="#c92a2a")
            rot.set_ylabel("orientation error [deg] (dots)")
            err = s.errors.get(arm)
            if err is not None:
                idx = np.arange(1, len(err.pos_mm) + 1)
                ax.bar(idx, err.pos_mm, color="#c92a2a", alpha=0.8)
                rot.plot(idx, err.rot_deg, "o", color="#212529", ms=4)
                rot.set_ylim(bottom=0.0)
            ax.grid(alpha=0.3, axis="y")

        ax = self.ax_axis
        ax.clear()
        ax.set_title("error per base_link axis (circles left, squares right)")
        ax.set_xlabel("pose #")
        ax.set_ylabel("OptiTrack - FK [mm]")
        ax.axhline(0.0, color="black", lw=0.8)
        for arm, err in s.errors.items():
            idx = np.arange(1, len(err.pos_mm) + 1)
            marker = "o" if arm == "left" else "s"
            for k, axis in enumerate("xyz"):
                ax.plot(
                    idx,
                    err.pos[:, k] * 1000.0,
                    marker + "-",
                    color=AXIS_COLORS[axis],
                    ms=4,
                    lw=0.8,
                    label=f"{arm} {axis}",
                )
        if s.errors:
            ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)

        ax = self.ax_3d
        for artist in list(ax.collections):
            artist.remove()
        if s.captures:
            fk, _ = s.fk_and_markers()
            for arm in s.arms:
                p = fk[arm][:, :3, 3]
                ax.scatter(*p.T, color=ARM_COLORS[arm], s=20, depthshade=False)
        ax.set_title("captured TCP positions (base_link); x = now")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")

    def _update(self, _frame) -> None:
        if self.auto is not None:
            captured = self.auto.poll(time.monotonic())
            if captured is not None:
                self.message = captured
                self._print_fit()
        self.txt_streams.set_text(self.streams.status_line() + f"\nlog: {self.session.log.path}")
        still, _ = self.session.stillness()
        auto = f"\n{self.auto.status}" if self.auto is not None else ""
        self.txt_still.set_text(f"{still.text}\n{self.message}{auto}")
        self.txt_still.set_color("#2b8a3e" if still.ok else "#c92a2a")
        if self.session.version != self._drawn_version:
            self._redraw_fit()
        latest = self.session.latest()
        if latest is not None:
            for arm in self.session.arms:
                p = self.session.kin.tcp(arm, latest.q[arm])[:3, 3]
                self.current[arm].set_data_3d([p[0]], [p[1]], [p[2]])

    def run(self) -> None:
        from matplotlib.animation import FuncAnimation

        self._anim = FuncAnimation(
            self.fig, self._update, interval=REFRESH_MS, cache_frame_data=False
        )
        self.plt.show()


def corrections_text(cal) -> str:
    """One line per joint to correct (optitrack.py auto), or the offsets used."""
    if cal is None:
        return "no calibration"
    report = getattr(cal, "report", None) or {}
    recs = [r for r in report.get("recommendations", []) if r["status"] != "fine"]
    kept = report.get("offsets_kept", {})
    if report:
        parts = [
            f"{r['arm']} J{r['joint']} {r['offset_deg']:+.1f} deg "
            + ("CORRECT" if r["status"] == "correct" else "(uncertain)")
            for r in recs
        ]
        dropped = [arm for arm, keep in kept.items() if not keep]
        text = "to correct: " + ("; ".join(parts) if parts else "nothing")
        if dropped:
            text += f"   (no offsets for: {', '.join(dropped)})"
        return text
    if cal.offset_joints:
        return "offsets used: " + "  ".join(line.strip() for line in cal.offset_lines()[1:])
    return "calibration without joint offsets"


class DynamicView:
    def __init__(
        self,
        session: DynamicSession,
        streams: LiveStreams,
        status: Callable[[], str] | None = None,
    ) -> None:
        self.session = session
        self.streams = streams
        self.status = status
        plt = self.plt = _pyplot()
        arms = session.arms
        self.fig, axs = plt.subplots(
            4, len(arms), figsize=(7 * len(arms), 10), sharex=True, squeeze=False
        )
        self.fig.canvas.manager.set_window_title("OptiTrack vs FK (dynamic)")
        calibrated = session.cal is not None
        self.lines: dict[str, dict[str, object]] = {}
        for col, arm in enumerate(arms):
            lines = {}
            for k, axis in enumerate("xyz"):
                ax = axs[k, col]
                (lines[f"m{axis}"],) = ax.plot([], [], **MOCAP_STYLE)
                (lines[f"f{axis}"],) = ax.plot([], [], **FK_STYLE)
                ax.set_ylabel(f"{axis} [m]")
                ax.grid(alpha=0.3)
            axs[0, col].set_title(
                f"{arm} TCP in base_link"
                if calibrated
                else f"{arm}: NO CALIBRATION - OptiTrack is the raw marker, frames differ"
            )
            axs[0, col].legend(loc="upper left", fontsize=8)
            ax = axs[3, col]
            if session.baseline is not None:
                (lines["base"],) = ax.plot(
                    [], [], color="#868e96", lw=1.0, ls="--", label="without corrections"
                )
            (lines["pos"],) = ax.plot([], [], color="#c92a2a", lw=1.2, label="with corrections")
            if session.baseline is not None:
                ax.legend(loc="upper left", fontsize=8)
            ax.set_ylabel("position error [mm]", color="#c92a2a")
            ax.set_xlabel("time [s]")
            ax.grid(alpha=0.3)
            ax2 = ax.twinx()
            (lines["rot"],) = ax2.plot([], [], color="#495057", lw=1.0)
            ax2.set_ylabel("orientation error [deg]", color="#495057")
            lines["axes"] = [axs[k, col] for k in range(4)] + [ax2]
            self.lines[arm] = lines
        self.title = self.fig.suptitle("", family="monospace", fontsize=9)
        self.footer = self.fig.text(
            0.01, 0.01, corrections_text(session.cal), family="monospace", fontsize=9,
            color="#c92a2a",
        )
        self.fig.tight_layout(rect=(0, 0.03, 1, 0.93))

    def _update(self, _frame) -> None:
        points = self.session.points()
        rms = "  ".join(
            f"{arm} {c:.1f} mm" + (f" (without corrections {b:.1f})" if b is not None else "")
            for arm, (n, c, b) in self.session.running_rms().items()
            if n
        )
        status = f"{self.status()}\n" if self.status is not None else ""
        self.title.set_text(
            f"{status}{self.streams.status_line()}\n"
            f"recording {self.session.log.path} ({self.session.log.rows} samples) - q: stop\n"
            f"RMS so far: {rms or '-'}"
        )
        if len(points) < 2:
            return
        t_now = points[-1].t
        t = np.array([p.t for p in points]) - t_now
        for arm, lines in self.lines.items():
            fk = np.array([p.fk[arm] for p in points])
            meas = np.array([p.measured[arm] for p in points])
            for k, axis in enumerate("xyz"):
                lines[f"m{axis}"].set_data(t, meas[:, k])
                lines[f"f{axis}"].set_data(t, fk[:, k])
            lines["pos"].set_data(t, [p.pos_mm[arm] for p in points])
            if "base" in lines:
                lines["base"].set_data(t, [p.base_mm.get(arm, np.nan) for p in points])
            lines["rot"].set_data(t, [p.rot_deg[arm] for p in points])
            for ax in lines["axes"]:
                ax.relim()
                ax.autoscale_view()
                ax.set_xlim(-self.session.window_s, 0.0)

    def run(self) -> None:
        from matplotlib.animation import FuncAnimation

        self._anim = FuncAnimation(
            self.fig, self._update, interval=REFRESH_MS, cache_frame_data=False
        )
        self.plt.show()
