"""One figure per processed trial, for checking the labels by eye."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from g7_openarm_optitrack.plots import new_figure

from .labels import MODES
from .pipeline import Processed
from .smoothing import runs

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
MEASURED, FITTED = "#f47230", "#257de0"
LANES = (*MODES, "slip_turn", "slip_axial", "cross_thread")
BOLT_LANES = ("bolt_turn", "bolt_slide", "bolt_tilt")
LANE_NAMES = (
    "no contact",
    "face",
    "engaged",
    "jammed",
    "nut slips: turning",
    "nut slips: sliding",
    "cross-threaded",
    "bolt slips: turning",
    "bolt slips: sliding",
    "bolt slips: tilting",
)
EVENT_NAMES = {
    "contact": "contact",
    "drop": "drop",
    "engaged": "engaged",
    "jam": "jam",
    "release": "release",
    "regrasp": "regrasp",
    "bolt_slip": "bolt slips",
    "bolt_lost": "bolt lost",
}
DOUBT = 0.8


def plot_trial(trial: Processed, out: Path) -> Path:
    d, t = trial.data, trial.data["t"] - trial.data["t"][0]
    robot = "press" in d
    shown = LANES + (BOLT_LANES if trial.info["bolt_held_by"] == "left" else ())
    fig = new_figure(False, figsize=(12, 9.5 if robot else 7.5), layout="constrained")
    heights = [3, 1.6, 1.6, 3] if robot else [3, 1.6, 3]
    axes = fig.subplots(len(heights), 1, sharex=True, height_ratios=heights)
    depth, ratio, lanes = axes[0], axes[1], axes[-1]

    near = (np.abs(d["s_raw"]) < 25) & (np.linalg.norm(d["lateral_raw"], axis=1) < 16)
    depth.plot(t, np.where(near, d["s_raw"], np.nan), color=MEASURED, lw=1, label="measured")
    depth.plot(t, np.where(near, d["s"], np.nan), color=FITTED, lw=2, label="fitted to the thread")
    low, high = (
        np.nanpercentile(np.where(d["mode"] > 0, d["s_raw"], np.nan), [0, 100])
        if np.any(d["mode"] > 0)
        else (-5, 5)
    )
    depth.set_ylim(low - 2, high + 1)
    depth.set_ylabel("axial position s [mm]")
    depth.legend(loc="lower right", frameon=False, labelcolor=INK)

    known = d["lead_ratio_std"] < 0.3
    ratio.plot(t, np.where(known, np.clip(d["lead_ratio"], -1, 2), np.nan), color=FITTED, lw=2)
    for level, name in ((1.0, "on the thread 1"), (0.0, "spinning 0")):
        ratio.axhline(level, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=0)
        ratio.annotate(
            name,
            (1.0, level),
            xycoords=("axes fraction", "data"),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=MUTED,
            fontsize=9,
        )
    ratio.set_ylim(-1.1, 2.1)
    ratio.set_ylabel("feed per turn\n/ lead")
    if robot:
        axes[2].plot(t, np.where(d["grasped"], d["windup"], np.nan), color=FITTED, lw=2)
        axes[2].set_ylabel("wind-up of the\nhands [deg]")

    for row, name in enumerate(shown):
        on = d["mode"] == row if row < len(MODES) else d[name].astype(bool)
        bars = [(t[a], t[b - 1] - t[a] + 0.01) for a, b in runs(on)]
        lanes.broken_barh(bars, (row - 0.3, 0.6), color=FITTED if row < len(MODES) else MEASURED)
    doubt = [
        (t[a], t[b - 1] - t[a] + 0.01)
        for a, b in runs((d["confidence"] < DOUBT) & (d["mode"] >= 0))
    ]
    lanes.broken_barh(doubt, (len(shown) - 0.3, 0.6), color=MUTED)
    lanes.set_yticks(range(len(shown) + 1), [*LANE_NAMES[: len(shown)], "doubtful"])
    lanes.set_ylim(len(shown) + 0.6, -0.6)
    lanes.set_xlabel("time [s]")

    used = -np.inf
    row = 0
    for event in trial.info["events"]:
        if event["event"] not in EVENT_NAMES:
            continue
        x = event["t"] - d["t"][0]
        row = (row + 1) % 3 if x - used < 0.06 * t[-1] else 0
        used = x
        for ax in axes:
            ax.axvline(x, color=GRID, lw=1, zorder=0)
        depth.annotate(
            EVENT_NAMES[event["event"]],
            (x, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(2, 3 + 11 * row),
            textcoords="offset points",
            fontsize=8,
            color=MUTED,
        )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=MUTED, labelcolor=INK, length=0)
        ax.grid(axis="y" if ax is not lanes else "x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    turns = trial.info["turns"]
    fig.suptitle(
        f"{trial.trial}: {trial.info['outcome']}, {turns:.2f} turns on the thread",
        color=INK,
        x=0.01,
        ha="left",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor="white")
    return out
