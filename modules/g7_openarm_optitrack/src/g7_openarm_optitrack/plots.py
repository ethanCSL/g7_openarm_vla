"""Figures of a finished recording: OptiTrack TCP vs. forward-kinematics TCP."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .calibration import RANGE_TOLERANCE_DEG, Calibration, TcpErrors, tcp_errors
from .dataset import Recording
from .kinematics import TcpKinematics

AXES = ("x", "y", "z")
MOCAP_STYLE = {"color": "#e8590c", "lw": 2.0, "label": "OptiTrack"}  # reference: bold orange
FK_STYLE = {"color": "#2a6fdb", "lw": 1.2, "label": "FK (motors)"}
AXIS_COLORS = {"x": "#d62728", "y": "#2ca02c", "z": "#1f77b4"}


def new_figure(show: bool, **kwargs):
    if show:
        import matplotlib.pyplot as plt

        return plt.figure(**kwargs)
    from matplotlib.figure import Figure

    return Figure(**kwargs)


def evaluate(rec: Recording, cal: Calibration, kin: TcpKinematics) -> dict[str, TcpErrors]:
    """Errors of every sample; FK at q + the calibration's joint offsets, if it has any."""
    errors = {}
    if cal.offset_joints:
        print("applying the calibration's joint offsets (FK at q_measured + offset)")
    for arm in rec.arms():
        if arm not in cal.marker_in_tcp:
            print(f"[{arm}] not in the calibration, skipped")
            continue
        warn_outside_range(cal, arm, rec.q[arm])
        fk = kin.tcp(arm, cal.model_q(arm, rec.q[arm]))
        errors[arm] = tcp_errors(cal, arm, fk, rec.marker_in_base_marker(arm))
    if not errors:
        raise SystemExit("no arm has both recorded data and a calibration")
    return errors


def warn_outside_range(cal: Calibration, arm: str, q: np.ndarray) -> float | None:
    """Print how many samples lie outside the joint range the calibration was fitted
    on; returns that share (None: the calibration does not know its range)."""
    outside = cal.outside_range(arm, q)
    if outside is None:
        print(f"[{arm}] the calibration does not record its joint range: coverage not checked")
        return None
    share = float(outside.any(axis=1).mean())
    if share == 0.0:
        print(f"[{arm}] all samples inside the calibrated joint range")
        return share
    per_joint = ", ".join(
        f"J{j + 1} {100 * v:.0f}%" for j, v in enumerate(outside.mean(axis=0)) if v > 0
    )
    lo, hi = np.degrees(cal.joint_range[arm])
    span = ", ".join(f"J{j + 1} [{lo[j]:.0f}, {hi[j]:.0f}]" for j in range(len(lo)))
    print(
        f"WARNING [{arm}] {100 * share:.1f}% of the samples are outside the calibrated joint "
        f"range (by > {RANGE_TOLERANCE_DEG:.0f} deg; per joint: {per_joint}); errors there are "
        f"extrapolated. Calibrated range [deg]: {span}"
    )
    return share


def print_summary(errors: dict[str, TcpErrors]) -> None:
    for arm, err in errors.items():
        print(f"[{arm}] {err.stats().describe()}")


def plot_dynamic(
    rec: Recording, errors: dict[str, TcpErrors], out_base: Path, show: bool = False
) -> list[Path]:
    t = rec.t - rec.t[0]
    paths = []
    for arm, err in errors.items():
        fig = new_figure(show, figsize=(12, 10), constrained_layout=True)
        axs = fig.subplots(4, 1, sharex=True)
        for k, axis in enumerate(AXES):
            ax = axs[k]
            ax.plot(t, err.measured[:, k, 3], **MOCAP_STYLE)
            ax.plot(t, err.fk[:, k, 3], **FK_STYLE)
            ax.set_ylabel(f"{axis} [m]")
            ax.grid(alpha=0.3)
        axs[0].legend(loc="upper right")
        ax = axs[3]
        ax.plot(t, err.pos_mm, color="#c92a2a", lw=1.2, label="position error")
        ax.set_ylabel("position error [mm]", color="#c92a2a")
        ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(t, err.rot_deg, color="#495057", lw=1.0, alpha=0.8, label="orientation error")
        ax2.set_ylabel("orientation error [deg]", color="#495057")
        ax.set_xlabel("time [s]")
        s = err.stats()
        fig.suptitle(
            f"{arm} TCP in base_link: OptiTrack vs FK - {rec.path.name}\n"
            f"position rms {s.rms_mm:.1f} mm, p95 {s.p95_mm:.1f}, max {s.max_mm:.1f} | "
            f"orientation rms {s.rms_deg:.2f} deg"
        )
        path = out_base.with_name(f"{out_base.name}_{arm}.png")
        fig.savefig(path, dpi=120)
        paths.append(path)

    fig = new_figure(show, figsize=(8, 7), constrained_layout=True)
    ax = fig.add_subplot(projection="3d")
    for arm, err in errors.items():
        ax.plot(*err.measured[:, :3, 3].T, color=MOCAP_STYLE["color"], lw=2.0)
        ax.plot(*err.fk[:, :3, 3].T, color=FK_STYLE["color"], lw=1.2)
        ax.text(*err.fk[0, :3, 3], arm)
    ax.plot([], [], **MOCAP_STYLE)
    ax.plot([], [], **FK_STYLE)
    ax.legend()
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_aspect("equal")
    ax.set_title(f"TCP paths in base_link - {rec.path.name}")
    path = out_base.with_name(f"{out_base.name}_3d.png")
    fig.savefig(path, dpi=120)
    paths.append(path)
    return paths


def plot_static(
    rec: Recording, errors: dict[str, TcpErrors], out_base: Path, show: bool = False
) -> list[Path]:
    fig = new_figure(show, figsize=(12, 4.2 * len(errors)), constrained_layout=True)
    axs = np.atleast_2d(fig.subplots(len(errors), 2, squeeze=False))
    for row, (arm, err) in enumerate(errors.items()):
        idx = np.arange(1, len(err.pos_mm) + 1)
        ax = axs[row, 0]
        ax.bar(idx, err.pos_mm, color="#c92a2a", alpha=0.8, label="position error")
        ax.set_ylabel("position error [mm]")
        ax.set_xlabel("pose #")
        ax2 = ax.twinx()
        ax2.plot(idx, err.rot_deg, "o", color="#212529", ms=4, label="orientation error")
        ax2.set_ylabel("orientation error [deg]")
        ax2.set_ylim(bottom=0.0)
        s = err.stats()
        ax.set_title(
            f"{arm}: rms {s.rms_mm:.1f} mm, max {s.max_mm:.1f} mm | "
            f"orientation rms {s.rms_deg:.2f} deg"
        )
        ax.grid(alpha=0.3, axis="y")
        ax = axs[row, 1]
        for k, axis in enumerate(AXES):
            ax.plot(idx, err.pos[:, k] * 1000.0, "o-", color=AXIS_COLORS[axis], ms=4, label=axis)
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_ylabel("OptiTrack - FK [mm]")
        ax.set_xlabel("pose #")
        ax.set_title(f"{arm}: error per base_link axis")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(f"Static poses after calibration - {rec.path.name}")
    path = out_base.with_name(f"{out_base.name}_static.png")
    fig.savefig(path, dpi=120)
    return [path]
