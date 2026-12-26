"""Steps 6 and 7: split by trial, then cut windows; the data sets that come out.

contact/<split>.npz   signals of every trial of the split end to end, targets, and the
                      sample every window ends at. ContactWindows cuts the windows on
                      reading: stored cut, 0.5 s windows every 50 ms would take ten times
                      the space.
real2sim.npz          full states and the MIT commands that followed them
trials.jsonl          one line per trial: outcome, stages, events, quality
meta.json             feature names, normalisation (training split only), split, config

The model's inputs are the robot's own signals. OptiTrack only makes the targets.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .config import ContactConfig
from .labels import INVALID, MODES
from .pipeline import Processed
from .recording import JOINT_NAMES
from .smoothing import local_line

SPLITS = ("train", "val", "test")
FLAGS = (
    *("slip_turn", "slip_axial", "cross_thread", "spinning"),
    *("bolt_turn", "bolt_slide", "bolt_tilt"),
)
POSE_TARGETS = ("s_mm", "lateral_x_mm", "lateral_y_mm", "tilt_x_deg", "tilt_y_deg", "theta_deg")
BOLT_TARGETS = ("x_mm", "y_mm", "s_mm", "tilt_x_deg", "tilt_y_deg", "theta_deg")
YIELD_S = 0.05  # half window the bolt's yield is and its motion in the gripper are smoothed over
REAL2SIM_STATE = ("state_q", "state_dq", "state_grip", "bolt_pose", "nut_pose", "nut_in_right")
REAL2SIM_CMD = ("cmd_q", "cmd_dq", "cmd_tau", "cmd_kp", "cmd_kd", "cmd_grip")


def features(trial: Processed) -> tuple[np.ndarray, list[str]]:
    """(N, F) model inputs and their names: 78 with torque residuals, 64 without."""
    d = trial.data
    blocks = [("q", "state_q"), ("dq", "state_dq"), ("tau", "state_tau"), ("q_cmd", "cmd_q")]
    if "torque_residual" in d:
        blocks.insert(3, ("tau_res", "torque_residual"))
    names = [f"{joint}_{name}" for name, _ in blocks for joint in JOINT_NAMES]
    values = [d[key] for _, key in blocks]
    for name, key in (
        ("grip", "state_grip"),
        ("grip_dq", "state_grip_dq"),
        ("grip_tau", "state_grip_tau"),
        ("grip_cmd", "cmd_grip"),
    ):
        names += [f"{side}_{name}" for side in ("left", "right")]
        values.append(d[key])
    return np.concatenate(values, axis=1).astype(np.float32), names


def targets(trial: Processed, horizon: int, hz: float) -> dict[str, np.ndarray]:
    """Per sample: the labels now and what happens over the next ``horizon`` samples."""
    d = trial.data
    n = len(trial)
    pose = np.column_stack([d["s"], d["lateral"], d["tilt"], np.degrees(d["theta"])])
    steps = np.arange(1, horizon + 1)
    ahead = np.minimum(np.arange(n)[:, None] + steps, n - 1)
    out = {
        "mode": d["mode"].astype(np.int8),
        "confidence": d["confidence"].astype(np.float32),
        "flags": np.column_stack([d[name] for name in FLAGS]),
        "pose_ahead": (pose[ahead] - pose[:, None]).astype(np.float32),
        "feed": (pose[ahead[:, -1], 0] - pose[:, 0]).astype(np.float32),
    }
    pushed = local_line(d["yield"][:, 2], int(YIELD_S * hz), hz)[0]
    out["yield"] = (pushed[ahead[:, -1]] - pushed).astype(np.float32)
    # The bolt against what holds it: the left gripper, or the fixture.
    bolt = local_line(d["bolt_moved"], int(YIELD_S * hz), hz)[0]
    out["bolt_ahead"] = (bolt[ahead[:, -1]] - bolt).astype(np.float32)
    out["bolt_in_hand"] = np.full(n, trial.info["bolt_held_by"] == "left")
    if "torque_residual" in d:
        r = d["torque_residual"]
        out["torque_residual_ahead"] = (r[ahead] - r[:, None]).astype(np.float32)
    return out


def window_ends(
    x: np.ndarray, y: dict[str, np.ndarray], history: int, horizon: int, stride: int
) -> np.ndarray:
    """Samples a window may end at: inputs complete over the history, targets over the horizon."""
    good_x = np.concatenate([[0], np.cumsum(~np.all(np.isfinite(x), axis=1))])
    labelled = y["mode"] != INVALID
    for name in ("pose_ahead", "feed", "yield", "bolt_ahead"):
        labelled &= np.all(np.isfinite(y[name].reshape(len(x), -1)), axis=1)
    gaps = np.concatenate([[0], np.cumsum(y["mode"] == INVALID)])
    ends = np.arange(history - 1, len(x) - horizon, stride)
    ends = ends[good_x[ends + 1] == good_x[ends + 1 - history]]
    return ends[labelled[ends] & (gaps[ends + horizon + 1] == gaps[ends])]


def split_trials(outcomes: dict[str, str], shares: tuple[float, ...], seed: int) -> dict[str, str]:
    """Trial -> split. Whole trials only, every outcome spread over the splits by the shares."""
    groups = defaultdict(list)
    for trial in sorted(outcomes):
        groups[outcomes[trial]].append(trial)
    rng = np.random.default_rng(seed)
    out: dict[str, str] = {}
    given = np.zeros(3)
    for name in sorted(groups, key=lambda k: (len(groups[k]), k)):
        for trial in rng.permutation(groups[name]):
            total = given.sum() + 1.0
            # The split furthest behind its share, within the outcome first.
            here = np.array([sum(out.get(x) == s for x in groups[name]) for s in SPLITS])
            want = np.array(shares) * (here.sum() + 1.0) - here
            want += 1e-3 * (np.array(shares) * total - given)
            want[np.array(shares) == 0] = -np.inf
            i = int(np.argmax(want))
            out[str(trial)] = SPLITS[i]
            given[i] += 1
    return out


class ContactWindows:
    """The windows of one split. ``windows[i]`` or ``windows.batch(indices)``."""

    def __init__(self, path: str | Path, history: int) -> None:
        with np.load(path, allow_pickle=False) as f:
            self.arrays = {k: f[k] for k in f.files}
        self.history = history
        self.ends = self.arrays["ends"]

    def __len__(self) -> int:
        return len(self.ends)

    def batch(self, index: np.ndarray) -> dict[str, np.ndarray]:
        ends = self.ends[np.atleast_1d(index)]
        out = {k: v[ends] for k, v in self.arrays.items() if k not in ("x", "ends", "trial_start")}
        out["x"] = self.arrays["x"][ends[:, None] + np.arange(1 - self.history, 1)]
        return out

    def __getitem__(self, i: int) -> dict[str, np.ndarray]:
        return {k: v[0] for k, v in self.batch(np.array([i])).items()}


def usable(trial: Processed) -> str | None:
    """Why a trial gives no windows, or None."""
    missing = [k for k in ("state_q", "cmd_q", "yield") if k not in trial.data]
    return f"no {', '.join(missing)}" if missing else None


def build(trials: list[Processed], out: str | Path, cfg: ContactConfig) -> dict:
    """Write every data set to ``out``; returns meta.json's content."""
    out, hz, w = Path(out), cfg.sync.hz, cfg.windows
    history, horizon = round(w.history * hz), round(w.horizon * hz)
    stride = max(round(w.stride * hz), 1)
    skipped = {trial.trial: why for trial in trials if (why := usable(trial))}
    usable_trials = [trial for trial in trials if trial.trial not in skipped]
    if not usable_trials:
        raise ValueError(f"no trial can be used: {skipped}")
    names = [trial.trial for trial in usable_trials]
    if len(set(names)) != len(names):
        raise ValueError("two processed trials have the same name")
    with_torque = ["torque_residual" in trial.data for trial in usable_trials]
    if len(set(with_torque)) > 1:
        raise ValueError("some trials have torque residuals and some do not: process them alike")
    split = split_trials(
        {trial.trial: trial.info["outcome"] for trial in usable_trials}, w.split, w.seed
    )

    (out / "contact").mkdir(parents=True, exist_ok=True)
    feature_names: list[str] = []
    counts: dict[str, dict] = {}
    normal: dict[str, list[float]] = {}
    for part in SPLITS:
        xs, ys, ends, starts, offset = [], defaultdict(list), [], [], 0
        chosen = [trial for trial in usable_trials if split[trial.trial] == part]
        for trial in chosen:
            x, feature_names = features(trial)
            y = targets(trial, horizon, hz)
            ends.append(window_ends(x, y, history, horizon, stride) + offset)
            xs.append(x)
            for key, value in y.items():
                ys[key].append(value)
            starts.append(offset)
            offset += len(x)
        if not chosen:
            counts[part] = {"trials": 0, "windows": 0}
            continue
        x, end = np.concatenate(xs), np.concatenate(ends)
        arrays = {key: np.concatenate(value) for key, value in ys.items()}
        np.savez_compressed(
            out / "contact" / f"{part}.npz", x=x, ends=end, trial_start=np.array(starts), **arrays
        )
        counts[part] = {
            "trials": len(chosen),
            "windows": len(end),
            "modes": {m: int(np.sum(arrays["mode"][end] == i)) for i, m in enumerate(MODES)},
            "flags": {f: int(np.sum(arrays["flags"][end, i])) for i, f in enumerate(FLAGS)},
        }
        if part == "train":
            normal = {
                "mean": [float(v) for v in np.nanmean(x, axis=0)],
                "std": [float(max(v, 1e-6)) for v in np.nanstd(x, axis=0)],
            }

    segments = real2sim_segments(usable_trials, cfg)
    np.savez_compressed(out / "real2sim.npz", **segments)
    with (out / "trials.jsonl").open("w") as f:
        for trial in trials:
            line = {k: v for k, v in trial.info.items() if k != "meta"}
            line |= {"session": trial.info["meta"].get("session"), "split": split.get(trial.trial)}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    meta = {
        "hz": hz,
        "history": history,
        "horizon": horizon,
        "features": feature_names,
        "normalisation": normal,
        "modes": MODES,
        "flags": FLAGS,
        "pose_targets": POSE_TARGETS,
        "bolt_targets": BOLT_TARGETS,
        "counts": counts,
        "real2sim_segments": len(segments["trial"]),
        "split": split,
        "skipped": skipped,
        "config": asdict(cfg),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def real2sim_segments(trials: list[Processed], cfg: ContactConfig) -> dict[str, np.ndarray]:
    """Where to reset the simulation, the commands to replay, and what the robot then did."""
    hz = cfg.sync.hz
    length = round(cfg.windows.real2sim_horizon * hz)
    stride = round(cfg.windows.real2sim_stride * hz)
    out: dict[str, list] = defaultdict(list)
    for trial in trials:
        d = trial.data
        complete = d["valid"].copy()
        in_hand = trial.info["bolt_held_by"] == "left"
        for key in REAL2SIM_STATE + REAL2SIM_CMD + (("bolt_in_left",) if in_hand else ()):
            complete &= np.all(np.isfinite(d[key]), axis=1)
        for i in range(0, len(trial) - length, stride):
            if not np.all(complete[i : i + length + 1]):
                continue
            out["trial"].append(trial.trial)
            out["t"].append(d["t"][i])
            out["mode"].append(d["mode"][i])
            out["bolt_in_hand"].append(in_hand)
            for key in (*REAL2SIM_STATE, "bolt_in_left"):  # the last: NaN for a fixture
                out[key].append(d[key][i : i + length + 1])  # [0]: the state to reset to
            for key in REAL2SIM_CMD:
                out[key].append(d[key][i : i + length])
    if not out:
        return {"trial": np.array([], dtype=str)}
    return {
        k: np.array(v)
        if k in ("trial", "t", "mode", "bolt_in_hand")
        else np.array(v, dtype=np.float32)
        for k, v in out.items()
    }
