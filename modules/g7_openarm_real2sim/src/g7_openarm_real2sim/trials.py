"""Processed recordings, in this package's own words, and the short windows cut from them.

The names of the arrays in the file are in ``[fields]`` of the task file, so a recording of
another task, or from another pipeline, needs no change here. What must be in it:

    t                               (N,) [s], evenly spaced
    moving_pose, fixed_pose         (N, 7) mating frames of the parts in base_link, NaN unseen
    moving_in_right / _left         (N, 7) the moving part's mating frame in the TCP
    fixed_in_right / _left          (N, 7) the same of the fixed part, when a hand holds it
    grasped                         (N,) the moving hand is closed around its part; optional
    valid, filled                   (N,) both parts seen; bridged by the processing; optional
    mode                            (N,) contact mode, for task.coupling.mated_modes; optional
    state_q, state_dq, state_grip   (N, 14), (N, 14), (N, 2) openness
    cmd_q, _dq, _tau, _kp, _kd      (N, 14) the MIT commands
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import poses
from .simulator import COMMANDS
from .task import HANDS, Coupling, Task

OPTIONAL = ("grasped", "valid", "filled", "mode")


@dataclass
class Trial:
    name: str
    hz: float
    relative: np.ndarray  # (N, 4, 4) moving mating frame in the fixed one, NaN unseen
    in_hand: np.ndarray  # (N, 4, 4) moving mating frame in the TCP that holds it
    fixed_in_hand: np.ndarray | None  # (N, 4, 4) the fixed one, when a hand holds it
    held_by: str  # "fixture" or a hand
    seen: np.ndarray  # (N,) measured, not bridged
    grasped: np.ndarray  # (N,)
    mated: np.ndarray  # (N,)
    q: np.ndarray  # (N, 14)
    dq: np.ndarray
    openness: np.ndarray  # (N, 2)
    age: np.ndarray  # (T,) seconds since the newest command was sent
    command: dict[str, np.ndarray]
    phase: float | None = None  # [mm] of the parts as calibrated, coupling_phase()
    offset_given: bool = True  # False: nobody measured mark_offset, 0 is assumed

    def __len__(self) -> int:
        return len(self.q)


@dataclass(frozen=True)
class Window:
    trial: int
    start: int  # sample at which the simulation is set to the recorded state
    burn_in: int  # samples until the comparison starts
    length: int  # samples that are compared

    @property
    def stop(self) -> int:
        return self.start + self.burn_in + self.length

    @property
    def compared(self) -> slice:
        return slice(self.start + self.burn_in, self.stop)


def _matrices(pose: np.ndarray) -> np.ndarray:
    out = np.full((len(pose), 4, 4), np.nan)
    ok = np.all(np.isfinite(pose), axis=1)
    out[ok] = poses.from_pose(pose[ok])
    return out


def load_trial(path: str | Path, task: Task) -> Trial:
    path = Path(path)
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    info = json.loads(str(data["info"])) if "info" in data else {}

    def get(name: str) -> np.ndarray:
        field = task.fields.get(name, name)
        if field not in data:
            raise ValueError(f"{path}: no array {field!r} ({name}), see [fields] of the task file")
        return data[field]

    def flag(name: str, default: bool) -> np.ndarray:
        field = task.fields.get(name, name)
        return data[field].astype(bool) if field in data else np.full(len(t), default)

    t = data["t"]
    moving, fixed = _matrices(get("moving_pose")), _matrices(get("fixed_pose"))
    held_by = str(info.get(f"{task.fixed}_held_by", info.get("fixed_held_by", "fixture")))
    if held_by not in ("fixture", *HANDS):
        raise ValueError(f"{path}: the {task.fixed} is held by {held_by!r}?")
    offset_given = "mark_offset_mm" in info or task.parts[task.moving].mark_offset != 0.0
    offset = info.get("mark_offset_mm", task.parts[task.moving].mark_offset * 1e3)
    ahead = poses.from_mating([float(offset), 0.0, 0.0, 0.0, 0.0, 0.0])
    moving, fixed = moving @ ahead, fixed @ ahead
    relative = poses.inv(fixed) @ moving
    in_hand = _matrices(get(f"moving_in_{task.moving_hand}")) @ ahead
    fixed_in_hand = None
    if held_by != "fixture":
        fixed_in_hand = _matrices(get(f"fixed_in_{held_by}")) @ ahead
    seen = flag("valid", True) & ~flag("filled", False)
    seen &= np.isfinite(relative[:, 0, 0]) & np.isfinite(in_hand[:, 0, 0])
    mode = task.fields.get("mode", "mode")
    if task.coupling.mated_modes and mode in data:
        mated = np.isin(data[mode], task.coupling.mated_modes)
    else:
        mated = np.nan_to_num(relative[:, 2, 3], nan=-1.0) * 1e3 > task.coupling.mated_depth
    return Trial(
        name=str(info.get("trial", path.stem)),
        hz=1.0 / float(np.median(np.diff(t))),
        relative=relative,
        in_hand=in_hand,
        fixed_in_hand=fixed_in_hand,
        held_by=held_by,
        seen=seen,
        grasped=flag("grasped", True),
        mated=mated,
        q=get("state_q"),
        dq=get("state_dq"),
        openness=get("state_grip"),
        age=data["cmd_age"] if "cmd_age" in data else np.zeros(len(t)),
        command={k: get(f"cmd_{k}") for k in COMMANDS},
        offset_given=offset_given,
    )


def coupling_phase(trials: Iterable[Trial], coupling: Coupling) -> float | None:
    """[mm] s - lead / 360 turn of the real parts while mated: how their marked frames were laid
    into them, the same for every recording with one calibration. None without mated samples."""
    found = []
    for trial in trials:
        on = trial.mated & trial.seen
        if np.any(on):
            c = poses.mating(trial.relative[on])
            found.append(c[:, 0] - coupling.lead / 360.0 * c[:, 5])
    if not found:
        return None
    angle = np.concatenate(found) * 2 * np.pi / coupling.pitch
    return float(np.angle(np.mean(np.exp(1j * angle))) * coupling.pitch / (2 * np.pi))


def _strays(trial: Trial, coupling: Coupling) -> bool:
    """Whether a recording's own phase is more than a tenth of a pitch off the common one."""
    own = coupling_phase([trial], coupling)
    if own is None or trial.phase is None:
        return False
    off = (own - trial.phase + coupling.pitch / 2) % coupling.pitch - coupling.pitch / 2
    return bool(abs(off) > 0.1 * coupling.pitch)


def load_trials(paths: Iterable[str | Path], task: Task) -> list[Trial]:
    """A folder is what was recorded with one calibration: where the thread starts are in the
    marked frames is found for every folder by itself."""
    paths = [Path(p) for p in paths]
    trials = [load_trial(p, task) for p in paths]
    if not trials:
        raise ValueError("no recordings")
    if off := [t.name for t in trials if abs(t.hz - task.windows.hz) > 0.01 * task.windows.hz]:
        raise ValueError(f"{off}: not at windows.hz = {task.windows.hz}")
    if task.coupling.kind == "helix":
        folders: dict[Path, list[Trial]] = {}
        for path, trial in zip(paths, trials, strict=True):
            folders.setdefault(path.parent.resolve(), []).append(trial)
        for folder, some in folders.items():
            phase = coupling_phase(some, task.coupling)
            for trial in some:
                trial.phase = phase
            if off := [t.name for t in some if _strays(t, task.coupling)]:
                warnings.warn(
                    f"{folder}: the thread starts of {off} are elsewhere than in the others, "
                    "recorded with another calibration? One folder for each",
                    stacklevel=2,
                )
    return trials


def lead_rows(task: Task) -> int:
    """Command rows a window needs from before its start: the longest delay that is searched."""
    longest = max((p.high for p in task.space.all if p.kind == "delay"), default=0.0)
    return int(np.ceil(longest * task.windows.hz)) + 1


def cut(trials: Sequence[Trial], task: Task) -> list[Window]:
    """Every window of the recordings that can be replayed and compared."""
    cfg, out = task.windows, []
    burn, length = round(cfg.burn_in * cfg.hz), round(cfg.length * cfg.hz)
    stride, lead = max(round(cfg.stride * cfg.hz), 1), lead_rows(task)
    near = max(round(cfg.average * cfg.hz), 1)
    for k, trial in enumerate(trials):
        robot = np.all(np.isfinite(trial.q) & np.isfinite(trial.dq), axis=1)
        for name in COMMANDS:
            robot &= np.all(np.isfinite(trial.command[name]), axis=1)
        held = trial.grasped.copy()
        if task.coupling.kind == "helix" and trial.phase is None:
            continue  # nobody knows where the thread starts are
        for start in range(max(lead, near), len(trial) - burn - length + 1, stride):
            w = Window(k, start, burn, length)
            whole = slice(start - lead, w.stop)
            around = trial.seen[start - near : start + near + 1]
            if (
                np.all(robot[whole])
                and np.all(held[start - near : w.stop])
                and np.mean(around) >= 0.5
                and np.mean(trial.seen[w.compared]) >= cfg.min_tracked
            ):
                out.append(w)
    return out


def choose(
    windows: Sequence[Window], trials: Sequence[Trial], count: int, seed: int = 0
) -> list[Window]:
    """``count`` windows, from every trial and from before and after mating alike."""
    rng = np.random.default_rng(seed)
    groups: dict[tuple[int, bool], list[Window]] = {}
    for w in windows:
        groups.setdefault((w.trial, bool(trials[w.trial].mated[w.start])), []).append(w)
    queues = [[g[i] for i in rng.permutation(len(g))] for g in groups.values()]
    out: list[Window] = []
    while len(out) < min(count, len(windows)):
        for queue in queues:
            if queue and len(out) < count:
                out.append(queue.pop())
    return sorted(out, key=lambda w: (w.trial, w.start))
