"""The files in contact_model/: one for every contact model, on top of a task file of real2sim.

task      the task file, from the folder of this one
holder    "fixture", or the hand that holds the fixed part
inputs    groups of inputs.py
[pose]        (7,) joint angles ``moving`` and ``other`` with the parts in front of each other
[simulate]    simulate.Plan, with [simulate.correction] and [simulate.ways] in it
[labels]      labels.Limits
[errors]      pool.Errors
[network]     model.Settings
[training]    train.Training
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

from g7_openarm_real2sim import task as task_file
from g7_openarm_real2sim.task import HANDS, Task

from .drive import Correction
from .inputs import Setup
from .labels import Limits
from .model import Settings
from .pool import Errors
from .simulate import Plan
from .train import Training

SECTIONS = ("pose", "simulate", "labels", "errors", "network", "training")
OTHERS = ("task", "holder", "inputs", "include")


@dataclass(frozen=True)
class Recipe:
    name: str
    task: Task
    setup: Setup
    plan: Plan
    limits: Limits
    errors: Errors
    network: Settings
    training: Training


def _made(cls: Any, where: str, data: Mapping[str, Any]) -> Any:
    known = {f.name for f in fields(cls)}
    if wrong := sorted(set(data) - known):
        raise ValueError(f"[{where}]: unknown keys {wrong}, there are {sorted(known)}")
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in data.items()})


def _read(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        data = tomllib.load(f)
    if wrong := sorted(set(data) - set(SECTIONS) - set(OTHERS)):
        raise ValueError(f"{path}: unknown {wrong}")
    data = {k: str(path.parent / v) if k == "task" else v for k, v in data.items()}
    if shared := data.pop("include", None):
        base = _read(path.parent / shared)
        data = {
            k: {**base.get(k, {}), **v} if isinstance(v, dict) else v
            for k, v in {**base, **data}.items()
        }
    return data


def load(path: str | Path) -> Recipe:
    path = Path(path)
    data = _read(path)
    task = task_file.load(data["task"])
    holder = data.get("holder", "fixture")
    if holder not in ("fixture", task.other_hand):
        raise ValueError(f"{path}: holder must be fixture or {task.other_hand}, not {holder!r}")
    pose = {k: tuple(v) for k, v in data.get("pose", {}).items()}
    if (holder != "fixture") != ("other" in pose):
        raise ValueError(f"{path}: [pose] other goes with a hand that holds the fixed part")
    given = dict(data.get("simulate", {}))
    if "correction" in given:
        given["correction"] = _made(Correction, "simulate.correction", given["correction"])
    plan = _made(Plan, "simulate", given)
    if "moving" in pose:
        plan = replace(plan, work=pose["moving"])
    return Recipe(
        name=path.stem,
        task=task,
        setup=Setup(
            holder,
            HANDS.index(task.moving_hand),
            tuple(data.get("inputs", Setup().groups)),
            level=task.coupling.kind != "keyed",
        ),
        plan=replace(plan, other=pose.get("other", ())),
        limits=_made(Limits, "labels", data.get("labels", {})),
        errors=_made(Errors, "errors", data.get("errors", {})),
        network=_made(Settings, "network", data.get("network", {})),
        training=_made(Training, "training", data.get("training", {})),
    )
