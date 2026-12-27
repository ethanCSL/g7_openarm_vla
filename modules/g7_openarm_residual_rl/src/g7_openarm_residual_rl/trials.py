"""Methods against each other on the robot: in which order to run them, and what the logs say.

Every start is run once with every method, in a random order, so that a table that got warm or a
nut that got worn does not count for one of them only."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .evaluate import paired, summary

DEEP = 2.0  # mm of measured depth from which on the parts have met


def plan(starts: int, methods: Sequence[str], seed: int = 0) -> list[tuple[int, str]]:
    """(start, method) in the order to run them. ``methods``: "shadow" is the bare policy,
    "guard", "live" or "live 0.5"."""
    rng = np.random.default_rng(seed)
    return [(k + 1, methods[m]) for k in range(starts) for m in rng.permutation(len(methods))]


def write_plan(path: Path, rows: Sequence[tuple[int, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [("run", "start", "method"), *((k + 1, *r) for k, r in enumerate(rows))]
        )


def read_plan(path: Path) -> list[tuple[int, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [(int(row["start"]), row["method"]) for row in csv.DictReader(f)]


def report_of(path: Path) -> dict[str, Any] | None:
    """What one log of node.py says, in the words of evaluate.py; None for a run that nobody said
    the end of: it was stopped to be done again."""
    with np.load(path) as data:
        about = json.loads(str(data["about"]))
        if about.get("outcome", "unknown") == "unknown":
            return None
        scale = float(about.get("scale", 1.0))
        method = about["mode"]
        if method == "live" and scale < 1.0:
            method = f"live {scale:g}"
        return {
            "path": path,
            "method": method,
            "why": about["outcome"],
            "success": about["outcome"] == "success",
            "mated": bool(data["measured"][:, 0].max() > DEEP),
            "seconds": float(data["t"][-1] - data["t"][0]),
            "peak": np.abs(data["push"]).max(axis=0),
        }


def tally(
    reports: Sequence[dict[str, Any]], order: Sequence[tuple[int, str]] | None = None
) -> list[dict[str, Any]]:
    """Rows for evaluate.table. With ``order``, the plan that the runs followed, the methods are
    compared start by start, and a run that is not the planned one is an error."""
    methods = list(dict.fromkeys(r["method"] for r in reports))
    if order is None:
        return [summary(m, [r for r in reports if r["method"] == m]) for m in methods]
    if len(reports) > len(order):
        raise ValueError(f"{len(reports)} runs with an outcome, but only {len(order)} planned")
    by: dict[str, dict[int, dict[str, Any]]] = {}
    for k, (r, (start, method)) in enumerate(zip(reports, order, strict=False)):
        if r["method"] != method:
            raise ValueError(f"run {k + 1} was to be {method}, {r['path'].name} is {r['method']}")
        by.setdefault(method, {})[start] = r
    methods = sorted(
        by, key=lambda m: ("shadow", "guard").index(m) if m in ("shadow", "guard") else 2
    )
    # Only starts that every method had its go at: the last one may be unfinished.
    both = sorted(set.intersection(*(set(runs) for runs in by.values())))
    rows = [summary(m, [by[m][s] for s in both]) for m in methods if both]
    for row in rows[1:]:
        row["p_against_first"] = paired(rows[0]["solved"], row["solved"])
    return rows
