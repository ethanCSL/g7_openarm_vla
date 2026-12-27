"""Comparing methods on the robot: the order of the runs and what is made of their logs."""

import json

import numpy as np
import pytest

from g7_openarm_residual_rl import evaluate, trials


def _log(folder, k, mode, outcome, scale=1.0):
    path = folder / f"correction_20270101_{k:06d}.npz"
    about = json.dumps({"mode": mode, "scale": scale, "outcome": outcome})
    depth = 22.0 if outcome == "success" else 1.0
    np.savez(
        path,
        about=np.array(about),
        t=np.arange(5) * 1.0,
        measured=np.full((5, 6), depth),
        push=np.full((5, 6), -7.0),
    )
    return path


def test_every_start_gets_every_method_once_in_a_random_order(tmp_path):
    rows = trials.plan(30, ["shadow", "guard", "live"], seed=1)
    assert sorted(rows) == sorted((s, m) for s in range(1, 31) for m in ("shadow", "guard", "live"))
    assert [s for s, _ in rows] == sorted(s for s, _ in rows)  # one start after the other
    assert len({tuple(m for s, m in rows if s == k) for k in range(1, 31)}) == 6
    trials.write_plan(tmp_path / "plan.csv", rows)
    assert trials.read_plan(tmp_path / "plan.csv") == rows


def test_the_tally_pairs_runs_from_the_same_start(tmp_path):
    order = trials.plan(8, ["shadow", "live"])
    paths, k = [], 0
    for start, method in order:
        if start == 3:  # stopped and done again: nobody said how it ended
            paths.append(_log(tmp_path, k, method, "unknown"))
            k += 1
        good = method == "live" or start == 1
        paths.append(_log(tmp_path, k, method, "success" if good else "time"))
        k += 1
    reports = [r for p in paths if (r := trials.report_of(p)) is not None]
    assert len(reports) == 16
    bare, live = trials.tally(reports[:-1], order)  # the last start is not finished
    assert (bare["method"], bare["episodes"], bare["success"]) == ("shadow", 7, 1 / 7)
    assert (live["success"], live["mated"], live["seconds"]) == (1.0, 1.0, 4.0)
    assert live["peak_along"] == 7.0
    assert live["p_against_first"] == pytest.approx(2 / 2**6)
    assert "shadow" in evaluate.table([bare, live])
    with pytest.raises(ValueError, match="run 1 was to be"):
        trials.tally(reports[1:], order)


def test_a_reduced_scale_is_a_method_of_its_own(tmp_path):
    reports = [
        trials.report_of(_log(tmp_path, k, "live", "success", s)) for k, s in enumerate((0.5, 1.0))
    ]
    assert [r["method"] for r in trials.tally(reports)] == ["live 0.5", "live"]
