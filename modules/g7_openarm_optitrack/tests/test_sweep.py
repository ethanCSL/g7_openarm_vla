"""Single-joint sweeps (sweep.py): the plan for the lowlevel and finding the sweeps."""

import tomllib
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from g7_openarm_lowlevel.poses import allowed_range, parse_poses
from g7_openarm_optitrack.sweep import (
    SweepSpec,
    find_sweeps,
    load_spec,
    make_plan,
    parse_spec,
)

ARMS = ("left", "right")
REPO = Path(__file__).resolve().parents[3]
BASE_DEG = [25.0, 30.0, 15.0, -90.0, 0.0, 0.0, 0.0]
AMPLITUDE_DEG = [30.0, 25.0, 30.0, 35.0, 60.0, 25.0, 60.0]
HOLD = {5: {4: np.radians(-60.0), 6: np.radians(-25.0)}}


def spec(**changes) -> SweepSpec:
    s = SweepSpec(
        base=np.radians(BASE_DEG * 2), amplitude=np.radians(AMPLITUDE_DEG), cycles=1, speed=0.15
    )
    return s.replace(**changes)


def plan(**changes):
    return make_plan(spec(**changes), *allowed_range())


def walk(poses: np.ndarray, hz: float = 25.0, speed: float = 0.3, hold: float = 1.0):
    """Times and joint angles (N, 14) of constant-speed straight moves with holds."""
    t, q = [0.0], [poses[0]]
    for target in poses[1:]:
        start = q[-1]
        for _ in range(int(hold * hz)):
            t.append(t[-1] + 1.0 / hz)
            q.append(start)
        steps = max(2, int(np.ceil(np.max(np.abs(target - start)) / speed * hz)))
        for s in np.linspace(0.0, 1.0, steps + 1)[1:]:
            t.append(t[-1] + 1.0 / hz)
            q.append(start + s * (target - start))
    return np.array(t), np.array(q)


# ----------------------------------------------------------------- the plan


def test_every_move_turns_one_joint_inside_the_allowed_range():
    p = plan()
    lo, hi = allowed_range()
    assert np.all(p.poses >= lo) and np.all(p.poses <= hi)
    np.testing.assert_allclose(p.poses[0], spec().base)
    np.testing.assert_allclose(p.poses[-1], spec().base)
    for (a, b), step in zip(pairwise(p.poses), p.steps[1:], strict=True):
        changed = np.flatnonzero(np.abs(b - a) > 1e-12)
        joints = {i % 7 + 1 for i in changed}
        assert joints == {step.joint}, (step, changed)
        assert len(changed) == 2  # the same joint on both arms
    # base -> low, (high, low) x cycles, back to the middle: 4 poses per joint with one cycle
    assert len(p.poses) == 1 + 7 * 4
    assert len(plan(cycles=2).poses) == 1 + 7 * 6


def test_a_hold_sets_the_other_joints_around_that_joints_sweeps():
    p = plan(hold=HOLD)
    assert len(p.poses) == 1 + 7 * 4 + 2  # into the hold, and back to the base
    k = next(n for n, s in enumerate(p.steps) if s.end == "hold")
    assert p.steps[k].for_joint == 5 and "J4 -60" in p.steps[k].describe(ARMS)
    for arm in range(2):
        assert np.degrees(p.poses[k][7 * arm + 3]) == pytest.approx(-60.0)
        assert np.degrees(p.poses[k][7 * arm + 5]) == pytest.approx(-25.0)
    sweeps = [n for n, s in enumerate(p.steps) if s.joint == 5]
    assert sweeps == list(range(k + 1, k + 5))
    for n in sweeps:  # the hold stays on through J5's sweeps, every one turns J5 alone
        changed = np.flatnonzero(np.abs(p.poses[n] - p.poses[n - 1]) > 1e-12)
        assert {i % 7 + 1 for i in changed} == {5}
        assert np.degrees(p.poses[n][3]) == pytest.approx(-60.0)
    assert p.steps[sweeps[-1] + 1].end == "base" and p.steps[sweeps[-1] + 1].joint is None
    np.testing.assert_allclose(p.poses[sweeps[-1] + 1], spec().base)
    # the other joints sweep at the base
    j4 = [n for n, s in enumerate(p.steps) if s.joint == 4]
    assert np.degrees(p.poses[j4[0]][5]) == pytest.approx(0.0)


def test_ranges_are_clipped_to_the_allowed_range():
    p = plan()
    lo, _ = allowed_range()
    j2, j4 = 1, 3
    assert p.low[j2] == pytest.approx(lo[j2], abs=1e-5)  # 30 - 25 below the J2 limit
    assert p.low[j4] == pytest.approx(lo[j4], abs=1e-5)  # -90 - 35 below -125
    assert np.degrees(p.high[0]) == pytest.approx(55.0)


def test_one_arm_holds_the_base():
    p = plan(arms=("left",), joints=(5,), hold=HOLD)
    assert np.all(p.poses[:, 7:] == spec().base[7:])
    assert {round(v, 6) for v in np.degrees(p.poses[:, 4])} == {0.0, -60.0, 60.0}


def test_pose_file_reads_back_through_the_lowlevel():
    p = plan(hold=HOLD)
    poses = parse_poses(tomllib.loads(p.to_toml("header\nsecond line")))
    np.testing.assert_allclose(poses, p.poses, atol=1e-7)


def test_bad_plans_are_refused():
    lo, hi = allowed_range()
    base = spec().base.copy()
    base[3] = np.radians(-130.0)  # J4 outside [-125, -30]
    with pytest.raises(ValueError, match="base pose outside"):
        make_plan(spec(base=base), lo, hi)
    tiny = np.radians(AMPLITUDE_DEG)
    tiny[4] = np.radians(3.0)
    with pytest.raises(ValueError, match="J5 would sweep only"):
        make_plan(spec(amplitude=tiny), lo, hi)
    with pytest.raises(ValueError, match="hold for J5 outside"):
        make_plan(spec(hold={5: {6: np.radians(40.0)}}), lo, hi)  # J6 within +-30
    for bad in (
        {"joints": (0,)},
        {"joints": (2, 2)},
        {"arms": ("middle",)},
        {"cycles": 0},
        {"hold": {5: {5: 0.0}}},  # a joint cannot hold itself
        {"hold": {8: {4: 0.0}}},
    ):
        with pytest.raises(ValueError):
            spec(**bad)


def test_spec_file_parsing():
    data = {
        "speed": 0.1,
        "cycles": 2,
        "joints": [4, 5],
        "arms": ["right"],
        "amplitude": AMPLITUDE_DEG,
        "base": {"left": BASE_DEG, "right": BASE_DEG},
        "hold": {"J5": {"J4": -60.0, "J6": 25}},
    }
    s = parse_spec(data)
    assert s.joints == (4, 5) and s.arms == ("right",) and s.cycles == 2 and s.speed == 0.1
    np.testing.assert_allclose(np.degrees(s.base[7:]), BASE_DEG)
    assert set(s.hold) == {5} and np.degrees(s.hold[5][6]) == pytest.approx(25.0)
    for broken in (
        {"base": {"left": BASE_DEG}},
        {"amplitude": [1.0] * 6},
        {"cycles": 1.5},
        {"hold": {"5": {"J4": 0.0}}},
        {"hold": {"J5": {"J4": "x"}}},
        {"hold": {"J5": 3}},
    ):
        with pytest.raises(ValueError):
            parse_spec({**data, **broken})


def test_the_repository_sweep_file_makes_a_plan():
    s = load_spec(REPO / "joint_sweep.toml")
    p = make_plan(s, *allowed_range())
    holds = sum(1 for j in s.joints if s.hold.get(j))
    assert len(p.poses) == 1 + len(s.joints) * (2 + 2 * s.cycles) + 2 * holds
    assert s.speed is not None and 0.0 < s.speed <= 0.3


# --------------------------------------------------------------- the sweeps


def test_finds_one_sweep_per_joint_and_direction():
    t, q = walk(plan(hold=HOLD).poses, speed=0.15)  # the plan's speed: half sweeps last > 1 s
    for i, arm in enumerate(ARMS):
        qa = q[:, 7 * i : 7 * i + 7]
        sweeps = find_sweeps(t, qa, arm)
        found = {(s.joint + 1, s.direction) for s in sweeps}
        assert found == {(j, d) for j in range(1, 8) for d in (1, -1)}
        for s in sweeps:
            moved = np.ptp(qa[s.index], axis=0)
            assert np.all(np.delete(moved, s.joint) < 1e-9)
            assert moved[s.joint] > np.radians(10.0)
        # the moves into and out of the hold turn several joints: not sweeps
        assert len(sweeps) == 7 * 4
