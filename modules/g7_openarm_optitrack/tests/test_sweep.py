"""Single-joint sweeps: the plan, finding the sweeps, and the axis fit (sweep.py),
on recordings made from the kinematics with known faults."""

import importlib.util
import json
import tomllib
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from g7_openarm_lowlevel.poses import allowed_range, parse_poses
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.dataset import CsvLog, Recording, Sample
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_optitrack.sweep import (
    JointResult,
    SweepSpec,
    compare_axis,
    find_sweeps,
    fit_recording,
    load_spec,
    make_plan,
    parse_spec,
)

ARMS = ("left", "right")
REPO = Path(__file__).resolve().parents[3]
BASE_DEG = [25.0, 30.0, 15.0, -90.0, 0.0, 0.0, 0.0]
AMPLITUDE_DEG = [30.0, 25.0, 30.0, 35.0, 60.0, 25.0, 60.0]


@pytest.fixture(scope="module")
def kin() -> TcpKinematics:
    return TcpKinematics()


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


def driven_direction(q: np.ndarray) -> np.ndarray:
    """Per sample and joint, the direction it was last driven (+1 / -1)."""
    d = np.sign(np.gradient(q, axis=0))
    out = np.ones_like(d)
    last = np.ones(q.shape[1])
    for i, row in enumerate(d):
        last = np.where(row != 0.0, row, last)
        out[i] = last
    return out


def record(
    kin,
    poses,
    *,
    offsets=None,
    scale=None,
    flip=(),
    backlash=None,
    noise=(0.0, 0.0),
    seed=0,
):
    """A Recording of the arms walking through ``poses``: reported angles, and rigid
    bodies that follow the TRUE angles. Faults per arm: ``offsets`` (7,) [rad]
    (true = reported + offset), ``scale`` {joint: s} (the joint turns s x what is
    reported), ``flip`` joints that turn the other way, ``backlash`` {joint: h}
    [rad] (true = reported +- h/2 by the direction last driven)."""
    rng = np.random.default_rng(seed)
    t, q = walk(poses)
    X = se3.from_rotvec([0.3, -0.2, 1.1], [0.4, -0.1, 0.2])
    Y = {
        "left": se3.from_rotvec([0.1, 0.5, 0.0], [0.02, 0.0, 0.05]),
        "right": se3.from_rotvec([-0.4, 0.1, 0.2], [0.0, 0.03, 0.04]),
    }
    reported, mocap = {}, {"base": np.tile([0.0, 0, 0, 1, 0, 0, 0], (len(t), 1))}
    for a, arm in enumerate(ARMS):
        rep = q[:, 7 * a : 7 * a + 7]
        true = rep.copy()
        base = poses[0, 7 * a : 7 * a + 7]
        for j, s in ((scale or {}).get(arm, {})).items():
            true[:, j] = base[j] + s * (rep[:, j] - base[j])
        for arm_flip, j in flip:
            if arm_flip == arm:
                true[:, j] = 2 * base[j] - rep[:, j]
        for j, h in ((backlash or {}).get(arm, {})).items():
            true[:, j] += 0.5 * h * driven_direction(rep)[:, j]
        if offsets is not None:
            true += offsets[arm]
        M = X @ kin.tcp(arm, true) @ Y[arm]
        pos_std, rot_std = noise
        if pos_std or rot_std:
            for i in range(len(M)):
                M[i] = M[i] @ se3.from_rotvec(
                    rng.normal(size=3) * rot_std, rng.normal(size=3) * pos_std
                )
        reported[arm] = rep
        mocap[arm] = se3.to_pose(M)
    rec = Recording(path=Path("synthetic-sweep.csv"), t=t, q=reported, mocap=mocap)
    return rec, X


def fits_of(rec):
    q = {arm: rec.q[arm] for arm in ARMS}
    marker = {arm: rec.marker_in_base_marker(arm) for arm in ARMS}
    return fit_recording(rec.t, q, marker)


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
    # base -> low, (high, low) x cycles, base: 4 poses per joint with one cycle
    assert len(p.poses) == 1 + 7 * 4
    assert len(plan(cycles=2).poses) == 1 + 7 * 6


def test_ranges_are_clipped_to_the_allowed_range():
    p = plan()
    lo, _ = allowed_range()
    j2, j4 = 1, 3
    assert p.low[j2] == pytest.approx(lo[j2], abs=1e-5)  # 30 - 25 below the J2 limit
    assert p.low[j4] == pytest.approx(lo[j4], abs=1e-5)  # -90 - 35 below -125
    assert np.degrees(p.high[0]) == pytest.approx(55.0)


def test_one_arm_holds_the_base():
    p = plan(arms=("left",), joints=(5,))
    assert np.all(p.poses[:, 7:] == spec().base[7:])
    assert {round(v, 6) for v in np.degrees(p.poses[:, 4])} == {0.0, -60.0, 60.0}


def test_pose_file_reads_back_through_the_lowlevel():
    p = plan()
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
    for bad in ({"joints": (0,)}, {"joints": (2, 2)}, {"arms": ("middle",)}, {"cycles": 0}):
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
    }
    s = parse_spec(data)
    assert s.joints == (4, 5) and s.arms == ("right",) and s.cycles == 2 and s.speed == 0.1
    np.testing.assert_allclose(np.degrees(s.base[7:]), BASE_DEG)
    for broken in ({"base": {"left": BASE_DEG}}, {"amplitude": [1.0] * 6}, {"cycles": 1.5}):
        with pytest.raises(ValueError):
            parse_spec({**data, **broken})


def test_the_repository_sweep_file_makes_a_plan():
    s = load_spec(REPO / "joint_sweep.toml")
    p = make_plan(s, *allowed_range())
    assert len(p.poses) == 1 + len(s.joints) * (2 + 2 * s.cycles)
    assert s.speed is not None and 0.0 < s.speed <= 0.3


# --------------------------------------------------------------- the sweeps


def test_finds_one_sweep_per_joint_and_direction(kin):
    rec, _ = record(kin, plan().poses)
    for arm in ARMS:
        sweeps = find_sweeps(rec.t, rec.q[arm], arm)
        found = {(s.joint + 1, s.direction) for s in sweeps}
        assert found == {(j, d) for j in range(1, 8) for d in (1, -1)}
        for s in sweeps:
            moved = np.ptp(rec.q[arm][s.index], axis=0)
            assert np.all(np.delete(moved, s.joint) < 1e-9)
            assert moved[s.joint] > np.radians(10.0)


def test_clean_sweeps_match_the_urdf(kin):
    rec, X = record(kin, plan().poses)
    _, fits = fits_of(rec)
    assert len(fits) == 14
    for f in fits:
        assert f.scale == pytest.approx(1.0, abs=1e-4), f.name
        assert abs(np.degrees(f.hysteresis)) < 0.01, f.name
        assert f.pos_rms < 1e-5 and f.rot_rms < 1e-5, f.name
        check = compare_axis(f, X, kin)
        assert np.degrees(check.angle) < 0.01, f.name
        assert check.distance < 1e-4, f.name
        r = JointResult(f, model=check)
        assert r.judge() == [], (f.name, r.notes)


def test_scale_backlash_and_direction_faults_are_seen(kin):
    rec, X = record(
        kin,
        plan().poses,
        scale={"left": {4: 1.05}},
        backlash={"right": {3: np.radians(1.0)}},
        flip=[("left", 5)],
    )
    _, fits = fits_of(rec)
    by = {(f.arm, f.joint + 1): f for f in fits}
    assert by["left", 5].scale == pytest.approx(1.05, abs=1e-3)
    assert np.degrees(by["right", 4].hysteresis) == pytest.approx(1.0, abs=0.05)
    assert by["right", 4].scale == pytest.approx(1.0, abs=5e-3)
    flipped = compare_axis(by["left", 6], X, kin)
    assert np.degrees(flipped.angle) > 179.0
    notes = {key: JointResult(f, model=compare_axis(f, X, kin)).judge() for key, f in by.items()}
    assert any("gear ratio" in n for n in notes["left", 5])
    assert any("backlash" in n for n in notes["right", 4])
    assert any("opposite way" in n for n in notes["left", 6])
    assert notes["left", 3] == [] and notes["right", 6] == []


def test_a_joint_offset_tilts_the_axes_after_it(kin):
    offsets = {"left": np.radians([0, 0, 0, -8.0, 0, 0, 0]), "right": np.zeros(7)}
    rec, X = record(kin, plan().poses, offsets=offsets)
    _, fits = fits_of(rec)
    for f in fits:
        before = np.degrees(compare_axis(f, X, kin).angle)
        after = np.degrees(compare_axis(f, X, kin, offsets[f.arm]).angle)
        assert after < 0.01, f.name
        # J5 and J6 turn with J4's offset. At the base pose (J5 = J6 = 0) the J7 axis
        # is parallel to J4's, so its direction does not change.
        if f.arm == "left" and f.joint in (4, 5):
            assert before > 2.0, f.name
        if f.arm == "right" or f.joint < 4:
            assert before < 0.01, f.name
        assert f.scale == pytest.approx(1.0, abs=1e-4)  # an offset leaves the scale alone


# ------------------------------------------------------- the whole analysis


def _load_script():
    path = REPO / "scripts" / "joint_sweep.py"
    module_spec = importlib.util.spec_from_file_location("joint_sweep_script", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def test_analyze_recovers_the_offsets_from_a_noisy_recording(kin, tmp_path, capsys):
    true = {
        "left": np.radians([0, 2.0, -1.5, -8.0, 3.0, 2.5, 0]),
        "right": np.radians([0, -1.0, 1.0, 1.5, 4.0, -2.0, 0]),
    }
    rec, _ = record(kin, plan().poses, offsets=true, noise=(0.3e-3, np.radians(0.05)), seed=3)
    path = tmp_path / "2026-01-01_00-00-00-sweep.csv"
    log = CsvLog(path)
    for i in range(len(rec)):
        log.write(
            Sample(
                t=float(rec.t[i]),
                q={arm: rec.q[arm][i] for arm in ARMS},
                mocap={role: rec.mocap[role][i] for role in ("base", *ARMS)},
            )
        )
    log.close()
    results = _load_script().analyze([path], (2, 3, 4, 5, 6))
    report = json.loads((tmp_path / "2026-01-01_00-00-00-sweep.report.json").read_text())
    assert (tmp_path / "2026-01-01_00-00-00-sweep.calib.json").exists()
    for arm in ARMS:
        got = np.array(report["joint_offsets_deg"][arm])
        np.testing.assert_allclose(got[1:6], np.degrees(true[arm][1:6]), atol=0.3)
    assert len(results) == 14
    for r in results:
        assert r.fit.scale == pytest.approx(1.0, abs=0.01)
        assert np.degrees(r.corrected.angle) < 0.5, r.fit.name
        assert np.degrees(r.model.angle) < 12.0
    out = capsys.readouterr().out
    assert "joint zero offsets fitted on the sweeps" in out
    assert "no joint flagged" in out
