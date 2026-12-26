"""Joint zero offsets from gravity torque (gravity.py, torque_log.py) on recordings made
from the URDF with known offsets, torque scales, friction and noise."""

import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from g7_openarm_lowlevel.initializer import initial_arm_positions
from g7_openarm_lowlevel.poses import allowed_range
from g7_openarm_optitrack import torque_log
from g7_openarm_optitrack.gravity import (
    ArmFit,
    GravityModel,
    common_j1,
    fit,
    hardware_offsets,
    planned_slopes,
    plot,
    quat_tilt,
    report_lines,
    tilt_quat,
)
from g7_openarm_optitrack.sweep import SweepSpec, make_plan
from g7_openarm_optitrack.torque_log import TorqueRecording

REPO = Path(__file__).resolve().parents[3]
BASE_DEG = [25.0, 30.0, 15.0, -90.0, 0.0, 0.0, 0.0]
AMPLITUDE_DEG = [30.0, 25.0, 30.0, 35.0, 60.0, 25.0, 60.0]
OFFSET_DEG = np.array([1.5, -2.0, 0.8, -6.0, 0, 0, 0, -1.0, 0.5, 2.5, 1.0, 0, 0, 0])
SCALE = np.array([0.95, 1.05, 1.0, 0.9, 1.0, 1.0, 1.0] * 2)
FRICTION = np.array([0.65, 0.68, 0.5, 0.99, 0.13, 0.135, 0.14] * 2)


def walk(poses: np.ndarray, hz: float, speed: float, hold: float = 1.0):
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


@pytest.fixture(scope="module")
def model() -> GravityModel:
    return GravityModel()


def sweep_plan(joints=(1, 2, 3, 4)):
    spec = SweepSpec(
        base=np.radians(BASE_DEG * 2), amplitude=np.radians(AMPLITUDE_DEG), joints=joints
    )
    return make_plan(spec, *allowed_range())


def recording(model, *, joints=(1, 2, 3, 4), noise=0.02, seed=0, roll_deg=0.0, pitch_deg=0.0):
    """Sweeps of ``joints`` at 0.2 rad/s, 50 Hz; torque k G(q_true) + f sign(dq) + noise,
    angles reported as q_true - offset."""
    rng = np.random.default_rng(seed)
    t, q_true = walk(np.vstack([initial_arm_positions(), sweep_plan(joints).poses]), 50.0, 0.2)
    dq = np.gradient(q_true, t, axis=0)
    quat = tilt_quat(roll_deg, pitch_deg)
    g = model.torques(q_true, dq, quat=quat)
    tau = SCALE * g + FRICTION * np.sign(np.round(dq, 6)) + rng.normal(0.0, noise, g.shape)
    n = len(t)
    return TorqueRecording(
        t=t,
        tick=np.arange(n),
        status=np.zeros(n, dtype=np.int64),
        q=q_true - np.radians(OFFSET_DEG),
        dq=dq,
        tau=tau,
        tau_cmd=tau + rng.normal(0.0, noise, g.shape),
        grip=np.zeros((n, 2)),
        quat=np.tile(quat, (n, 1)),
    )


@pytest.fixture(scope="module")
def noisy(model):
    rec = recording(model)
    fits, samples = fit(rec, offset_joints=(1, 2, 3, 4), model=model)
    return rec, fits, samples


def test_the_offsets_scales_and_friction_come_back(noisy):
    _, fits, _ = noisy
    for i, arm in enumerate(("left", "right")):
        fa = fits[arm]
        sl = slice(7 * i, 7 * i + 4)
        np.testing.assert_allclose(np.degrees(fa.offset[:4]), OFFSET_DEG[sl], atol=0.3)
        np.testing.assert_allclose(fa.scale[:4], SCALE[sl], atol=0.01)
        np.testing.assert_allclose(fa.friction[:4], FRICTION[sl], atol=0.01)
        assert np.all(fa.offset[4:] == 0.0) and np.all(fa.samples[4:] == 0)
        # the jackknife spread is about the error, and the offsets lower the residual
        err = np.abs(np.degrees(fa.offset[:4]) - OFFSET_DEG[sl])
        assert np.all(err < 4.0 * np.degrees(fa.offset_std[:4]) + 0.05)
        assert np.all(fa.rms[:4] < 0.03)
        # a scale and friction refit hide part of an offset, so per arm, not per joint
        assert np.mean(fa.rms_plain[:4]) > 1.5 * np.mean(fa.rms[:4])
        assert np.all(fa.slope[:4] > 0.015)
        assert fa.notes == {j: ["no sweep"] for j in (4, 5, 6)}


def test_samples_are_the_sweeps_of_each_arm(noisy):
    rec, _, samples = noisy
    for arm, s in samples.arms.items():
        assert {sw.joint for sw in s.sweeps} == {0, 1, 2, 3}
        assert len(s.sweeps) == 4 * 4  # down to low, up, down, up to the middle
        first = 0 if arm == "left" else 7
        q = rec.q[samples.rows[s.pos], first : first + 7]
        for j in range(4):  # only the swept joint moves in its samples
            moved = np.ptp(q[s.joint == j], axis=0)
            assert moved[j] > np.radians(20.0) and np.all(np.delete(moved, j) < 1e-9)


def test_commanded_torque_and_no_offsets(model, noisy):
    rec, _, _ = noisy
    fits, _ = fit(rec, offset_joints=(1, 2, 3, 4), torque="cmd", model=model)
    np.testing.assert_allclose(np.degrees(fits["left"].offset[:4]), OFFSET_DEG[:4], atol=0.4)
    plain, _ = fit(rec, offset_joints=(), model=model)
    assert plain["left"].offset_joints == () and np.all(plain["left"].offset == 0.0)
    assert np.all(np.isfinite(plain["left"].scale[:4]))
    no_cmd = TorqueRecording(**{**rec.__dict__, "tau_cmd": np.full_like(rec.tau, np.nan)})
    with pytest.raises(ValueError, match="no commanded torque"):
        fit(no_cmd, torque="cmd", model=model)


def test_hold_and_lost_motor_samples_are_left_out(model, noisy):
    from g7_openarm_utils.hardware_link import STATUS_CMD_HOLD, STATUS_MOTOR_LOST

    rec, _, samples = noisy
    half = len(rec) // 2
    status = rec.status.copy()
    status[:half] = STATUS_CMD_HOLD
    held = TorqueRecording(**{**rec.__dict__, "status": status})
    _, kept = fit(held, offset_joints=(), model=model)
    assert kept.rows.min() >= half and len(kept.rows) < len(samples.rows)
    lost = TorqueRecording(
        **{**rec.__dict__, "status": np.full_like(rec.status, STATUS_MOTOR_LOST)}
    )
    with pytest.raises(ValueError, match="no single-joint sweep"):
        fit(lost, model=model)


def test_a_tilted_base_is_taken_from_odom(model):
    rec = recording(model, noise=0.0, pitch_deg=3.0)
    fits, _ = fit(rec, offset_joints=(1, 2, 3, 4), model=model)
    for i, arm in enumerate(fits):
        np.testing.assert_allclose(
            np.degrees(fits[arm].offset[:4]), OFFSET_DEG[7 * i : 7 * i + 4], atol=0.05
        )
    level = TorqueRecording(**{**rec.__dict__, "quat": np.full_like(rec.quat, np.nan)})
    fits, _ = fit(level, offset_joints=(1, 2, 3, 4), model=model)
    # taken as level, a 3 deg base pitch shows up as the same J1 shift on both arms
    shift = [np.degrees(fits[a].offset[0]) - OFFSET_DEG[7 * i] for i, a in enumerate(fits)]
    assert abs(shift[0]) > 2.0 and shift[0] == pytest.approx(shift[1], abs=0.3)
    expected = np.mean(OFFSET_DEG[[0, 7]]) + np.mean(shift)
    assert np.degrees(common_j1(fits)) == pytest.approx(expected, abs=1e-6)


def test_tilt_convention():
    # that of g7-sysid-fit --tilt: roll > 0 lifts the left (+y), pitch > 0 lowers the front (+x)
    from scipy.spatial.transform import Rotation

    def up(quat, axis):
        return Rotation.from_quat(quat, scalar_first=True).apply(axis)[2]

    left, front = [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]
    assert up(tilt_quat(2.0, 0.0), left) == pytest.approx(np.sin(np.radians(2.0)))
    assert up(tilt_quat(0.0, 2.0), front) == pytest.approx(-np.sin(np.radians(2.0)))
    expected = Rotation.from_euler("y", -1.2, degrees=True) * Rotation.from_euler(
        "x", 0.8, degrees=True
    )
    np.testing.assert_allclose(
        Rotation.from_quat(tilt_quat(0.8, -1.2), scalar_first=True).as_matrix(),
        expected.as_matrix(),
        atol=1e-12,
    )
    assert quat_tilt(tilt_quat(0.8, -1.2)) == pytest.approx((0.8, -1.2))
    heading = Rotation.from_euler("z", 70.0, degrees=True) * expected
    assert quat_tilt(heading.as_quat(scalar_first=True)) == pytest.approx((0.8, -1.2))
    for bad in ((0.0, 30.0), (float("nan"), 0.0)):
        with pytest.raises(ValueError, match="base tilt"):
            tilt_quat(*bad)


def test_a_measured_tilt_replaces_odom(model):
    rec = recording(model, noise=0.0, roll_deg=0.8, pitch_deg=-1.2)
    # what arm-only records: a level rt/odom, whatever the base does
    level = TorqueRecording(**{**rec.__dict__, "quat": np.tile([1.0, 0, 0, 0], (len(rec), 1))})
    truth = np.array([OFFSET_DEG[:4], OFFSET_DEG[7:11]])

    def error(**kwargs):
        fits, _ = fit(level, offset_joints=(1, 2, 3, 4), model=model, **kwargs)
        return np.array([np.degrees(fits[a].offset[:4]) for a in ("left", "right")]) - truth

    np.testing.assert_allclose(error(tilt_deg=(0.8, -1.2)), 0.0, atol=0.05)
    without = error()
    np.testing.assert_allclose(without[:, 0].mean(), 1.2, atol=0.2)  # minus the pitch, on both J1
    assert np.all(np.abs(without[:, 1]) > 0.5)  # the roll, on J2
    assert np.all(np.abs(error(tilt_deg=(0.8, 1.2))[:, 0]) > 2.0)  # wrong sign: twice as bad


def test_weak_and_wrong_joints_are_flagged():
    fa = ArmFit(arm="left", offset_joints=(5, 6), bias_fitted=False)
    fa.samples[:] = [0, 0, 0, 0, 400, 400, 20]
    fa.scale[4:] = [1.0, -0.9, 1.6]
    fa.slope[4:] = [0.010, 0.05, 0.05]
    fa.offset_std[4:6] = np.radians([0.2, 0.8])
    fa.offset[5] = np.radians(15.0)
    fa.judge()
    assert fa.notes[0] == ["no sweep"]
    assert any("weak" in n for n in fa.notes[4])
    assert any("against gravity" in n for n in fa.notes[5])
    assert any("uncertain" in n for n in fa.notes[5]) and any("bound" in n for n in fa.notes[5])
    assert any("only 20 samples" in n for n in fa.notes[6])
    assert any("scale 1.60" in n for n in fa.notes[6])


def test_report_hardware_offsets_and_plot(noisy, tmp_path):
    _, fits, _ = noisy
    lines = report_lines(fits)
    j4 = f"{np.degrees(fits['left'].offset[3]):+6.2f}"
    assert any(line.startswith("left  J4") and j4 in line for line in lines)
    assert any("no sweep" in line for line in lines)
    hardware = {
        "left_arm_direction": [-1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
        "left_arm_offset": [0.0] * 8 + [-0.967],
    }
    rows = hardware_offsets(fits, hardware)
    assert set(rows) == {"left"}  # no right_arm_* given
    expect = np.array(hardware["left_arm_direction"][:7]) * fits["left"].offset
    np.testing.assert_allclose(rows["left"]["change"], expect)
    np.testing.assert_allclose(rows["left"]["new"][:7], expect, atol=1e-6)
    assert rows["left"]["new"][7:] == [0.0, -0.967]  # gripper and camera untouched
    png = plot(fits, tmp_path / "fit.png")
    assert png.stat().st_size > 10_000
    json.dumps({arm: f.to_dict() for arm, f in fits.items()})


def test_planned_slopes_show_the_weak_wrist(model):
    from g7_openarm_optitrack.sweep import load_spec

    spec = load_spec(REPO / "joint_sweep.toml")
    slopes = planned_slopes(make_plan(spec, *allowed_range()), model)
    assert np.all(slopes[[0, 1, 2, 3, 7, 8, 9, 10]] > 0.02)  # J1-J4
    assert np.all(slopes[[4, 5, 6, 11, 12, 13]] > 0.008)  # the wrist, with the holds
    no_hold = make_plan(spec.replace(hold={}), *allowed_range())
    assert planned_slopes(no_hold, model)[4] < 0.002  # J5 at the base: hardly any gravity


def test_csv_round_trip_and_analyze_script(model, noisy, tmp_path, capsys):
    rec, _, _ = noisy
    path = tmp_path / "2026-01-01_00-00-00-sweep.csv"
    torque_log.write(path, rec)
    back = torque_log.load(path)
    np.testing.assert_allclose(back.q, rec.q, atol=1e-6)
    np.testing.assert_allclose(back.tau, rec.tau, atol=1e-4)
    np.testing.assert_allclose(back.quat, rec.quat, atol=1e-6)
    with pytest.raises(ValueError, match="not a joint sweep"):
        bad = tmp_path / "bad.csv"
        bad.write_text("a,b\n1,2\n")
        torque_log.load(bad)

    script_path = REPO / "scripts" / "joint_sweep.py"
    module_spec = importlib.util.spec_from_file_location("joint_sweep_script", script_path)
    script = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(script)
    args = Namespace(offset_joints=(1, 2, 3, 4), bias=False, torque="est", fit_hz=25.0, tilt=None)
    fits = script.analyze([path], args)
    out = capsys.readouterr().out
    assert "J1 of both arms" in out and "left_arm_offset" in out
    np.testing.assert_allclose(np.degrees(fits["right"].offset[:4]), OFFSET_DEG[7:11], atol=0.3)
    report = json.loads(path.with_suffix(".gravity.json").read_text())
    assert report["arms"]["left"]["offset_deg"][3] == pytest.approx(-6.0, abs=0.3)
    for row in report["hardware_offsets"].values():  # from this repo's config.toml
        old, change, new = (
            np.array(row[k][:7]) for k in ("old", "direction_times_offset_rad", "new")
        )
        np.testing.assert_allclose(new, old + change, atol=1e-6)
    assert path.with_suffix(".gravity.png").exists()
    assert "LEVEL" in out and report["base_tilt"]["source"] == "assumed level"

    args.tilt = [0.0, 1.5]  # as argparse gives it
    tilted = script.analyze([path], args)
    assert "from --tilt: roll +0.00, pitch +1.50" in capsys.readouterr().out
    report = json.loads(path.with_suffix(".gravity.json").read_text())
    assert report["base_tilt"] == {"source": "--tilt", "roll_deg": 0.0, "pitch_deg": 1.5}
    shift = np.degrees(tilted["left"].offset[0] - fits["left"].offset[0])
    assert shift == pytest.approx(1.5, abs=0.2)  # J1 turns about -y


def test_tilt_is_refused_before_anything_moves(capsys):
    script_path = REPO / "scripts" / "joint_sweep.py"
    module_spec = importlib.util.spec_from_file_location("joint_sweep_script", script_path)
    script = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(script)
    with pytest.raises(SystemExit, match="simulated base"):
        script.main(["run", "--sim", "--tilt", "0.8", "-1.2"])
    with pytest.raises(SystemExit):
        script.main(["analyze", "--tilt", "0", "80"])
    assert "at most 10" in capsys.readouterr().err
