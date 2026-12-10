"""Joint zero offsets: M = X @ F(q_measured + d) @ Y, and the still-sample selection."""

import json

import numpy as np
import pytest

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.calibration import (
    DEFAULT_OFFSET_JOINTS,
    Calibration,
    coverage_warnings,
    cross_validate,
    solve,
)
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_optitrack.session import runs, still_samples

ARMS = ("left", "right")
# A wide pose range, inside the lowlevel's allowed range (degrees, J1..J7).
WIDE_LO = np.array([-30.0, 5.0, -14.0, -125.0, -60.0, -30.0, -60.0])
WIDE_HI = np.array([60.0, 65.0, 44.0, -35.0, 60.0, 30.0, 60.0])
TRUE_OFFSETS_DEG = {
    "left": np.array([0.0, 2.0, -3.3, -6.8, 5.9, 2.2, 0.0]),
    "right": np.array([0.0, 1.7, -0.3, 1.7, 4.4, 3.8, 0.0]),
}


@pytest.fixture(scope="module")
def kin() -> TcpKinematics:
    return TcpKinematics()


def transform(rng, max_angle: float, max_offset: float) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    return se3.from_rotvec(axis * rng.uniform(0, max_angle), rng.uniform(-1, 1, 3) * max_offset)


def noisy(rng, T: np.ndarray, pos_std: float, rot_std: float) -> np.ndarray:
    out = T.copy()
    for i in range(len(T)):
        out[i] = T[i] @ se3.from_rotvec(rng.normal(size=3) * rot_std, rng.normal(size=3) * pos_std)
    return out


def synthetic(kin, n: int, seed: int, noise_mm: float, noise_deg: float, lo=WIDE_LO, hi=WIDE_HI):
    """Recorded angles q; the markers follow the true angles q + offsets."""
    rng = np.random.default_rng(seed)
    X = transform(rng, np.pi, 0.4)
    Y = {arm: transform(rng, np.pi, 0.08) for arm in ARMS}
    q = {arm: np.radians(rng.uniform(lo, hi, (n, 7))) for arm in ARMS}
    marker = {
        arm: noisy(
            rng,
            X @ kin.tcp(arm, q[arm] + np.radians(TRUE_OFFSETS_DEG[arm])) @ Y[arm],
            noise_mm / 1000.0,
            np.radians(noise_deg),
        )
        for arm in ARMS
    }
    screws = {arm: kin.screws(arm, q[arm]) for arm in ARMS}
    fk = {arm: screws[arm].fk for arm in ARMS}
    return X, Y, q, fk, marker, screws


def test_screws_turn_the_tcp_exactly(kin):
    rng = np.random.default_rng(3)
    q = np.radians(rng.uniform(WIDE_LO, WIDE_HI, (20, 7)))
    d = np.radians([3.0, -7.0, 5.0, 9.0, -4.0, 6.0, -8.0])
    for arm in ARMS:
        screws = kin.screws(arm, q)
        assert np.allclose(screws.fk, kin.tcp(arm, q), atol=1e-12)
        assert np.allclose(screws.turned(d), kin.tcp(arm, q + d), atol=1e-12)
        assert np.allclose(np.linalg.norm(screws.axis, axis=-1), 1.0)


def test_recovers_joint_offsets_from_noisy_poses(kin):
    """30 wide poses, 0.5 mm / 0.2 deg noise: offsets back within 0.3 deg."""
    X, Y, q, fk, marker, screws = synthetic(kin, 30, seed=11, noise_mm=0.5, noise_deg=0.2)
    cal = solve(fk, marker, screws, DEFAULT_OFFSET_JOINTS, q=q)
    assert cal.offset_joints == DEFAULT_OFFSET_JOINTS
    for arm in ARMS:
        found = np.degrees(cal.offsets(arm))
        error = found - TRUE_OFFSETS_DEG[arm]
        assert np.abs(error).max() < 0.3, (arm, found.round(2))
        assert found[0] == 0.0 and found[6] == 0.0  # J1 and J7 are not fitted
        std = np.degrees(cal.offset_std[arm][1:6])
        assert np.all(std > 0.0) and np.all(std < 0.3)
        assert np.isnan(cal.offset_std[arm][0]) and np.isnan(cal.offset_std[arm][6])
        assert np.linalg.norm(cal.marker_in_tcp[arm][:3, 3] - Y[arm][:3, 3]) < 0.003
    assert np.linalg.norm(cal.base_link_in_base_marker[:3, 3] - X[:3, 3]) < 0.003
    assert not cal.offset_fit["warnings"], cal.offset_fit["warnings"]


def test_offset_sign_convention(kin):
    """The markers follow F(q_measured + d): the fit must report +d, not -d."""
    *_, q, fk, marker, screws = synthetic(kin, 25, seed=5, noise_mm=0.0, noise_deg=0.0)
    cal = solve(fk, marker, screws, DEFAULT_OFFSET_JOINTS, q=q)
    for arm in ARMS:
        assert np.allclose(np.degrees(cal.offsets(arm)), TRUE_OFFSETS_DEG[arm], atol=0.01)
        # model_q is what the kinematics is evaluated at: recorded angle + offset.
        assert np.allclose(cal.model_q(arm, q[arm]) - q[arm], cal.offsets(arm))


def test_without_the_option_offsets_stay_zero(kin):
    *_, q, fk, marker, _ = synthetic(kin, 20, seed=2, noise_mm=0.0, noise_deg=0.0)
    cal = solve(fk, marker, q=q)
    assert cal.offset_joints == ()
    assert not cal.joint_offsets
    assert np.all(cal.offsets("left") == 0.0)
    assert cal.stats["left"].rms_mm > 1.0  # the unmodelled offsets stay in the residual


def test_narrow_poses_warn(kin):
    lo = np.array([-15.0, 9.0, -2.0, -115.0, -40.0, -23.0, -68.0])
    hi = np.array([0.0, 28.0, 2.0, -108.0, 16.0, 17.0, -20.0])
    *_, q, fk, marker, screws = synthetic(
        kin, 20, seed=4, noise_mm=0.5, noise_deg=0.2, lo=lo, hi=hi
    )
    cal = solve(fk, marker, screws, DEFAULT_OFFSET_JOINTS, q=q)
    text = "\n".join(cal.offset_fit["warnings"])
    assert "left J3 varies only" in text and "right J4 varies only" in text
    assert "uncertain" in text or "ill-conditioned" in text
    assert coverage_warnings({"left": np.radians(np.array([lo, hi]))}, (5,)) == []


def test_file_round_trip_with_offsets(kin, tmp_path):
    *_, q, fk, marker, screws = synthetic(kin, 20, seed=6, noise_mm=0.3, noise_deg=0.1)
    cal = solve(fk, marker, screws, (2, 4), q=q)
    path = tmp_path / "calibration.json"
    cal.save(path)
    data = json.loads(path.read_text())
    assert data["joint_offsets_estimated"] == [2, 4]
    assert "q_measured + joint_offsets" in data["joint_offsets_convention"]
    assert len(data["joint_offsets_deg"]["left"]) == 7
    assert data["joint_offsets_deg"]["left"][2] == 0.0  # J3 not fitted
    assert data["joint_offsets_std_deg"]["left"][0] is None
    assert len(data["joint_range_deg"]["right"]["min"]) == 7
    loaded = Calibration.load(path)
    for arm in ARMS:
        assert np.allclose(loaded.offsets(arm), cal.offsets(arm), atol=1e-6)
        assert np.allclose(loaded.joint_range[arm], cal.joint_range[arm], atol=1e-3)
    assert loaded.offset_joints == (2, 4)


def test_old_calibration_file_loads_with_zero_offsets(kin, tmp_path):
    *_, fk, marker, _ = synthetic(kin, 12, seed=8, noise_mm=0.0, noise_deg=0.0)
    path = tmp_path / "old.json"
    solve(fk, marker).save(path)
    data = json.loads(path.read_text())
    for key in [k for k in data if k.startswith(("joint_", "validation"))]:
        del data[key]  # the format before joint offsets
    path.write_text(json.dumps(data))
    cal = Calibration.load(path)
    assert cal.offset_joints == () and not cal.joint_range
    assert np.all(cal.offsets("right") == 0.0)
    assert cal.outside_range("left", np.zeros((3, 7))) is None


def test_outside_range():
    cal = Calibration(np.eye(4), {"left": np.eye(4)})
    cal.joint_range = {"left": np.radians([[0.0] * 7, [10.0] * 7])}
    q = np.radians([[5.0] * 7, [10.5] * 7, [-2.0] + [5.0] * 6])
    out = cal.outside_range("left", q)
    assert out.any(axis=1).tolist() == [False, False, True]  # 0.5 deg over is tolerated


def test_validation_prefers_the_offsets(kin):
    *_, fk, marker, screws = synthetic(kin, 24, seed=9, noise_mm=0.5, noise_deg=0.2)
    v = cross_validate(fk, marker, np.arange(24), screws, DEFAULT_OFFSET_JOINTS)
    assert v["scheme"].startswith("leave one group out")
    for arm in ARMS:
        assert v["with_offsets"][arm]["rms_mm"] < 2.0
        assert v["without_offsets"][arm]["rms_mm"] > 3.0 * v["with_offsets"][arm]["rms_mm"]
        assert max(v["with_offsets"][arm]["offset_jackknife_std_deg"].values()) < 0.3


def test_dynamic_and_evaluate_apply_the_offsets(kin, tmp_path, capsys):
    """Markers that follow q + offsets: no error once the calibration's offsets
    are applied, in the live dynamic session and in plots.evaluate alike."""
    from g7_openarm_optitrack.dataset import CsvLog, Sample, load
    from g7_openarm_optitrack.plots import evaluate
    from g7_openarm_optitrack.session import DynamicSession

    rng = np.random.default_rng(12)
    X = transform(rng, 1.0, 0.3)
    Y = {arm: transform(rng, 1.0, 0.05) for arm in ARMS}
    cal = Calibration(X, Y)
    cal.joint_offsets = {arm: np.radians(TRUE_OFFSETS_DEG[arm]) for arm in ARMS}
    cal.offset_joints = DEFAULT_OFFSET_JOINTS
    cal.joint_range = {arm: np.radians(np.stack([WIDE_LO, WIDE_HI])) for arm in ARMS}
    base = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])
    log = CsvLog(tmp_path / "x-dynamic.csv")
    session = DynamicSession(kin, ARMS, log, cal, 10.0)
    for t in (0.0, 0.01):
        q = {arm: np.radians(rng.uniform(WIDE_LO, WIDE_HI)) for arm in ARMS}
        mocap = {"base": base}
        for arm in ARMS:
            true_tcp = kin.tcp(arm, q[arm] + np.radians(TRUE_OFFSETS_DEG[arm]))
            mocap[arm] = se3.to_pose(se3.from_pose(base) @ X @ true_tcp @ Y[arm])
        session.on_sample(Sample(t=t, q=q, mocap=mocap))
        point = session.points()[-1]
        assert max(point.pos_mm.values()) < 1e-6 and max(point.rot_deg.values()) < 1e-5
    log.close()
    errors = evaluate(load(log.path), cal, kin)
    assert all(e.pos_mm.max() < 1e-3 for e in errors.values())
    assert "all samples inside the calibrated joint range" in capsys.readouterr().out
    # Without the offsets the same samples are off by millimetres.
    plain = Calibration(X, Y)
    errors = evaluate(load(log.path), plain, kin)
    assert all(e.pos_mm.max() > 1.0 for e in errors.values())


def test_still_samples_and_runs():
    hz = 100.0
    t = np.arange(0.0, 6.0, 1.0 / hz)
    rng = np.random.default_rng(1)
    q = np.zeros((len(t), 7))
    moving = (t >= 2.0) & (t < 4.0)
    q[moving, 1] = np.radians(20.0) * (t[moving] - 2.0)  # J2 turns at 20 deg/s
    q[t >= 4.0, 1] = np.radians(40.0)
    q += np.radians(0.02) * rng.normal(size=q.shape)  # encoder noise, well under 0.3 deg
    marker = np.repeat(np.eye(4)[None], len(t), axis=0)
    marker[:, :3, 3] = 0.0003 * rng.normal(size=(len(t), 3))  # 0.3 mm OptiTrack noise
    still = still_samples(t, {"left": q}, {"left": marker})
    assert not still[:25].any()  # fewer than 60 % of a 0.5 s window (30 samples) yet
    assert still[31:200].all() and not still[205:400].any()
    assert still[460:].all()  # 0.5 s after the motion stopped
    labels = runs(still)
    assert labels[100] == 0 and labels[500] == 1 and labels[300] == -1
    # A non-finite sample breaks the windows it is in.
    q[100, 0] = np.nan
    still = still_samples(t, {"left": q}, {"left": marker})
    assert not still[100:150].any() and still[160:200].all()
