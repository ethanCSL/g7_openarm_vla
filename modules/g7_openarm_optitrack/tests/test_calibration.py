import numpy as np
import pytest

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.calibration import (
    Calibration,
    CalibrationError,
    solve,
    tcp_errors,
)
from g7_openarm_optitrack.dataset import COLUMNS, CsvLog, Sample, load
from g7_openarm_optitrack.kinematics import TcpKinematics

RNG = np.random.default_rng(7)


def random_transform(max_angle: float, max_offset: float) -> np.ndarray:
    axis = RNG.normal(size=3)
    axis /= np.linalg.norm(axis)
    return se3.from_rotvec(axis * RNG.uniform(0, max_angle), RNG.uniform(-1, 1, 3) * max_offset)


def noisy(T: np.ndarray, pos_std: float, rot_std: float) -> np.ndarray:
    out = T.copy()
    for i in range(len(T)):
        out[i] = T[i] @ se3.from_rotvec(RNG.normal(size=3) * rot_std, RNG.normal(size=3) * pos_std)
    return out


@pytest.fixture(scope="module")
def kin() -> TcpKinematics:
    return TcpKinematics()


def synthetic(kin: TcpKinematics, n: int, q_range: float = 0.7):
    X = random_transform(np.pi, 0.4)
    Y = {arm: random_transform(np.pi, 0.08) for arm in ("left", "right")}
    q = {arm: RNG.uniform(-q_range, q_range, (n, 7)) for arm in Y}
    fk = {arm: kin.tcp(arm, q[arm]) for arm in Y}
    marker = {arm: X @ fk[arm] @ Y[arm] for arm in Y}
    return X, Y, q, fk, marker


def assert_close(A: np.ndarray, B: np.ndarray, mm: float, deg: float) -> None:
    assert np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1000.0 < mm
    assert se3.angle_deg(A[:3, :3].T @ B[:3, :3]) < deg


def test_se3_round_trip():
    T = np.stack([random_transform(np.pi, 1.0) for _ in range(5)])
    assert np.allclose(se3.from_pose(se3.to_pose(T)), T)
    assert np.allclose(se3.inv(T) @ T, np.eye(4), atol=1e-12)


def test_fk_batch_matches_single(kin):
    q = RNG.uniform(-0.5, 0.5, (3, 7))
    batch = kin.tcp("left", q)
    assert np.allclose(batch[1], kin.tcp("left", q[1]))
    assert not np.allclose(batch[0], batch[1])


def test_recovers_mounting_from_exact_data(kin):
    X, Y, _, fk, marker = synthetic(kin, 12)
    cal = solve(fk, marker)
    assert_close(cal.base_link_in_base_marker, X, mm=0.01, deg=0.001)
    for arm in Y:
        assert_close(cal.marker_in_tcp[arm], Y[arm], mm=0.01, deg=0.001)
        assert cal.stats[arm].max_mm < 0.01


def test_recovers_mounting_from_noisy_data(kin):
    X, Y, _, fk, marker = synthetic(kin, 25)
    marker = {arm: noisy(m, 0.0003, np.radians(0.1)) for arm, m in marker.items()}
    cal = solve(fk, marker)
    assert_close(cal.base_link_in_base_marker, X, mm=1.5, deg=0.3)
    for arm in Y:
        assert_close(cal.marker_in_tcp[arm], Y[arm], mm=1.5, deg=0.3)
        assert cal.stats[arm].rms_mm < 1.0


def test_residual_shows_a_joint_offset(kin):
    """An encoder offset the FK does not know about must stay in the residual."""
    X, Y, q, _, _ = synthetic(kin, 30)
    true_q = {arm: v.copy() for arm, v in q.items()}
    true_q["left"][:, 1] += np.radians(2.0)
    marker = {arm: X @ kin.tcp(arm, true_q[arm]) @ Y[arm] for arm in Y}
    fk = {arm: kin.tcp(arm, q[arm]) for arm in Y}
    cal = solve(fk, marker)
    # The shared base frame spreads the left arm's error into the right arm...
    assert cal.stats["left"].rms_mm > cal.stats["right"].rms_mm > 1.0
    # ...but fitted alone, the clean right arm has no residual and the left keeps it.
    assert cal.alone["right"].rms_mm < 0.1
    assert cal.alone["left"].rms_mm > 1.0


def test_rejects_poses_without_rotation(kin):
    *_, fk, marker = synthetic(kin, 8, q_range=0.01)
    with pytest.raises(CalibrationError):
        solve(fk, marker)


def test_rejects_too_few_samples(kin):
    _, _, _, fk, marker = synthetic(kin, 3)
    with pytest.raises(CalibrationError):
        solve(fk, marker)


def test_calibration_file_round_trip(kin, tmp_path):
    *_, fk, marker = synthetic(kin, 10)
    cal = solve(fk, marker)
    path = tmp_path / "calibration.json"
    cal.save(path)
    loaded = Calibration.load(path)
    assert_close(loaded.base_link_in_base_marker, cal.base_link_in_base_marker, 0.01, 0.001)
    err = tcp_errors(loaded, "left", fk["left"], marker["left"])
    assert err.pos_mm.max() < 0.01


def test_csv_round_trip(tmp_path):
    path = tmp_path / "x-static.csv"
    log = CsvLog(path)
    pose = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])
    sample = Sample(t=12.5, q={"left": np.arange(7) * 0.1}, mocap={"base": pose, "left": pose})
    log.write(sample)
    log.close()
    rec = load(path)
    assert path.read_text().splitlines()[0].split(",") == COLUMNS
    assert rec.kind == "static"
    assert rec.arms() == ("left",)
    assert np.allclose(rec.q["left"][0], np.arange(7) * 0.1)
    assert np.isnan(rec.q["right"]).all()
