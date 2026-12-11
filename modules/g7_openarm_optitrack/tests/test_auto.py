"""optitrack.py auto: per-arm offsets, the decision which arm keeps them, the report."""

from pathlib import Path

import numpy as np
import pytest

from g7_openarm_optitrack import auto, se3
from g7_openarm_optitrack.calibration import DEFAULT_OFFSET_JOINTS, Calibration, solve
from g7_openarm_optitrack.dataset import CsvLog, Sample
from g7_openarm_optitrack.kinematics import TcpKinematics

ARMS = ("left", "right")
LO = np.array([-60.0, 0.0, -20.0, -125.0, -75.0, -35.0, -75.0])
HI = np.array([100.0, 110.0, 50.0, -15.0, 75.0, 35.0, 75.0])
# Only the left arm is off; the right arm's offsets must be dropped.
TRUE_DEG = {"left": np.array([0, 0, 0, -6.0, 2.5, 0, 0.0]), "right": np.zeros(7)}


@pytest.fixture(scope="module")
def kin() -> TcpKinematics:
    return TcpKinematics()


def _samples(kin, n=40, seed=3, noise_mm=0.3, noise_deg=0.1):
    rng = np.random.default_rng(seed)
    X = se3.from_rotvec(np.array([0.1, -0.2, 1.4]), np.array([0.05, -0.02, -0.4]))
    Y = {
        "left": se3.from_rotvec(np.array([0.2, 0.0, 0.7]), np.array([0.01, 0.03, 0.06])),
        "right": se3.from_rotvec(np.array([-0.2, 0.1, -0.7]), np.array([0.0, -0.03, 0.07])),
    }
    world_base = se3.from_rotvec(np.array([0.0, 0.0, 0.5]), np.array([1.0, 0.3, 0.9]))
    q = {arm: np.radians(rng.uniform(LO, HI, (n, 7))) for arm in ARMS}
    out = []
    for i in range(n):
        mocap = {"base": se3.to_pose(world_base)}
        for arm in ARMS:
            F = kin.tcp(arm, q[arm][i] + np.radians(TRUE_DEG[arm]))
            noise = se3.from_rotvec(
                rng.normal(size=3) * np.radians(noise_deg), rng.normal(size=3) * noise_mm / 1000
            )
            mocap[arm] = se3.to_pose(world_base @ X @ F @ Y[arm] @ noise)
        out.append(Sample(t=float(i), q={arm: q[arm][i] for arm in ARMS}, mocap=mocap))
    return q, out


def test_solve_fits_each_arms_own_joints(kin):
    q, samples = _samples(kin)
    marker = {
        arm: np.stack(
            [se3.inv(se3.from_pose(s.mocap["base"])) @ se3.from_pose(s.mocap[arm]) for s in samples]
        )
        for arm in ARMS
    }
    screws = {arm: kin.screws(arm, q[arm]) for arm in ARMS}
    fk = {arm: screws[arm].fk for arm in ARMS}
    cal = solve(fk, marker, screws, {"left": DEFAULT_OFFSET_JOINTS, "right": ()}, q=q)
    assert cal.joints_of("left") == DEFAULT_OFFSET_JOINTS
    assert cal.joints_of("right") == ()
    assert np.allclose(cal.offsets("right"), 0.0)
    assert np.allclose(np.degrees(cal.offsets("left")), TRUE_DEG["left"], atol=0.3)
    assert np.isfinite(cal.offset_std["left"][3]) and np.all(np.isnan(cal.offset_std["right"]))
    assert cal.stats["left"].rms_mm < 1.0 and cal.stats["right"].rms_mm < 1.0
    assert any("right: none" in line for line in cal.offset_lines())


def test_auto_keeps_offsets_only_for_the_arm_they_help(kin, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, samples = _samples(kin)
    path = tmp_path / "2026-12-11_10-00-00-static.csv"
    log = CsvLog(path)
    for s in samples:
        log.write(s)
    log.close()
    fit = auto.fit_and_decide(path, kin, print)
    assert fit.kept == {"left": True, "right": False}
    by_joint = {(r["arm"], r["joint"]): r for r in fit.recommendations}
    assert by_joint[("left", 4)]["status"] == "correct"
    assert by_joint[("left", 4)]["offset_deg"] == pytest.approx(-6.0, abs=0.3)
    assert by_joint[("left", 5)]["status"] == "correct"
    assert by_joint[("left", 2)]["status"] == "fine"
    assert not any(r["arm"] == "right" for r in fit.recommendations)

    (tmp_path / "logs" / "optitrack").mkdir(parents=True)
    monkeypatch.setattr(auto, "DEFAULT_CALIBRATION", tmp_path / "logs/optitrack/calibration.json")
    final = auto.save_fit(fit, path, {"base": "base_link"}, {"sim": True})
    loaded = Calibration.load(final)
    assert loaded.report["offsets_kept"] == {"left": True, "right": False}
    assert Path(loaded.report["baseline_calibration"]).exists()
    assert auto.load_baseline(loaded) is not None
    assert (tmp_path / "logs/optitrack/calibration.json").exists()

    # Thor's left J4 direction is -1: a -6 deg correction raises the offset by 0.1047 rad.
    monkeypatch.setattr(
        auto,
        "hardware_offsets",
        lambda: {
            "left": {"offset": [0.0] * 9, "direction": [-1.0] * 9},
            "right": {"offset": [], "direction": []},
        },
    )
    text = "\n".join(auto.correction_lines(fit.recommendations, fit.kept))
    assert "left J4: -6.0 deg" in text and "CORRECT" in text
    assert "left_arm_offset[3]" in text and "now +0.0000 rad -> +0.104" in text
    assert "(= now + 0.104" in text and "left_arm_direction[3] is -1" in text
    assert " or " not in text.split("left_arm_offset[3]")[1].splitlines()[0]
    assert "right: none" in text


class FakeStreams:
    def __init__(self, rows):
        self.rows = rows

    def snapshot(self):
        return self.rows


def test_all_tracked_names_what_is_missing():
    streams = FakeStreams(
        [("rt/lowstate", 0.01, False), ("base_link", 0.01, False), ("openarm_left", 0.02, True),
         ("openarm_right", None, False)]
    )
    ok, why = auto.all_tracked(streams)
    assert not ok and "openarm_left untracked" in why and "openarm_right not heard" in why
    assert auto.all_tracked(streams, ("rt/lowstate", "base_link")) == (True, "")


def test_report_lists_skipped_poses_and_settling_joints():
    records = [
        auto.PoseRecord(1, "captured", "captured pose #1", [0.0] * 14),
        auto.PoseRecord(2, "skipped", "markers: openarm_left untracked", None),
        auto.PoseRecord(3, "captured", "captured pose #2", [0.0, -3.5] + [0.0] * 12),
    ]
    text = auto.report_text(None, records, None, ["base_link stalled 1x"], {"x": "y"})
    assert "2 of 3 captured" in text
    assert "skipped pose 2: markers: openarm_left untracked" in text
    assert "left J2" in text and "base_link stalled" in text
    assert "NOT a correction" in text and "(pose 3)" in text


def test_report_of_a_stopped_run_says_why_and_that_there_is_no_fit():
    records = [
        auto.PoseRecord(1, "captured", "captured pose #1", [0.0] * 14),
        auto.PoseRecord(2, "captured", "captured pose #2", [0.0, 0.0, 33.1] + [0.0] * 11),
    ]
    text = auto.report_text(
        None, records, None, [], {}, planned=50, stopped="stopped by the operator"
    )
    assert "STOPPED: stopped by the operator" in text
    assert "2 of 50 captured (reached pose 2 of 50)" in text
    assert "NO corrections" in text
    assert "pose 2: left J3 +33.1" in text


def test_dynamic_view_draws_both_errors_and_the_corrections(kin, tmp_path):
    import matplotlib

    matplotlib.use("Agg", force=True)
    from g7_openarm_optitrack.live import DynamicView, corrections_text
    from g7_openarm_optitrack.session import DynamicSession

    q, samples = _samples(kin, n=12)
    marker = {
        arm: np.stack(
            [se3.inv(se3.from_pose(s.mocap["base"])) @ se3.from_pose(s.mocap[arm]) for s in samples]
        )
        for arm in ARMS
    }
    screws = {arm: kin.screws(arm, q[arm]) for arm in ARMS}
    fk = {arm: screws[arm].fk for arm in ARMS}
    cal = solve(fk, marker, screws, {"left": DEFAULT_OFFSET_JOINTS, "right": ()}, q=q)
    cal.report = {
        "offsets_kept": {"left": True, "right": False},
        "recommendations": [
            {"arm": "left", "joint": 4, "offset_deg": -6.0, "std_deg": 0.1, "status": "correct"}
        ],
    }
    baseline = solve(fk, marker, q=q)
    log = CsvLog(tmp_path / "x-dynamic.csv")
    session = DynamicSession(kin, ARMS, log, cal, 10.0, baseline=baseline)
    for s in samples:
        session.on_sample(s)
    log.close()
    rms = session.running_rms()
    assert rms["left"][0] == len(samples)
    assert rms["left"][1] < 1.0 < rms["left"][2]  # the corrections help the left arm

    class Streams:
        def status_line(self):
            return "rt/lowstate: 100 Hz"

    view = DynamicView(session, Streams(), status=lambda: "check pose 1/3: moving")
    view._update(0)
    assert "check pose 1/3" in view.title.get_text()
    assert "without corrections" in view.title.get_text()
    assert "left J4 -6.0 deg CORRECT" in corrections_text(cal)
    assert "no offsets for: right" in corrections_text(cal)
