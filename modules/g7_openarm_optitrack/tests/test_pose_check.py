from pathlib import Path

import numpy as np
import pytest

from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_optitrack.pose_check import check_poses, synthetic_fit

REPO = Path(__file__).resolve().parents[3]
HOME = np.array([-0.301, 0.0, 0.0, -2.268, 0.0, 0.0, -0.931] * 2)
CENTER = np.radians([-10.0, 12.0, 0.0, -115.0, 0.0, 0.0, -45.0] * 2)


@pytest.fixture(scope="module")
def kin() -> TcpKinematics:
    return TcpKinematics()


def test_shipped_poses_pass(kin):
    from g7_openarm_lowlevel.poses import load_poses

    report = check_poses(kin, load_poses(REPO / "optitrack_poses.toml"), HOME)
    assert report.ok, report.problems
    for arm in report.arms.values():
        assert arm.step_deg.min() >= 20.0 and arm.step_deg.max() <= 45.0
        assert arm.offset_m.max() <= 0.15
        assert arm.hand_eye == ""
    assert report.fit.ok


def test_one_axis_poses_are_refused(kin):
    # Only the wrist pitch (J7) changes: large steps, but all about one axis.
    poses = np.repeat(CENTER[None], 20, axis=0)
    for k in range(20):
        poses[k, [6, 13]] += np.radians(15.0 if k % 2 else -15.0)
    report = check_poses(kin, poses, HOME)
    assert not report.ok
    text = "\n".join(report.problems)
    assert "nearly one axis" in text
    assert "swing axis span" in text and "twist axis span" in text


def test_small_steps_are_refused(kin):
    poses = np.repeat(CENTER[None], 20, axis=0)
    poses[1::2, [4, 11]] += np.radians(5.0)  # 5 deg forearm twist back and forth
    text = "\n".join(check_poses(kin, poses, HOME).problems)
    assert "pose 1 -> 2 turns the TCP 5.0 deg, not 20-45" in text
    assert "moves no joint more than 5.0 deg" in text
    assert "the plan asks for" not in text


def test_pose_count_and_offset_rules(kin):
    poses = np.repeat(CENTER[None], 3, axis=0)
    poses[1, [0, 7]] += np.radians(30.0)  # whole arm forward: TCP far from initial_pos
    text = "\n".join(check_poses(kin, poses, HOME).problems)
    assert "3 poses, the plan asks for 20-24" in text
    assert "cm from initial_pos" in text


def test_synthetic_fit_needs_rotation(kin):
    poses = np.repeat(CENTER[None], 6, axis=0)
    fit = synthetic_fit(kin, poses)
    assert not fit.ok and "solve failed" in fit.text
