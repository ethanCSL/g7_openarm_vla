import numpy as np

from g7_openarm_optitrack.stream import MAX_GAP_S, _Series


def test_joint_series_interpolates_linearly():
    s = _Series(is_pose=False)
    s.append(1.0, np.array([0.0, 10.0]))
    s.append(1.01, np.array([1.0, 20.0]))
    assert np.allclose(s.at(1.0025), [0.25, 12.5])
    assert s.at(0.99) is None
    assert s.at(1.02) is None


def test_pose_series_takes_the_short_way_between_quaternions():
    s = _Series(is_pose=True)
    s.append(0.0, np.array([0, 0, 0, 1.0, 0, 0, 0]))
    s.append(0.01, np.array([1.0, 0, 0, -1.0, 0, 0, 0]))  # same rotation, flipped sign
    v = s.at(0.005)
    assert np.allclose(v[:3], [0.5, 0, 0])
    assert np.allclose(np.abs(v[3]), 1.0)


def test_series_does_not_bridge_a_dropout():
    s = _Series(is_pose=False)
    s.append(0.0, np.zeros(1))
    s.append(2 * MAX_GAP_S, np.ones(1))
    assert s.at(MAX_GAP_S) is None


def test_series_reports_untracked_frames():
    s = _Series(is_pose=True)
    assert not s.untracked()
    s.reject()
    assert s.untracked()
