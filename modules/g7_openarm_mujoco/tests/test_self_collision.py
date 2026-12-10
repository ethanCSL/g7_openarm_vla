import numpy as np
import pytest

from g7_openarm_mujoco.self_collision import REQUIRED, SelfCollision, _pair_group

MIRROR = np.array([1, 1, -1, 1, -1, -1, 1.0])
HOME = np.array([-0.301, 0.0, 0.0, -2.268, 0.0, 0.0, -0.931])


def both(left_deg):
    left = np.radians(left_deg)
    return np.concatenate([left, MIRROR * left])


@pytest.fixture(scope="module")
def sc() -> SelfCollision:
    return SelfCollision()


@pytest.mark.parametrize(
    ("a", "b", "group"),
    [
        ("L_link7", "R_link3", "left-right arm"),
        ("L_link8_L", "chest_link", "forearm/hand-body"),
        ("R_link4", "HEAD_yaw_link", "forearm/hand-body"),
        ("L_link3", "chest_link", "upper arm-body"),
        ("L_link1", "chest_link", None),  # mounted there
        ("L_link3", "L_link6", "arm-itself"),
        ("L_link3", "L_link5", None),  # the elbow: always close
        ("chest_link", "HEAD_yaw_link", None),
    ],
)
def test_pair_groups(a, b, group):
    assert _pair_group(a, b) == group
    assert _pair_group(b, a) == group


def test_initial_pos_is_clear(sc):
    clearances = sc.clearances(np.concatenate([HOME, HOME * MIRROR]))
    assert set(clearances) == set(REQUIRED)
    assert all(c.ok for c in clearances.values())


def test_hands_in_the_base_collide(sc):
    c = sc.clearances(np.zeros(14))["forearm/hand-body"]
    assert c.distance < 0 and not c.ok
    assert "AMR_base_link" in c.bodies


def test_forearms_folded_into_each_other_collide(sc):
    c = sc.clearances(both([90, 0, 90, -90, 0, 0, 0]))["left-right arm"]
    assert c.distance < 0 and not c.ok


def test_path_finds_the_collision_between_two_clear_poses(sc):
    clear = both([90, 0, -60, -90, 0, 0, 0])
    assert all(c.ok for c in sc.clearances(clear).values())
    crossed = both([90, 0, 60, -90, 0, 0, 0])
    worst = sc.path_clearances(clear, crossed)
    assert worst["left-right arm"].distance <= sc.clearances(crossed)["left-right arm"].distance


def test_wrong_joint_count_is_refused(sc):
    with pytest.raises(ValueError, match="14 arm joint"):
        sc.clearances(np.zeros(7))
