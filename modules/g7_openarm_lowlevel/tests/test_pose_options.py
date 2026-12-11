"""The `pose` move speed a launcher may pass to the lowlevel (scripts/joint_sweep.py)."""

import math

import pytest

from g7_openarm_lowlevel.config import MAX_POSE_SPEED, config
from g7_openarm_lowlevel.lowlevel_node import pose_speed_or_default


def test_default_is_the_configured_speed():
    assert pose_speed_or_default(None) == config.pose_max_speed


def test_a_speed_up_to_the_maximum_is_used():
    assert pose_speed_or_default(0.1) == 0.1
    assert pose_speed_or_default(MAX_POSE_SPEED) == MAX_POSE_SPEED


@pytest.mark.parametrize("bad", [0.0, -0.1, MAX_POSE_SPEED + 0.01, math.nan, math.inf])
def test_other_speeds_are_refused(bad):
    with pytest.raises(ValueError, match="pose speed"):
        pose_speed_or_default(bad)
