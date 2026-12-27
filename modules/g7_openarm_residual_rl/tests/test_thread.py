"""The nut goes onto the thread where the threads' starts meet, at the angle the setup says."""

import numpy as np
import pytest

from g7_openarm_residual_rl.env import Episodes


def test_the_wrist_gets_past_the_meeting_angle_in_its_first_half(setup_of):
    for name in ("nut", "nut_dual"):
        setup = setup_of(name)
        stroke = next(m["turn"] for m in setup.moves if "turn" in m) - setup.start[5]
        for spin in setup.spin:
            to_go = np.mod(setup.shape.meets - (setup.start[5] - spin), 360.0)
            assert 15.0 < to_go < 0.65 * stroke


@pytest.mark.parametrize(("lean", "caught"), [(1.0, True), (5.0, False)])
def test_a_leaning_nut_rides_over_the_start(setup_of, folders, lean, caught):
    env = Episodes(setup_of("nut"), 1, folders)
    env.reset()
    world, turn = env.robots.robots[0].world, 100.0
    assert not world.mated
    world.d.qpos[world.nut_q] = [0.0, 0.0, world.shape.touch / 1e3, np.radians(lean), 0.0, 0.0]
    world.press = 2.0
    world.round = np.ceil(world._ahead(turn)) - 0.01  # the last look was just in front of it
    past = turn + 360.0 * (world.round + 0.02 - world._ahead(turn))
    world._start(past)
    assert (world.mated, world.press) == (caught, 2.0)
    # Not caught: it has to come up again, by what it had dropped since the last time.
    top = world.m.jnt_range[world.nut_joints["s"], 1] * 1e3
    assert caught or top < world.shape.touch - 0.9 * world.shape.climb
