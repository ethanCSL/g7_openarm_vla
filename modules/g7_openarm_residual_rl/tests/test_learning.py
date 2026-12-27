"""Networks, episodes and the numbers of the comparison."""

import numpy as np
import pytest

from g7_openarm_residual_rl import evaluate
from g7_openarm_residual_rl.base import ScriptedBase
from g7_openarm_residual_rl.observe import push_of

torch = pytest.importorskip("torch")
from g7_openarm_residual_rl import network  # noqa: E402


def test_a_new_actor_corrects_nothing_and_numpy_says_what_torch_says(tmp_path):
    rng = np.random.default_rng(0)
    actor = network.Actor(20, (32, 32), -0.7)
    seen = rng.normal(size=(50, 20)).astype(np.float32) * 3 + 1
    assert np.all(actor.brain()(seen) == 0.0)
    actor.scale.learn(torch.as_tensor(seen))
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(0.1 * torch.randn_like(p))
    want = actor(torch.as_tensor(seen)).detach().numpy()
    np.testing.assert_allclose(actor.brain()(seen), want, atol=1e-5)
    network.save(tmp_path / "a.pt", actor, {"setup": "peg"})
    again, about, _ = network.load(tmp_path / "a.pt")
    np.testing.assert_allclose(again.brain()(seen), want, atol=1e-5)
    assert about["setup"] == "peg"


def test_statistics():
    low, high = evaluate.wilson(15, 30)
    assert low == pytest.approx(0.331, abs=2e-3)
    assert high == pytest.approx(0.669, abs=2e-3)
    assert evaluate.paired([True] * 10, [True] * 10) == 1.0
    assert evaluate.paired([False] * 6, [True] * 6) == pytest.approx(2 / 2**6)


def test_the_push_is_found_again():
    rng = np.random.default_rng(1)
    J = rng.normal(size=(1, 6, 7)) * 0.4
    axis, hand, part = (np.eye(4)[None].copy() for _ in range(3))
    part[0, :3, 3] = [0.0, 0.0, 0.05]
    load = np.array([4.0, -3.0, 15.0, 0.3, -0.2, 0.1])  # x, y, z, moments, at the part
    at_hand = np.r_[load[:3], load[3:] + np.cross(part[0, :3, 3], load[:3])]
    push = push_of(J, (J[0].T @ at_hand)[None], axis, hand, part)[0]
    np.testing.assert_allclose(push, load[[2, 0, 1, 3, 4, 5]], rtol=0.15, atol=0.8)


@pytest.mark.parametrize("name", ["peg", "nut", "nut_dual"])
def test_an_episode_is_the_same_twice(setup_of, folders, name):
    from g7_openarm_residual_rl.env import Episodes

    env = Episodes(setup_of(name, goal={"seconds": 1.0}), 2, folders, seed=3)
    ends = []
    for _ in range(2):
        env.robots.rng = np.random.default_rng(0)
        env.base.rng = env.rng = np.random.default_rng(0)
        env.queue = env.reach.draws(2, 5, 0.5)
        seen, _ = env.reset()
        assert seen.shape == (2, env.observer.width) and np.all(np.isfinite(seen))
        while env.live.any():
            step = env.step(np.zeros((2, 6)))
        ends.append(sorted((d["seed"], *d["peak"]) for d in step.finished))
    np.testing.assert_allclose(ends[0], ends[1], rtol=1e-6)


def test_the_policy_waits_for_a_part_that_is_behind_but_not_for_one_ahead(setup_of):
    setup = setup_of("peg")
    base = ScriptedBase(setup, 2, np.random.default_rng(0), 100.0)
    for i in range(2):
        base.reset(i, setup.start)
    last = np.zeros(2)
    for _ in range(900):
        # One part is stuck on the face of the hole, the other one is 6 mm in from the start.
        measured = np.zeros((2, 6))
        measured[1, 0] = 6.0
        out, _ = base.targets(measured, np.ones(2, dtype=bool), 0.01)
        last = out[:, 0]
    assert last[0] < 7.0  # 5 mm and what its aim wanders
    assert 9.0 < last[1] < 13.0


def test_the_open_hand_closes_only_where_it_wants_to_take_hold(setup_of):
    setup = setup_of("nut")
    base = ScriptedBase(setup, 3, np.random.default_rng(0), 100.0)
    for i in range(3):
        base.reset(i, setup.start)
    shut, opened, closed_again = np.ones(3, dtype=bool), np.zeros(3, bool), np.zeros(3, bool)
    # The second hand stays behind when it turns back, the third one beside the nut.
    late = np.zeros((3, 6))
    late[1, 5], late[2, 1] = 30.0, 9.0  # deg, mm
    measured = np.tile(setup.start, (3, 1)).astype(float)
    for _ in range(900):
        out, closed = base.targets(measured, shut, 0.01)
        opened |= ~closed
        closed_again |= opened & closed
        shut, measured = closed, out.copy()
        measured += late * opened[:, None]
    assert opened.all()
    assert closed_again.tolist() == [True, False, False]
