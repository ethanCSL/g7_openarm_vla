"""Stage 2: the rewards out of what the robot sees, the memory, and that it learns at all."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from g7_openarm_residual_rl import finetune, network  # noqa: E402
from g7_openarm_residual_rl.finetune import Episode, Learner, Memory, Settings  # noqa: E402
from g7_openarm_residual_rl.observe import NOW, THEN  # noqa: E402


@pytest.fixture
def setup(setup_of):
    return setup_of("peg")


def width_of(setup):
    return NOW + THEN * len(setup.network.history)


def episode(setup, T=40, outcome="success", action=0.0, rng=None):
    seen = np.zeros((T + 1, width_of(setup)), dtype=np.float32)
    if rng is not None:
        seen[:, :NOW] = rng.normal(size=(T + 1, NOW)) * 0.3
    seen[:, NOW] = np.linspace(-0.6, 2.2, T + 1)  # 22 mm in the end
    return Episode(seen, np.full((T, 6), action), outcome)


def test_rewards_add_up_to_what_the_episode_was_worth(setup):
    t = setup.training
    whole = finetune.rewards(setup, episode(setup)).sum()
    assert whole == pytest.approx(t.progress + t.success + 40 * 0.02 * t.second, abs=1e-6)
    lost = finetune.rewards(setup, episode(setup, outcome="failure")).sum()
    assert whole - lost == pytest.approx(t.success - t.failure)
    back = episode(setup)
    back.seen[:, NOW] = np.r_[np.linspace(0, 1, 11), np.linspace(1, 0, 10), np.linspace(0, 1, 20)]
    got = finetune.rewards(setup, back)[:-1].sum() + 39 * 0.02 * -t.second
    assert got == pytest.approx(t.progress * 10 / 22, abs=1e-5)  # to and fro earns nothing
    pushed = episode(setup)
    pushed.seen[1:, NOW + 5] = 2.0  # twice the budget
    assert whole - finetune.rewards(setup, pushed).sum() == pytest.approx(-t.overload * 0.8)


@pytest.mark.parametrize("outcome", ["success", "time"])
def test_the_memory_looks_ahead_as_far_as_there_is_an_episode(setup, outcome):
    how, one = Settings(ahead=5), episode(setup, outcome=outcome)
    memory = Memory(setup, how)
    assert memory.add(one) == 40
    r, g = finetune.rewards(setup, one), how.gamma
    _, _, gain, then, keep = (memory.parts[k][0] for k in Memory.KEYS)
    assert gain[3] == pytest.approx(sum(g**k * r[3 + k] for k in range(5)), abs=1e-5)
    np.testing.assert_allclose(then[3], one.seen[8])
    assert keep[3] == pytest.approx(g**5)
    assert gain[38] == pytest.approx(r[38] + g * r[39], abs=1e-5)
    assert keep[38] == pytest.approx(0.0 if outcome == "success" else g**2)


def test_it_finds_the_action_that_ends_well(setup):
    """Episodes that only differ in the action along x: +1 ends well, -1 does not."""
    rng = np.random.default_rng(0)
    actor = network.Actor(width_of(setup), (32, 32), -1.0)
    how = Settings(critics=3, hidden=(32, 32), batch=128, anchor=0.05, rate=1e-3)
    learner = Learner(setup, actor, how)
    for k in range(20):
        one = episode(setup, 20, "success" if k % 2 else "failure", rng=rng)
        one.action[:, 1] = 0.8 if k % 2 else -0.8
        learner.robot.add(one)
    learner.update(1200)
    seen = episode(setup, 20, rng=rng).seen
    assert learner.actor.brain()(seen)[:, 1].mean() > 0.2
    np.testing.assert_allclose(learner.first.brain()(seen), 0.0)  # the anchor stays


def test_logs_of_the_robot_become_episodes(setup, tmp_path):
    n, width = 60, width_of(setup)
    decided = np.arange(n) % 2 == 0
    rows = {
        "seen": np.random.default_rng(0).normal(size=(n, width)).astype(np.float32),
        "action": np.zeros((n, 6)),
        "decided": decided,
        "stopped": np.arange(n) >= 50,
    }

    def log(name, **about):
        np.savez(tmp_path / name, about=np.array(json.dumps(about)), **rows)
        return tmp_path / name

    got = finetune.episode_of(log("a.npz", mode="live", outcome="failure"))
    assert got is not None and got.outcome == "failure"
    assert got.seen.shape == (25, width) and got.action.shape == (24, 6)
    np.testing.assert_allclose(got.seen[3], rows["seen"][6])
    assert finetune.episode_of(log("b.npz", mode="live")) is None
    assert finetune.episode_of(log("c.npz", mode="shadow", outcome="success")) is None
    how = Settings(critics=2, hidden=(16, 16), batch=32, updates=1)
    learner = Learner(setup, network.Actor(width, (16, 16), -1.0), how)
    rounds, said = iter([False, False, True]), []
    out = tmp_path / "out" / "net.pt"
    finetune.follow(learner, tmp_path, out, 0.0, lambda: next(rounds), said.append)
    assert learner.robot.count == 24
    assert sum("left out" in s for s in said) == 2
    about = network.load(out)[1]
    assert about["episodes"] == 1 and about["explore"] == how.explore


def test_simulated_episodes_in_the_same_form(setup_of, folders):
    from g7_openarm_residual_rl.env import Episodes
    from g7_openarm_residual_rl.fleet import rollouts_of

    env = Episodes(setup_of("peg", goal={"seconds": 1.0}), 2, folders)
    brain = network.Actor(env.observer.width, (16,), -1.5).brain()
    draws = env.reach.draws(3, 5, 0.3)
    got = rollouts_of(env, draws, brain, np.random.default_rng(0))
    assert len(got) == 3
    for one in got:
        assert one.outcome in finetune.OUTCOMES[1:]
        assert np.abs(one.action).max() <= 1.0 and one.action.std() > 0.05
        # What was seen after an action contains that action.
        np.testing.assert_allclose(one.seen[1:, 24:30], one.action, atol=1e-6)
