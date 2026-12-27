"""Reading off the robot's runs how its policy misses."""

import json

import numpy as np
import pytest

from g7_openarm_residual_rl import adapt, env, ppo
from g7_openarm_residual_rl.finetune import Episode
from g7_openarm_residual_rl.observe import NOW, Observer

from g7_openarm_real2sim import poses  # isort: skip


def _run(setup, aim, hole, outcome):
    """A run that comes near, is pushed over and goes in, as the network sees it."""
    depth = np.r_[np.linspace(-6.0, 0.0, 40), np.linspace(0.0, 22.0, 60)]
    part = np.zeros((100, 5))
    part[:, 0] = depth
    part[:, 1:] = np.where(depth[:, None] < 0.5, aim, hole)
    policy = np.c_[depth + 3.0, np.tile(aim, (100, 1))]
    seen = np.zeros((100, NOW + 18 * 5), dtype=np.float32)
    seen[:, NOW : NOW + 5] = part / adapt.SCALE
    seen[:, 6:11] = (policy - part) / (2.0 * np.array(setup.guard.lead)[:5])
    return Episode(seen, np.zeros((99, 6)), outcome)


def test_miss_spread_and_axis_come_out_of_the_runs(setup_of):
    setup, rng = setup_of("peg"), np.random.default_rng(0)
    bias, hole = np.array([2.5, -1.5, 0.8, 0.6]), np.array([0.6, -0.4, 0.2, 0.0])
    wide = np.array([0.9, 0.9, 0.6, 0.6])
    runs = [
        _run(setup, hole + bias + wide * rng.normal(size=4), hole, "success" if k % 2 else "time")
        for k in range(40)
    ]
    aims = adapt.aims_of(setup, runs)
    assert (aims.runs, aims.holes) == (40, 20)
    np.testing.assert_allclose(aims.hole, hole, atol=0.25)
    np.testing.assert_allclose(aims.miss, bias, atol=0.4)
    assert (aims.unsure < 0.6 * np.repeat(setup.errors.axis, 2)).all()
    # Never wider than stage 1 had it, and the stage-1 file takes it as it is.
    new = setup_of("peg", errors=adapt.errors_of(setup, aims)).errors
    assert 0.0 < new.policy[1] <= setup.errors.policy[1] and new.tied
    # The simulation goes on with the whole doubt about the axis.
    assert new.axis == setup.errors.axis


def test_where_the_policy_aims_says_a_little_without_any_success(setup_of):
    """It aims at the hole, give or take what it may miss by; the axis is off by less than that."""
    setup, aim = setup_of("peg"), np.array([3.0, 0.0, 0.0, 0.0])
    aims = adapt.aims_of(setup, [_run(setup, aim, 0.0 * aim, "time") for _ in range(4)])
    assert 0.0 < aims.hole[0] < 1.0 < aims.miss[0] < 3.0
    np.testing.assert_allclose(aims.hole + aims.miss, aim, atol=0.1)


@pytest.mark.parametrize("p", [0.01, 0.2])
def test_training_goes_on_and_only_a_better_network_is_taken(setup_of, tmp_path, monkeypatch, p):
    setup, asked = setup_of("peg"), {}
    monkeypatch.setattr(ppo, "train", lambda known, out, *_, start: asked.update(at=known) or out)
    monkeypatch.setattr(adapt, "compared", lambda *_: (0.5, 0.6, p))
    aims = adapt.aims_of(setup, [_run(setup, np.ones(4), np.zeros(4), "success")] * 4)
    errors, old, new = adapt.errors_of(setup, aims), tmp_path / "actor.pt", tmp_path / "on"
    assert adapt.go_on(setup, errors, old, new, [], steps=7) == (new if p < 0.05 else old)
    assert asked["at"].errors.policy == tuple(errors["policy"])
    assert asked["at"].errors.tied and asked["at"].training.steps == 7
    assert json.loads((new / "errors.json").read_text()) == errors


def test_the_corrected_simulation_aims_like_the_robot(setup_of):
    """Whatever is still wrong with the axis, the policy aims at the same place in it."""
    errors = {"bias": [0.0, 2.0, -1.0, 0.5, 0.0, 0.0], "policy": [0.0] * 6, "tied": True}
    draws = [env.Draw.of(setup_of("peg", errors=errors), k) for k in range(50)]
    seen = [poses.inv(d.axis) @ poses.from_mating(d.policy) for d in draws]
    np.testing.assert_allclose(poses.mating(np.stack(seen)), [errors["bias"]] * 50, atol=1e-6)
    beside = np.array([d.policy[1:3] for d in draws])
    assert beside.std() > 0.5  # and misses the hole by what is wrong with the axis


def test_the_policy_aims_at_the_new_axis_once_its_miss_is_taken_off(setup_of):
    setup, hole = setup_of("peg"), np.array([0.6, -0.4, 0.2, 0.0])
    bias = np.array([2.5, -1.5, 0.8, 0.6])
    aims = adapt.aims_of(setup, [_run(setup, hole + bias, hole, "success") for _ in range(8)])
    axis = poses.from_mating([1.0, 2.0, 3.0, 10.0, 0.0, 0.0])
    better = adapt.better_axis(axis, aims)
    moved = poses.mating((poses.inv(axis) @ better)[None])[0]
    np.testing.assert_allclose(moved, [0.0, *aims.hole, 0.0], atol=0.03)
    target = axis @ poses.from_mating([0.0, *(hole + bias), 0.0])
    seen = poses.mating((poses.inv(better) @ target)[None])[0] - adapt.miss_of(aims)
    np.testing.assert_allclose(seen, 0.0, atol=0.15)


def test_runs_from_before_and_after_a_change_go_together(setup_of):
    setup = setup_of("peg")
    aim, hole = np.array([2.6, -1.4, 0.0, 0.0]), np.array([0.6, -0.4, 0.0, 0.0])
    moved, miss = poses.from_mating([0.0, *hole, 0.0]), np.array([0.0, 1.5, -1.0, 0.0, 0.0, 0.0])
    before = [_run(setup, aim, hole, "success") for _ in range(4)]
    after = [_run(setup, aim - hole - miss[1:5], 0.0 * hole, "success") for _ in range(4)]
    none = np.zeros(6)
    knew = ([np.eye(4)] * 4 + [moved] * 4, [none] * 4 + [miss] * 4)
    aims = adapt.aims_of(setup, before + after, *knew)
    np.testing.assert_allclose(aims.aim, aim, atol=0.02)
    np.testing.assert_allclose(aims.spread, 0.0, atol=0.02)
    np.testing.assert_allclose(aims.hole, hole, atol=0.2)


def test_what_a_log_knew_counts_not_the_file_of_today(tmp_path):
    then = poses.from_mating([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    about = {"axis_pose": [float(x) for x in poses.to_pose(then)], "miss": [0, 2.0, 0, 0, 0, 0]}
    np.savez(tmp_path / "a.npz", about=json.dumps(about))
    now = poses.from_mating([0.0, 3.0, 0.0, 0.0, 0.0, 0.0])
    move, miss = adapt.known_then(tmp_path / "a.npz", now)
    np.testing.assert_allclose(poses.mating(move[None])[0], [0.0, -2.0, 0, 0, 0, 0], atol=1e-6)
    assert miss[1] == 2.0


def test_the_miss_is_taken_off_near_the_parts_only(setup_of):
    setup, miss = setup_of("peg"), np.array([0.0, 2.0, -1.0, 0.5, 0.0, 0.0])
    observer = Observer(setup)
    observer.reset(0, np.eye(4), miss)
    for s, share in ((5.0, 1.0), (setup.guard.near, 1.0), (setup.guard.near - 60.0, 0.0)):
        hand = np.tile(np.eye(4), (1, 2, 1, 1))
        hand[0, observer.arm] = poses.from_mating([s, 0, 0, 0, 0, 0]) @ observer.out
        view = observer.view(
            hand, np.zeros((1, 2, 6, 7)), np.zeros((1, 14)), np.zeros((1, 14)), hand, 0.01
        )
        np.testing.assert_allclose(view.measured[0, 1:], 0.0, atol=1e-6)
        np.testing.assert_allclose(view.policy[0, 1:], -share * miss[1:], atol=1e-6)
