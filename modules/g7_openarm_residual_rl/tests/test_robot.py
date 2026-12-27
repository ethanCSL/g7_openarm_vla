"""The robot's Corrector has to do what the training did, and to stop when something is wrong."""

import numpy as np
import pytest

from g7_openarm_real2sim import poses
from g7_openarm_residual_rl import env, node, robot
from g7_openarm_residual_rl.contact import Contact, width_of
from g7_openarm_residual_rl.network import Brain
from g7_openarm_residual_rl.robot import HZ, Corrector, State, Wanted, taught_axis


def some_brain(setup, seed=0):
    rng, width = np.random.default_rng(seed), width_of(setup)
    return Brain(
        np.zeros(width, dtype=np.float32),
        np.ones(width, dtype=np.float32),
        [rng.normal(size=(16, width)) * 0.3, rng.normal(size=(6, 16)) * 0.5],
        [np.zeros(16), np.zeros(6)],
        np.zeros(6),
    )


@pytest.mark.parametrize(
    ("name", "contact"), [("peg", ""), ("nut_dual", ""), ("peg", "dynamics/v3/m_theta_peg.pt")]
)
def test_robot_and_training_command_the_same(setup_of, folders, name, contact):
    from g7_openarm_residual_rl.env import Episodes
    from g7_openarm_residual_rl.robots import Noise

    setup = setup_of(name, network={"contact": contact})
    if contact:
        pytest.importorskip("g7_openarm_dynamics")
        if not any((folder.expanduser() / contact).exists() for folder in folders):
            pytest.skip("no M_theta")
    brain = some_brain(setup)
    env = Episodes(setup, 1, folders)
    env.robots.noise = Noise(0.0, 0.0, 0.0)
    env.queue = env.reach.draws(1, 0, 0.5)
    seen, _ = env.reset()
    corrector = Corrector(
        setup,
        brain,
        env.observer.axis[0],
        node.kinematics_of(setup, folders),
        "live",
        contact=Contact.load(setup, 1, folders),
    )
    moved = poses.from_mating([300.0, 200.0, 0.0, 0.0, 0.0, 40.0])  # the base in the odom frame
    apart, ticks, tick = [], [0], env.robots.tick

    def compare(target, closed, live=None):
        x, c = env.robots.sensed(), env.robots.command
        now = ticks[0] / HZ
        state = State(
            now, x.q[0], x.dq[0], x.tau[0], x.grip[0], env.robots._bias[0].copy(),
            {k: v[0].copy() for k, v in zip(("q", "dq", "tau", "kp", "kd"), c.rows(), strict=True)},
            now, moved,
        )  # fmt: skip
        grip = np.zeros(2)
        grip[env.arm] = 0.0 if env.told[0] else 1.0
        out, _ = corrector.tick(now, state, Wanted(now, moved @ env.wanted[0], grip))
        assert not corrector.stopped
        apart.append(np.abs(out.hand - moved @ target[0]).max())
        assert (out.grip[env.arm] < 0.5) == bool(closed[0])
        ticks[0] += 1
        tick(target, closed, live)

    env.robots.tick = compare
    action = brain(seen)
    for _ in range(100 if name == "peg" else 60):
        step = env.step(action)
        if step.finished:
            break
        action = brain(step.seen)
    assert ticks[0] > 60
    assert max(apart) < 1e-4  # m


@pytest.fixture
def ready(setup_of, folders):
    setup = setup_of("peg")
    kin = node.kinematics_of(setup, folders)
    q = np.zeros(14)
    q[7:] = [0.15, 0.0, 0.0, -1.4208, 0.0, 0.0, 0.0]
    q[:7] = [-0.301, 0.0, 0.0, -2.268, 0.0, 0.0, -0.931]
    axis = taught_axis(setup, kin, np.tile(q, (20, 1)))

    def state(now, load=0.0, **changes):
        command = {"q": q.copy(), "dq": np.zeros(14), "tau": np.zeros(14)}
        command |= {"kp": np.full(14, 50.0), "kd": np.ones(14)}
        _, J = robot.hands(kin, q)
        force = load * axis[:3, 2]
        command["tau"][7:] = J[1, :3].T @ force
        values = {"at": now, "q": q.copy(), "dq": np.zeros(14), "tau": np.zeros(14)}
        values |= {"grip": np.zeros(2), "gravity": np.zeros(14), "command": command}
        return State(**(values | {"command_at": now} | changes))

    hand, _ = robot.hands(kin, q)

    def wanted(now, ahead=0.0):
        out = hand.copy()
        out[1, :3, 3] += ahead / 1e3 * axis[:3, 2]
        return Wanted(now, out, np.zeros(2))

    return setup, kin, axis, state, wanted, hand


def test_shadow_changes_nothing(ready):
    setup, kin, axis, state, wanted, _ = ready
    corrector = Corrector(setup, some_brain(setup), axis, kin, "shadow")
    for k in range(50):
        want = wanted(k / HZ, 3.0)
        out, about = corrector.tick(k / HZ, state(k / HZ), want)
        np.testing.assert_allclose(out.hand, want.hand, atol=1e-12)
    assert np.any(about["offset"] != 0.0)  # though it knows what it would do


def test_guard_limits_the_lead(ready):
    setup, kin, axis, state, wanted, hand = ready
    corrector = Corrector(setup, None, axis, kin, "guard")
    out, _ = corrector.tick(0.0, state(0.0), wanted(0.0, 40.0))
    ahead = 1e3 * (out.hand[1, :3, 3] - hand[1, :3, 3]) @ axis[:3, 2]
    assert ahead == pytest.approx(setup.guard.lead[0], abs=0.05)
    np.testing.assert_allclose(out.hand[0], hand[0], atol=1e-9)


@pytest.mark.parametrize(
    ("what", "changes", "reason"),
    [
        ("state", {"at": -1.0}, "robot state"),
        ("command", {"command_at": -1.0}, "motor command"),
        ("nan", {"dq": np.full(14, np.nan)}, "finite"),
    ],
)
def test_it_stops_and_stays_stopped(ready, what, changes, reason):
    setup, kin, axis, state, wanted, hand = ready
    corrector = Corrector(setup, some_brain(setup), axis, kin, "live")
    corrector.tick(0.0, state(0.0), wanted(0.0))
    out, _ = corrector.tick(0.01, state(0.01, **changes), wanted(0.01, 5.0))
    assert reason in corrector.stopped
    assert np.all(np.isfinite(out.hand))
    np.testing.assert_allclose(out.hand, hand, atol=1e-6)
    corrector.tick(0.02, state(0.02), wanted(0.02))
    assert corrector.stopped
    corrector.start()
    corrector.tick(0.03, state(0.03), wanted(0.03))
    assert not corrector.stopped


def test_a_late_policy_stops_it_with_the_hand_closed(ready):
    setup, kin, axis, state, wanted, _ = ready
    corrector = Corrector(setup, some_brain(setup), axis, kin, "live")
    corrector.tick(0.0, state(0.0), wanted(0.0))
    late = wanted(0.0)
    late.grip[:] = 1.0
    out, _ = corrector.tick(0.3, state(0.3), late)
    assert "policy" in corrector.stopped
    assert out.grip[1] == 0.0


def test_too_much_load_makes_it_stop_and_go_back(ready):
    setup, kin, axis, state, wanted, hand = ready
    corrector = Corrector(setup, some_brain(setup), axis, kin, "live")
    heavy = 1.6 * setup.guard.stop * setup.guard.budget[0]
    for k in range(60):
        out, _ = corrector.tick(k / HZ, state(k / HZ, load=heavy), wanted(k / HZ))
    assert "pushes" in corrector.stopped
    assert (out.hand[1, :3, 3] - hand[1, :3, 3]) @ axis[:3, 2] < -1e-3


def test_live_needs_a_network_and_an_axis_for_the_same_holder(ready, tmp_path, setup_of):
    setup, kin, axis, *_ = ready
    with pytest.raises(ValueError, match="network"):
        Corrector(setup, None, axis, kin, "live")
    robot.save_axis(tmp_path / "axis.json", setup, axis)
    np.testing.assert_allclose(robot.load_axis(tmp_path / "axis.json", setup), axis, atol=1e-6)
    with pytest.raises(ValueError, match="held by"):
        robot.load_axis(tmp_path / "axis.json", setup_of("nut_dual"))


@pytest.mark.parametrize("name", ["peg", "nut_dual"])
def test_training_can_go_on_where_the_parts_were_taught(setup_of, folders, tmp_path, name):
    setup = setup_of(name)
    kin, reach = node.kinematics_of(setup, folders), env.reach_of(setup, folders)
    q = np.r_[reach.q_other, reach.q]  # the right hand moves
    assert setup.task.moving_hand == "right"
    pose, far, turned = env.stands_at(setup, folders, taught_axis(setup, kin, q[None]), q)
    assert far < 0.1 and turned < 0.1
    np.testing.assert_allclose(pose["moving"], reach.q, atol=2e-3)
    # The whole robot leans over by its first joints: elsewhere, the same between the hands.
    q[[1, 8]] += [-0.05, 0.05]
    q[7] += 0.1
    axis = taught_axis(setup, kin, q[None])
    pose, far, turned = env.stands_at(setup, folders, axis, q)
    assert far > 10.0 and turned > 1.0
    robot.save_axis(tmp_path / "axis.json", setup, axis, pose=pose)
    there = env.reach_of(robot.taught_at(tmp_path / "axis.json", setup), folders)
    hand, _ = robot.hands(kin, np.r_[there.q_other, there.q])
    at = hand[1] @ poses.from_mating([setup.task.held_at, 0, 0, 0, 0, 0])
    want = hand[0] @ axis if setup.holder == "hand" else axis
    np.testing.assert_allclose(at, want, atol=1e-4)


def test_the_mean_of_some_teachings_and_the_axis_before_adapt(setup_of, tmp_path):
    setup, at = setup_of("peg"), poses.from_mating([300.0, 100.0, 50.0, 40.0, 10.0, 170.0])
    off = np.array([[0.4, 1.0, 0.0, 0.5, 0.0, 9.0], [-0.4, -1.0, 0.0, -0.5, 0.0, -9.0]])
    axis, left = robot.together([poses.to_pose(at @ poses.from_mating(x)) for x in off])
    away = poses.mating((poses.inv(at) @ axis)[None])[0]
    np.testing.assert_allclose(away, 0.0, atol=0.2)
    np.testing.assert_allclose(np.abs(left[:, :2]), np.abs(off[:, :2]), atol=0.2)
    path, moved = tmp_path / "axis.json", at @ poses.from_mating([0.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    robot.save_axis(path, setup, moved, taught_pose=[float(x) for x in poses.to_pose(at)])
    np.testing.assert_allclose(robot.load_axis(path, setup), moved, atol=1e-6)
    np.testing.assert_allclose(robot.load_axis(path, setup, taught=True), at, atol=1e-6)
