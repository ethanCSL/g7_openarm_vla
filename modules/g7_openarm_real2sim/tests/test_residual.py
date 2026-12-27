"""The network that adds contact force: what it may do, whatever it says, and whether it learns."""

from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import toy
from test_mujoco_sim import NUT, PEG, coordinates, held, load

from g7_openarm_real2sim import poses
from g7_openarm_real2sim.identify import Problem
from g7_openarm_real2sim.loss import surprises, whiten
from g7_openarm_real2sim.placement import Placer
from g7_openarm_real2sim.residual import (
    BRAKES,
    CHANNELS,
    Acting,
    Net,
    Residual,
    ResidualSettings,
    Trace,
    contact_frame,
    gate,
    sense_names,
)
from g7_openarm_real2sim.residual import coordinates as coordinates_of
from g7_openarm_real2sim.simulator import Batch, Motion
from g7_openarm_real2sim.trials import choose, cut, load_trials
from g7_openarm_real2sim.unmodelled import Unmodelled

mujoco_sim = pytest.importorskip("g7_openarm_real2sim.mujoco_sim")

ALL = ResidualSettings(
    channels=CHANNELS,
    limit=(8.0, 8.0, 8.0, 0.2, 0.2, 0.2),
    brakes=BRAKES,
    brake_limit=(10.0, 0.5),
    touch=1.0,
    near=0.5,
)


def wild(settings: ResidualSettings, kind: str = "helix", size: float = 30.0) -> Residual:
    """A network that says something large and different everywhere."""
    rng, out = np.random.default_rng(3), Residual.blank(settings, kind)
    w, b = out.net.layers[-1]
    last = (rng.normal(size=w.shape) * size, rng.normal(size=b.shape))
    return replace(out, net=Net([*out.net.layers[:-1], last]))


def steady(settings: ResidualSettings, kind: str, **share: float) -> Residual:
    """Always the same shares of the limits: steady(..., turn=-0.5, brake_s=1.0)."""
    out = Residual.blank(settings, kind)
    w, b = out.net.layers[-1]
    b = b.copy()
    for name, x in share.items():
        b[settings.names.index(name.replace("_", " ", 1) if "brake" in name else name)] = (
            np.arctanh(np.clip(x, -0.9999, 0.9999))
        )
    return replace(out, net=Net([*out.net.layers[:-1], (w, b)]))


def somewhere(count: int, seed: int = 0, deep: float = 5.0) -> tuple[np.ndarray, ...]:
    """Mating frames of the moving and the fixed part, joints and their goals."""
    rng = np.random.default_rng(seed)
    fixed = poses.from_mating(rng.normal(size=(count, 6)) * [300, 300, 300, 30, 30, 90])
    offset = rng.normal(size=(count, 6)) * [1.0, 0.3, 0.3, 1.0, 1.0, 60.0] + [deep, 0, 0, 0, 0, 0]
    q = rng.normal(size=(count, 14)) * 0.3
    return fixed @ poses.from_mating(offset), fixed, q, q + 0.02 * rng.normal(size=q.shape)


LEVER = np.random.default_rng(1).normal(size=(5, 6, 14)) * 0.3


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"channels": ("s", "z"), "limit": (1.0, 1.0)}, "channels"),
        ({"channels": ("s", "s"), "limit": (1.0, 1.0)}, "channels"),
        ({"channels": ("s",), "limit": (1.0, 2.0)}, "limit"),
        ({"brakes": ("x",), "brake_limit": (1.0,)}, "brakes"),
        ({"brakes": ("s",), "brake_limit": (0.0,)}, "limit"),
        ({}, "nothing to learn"),
    ],
)
def test_wrong_settings_are_named(change: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ResidualSettings(**change)


def test_gate_is_shut_apart_and_open_in_contact() -> None:
    depth = np.array([-5.0, 0.5, 0.75, 1.0, 9.0, 9.0])
    aside = np.array([0.0, 0.0, 0.0, 0.0, 3.0, 3.6])
    out = gate(np, depth, aside, ALL)
    np.testing.assert_allclose(out, [0.0, 0.0, 0.5, 1.0, 1.0, 0.0])


def test_no_answer_apart_and_never_more_than_the_limits() -> None:
    moving, fixed, q, goal = somewhere(5)
    acting = Acting(wild(ALL), np, LEVER, 100.0)
    near = acting(moving, fixed, q, goal)
    assert np.linalg.norm(near.force, axis=1).max() < np.sqrt(3) * 8.0 + 1e-9
    assert np.linalg.norm(near.torque, axis=1).max() < np.sqrt(3) * 0.2 + 1e-9
    assert np.abs(near.force).max() > 1.0  # it does say something
    assert np.all(near.brake >= 0.0) and np.all(near.brake <= [10.0, 0.5])
    far = Acting(wild(ALL), np, LEVER, 100.0)(*somewhere(5, deep=-9.0))
    for x in (far.force, far.torque, far.brake):
        assert np.all(x == 0.0)


def test_a_push_is_along_the_axes_of_the_contact() -> None:
    moving, fixed, q, goal = somewhere(5)
    z = fixed[:, :3, 2]
    answer = Acting(steady(ALL, "helix", s=0.5, turn=-1.0), np, LEVER, 100.0)(
        moving, fixed, q, goal
    )
    np.testing.assert_allclose(answer.force, 4.0 * z, atol=1e-9)
    np.testing.assert_allclose(answer.torque, -0.2 * z, atol=1e-3)
    np.testing.assert_allclose(answer.point, moving[:, :3, 3])


def test_the_turn_of_the_fixed_part_does_not_matter() -> None:
    """How a round hole was turned when it was clamped says nothing."""
    moving, fixed, q, goal = somewhere(5)
    turned = fixed @ poses.about_z(1.0)
    a, b = (
        Acting(wild(ALL, "free"), np, LEVER, 100.0)(moving, f, q, goal) for f in (fixed, turned)
    )
    np.testing.assert_allclose(a.force, b.force, atol=1e-6)
    np.testing.assert_allclose(a.torque, b.torque, atol=1e-6)


def test_what_the_hand_does_is_no_slip(tmp_path: Path) -> None:
    """Placer.lever: a part that sits still in a moving hand."""
    what = toy.task(fields=toy.FIELDS)
    placer = Placer(what, str(toy.REPO))
    kin = placer.kin["right"]
    H = kin.fk(toy.WORK)
    part = H @ poses.from_mating([60.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    q = np.r_[toy.HOME, toy.WORK]
    lever = placer.lever(q, part[:3, 3], "fixture")
    fixed = part @ poses.inv(poses.from_mating([8.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    acting = Acting(Residual.blank(ALL, "helix"), np, lever[None], 100.0)
    acting(part[None], fixed[None], q[None], q[None])
    later = q.copy()
    later[7:] += np.random.default_rng(0).normal(size=7) * 0.004
    moved = kin.fk(later[7:]) @ poses.inv(H) @ part
    acting(moved[None], fixed[None], later[None], later[None])
    names = sense_names("helix")
    x = acting.log[-1][0][0]
    assert abs(x[names.index("rate s")]) > 0.1 or abs(x[names.index("rate turn")]) > 0.1
    assert abs(x[names.index("slip s")]) < 0.05 and abs(x[names.index("slip turn")]) < 0.05
    c = coordinates_of(np, moved[None], fixed[None], contact_frame(np, fixed[None]))
    np.testing.assert_allclose(
        c[0, [0, 5]], poses.mating((poses.inv(fixed) @ moved)[None])[0, [0, 5]]
    )


def test_torch_says_the_same_as_numpy() -> None:
    torch = pytest.importorskip("torch")
    here = somewhere(5)

    def tensor(x: np.ndarray) -> object:
        return torch.as_tensor(x, dtype=torch.float64)

    a = Acting(wild(ALL, size=1.0), np, LEVER, 100.0)
    b = Acting(wild(ALL, size=1.0), torch, LEVER, 100.0, convert=tensor)
    for seed in range(3):
        here = somewhere(5, seed)
        one, other = a(*here), b(*(tensor(x) for x in here))
        for name in ("force", "torque", "point", "brake"):
            np.testing.assert_allclose(getattr(one, name), getattr(other, name).numpy(), atol=1e-9)
    trace = Trace.of(b, 4, lambda x: x.numpy())
    assert trace.senses.shape == (4, 3, len(sense_names("helix")))
    np.testing.assert_allclose(trace.wrench, Trace.of(a, 4).wrench, atol=1e-9)


def test_saved_and_loaded(tmp_path: Path) -> None:
    made = replace(wild(ALL), about={"task": "toy"})
    made.save(tmp_path / "residual.npz")
    back = Residual.load(tmp_path / "residual.npz")
    assert (back.settings, back.kind, back.about) == (made.settings, made.kind, made.about)
    x = np.random.default_rng(0).normal(size=(4, len(sense_names("helix"))))
    np.testing.assert_array_equal(made.net(np, x), back.net(np, x))


def test_surprises_add_up_to_the_loss() -> None:
    group = toy.task().residuals["position"]
    rng = np.random.default_rng(0)
    d = rng.normal(size=(40, 3)) * 0.2 + rng.normal(size=3)
    d[5:9] = np.nan
    for apart in (False, True):
        np.testing.assert_allclose(
            np.sum(surprises(d, group, apart) ** 2, axis=0),
            np.sum(whiten(d, group, apart) ** 2, axis=0),
        )
    # None of them knows what comes later.
    later = d.copy()
    later[20:] += 3.0
    np.testing.assert_allclose(surprises(later, group)[:20], surprises(d, group)[:20])


def test_hidden_effects() -> None:
    e = Unmodelled.parse(["drag=2", "spot=3", "at=5", "width=1", "slow=1", "snap=4", "full=2"])
    assert e.rubbing("free", -1.0, -1.0, 0.0, 0.0) == 0.0  # not in yet
    assert e.rubbing("free", 1.0, 1.0, 0.0, 1e9) == pytest.approx(1.0, rel=0.01)
    assert e.rubbing("free", 5.0, 5.0, 0.0, 1e9) == pytest.approx(5.0)
    assert e.rubbing("free", 5.0, 5.0, 0.0, 0.0) == pytest.approx(10.0)
    assert e.pushing("free", 4.0, 4.0, 0.0) == pytest.approx(-4.0)  # holds back before it
    assert e.pushing("free", 6.0, 6.0, 0.0) == pytest.approx(4.0)  # and pulls in behind
    assert e.rubbing("helix", 5.0, 0.0, 365.0, 1e9) == pytest.approx(5.0)  # every turn anew
    with pytest.raises(ValueError, match="drug"):
        Unmodelled.parse(["drug=1"])


# ---------------------------------------------------------------- in MuJoCo


@pytest.fixture(scope="module", params=[NUT, PEG])
def sim(request: pytest.FixtureRequest) -> Iterator["mujoco_sim.MujocoSimulator"]:
    what = load(request.param)
    made = mujoco_sim.MujocoSimulator(
        what, mujoco_sim.shape_from(what.mujoco), [Path("nowhere"), toy.REPO], workers=2
    )
    yield made
    made.close()


def replayed(
    sim: "mujoco_sim.MujocoSimulator", batch: Batch, residual: Residual | None = None
) -> tuple[Motion, np.ndarray]:
    values = sim.task.space.values(sim.task.space.initial()[None])
    motion = sim.run(replace(batch, lever=np.zeros((1, 6, 14))), values, residual)
    return motion, coordinates(sim.task, batch, motion)[0]


def test_nothing_learned_is_nothing_changed(sim: "mujoco_sim.MujocoSimulator") -> None:
    what = sim.task
    batch = held(what, 9.0, 60.0, 2.0)
    blank = Residual.blank(what.residual, what.coupling.kind)
    (plain, _), (same, _) = replayed(sim, batch), replayed(sim, batch, blank)
    np.testing.assert_array_equal(plain.moving, same.moving)
    assert same.trace is not None and same.trace.gate.shape == (1, batch.ticks - 1)
    # Parts that are apart do not notice even a wild one.
    apart = held(what, what.residual.touch - 4.0, 30.0, -2.0)
    loud = wild(what.residual, what.coupling.kind)
    (plain, _), (same, _) = replayed(sim, apart), replayed(sim, apart, loud)
    np.testing.assert_array_equal(plain.moving, same.moving)
    np.testing.assert_array_equal(plain.q, same.q)


def test_a_brake_holds_and_a_push_moves(sim: "mujoco_sim.MujocoSimulator") -> None:
    what = sim.task
    helix = what.coupling.kind == "helix"
    column, name = (5, "turn") if helix else (0, "s")
    way = held(what, 9.0, 60.0, 0.0) if helix else held(what, 9.0, 0.0, 6.0)
    rest = held(what, 9.0, 0.0, 0.0)

    def went(batch: Batch, **share: float) -> float:
        c = replayed(sim, batch, steady(what.residual, what.coupling.kind, **share))[1]
        return float(c[-1, column] - c[0, column])

    free, less = went(way), went(way, **{f"brake_{name}": 1.0})
    assert 0.0 <= less < 0.8 * free
    # A brake alone never moves anything, a push does, and either way.
    still, unit = abs(went(rest)), 1.0 if helix else 0.05
    assert abs(went(rest, **{f"brake_{name}": 1.0})) < still + 0.5 * unit
    assert went(rest, **{name: 1.0}) - went(rest, **{name: -1.0}) > unit


def test_the_brake_is_as_strong_as_it_says(sim: "mujoco_sim.MujocoSimulator") -> None:
    """Dry friction on a joint this light is a mere damper with MuJoCo's defaults."""
    what = sim.task
    if what.coupling.kind != "helix":
        pytest.skip("the last wrist joints do not carry it alone")
    batch = held(what, 9.0, 40.0, 0.0, ticks=60)
    share = 0.12 / what.residual.brake_limit[0]
    lag = [
        replayed(sim, batch, steady(what.residual, "helix", brake_turn=x))[0].q[0, -1, 11]
        for x in (0.0, share)
    ]
    stiffness = batch.command["kp"][0, 0, 11]
    assert stiffness * abs(lag[1] - lag[0]) == pytest.approx(0.12, rel=0.2)


def test_a_hidden_effect_is_seen_only_where_it_is_put(sim: "mujoco_sim.MujocoSimulator") -> None:
    helix = sim.task.coupling.kind == "helix"
    batch = held(sim.task, 9.0, 60.0, 0.0) if helix else held(sim.task, 9.0, 0.0, 6.0)
    _, plain = replayed(sim, batch)
    sim.beyond = Unmodelled(drag=0.6 if helix else 15.0)
    try:
        _, rough = replayed(sim, batch)
    finally:
        sim.beyond = None
    _, again = replayed(sim, batch)
    j = 5 if helix else 0
    assert rough[-1, j] - rough[0, j] < 0.8 * (plain[-1, j] - plain[0, j])
    np.testing.assert_array_equal(plain, again)


# ---------------------------------------------------------------- learning


class Rusty(toy.Toy):
    """The toy with a residual: its brake holds the nut back as the thread's friction does."""

    def run(
        self,
        batch: Batch,
        values: Mapping[str, np.ndarray],
        residual: Residual | None = None,
        probe: object = None,
    ) -> Motion:
        plain = super().run(batch, dict(values))
        if residual is None:
            return plain
        nut, bolt = (self.task.parts[k].mating_frame for k in ("nut", "bolt"))
        moving, fixed = plain.moving @ nut, plain.fixed @ bolt
        acting = Acting(residual, np, batch.lever, batch.hz, probe)
        T = batch.ticks
        behind, out = np.zeros(len(batch)), [moving[:, 0]]
        apart = (poses.inv(fixed) @ moving).reshape(-1, 4, 4)
        c = poses.mating(apart).reshape(len(batch), T, 6)
        for k in range(T - 1):
            answer = acting(out[-1], fixed[:, k], plain.q[:, k], batch.command["q"][:, k])
            step = c[:, k + 1, 5] - c[:, k, 5]
            behind = behind - step * np.clip(answer.brake[:, 1] / 2.0, 0.0, 1.0)
            now = c[:, k + 1].copy()
            now[:, 5] += behind
            now[:, 0] += behind * self.task.coupling.lead / 360.0
            out.append(fixed[:, k + 1] @ poses.from_mating(now))
        return Motion(
            plain.q, np.stack(out, 1) @ poses.inv(nut), plain.fixed, Trace.of(acting, len(batch))
        )


def test_training_finds_a_drag_and_leaves_a_good_simulation_alone(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from g7_openarm_real2sim import verdict, verdict_report
    from g7_openarm_real2sim.learn import Settings, learn
    from g7_openarm_real2sim.learn import steady as constant

    settings = ResidualSettings(brakes=("turn",), brake_limit=(0.2,), touch=0.0)
    what = replace(toy.task(fields=toy.FIELDS), residual=settings)
    truth = {"thread_friction": 0.2, "pad_friction": 0.8, "grip_force": 13.0}
    truth |= {"wrist_friction": 1.6, "delay": 0.008}
    sim, hidden = Rusty(what), steady(settings, "helix", brake_turn=0.5)

    class Real(Rusty):
        def run(self, batch: Batch, values: Mapping[str, np.ndarray], *_: object) -> Motion:
            return super().run(replace(batch, lever=np.zeros((len(batch), 6, 14))), values, hidden)

    point = what.space.to_unit(truth)
    cfg = Settings(rounds=4, nudge=0.15, far=0.25, levels=())
    gains = []
    for name, robot in (("drag", Real(what)), ("none", sim)):
        rough_one = name == "drag"
        folder = tmp_path / name
        folder.mkdir()
        for seed in range(4):
            toy.record(robot, folder / f"trial{seed}.npz", truth, seed)
        trials = load_trials(sorted(folder.glob("*.npz")), what)
        windows, placer = cut(trials, what), Placer(what, str(toy.REPO))
        train, check = (
            Problem(what, sim, trials, choose([w for w in windows if (w.trial == 3) == held_out],
                                              trials, 24), placer)
            for held_out in (False, True)
        )  # fmt: skip
        learned = learn(train, check, point, Residual.blank(settings, "helix"), cfg)
        before, after = learned.costs[0][1], learned.best
        gains.append((before, after))
        variants = [
            verdict.Variant("initial", what.space.initial()),
            verdict.Variant("identified", point),
            verdict.Variant("identified + residual", point, learned.residual),
        ]
        found = verdict.judge(check, variants, "identified", "identified + residual")
        assert found.costs["identified"]["all"] == pytest.approx(before)
        assert found.gain[0] == pytest.approx(before - after)
        assert found.free["largest_apart"] == 0.0 and 0.0 <= found.share <= 1.0
        # And the one number that would do here, found without any learning.
        flat, _ = constant(check, point, Residual.blank(settings, "helix"), before, (0.2, 0.45))
        assert flat.net.layers[-1][1][-1] == pytest.approx(np.arctanh(0.45) if rough_one else 0.0)
        report = verdict_report.save(found, what, learned.residual, folder / "out", "toy")
        assert "神經殘差驗收" in report.read_text(encoding="utf-8")
    (rough, better), (smooth, same) = gains
    assert better < 0.6 * rough
    assert same > 0.9 * smooth
