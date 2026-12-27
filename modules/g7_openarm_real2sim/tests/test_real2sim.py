import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import toy

from g7_openarm_real2sim import cli, poses
from g7_openarm_real2sim import task as task_file
from g7_openarm_real2sim.cmaes import CMAES
from g7_openarm_real2sim.identify import Problem, search
from g7_openarm_real2sim.kinematics import ArmKinematics
from g7_openarm_real2sim.params import ParameterSpace
from g7_openarm_real2sim.placement import Placer, couple, seat
from g7_openarm_real2sim.sensitivity import analyse
from g7_openarm_real2sim.task import Coupling, Part
from g7_openarm_real2sim.trials import choose, cut, load_trials

TRUTH = {
    "thread_friction": 0.2,
    "pad_friction": 0.8,
    "grip_force": 13.0,
    "wrist_friction": 1.6,
    "delay": 0.008,
}
X = np.array([1.0, 0.0, 0.0])


def test_poses_round_trip() -> None:
    rng = np.random.default_rng(0)
    c = rng.uniform(-1, 1, (20, 6)) * [50, 5, 5, 20, 20, 170]
    T = poses.from_mating(c)
    np.testing.assert_allclose(np.stack([poses.mating(x[None])[0] for x in T]), c, atol=1e-9)
    np.testing.assert_allclose(poses.from_pose(poses.to_pose(T)), T, atol=1e-12)
    np.testing.assert_allclose(poses.inv(T) @ T, np.tile(np.eye(4), (20, 1, 1)), atol=1e-12)


def test_kinematics_is_the_model_the_recordings_use() -> None:
    kinematics = pytest.importorskip("g7_openarm_optitrack.kinematics")
    try:
        reference = kinematics.TcpKinematics()
    except (OSError, RuntimeError) as error:  # PinnZoo is built for Linux only
        pytest.skip(str(error))
    q = np.random.default_rng(1).uniform(-1, 1, (50, 7))
    for arm, tip in (("left", "L_tcp"), ("right", "R_tcp")):
        kin = ArmKinematics(toy.REPO / toy.URDF, tip)
        np.testing.assert_allclose(kin.fk(q), reference.tcp(arm, q), atol=1e-6)


def test_jacobian_and_ik() -> None:
    kin = ArmKinematics(toy.REPO / toy.URDF, "R_tcp")
    rng = np.random.default_rng(2)
    q = toy.WORK + rng.uniform(-0.2, 0.2, 7)
    J, T, h = kin.jacobian(q), kin.fk(q), 1e-6
    for j in range(7):
        moved = kin.fk(q + h * np.eye(7)[j])
        np.testing.assert_allclose((moved[:3, 3] - T[:3, 3]) / h, J[:3, j], atol=1e-5)
        np.testing.assert_allclose(poses.rotvec(moved @ poses.inv(T)) / h, J[3:, j], atol=1e-5)
    goal = kin.fk(q + rng.uniform(-0.1, 0.1, 7))
    np.testing.assert_allclose(kin.fk(kin.ik(goal, q)), goal, atol=1e-7)


@pytest.mark.parametrize("turned", [-25.0, 4.0, 29.0, 61.0])
def test_seat_puts_a_flat_on_the_pad(turned: float) -> None:
    part = Part(usd="", fold=6, flat_angle=10.0)
    # Flats at 10 + 60 k deg; the hand found the part turned, a little tilted and off centre.
    ideal = poses.about_z(np.radians(-10.0))
    found = (
        ideal
        @ poses.from_mating([58.0, 0.1, 0.0, 0.3, 0.4, 0.0])
        @ poses.about_z(np.radians(turned))
    )
    seated, turn = seat(found, part, X)
    normal = seated[:3, :3].T @ X
    angle = np.degrees(np.arctan2(normal[1], normal[0])) - 10.0
    assert abs((angle + 30) % 60 - 30) < 1e-6 and abs(normal[2]) < 1e-9
    assert abs(seated[0, 3]) < 1e-12 and abs(turn) <= 30.0
    assert abs((turn + turned + 30) % 60 - 30) < 0.2


def test_couple_keeps_the_thread_and_undoes_itself() -> None:
    helix = Coupling("helix", lead=2.0, pitch=2.0, phase=0.3, mated_modes=(2,))
    measured = np.array([7.37, 0.05, -0.1, 0.2, -0.3, 500.0])
    c, turn = couple(measured, 12.0, 0.9, True, helix)
    assert abs((c[0] - c[5] * 2 / 360 - 0.3 + 1) % 2 - 1) < 1e-9
    assert abs(c[0] - measured[0]) < 1.0 and np.all(c[1:5] == 0)
    # Off the thread nothing is moved, only turned into the models' frames.
    c, turn = couple(measured, 12.0, 0.9, False, helix)
    back = poses.about_z(np.radians(turn)) @ poses.from_mating(c) @ poses.about_z(np.radians(-12.0))
    np.testing.assert_allclose(back, poses.from_mating(measured), atol=1e-12)
    c, _ = couple(measured, 12.0, None, True, Coupling("keyed"))
    assert abs((c[5] + 180) % 360 - 180) < 1e-9 and c[0] == measured[0]


def test_cmaes_finds_a_narrow_valley_and_a_corner() -> None:
    rng = np.random.default_rng(3)
    B = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    H = B @ np.diag(np.geomspace(1, 1e3, 6)) @ B.T
    goal = np.array([0.3, 0.7, 0.5, 0.6, 0.4, 0.2])
    cma = CMAES(np.full(6, 0.5), 0.2, 12, seed=1)
    for _ in range(150):
        x = cma.ask() - goal
        cma.tell(np.einsum("ni,ij,nj->n", x, H, x))
    np.testing.assert_allclose(cma.mean, goal, atol=1e-3)
    cma = CMAES(np.full(3, 0.5), 0.2, 10, seed=2)
    for _ in range(80):
        cma.tell(np.sum((cma.ask() - np.array([-0.5, 0.5, 1.4])) ** 2, axis=1))
    np.testing.assert_allclose(np.clip(cma.mean, 0, 1), [0.0, 0.5, 1.0], atol=0.02)


@pytest.fixture(scope="module")
def problem(tmp_path_factory: pytest.TempPathFactory) -> Problem:
    what, folder = toy.task(fields=toy.FIELDS), tmp_path_factory.mktemp("trials")
    # The thread's friction from a measurement before, or all three frictions show up as one.
    space = ParameterSpace(
        replace(p, initial=TRUTH[p.name], prior=0.05) if p.name == "thread_friction" else p
        for p in what.space.all
    )
    what = replace(what, space=space)
    sim = toy.Toy(what)
    for seed in range(4):
        toy.record(sim, folder / f"trial{seed}.npz", TRUTH, seed)
    trials = load_trials(sorted(folder.glob("*.npz")), what)
    windows = cut(trials, what)
    # A dropout costs the windows around it, no more.
    assert 4 * 12 < len(windows) < 4 * 18
    return Problem(what, sim, trials, choose(windows, trials, 16), Placer(what, str(toy.REPO)))


def test_truth_fits_up_to_the_noise(problem: Problem) -> None:
    space = problem.task.space
    points = np.stack([space.to_unit(TRUTH), space.initial()])
    at_truth, at_start = problem.cost(points)
    assert at_truth < 2.0 < at_start
    errors = problem.loss.errors(problem.replay(points[:1]))
    assert np.median(errors["position"]) < 0.15 and np.median(errors["rotation"]) < 0.3


def test_search_and_what_cannot_be_told_apart(problem: Problem) -> None:
    space = problem.task.space
    found = search(problem, generations=30, size=16, seed=1)
    values = {k: float(v[0]) for k, v in space.values(found.best).items()}
    assert values["wrist_friction"] == pytest.approx(TRUTH["wrist_friction"], rel=0.1)
    assert values["delay"] == pytest.approx(TRUTH["delay"], abs=0.002)
    # Friction and grip force of the pads only show up as their product.
    result = analyse(problem, found.best)
    tied = {frozenset(pair[:2]) for pair in result.tied()}
    assert frozenset(("pad_friction", "grip_force")) in tied
    i, j = (space.names.index(k) for k in ("pad_friction", "grip_force"))
    a, std = result.constrained(i, j)
    assert a == pytest.approx(1.0, abs=0.1) and std < 0.3 * result.std[i]
    assert not result.unknown()[space.names.index("wrist_friction")]
    assert not result.unknown()[space.names.index("delay")]


def test_mark_offset_moves_the_part_in_the_hand_only(tmp_path: Path) -> None:
    what = toy.task(fields=toy.FIELDS)
    toy.record(toy.Toy(what), tmp_path / "a.npz", TRUTH, 0, noise=0.0)
    nut = replace(what.parts["nut"], mark_offset=0.018)
    moved = replace(what, parts=what.parts | {"nut": nut})
    a, b = (load_trials([tmp_path / "a.npz"], t)[0] for t in (what, moved))
    c, d = poses.mating(a.in_hand[a.seen]), poses.mating(b.in_hand[b.seen])
    np.testing.assert_allclose(d[:, 0] - c[:, 0], 18.0, atol=0.01)
    c, d = poses.mating(a.relative[a.seen]), poses.mating(b.relative[b.seen])
    np.testing.assert_allclose(d[:, [0, 5]], c[:, [0, 5]], atol=0.02)


def test_check_tells_that_nobody_measured_the_mark_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    what = toy.task(fields=toy.FIELDS)
    toy.record(toy.Toy(what), tmp_path / "a.npz", TRUTH, 0, noise=0.0)
    args = argparse.Namespace(task="nut.toml", trials=[str(tmp_path / "a.npz")])
    for offset, told in ((0.0, True), (0.018, False)):
        nut = replace(what.parts["nut"], mark_offset=offset)
        task = replace(what, parts=what.parts | {"nut": nut})
        monkeypatch.setattr(cli, "load", lambda _, task=task: task)
        cli.cmd_check(args)
        assert ("without a measured mark_offset" in capsys.readouterr().out) == told


def test_every_folder_has_its_own_thread_starts(tmp_path: Path) -> None:
    what = toy.task(fields=toy.FIELDS)
    field = {**{k: k for k in ("moving_pose", "moving_in_right")}, **toy.FIELDS}
    turns = {"a": 0.0, "b": 100.0}
    for name, turn in turns.items():
        (tmp_path / name).mkdir()
        file = tmp_path / name / f"{name}.npz"
        toy.record(toy.Toy(what), file, TRUTH, 0, noise=0.0)
        with np.load(file) as f:
            data = dict(f)
        for key in (field["moving_pose"], field["moving_in_right"]):
            ok = np.all(np.isfinite(data[key]), axis=1)
            T = poses.from_pose(data[key][ok]) @ poses.about_z(np.radians(turn))
            data[key][ok] = poses.to_pose(T)
        np.savez(file, **data)
    files = [tmp_path / "a" / "a.npz", tmp_path / "b" / "b.npz"]
    alone = [load_trials([f], what)[0].phase for f in files]
    assert [t.phase for t in load_trials(files, what)] == alone
    assert alone[0] is not None and alone[1] is not None
    off = alone[1] - alone[0] + what.coupling.lead * turns["b"] / 360.0
    pitch = what.coupling.pitch
    assert abs((off + pitch / 2) % pitch - pitch / 2) < 0.01
    files[1] = files[1].rename(tmp_path / "a" / "b.npz")
    with pytest.warns(UserWarning, match="another calibration"):
        load_trials(files, what)


def test_task_files_load() -> None:
    folder = toy.REPO / "real2sim"
    names = [p for p in folder.glob("*.toml") if p.stem != "robot"]
    assert names
    for path in names:
        what = task_file.load(path)
        assert len(what.space) > 3 and what.parts[what.moving].usd


def test_task_file_mistakes_are_named(tmp_path: Path) -> None:
    text = (toy.REPO / "real2sim/m16_nut.toml").read_text(encoding="utf-8")
    robot = (toy.REPO / "real2sim/robot.toml").read_text(encoding="utf-8")
    (tmp_path / "robot.toml").write_text(robot, encoding="utf-8")
    for old, new, message in (
        ('kind = "helix"', 'kind = "screw"', "coupling.kind"),
        ('between = ["nut", "bolt"]', 'between = ["nut", "table"]', "table"),
        ("lead = 2.0", "led = 2.0", "led"),
        ('channels = ["s", "x", "y"]', 'channels = ["z"]', "channels"),
    ):
        assert old in text
        (tmp_path / "bad.toml").write_text(text.replace(old, new, 1), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            task_file.load(tmp_path / "bad.toml")


def test_included_task_replaces_only_the_parameters_it_names() -> None:
    nut, left = (
        task_file.load(toy.REPO / f"real2sim/{n}.toml") for n in ("m16_nut", "m16_nut_left")
    )
    old, new = ({p.name: p for p in t.space.all} for t in (nut, left))
    assert set(new) - set(old) == {"left_pad_friction", "left_pad_stiffness", "left_grip_force"}
    assert new["thread_friction"] == old["thread_friction"]
    assert len(new["wrist_friction"].joints) == 2 * len(old["wrist_friction"].joints)
    assert left.robot == nut.robot  # through two includes
    assert left.coupling == nut.coupling


def test_a_task_can_change_one_number_of_an_included_part(tmp_path: Path) -> None:
    shared = toy.REPO / "real2sim/m16_nut.toml"
    mine = tmp_path / "mine.toml"
    mine.write_text(f'include = "{shared.as_posix()}"\n[parts.nut]\nmark_offset = -0.018\n')
    old, new = task_file.load(shared), task_file.load(mine)
    assert new.parts == {**old.parts, "nut": replace(old.parts["nut"], mark_offset=-0.018)}
