"""The simulator without surfaces, and the whole way from a rehearsal to the parameters."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import toy

from g7_openarm_real2sim import poses, rehearsal
from g7_openarm_real2sim import task as task_file
from g7_openarm_real2sim.identify import Problem
from g7_openarm_real2sim.isaac import parts
from g7_openarm_real2sim.kinematics import ArmKinematics
from g7_openarm_real2sim.placement import Placer
from g7_openarm_real2sim.simulator import Batch
from g7_openarm_real2sim.task import Task
from g7_openarm_real2sim.trials import choose, cut, load_trials

mujoco_sim = pytest.importorskip("g7_openarm_real2sim.mujoco_sim")

NUT, PEG = "m16_nut", "peg_in_hole"
KP, KD = [150.0, 90.0, 54.0, 54.0, 5.0, 19.0, 18.0], [5.0, 5.0, 4.6, 4.6, 0.3, 0.9, 0.9]


def load(name: str) -> Task:
    what = task_file.load(toy.REPO / f"real2sim/{name}.toml")
    return replace(what, robot=replace(what.robot, urdf=toy.URDF))


@pytest.fixture(scope="module", params=[NUT, PEG])
def sim(request: pytest.FixtureRequest) -> Iterator[mujoco_sim.MujocoSimulator]:
    what = load(request.param)
    made = mujoco_sim.MujocoSimulator(
        what, mujoco_sim.shape_from(what.mujoco), [Path("nowhere"), toy.REPO], workers=2
    )
    yield made
    made.close()


def held(
    what: Task, depth: float, turn: float, push: float, ticks: int = 40, at: float | None = None
) -> Batch:
    """The part in the hand and in the fixed one, turned by ``at`` deg or, without it, as its
    thread wants it; the hand turns by ``turn`` deg and is told to go ``push`` mm along the axis."""
    kin = ArmKinematics(toy.REPO / toy.URDF, "R_tcp")
    H, q = kin.fk(toy.WORK), np.r_[toy.HOME, toy.WORK]
    front = H @ poses.from_mating([what.held_at, 0, 0, 0, 0, 0])
    c = what.coupling
    angle = (depth - c.phase) / c.lead * 360.0 if c.kind == "helix" else 0.0
    angle = angle if at is None else at
    hole = front @ poses.inv(poses.from_mating([depth, 0, 0, 0, 0, angle]))
    pushed = kin.ik(H @ poses.from_mating([push, 0, 0, 0, 0, 0]), toy.WORK)
    goal = np.tile(np.r_[toy.HOME, pushed], (ticks, 1))
    way = np.sign(kin.jacobian(toy.WORK)[3:, 4] @ H[:3, 2])
    goal[:, 11] += way * np.radians(turn) * np.linspace(0, 1, ticks)
    still = np.zeros((ticks, 14))
    return Batch(
        q=q[None],
        dq=np.zeros((1, 14)),
        opening=np.array([[0.03, what.parts[what.moving].finger_at]]),
        age=np.zeros(1),
        moving=(front @ poses.inv(what.parts[what.moving].mating_frame))[None],
        fixed=(hole @ poses.inv(what.parts[what.fixed].mating_frame))[None],
        moving_velocity=np.zeros((1, 6)),
        fixed_velocity=np.zeros((1, 6)),
        command={
            "q": goal[None],
            "dq": still[None],
            "tau": np.tile(_gravity(q), (1, ticks, 1)),
            "kp": np.tile(KP * 2, (1, ticks, 1)),
            "kd": np.tile(KD * 2, (1, ticks, 1)),
        },
        lead=0,
        hz=100.0,
    )


def _gravity(q: np.ndarray) -> np.ndarray:
    import mujoco

    what = load(NUT)
    shape = mujoco_sim.shape_from(what.mujoco)
    w = mujoco_sim._World(what, shape, toy.REPO / shape.model, toy.REPO / toy.URDF)
    w.d.qpos[w.arm_q] = q
    mujoco.mj_forward(w.m, w.d)
    return np.array(w.d.qfrc_bias[w.arm_v])


def coordinates(what: Task, batch: Batch, motion: object) -> np.ndarray:
    a, b = (what.parts[k].mating_frame for k in (what.moving, what.fixed))
    return np.stack(
        [
            poses.mating(poses.inv(f @ b) @ m @ a)
            for f, m in zip(motion.fixed, motion.moving, strict=True)
        ]
    )


def test_the_coupling_leads(sim: mujoco_sim.MujocoSimulator) -> None:
    what = sim.task
    values = {k: v for k, v in what.space.values(what.space.initial()[None]).items()}
    values["wrist_friction"] = np.array([0.3])
    batch = held(what, 9.0, 90.0, 0.0)
    c = coordinates(what, batch, sim.run(batch, values))[0]
    turned, went = c[-1, 5] - c[0, 5], c[-1, 0] - c[0, 0]
    assert turned > 40.0
    assert np.all(np.abs(c[:, 1:3]) < 0.3)  # it stays in the hole
    if what.coupling.kind == "helix":
        assert abs(went - turned * what.coupling.lead / 360.0) < 0.15
    else:
        assert abs(went) < 0.3


@pytest.mark.parametrize(("at", "caught"), [(-75.0, True), (-35.0, False)])
def test_the_nut_drops_onto_the_thread_where_the_starts_meet(
    sim: mujoco_sim.MujocoSimulator, at: float, caught: bool
) -> None:
    what = sim.task
    if what.coupling.kind != "helix":
        pytest.skip("only a thread has a start")
    shape = sim.shape
    assert shape.meets == -45.0
    values = {k: v for k, v in what.space.values(what.space.initial()[None]).items()}
    values["wrist_friction"] = np.array([0.3])
    batch = held(what, 1.3, 90.0, 3.0, ticks=80, at=at)
    c = coordinates(what, batch, sim.run(batch, values))[0]
    assert c[-1, 5] > at + 40.0
    before = c[:, 5] < shape.meets - 5.0
    assert np.all(c[before, 0] < shape.touch + 0.1)  # it rests on the end of the bolt
    off = c[-1, 0] - what.coupling.lead / 360.0 * c[-1, 5] - what.coupling.phase
    off -= what.coupling.pitch * np.round(off / what.coupling.pitch)
    assert (abs(off) < 0.25) == caught


def test_the_rehearsal_has_the_thread_start_of_the_simulation() -> None:
    what = load(NUT)
    start = rehearsal.thread_start(what)
    assert np.degrees(start["phase"]) == pytest.approx(-45.0)
    assert start["touch"] == pytest.approx(1.75)  # on the helix, at that angle
    assert rehearsal.first_turn_finds(what) == pytest.approx((-10.0, 60.0))
    before = replace(what, mujoco={"touch": 2.085, "climb": 0.67})  # as without ``meets``
    start = rehearsal.thread_start(before)
    assert start["touch"] == pytest.approx(2.085)
    assert np.degrees(start["phase"]) == pytest.approx(375.3)


def test_friction_holds_the_peg_and_not_the_nut_in_place(
    sim: mujoco_sim.MujocoSimulator,
) -> None:
    """Pushed along the axis a nut stays on its thread; a peg goes in."""
    what = sim.task
    values = what.space.values(what.space.initial()[None])
    batch = held(what, 9.0, 0.0, 6.0)
    c = coordinates(what, batch, sim.run(batch, values))[0]
    if what.coupling.kind == "helix":
        assert abs(c[-1, 0] - c[0, 0]) < 0.3
    else:
        assert c[-1, 0] - c[0, 0] > 1.0


def test_a_part_waved_about_beside_the_other_one(sim: mujoco_sim.MujocoSimulator) -> None:
    """It meets nothing, although it is level with the end of the other one, and does not creep
    in the hand."""
    what = sim.task
    batch = held(what, -4.0, 0.0, 0.0, ticks=80)
    t = np.arange(80) / 100.0
    batch.command["q"][0, :, 11:] += np.radians(15.0) * np.sin(2 * np.pi * 1.5 * t)[:, None]
    values = {k: v for k, v in what.space.values(what.space.initial()[None]).items()}
    out = []
    for beside in (0.06, 0.5):
        there = batch.fixed.copy()
        there[0, :3, 3] += beside * there[0, :3, 0]
        out.append(sim.run(replace(batch, fixed=there), values))
    np.testing.assert_allclose(out[0].q, out[1].q, atol=1e-9)
    kin = ArmKinematics(toy.REPO / toy.URDF, "R_tcp")
    q, moving = out[0].q[0], out[0].moving[0]
    assert np.degrees(np.ptp(q[:, 13])) > 15.0
    in_hand = np.stack(
        [(poses.inv(kin.fk(a[7:])) @ m)[:3, 3] for a, m in zip(q, moving, strict=True)]
    )
    assert 1e3 * np.linalg.norm(in_hand - in_hand[10], axis=1)[10:].max() < 1.0


def test_same_replay_same_answer(sim: mujoco_sim.MujocoSimulator) -> None:
    """Whatever ran in the process before: the parameters and the state are set completely."""
    what, space = sim.task, sim.task.space
    batch = held(what, 9.0, 60.0, 2.0).pick(np.zeros(3, dtype=int))
    points = np.stack([space.initial(), np.full(len(space), 0.8), space.initial()])
    motion = sim.run(batch, space.values(points))
    np.testing.assert_allclose(motion.moving[0], motion.moving[2], atol=1e-7)
    assert np.abs(motion.moving[0] - motion.moving[1]).max() > 1e-5


@pytest.mark.parametrize("name", [NUT, PEG])
def test_rehearsal_to_cost(name: str, tmp_path: Path) -> None:
    """The truth explains made-up recordings better than the starting values do."""
    kinematics = pytest.importorskip("g7_openarm_optitrack.kinematics")
    try:
        kinematics.TcpKinematics()
    except (OSError, RuntimeError) as error:  # PinnZoo is built for Linux only
        pytest.skip(str(error))
    what = load(name)
    kin = ArmKinematics(toy.REPO / toy.URDF, "R_tcp")
    truth = {k: float(v[0]) for k, v in what.space.values(what.space.initial()[None]).items()}
    truth |= {"wrist_friction": 1.6, "arm_friction": 0.8, "grip_force": 18.0, "delay": 0.006}
    truth |= {"pad_friction": 0.85, "pad_stiffness": 2e4}
    scripts = list(what.motions) or list(rehearsal.SCRIPTS)
    names = [f"{s}{i}" for i, s in enumerate(scripts)]
    programmes = rehearsal.session(kin, what, scripts, seed=0)
    sim = mujoco_sim.MujocoSimulator(
        what, mujoco_sim.shape_from(what.mujoco), [toy.REPO], workers=4
    )
    try:
        n = len(scripts)
        played = sim.play(
            programmes,
            {k: np.full(n, v) for k, v in truth.items()},
            rehearsal.hole_in_base(kin, what),
            np.array([40.0, 10.0])[:n],  # both turn the nut past the start of the thread
            np.ones((n, 14)),
        )
        played.save(tmp_path / "played.npz")
        played = rehearsal.Played.load(tmp_path / "played.npz")
        folder = tmp_path / "trials"
        folder.mkdir()
        files = rehearsal.recordings(played, names, what, folder, seed=0, noise_scale=0.3)
        trials = load_trials(files, what)
        assert all(np.any(t.mated) for t in trials)
        # Where the part is in the hand comes out right although the marks are anywhere.
        ahead = poses.mating(trials[0].in_hand[trials[0].seen][:50])[:, 0]
        assert abs(np.median(ahead) - what.held_at) < 1.0
        windows = choose(cut(trials, what), trials, 24)
        problem = Problem(what, sim, trials, windows, Placer(what, str(toy.REPO)))
        points = np.stack([what.space.to_unit(truth), what.space.initial()])
        at_truth, at_start = problem.cost(points)
    finally:
        sim.close()
    assert at_truth < 0.6 * at_start


def test_parts_are_closed_and_have_the_right_volume() -> None:
    for outline, volume in (
        (parts.peg(16.0, 40.0, 1.0), np.pi * 64 * 40),
        (parts.hole(16.1, 25.0, 40.0, 1.0), np.pi * (400 - 8.05**2) * 25),
    ):
        points, faces = parts.lathe(outline, 128)
        edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
        assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
        assert parts.volume(points, faces) == pytest.approx(volume, rel=0.01)
