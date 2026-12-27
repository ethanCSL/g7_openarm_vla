"""The contact model with made-up trials: what goes in, what comes out, and that it can learn."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from g7_openarm_dynamics import (
    COORDINATES,
    ContactModel,
    Window,
    examine,
    frames,
    labels,
    recorded,
    settings,
)
from g7_openarm_dynamics.drive import Body, Correction, script
from g7_openarm_dynamics.inputs import Setup, look, plan
from g7_openarm_dynamics.model import About, Settings, _squeezed
from g7_openarm_dynamics.pool import Errors, Pool, transform
from g7_openarm_dynamics.rollout import SIGNALS, Rollout, way_in_hand
from g7_openarm_dynamics.train import Training, fit
from g7_openarm_real2sim import poses
from g7_openarm_real2sim import task as task_file
from g7_openarm_real2sim.kinematics import ArmKinematics
from g7_openarm_real2sim.programme import coordinates

REPO = Path(__file__).resolve().parents[3]
URDF = REPO / "modules/g7_openarm_mujoco/src/g7_openarm_mujoco/model/urdf/g7_openarm.urdf"
TIPS = ("L_tcp", "R_tcp")
WORK = np.array([0.15, 0.0, 0.0, -1.42, 0.0, 0.0, 0.0])
LEFT = np.array([0.5, 0.3, 0.2, -1.2, 0.1, 0.1, 0.2])
SMALL = Settings(members=2, width=16, features=16, hidden=24)


@pytest.fixture(scope="module")
def arms() -> frames.Arms:
    return frames.Arms.from_urdf(URDF, TIPS)


def trial(seed: int, holder: str = "fixture", ticks: int = 160) -> Rollout:
    """The right hand goes to and fro; the part goes with it, but only ``STOP`` deep, where it is
    held up by a spring of 1 N/mm that the motors feel."""
    rng = np.random.default_rng(seed)
    left, right = (ArmKinematics(URDF, tip) for tip in TIPS)
    q = np.zeros((ticks, 14))
    q[:, :7], q[:, 7:] = LEFT, WORK
    t = np.arange(ticks) / 100.0
    q[:, 7] += 0.03 * np.sin(2 * np.pi * rng.uniform(0.4, 1.2) * t + rng.uniform(0, 6))
    q[:, 11] += 0.1 * np.sin(2 * np.pi * rng.uniform(0.4, 1.2) * t)
    in_hand = poses.from_mating([60.0, 0, 0, 0, 0, 0])
    hole = right.fk(WORK) @ in_hand
    holder_now = left.fk(q[:, :7]) if holder == "left" else np.tile(np.eye(4), (ticks, 1, 1))
    axis = np.linalg.inv(holder_now[0]) @ hole
    part = right.fk(q[:, 7:]) @ in_hand
    pose = poses.mating(np.linalg.inv(holder_now @ axis) @ part)
    load = np.zeros((ticks, 6))
    load[:, 0] = -np.maximum(pose[:, 0], 0.0)
    torque = np.zeros((ticks, 14))
    for k in range(ticks):
        J = right.jacobian(q[k, 7:])
        force = hole[:3, 2] * load[k, 0]
        arm = part[k, :3, 3] - right.fk(q[k, 7:])[:3, 3]
        torque[k, 7:] = -(J[:3].T @ force + J[3:].T @ np.cross(arm, force))
    dq = np.gradient(q, 0.01, axis=0)
    o = np.zeros((ticks, 14))
    signals = {"q": q, "dq": dq, "tau": torque, "q_cmd": q, "dq_cmd": dq, "tau_cmd": o}
    signals |= {"kp": o + 50.0, "kd": o + 1.0}
    signals |= {"grip": np.zeros((ticks, 2)), "grip_cmd": np.zeros((ticks, 2))}
    mode = labels.modes(pose, load, pose[:, 0] > 2.0, 100.0, "free", labels.Limits())
    info = {"holder": holder, "moving": 1, "kind": "free", "hz": 100.0}
    return Rollout(
        signals,
        axis,
        np.tile(in_hand, (ticks, 1, 1)),
        pose,
        load,
        mode,
        np.zeros((ticks, 2), np.int8),
        info,
    )


def window(n: int = 3, h: int = 50, seed: int = 0) -> Window:
    rng = np.random.default_rng(seed)
    q = np.tile(np.r_[LEFT, WORK], (n, h, 1)) + rng.normal(0, 0.01, (n, h, 14))
    other = {k: rng.normal(0, 0.1, (n, h, 14)) for k in SIGNALS[1:8]}
    grip = {k: rng.random((n, h, 2)) for k in ("grip", "grip_cmd")}
    T = np.tile(poses.from_mating([60.0, 0, 0, 0, 0, 0]), (n, 1, 1))
    return Window(q=q, **(other | {"q_cmd": q + 0.005}), **grip, axis=T, in_hand=T)


# ---------------------------------------------------------------- frames


def test_the_arms_are_those_of_real2sim(arms: frames.Arms) -> None:
    q = np.random.default_rng(0).uniform(-0.5, 0.5, (5, 14))
    R, p, J = deepcopy(arms).double()(torch.as_tensor(q), (1, 0), True)
    assert J is not None
    for side, column in ((1, 0), (0, 1)):
        kin = ArmKinematics(URDF, TIPS[side])
        for k in range(5):
            own = q[k, 7 * side : 7 * side + 7]
            T = kin.fk(own)
            np.testing.assert_allclose(p[k, column], T[:3, 3], atol=1e-7)
            np.testing.assert_allclose(R[k, column], T[:3, :3], atol=1e-7)
            np.testing.assert_allclose(J[k, column], kin.jacobian(own), atol=1e-7)


def test_coordinates_are_those_of_real2sim() -> None:
    wanted = np.random.default_rng(1).uniform(-1, 1, (20, 6)) * [20, 5, 5, 8, 8, 170]
    T = np.stack([poses.from_mating(c) for c in wanted])
    o = torch.zeros(20, 3, dtype=torch.float64)
    eye = torch.eye(3, dtype=torch.float64).expand(20, 3, 3)
    got = frames.coordinates(torch.as_tensor(T[:, :3, :3]), torch.as_tensor(T[:, :3, 3]), eye, o)
    off = got.numpy() - poses.mating(T)
    off[:, 5] = (off[:, 5] + 180.0) % 360.0 - 180.0  # that one is unwrapped along the samples
    np.testing.assert_allclose(off, 0.0, atol=1e-6)


@pytest.mark.parametrize("holder", ["fixture", "left"])
def test_how_the_frames_are_turned_does_not_matter(arms: frames.Arms, holder: str) -> None:
    """Whoever turns the fixed one about the axis gets the same answers along the axes as they
    turned them; and a nut may be in the hand with its thread starting anywhere."""
    torch.manual_seed(0)
    model = ContactModel(arms, Setup(holder), SMALL, About()).eval()
    w = window(4).map(lambda x: torch.as_tensor(x).float())
    by = torch.tensor([0.0, 35.0, 140.0, 290.0])
    about = torch.zeros(4, 6)
    about[:, 5] = by
    other = replace(w, axis=w.axis @ transform(about))
    q_cmd, grip = w.q_cmd[:, -8:] + 0.01, w.grip_cmd[:, -8:]
    a, b = model.read(w), model.read(other)
    torch.testing.assert_close(a.mode, b.mode, atol=1e-4, rtol=0)
    torch.testing.assert_close(a.features, b.features, atol=1e-3, rtol=0)
    off = frames.wrapped(frames.placed(a.pose, by) - b.pose)
    assert off.abs().max() < 1e-2
    a, b = model.ahead(w, q_cmd, grip), model.ahead(other, q_cmd, grip)
    for name in ("pose", "load"):
        x, y = getattr(a, name), getattr(b, name)
        torch.testing.assert_close(frames.turned(x, by[:, None]), y, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(a.doubt, b.doubt, atol=1e-3, rtol=1e-3)
    nut = replace(w, in_hand=w.in_hand @ transform(about))
    b, a = model.read(nut), model.read(w)
    torch.testing.assert_close(a.features, b.features, atol=1e-3, rtol=0)
    assert frames.wrapped(a.pose + about - b.pose).abs().max() < 1e-2
    b, a = model.ahead(nut, q_cmd, grip), model.ahead(w, q_cmd, grip)
    torch.testing.assert_close(a.pose, b.pose, atol=1e-3, rtol=1e-3)
    keyed = ContactModel(arms, Setup(holder, level=False), SMALL, About()).eval()
    assert (keyed.read(w).features - keyed.read(other).features).abs().max() > 1e-2


@pytest.mark.parametrize("hands", [(1,), (1, 0)])
def test_the_load_is_found_in_the_torques(arms: frames.Arms, hands: tuple[int, ...]) -> None:
    r = trial(3)
    deep = int(np.argmin(r.load[:, 0]))
    q = torch.as_tensor(r.signals["q"][deep : deep + 1]).float()
    axis = (
        r.axis if len(hands) == 1 else np.linalg.inv(ArmKinematics(URDF, "L_tcp").fk(LEFT)) @ r.axis
    )
    T = [torch.as_tensor(x[None]).float() for x in (axis, r.in_hand[deep])]
    at = frames.Contact(arms, q, *T, hands, True)
    np.testing.assert_allclose(at.coordinates[0], r.pose[deep], atol=1e-2)
    torque = torch.as_tensor(r.signals["tau"][deep]).float().reshape(1, 2, 7)[:, list(hands)]
    load = frames.wrenches(at.levers(), torque)[0, 0]
    np.testing.assert_allclose(load, r.load[deep], atol=0.05 * abs(r.load[deep, 0]) + 0.02)


def test_small_errors_of_a_frame() -> None:
    c = np.array([1.0, -2.0, 0.5, 0.6, -0.4, 30.0])
    T = transform(torch.as_tensor(c[None]))[0].numpy()
    np.testing.assert_allclose(poses.mating(T[None])[0], c, atol=1e-6)


# ---------------------------------------------------------------- labels


def test_modes() -> None:
    t = np.arange(400) / 100.0
    s = np.interp(t, [0, 1, 2, 3, 4], [-10.0, 0.0, 5.0, 5.0, 8.0])
    pose, load = np.zeros((400, 6)), np.zeros((400, 6))
    pose[:, 0] = s
    load[80:, 0] = -1.0
    load[200:300, 0] = -10.0
    mode = labels.modes(pose, load, s > 2.0, 100.0, "free", labels.Limits())
    assert list(mode[[10, 95, 180, 250, 380]]) == [
        labels.APART,
        labels.TOUCHING,
        labels.MATED,
        labels.STUCK,
        labels.MATED,
    ]


def test_slips_only_count_in_a_closed_hand() -> None:
    T = np.stack([poses.from_mating([0.05 * k, 0, 0, 0, 0, 0]) for k in range(100)])
    closed = np.arange(100) < 50
    slip = labels.slips(way_in_hand(T), closed, 100.0, labels.Limits())
    assert slip[20, 1] == 1 and slip[80, 1] == 0 and not slip[:, 0].any()


# ---------------------------------------------------------------- the model


@pytest.mark.parametrize("groups", [("frame", "joint"), ("frame",), ("joint",), ("raw",)])
@pytest.mark.parametrize("holder", ["fixture", "left"])
def test_it_answers_in_kind(arms: frames.Arms, tmp_path: Path, holder: str, groups: tuple) -> None:
    model = ContactModel(arms, Setup(holder, 1, groups), SMALL, About("toy")).eval()
    model.save(tmp_path / "m.pt")
    model = ContactModel.load(tmp_path / "m.pt")
    assert (model.holder, model.task, model.members, model.setup.groups) == (
        holder,
        "toy",
        2,
        groups,
    )
    w = window()
    q_cmd, grip_cmd = np.tile(w.q_cmd[:, -1:], (1, 4, 1)), np.zeros((3, 4, 2))
    reading, ahead = model.read(w), model.ahead(w, q_cmd, grip_cmd)
    assert isinstance(reading.mode, np.ndarray) and reading.features.shape == (3, 16)
    np.testing.assert_allclose(reading.mode.sum(1), 1.0, atol=1e-5)
    assert ahead.pose.shape == ahead.load_sd.shape == (2, 3, 4, len(COORDINATES))
    assert ahead.q.shape == (2, 3, 4, 14) and ahead.doubt.shape == (3, 4)
    later = model.advance(w, q_cmd, grip_cmd, member=1)
    np.testing.assert_allclose(later.q[:, :-4], w.q[:, 4:], atol=1e-6)
    np.testing.assert_allclose(later.q[:, -4:], ahead.q[1], atol=1e-6)
    still = [j for j in range(14) if j not in model.setup.joints]
    np.testing.assert_allclose(later.q[:, -1, still], w.q[:, -1, still], atol=1e-6)
    tensor = model.read(w.map(torch.as_tensor))
    np.testing.assert_allclose(tensor.pose, reading.pose, atol=1e-5)
    with pytest.raises(ValueError, match="history"):
        model.read(w.map(lambda x: x[:, 1:] if x.shape[1] == 50 else x))
    with pytest.raises(ValueError, match="ticks ahead"):
        model.ahead(w, np.zeros((3, 11, 14)), np.zeros((3, 11, 2)))


def test_no_sample_knows_a_later_command(arms: frames.Arms) -> None:
    model = ContactModel(arms, Setup(), SMALL, About()).eval()
    w = window()
    a = np.tile(w.q_cmd[:, -1:], (1, 10, 1))
    b = a.copy()
    b[:, 6:] += 0.02
    first, second = (model.ahead(w, x, np.zeros((3, 10, 2))).pose for x in (a, b))
    np.testing.assert_allclose(first[:, :, :6], second[:, :, :6], atol=1e-6)
    assert np.abs(first[:, :, 6:] - second[:, :, 6:]).max() > 1e-6


def test_the_members_share_nothing(arms: frames.Arms) -> None:
    model = ContactModel(arms, Setup(), SMALL, About())
    w = window().map(lambda x: torch.as_tensor(x).float())
    q_cmd = w.q_cmd[:, -1:].expand(-1, 10, -1)
    *fed, _ = model.prepared(w, q_cmd, torch.zeros(3, 10, 2))
    model.net(*fed).parts[0].sum().backward()
    for name, p in model.net.named_parameters():
        if p.grad is not None:
            own = p.grad.reshape(2, -1)
            assert own[1].abs().max() == 0, name
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.net.parameters())


def test_the_plan_starts_where_the_window_ends(arms: frames.Arms) -> None:
    setup, w = Setup(), window().map(lambda x: torch.as_tensor(x).float())
    seen = look(arms, w, setup)
    still = w.q_cmd[:, -1:].expand(-1, 10, -1)
    a, carried = plan(arms, w, seen, still, w.grip_cmd[:, -1:].expand(-1, 10, -1), setup)
    np.testing.assert_allclose(a[:, 0], a[:, 9], atol=1e-4)
    np.testing.assert_allclose(carried, 0.0, atol=1e-3)


def test_a_plan_carries_the_parts_as_far_as_the_hand_goes(arms: frames.Arms) -> None:
    setup, w = Setup(), window().map(lambda x: torch.as_tensor(x).float())
    kin = ArmKinematics(URDF, "R_tcp")
    q = w.q_cmd[:, -1:].expand(-1, 10, -1).clone()
    q[..., 7] += 0.02 * torch.arange(1, 11)
    _, carried = plan(arms, w, look(arms, w, setup), q, torch.zeros(3, 10, 2), setup)
    held = w.in_hand[0].double().numpy()
    a, b = (kin.fk(x[0, 7:].double().numpy()) @ held for x in (w.q_cmd[:, -1], q[:, -1]))
    way = np.linalg.norm(carried[0, -1, :3])
    assert way == pytest.approx(np.linalg.norm(b[:3, 3] - a[:3, 3]) * 1e3, rel=1e-3)
    np.testing.assert_allclose(carried[..., 6], 0.02 * torch.arange(1, 11).expand(3, -1), atol=1e-6)
    np.testing.assert_allclose(carried[..., 13], 2.0, atol=1e-4)


def test_far_inputs_are_squeezed_but_stay_in_order() -> None:
    x = torch.linspace(-60, 60, 241)
    y = _squeezed(x)
    assert torch.all(torch.diff(y) > 0) and y.abs().max() < 9
    near = x.abs() <= 4
    np.testing.assert_allclose(y[near], x[near])


def test_trials_can_begin_further_away() -> None:
    task = task_file.load(REPO / "real2sim/peg_in_hole.toml")
    far = []
    for seed in range(20):
        moves, start = script(task, np.random.default_rng(seed), 4.0, approached=1.0)
        coords, _ = coordinates(start, moves, 100.0)
        far.append(np.linalg.norm(start[1:3]))
        speed = np.linalg.norm(np.diff(coords[:250, :3], axis=0), axis=1).max() * 100.0
        assert speed < 750 and coords[:, 0].min() < -1.0 and start[0] < 0
    assert min(far) >= 20.0 and max(far) <= 150.0
    near = script(task, np.random.default_rng(0), 4.0)[1]
    assert np.linalg.norm(near[1:3]) < 20.0


# ---------------------------------------------------------------- data and training


def test_rollouts_survive_a_file(tmp_path: Path) -> None:
    r = trial(0)
    r.save(tmp_path / "a.npz")
    same = Rollout.load_file(tmp_path / "a.npz")
    np.testing.assert_allclose(same.pose, r.pose, atol=1e-4)
    np.testing.assert_array_equal(same.mode, r.mode)
    assert same.info == r.info


def test_a_rollout_without_labels_gets_them(tmp_path: Path) -> None:
    r = trial(0)
    r.save(tmp_path / "a.npz")
    with np.load(tmp_path / "a.npz") as f:
        data = {k: f[k] for k in f.files if k not in ("mode", "slip")}
    np.savez(tmp_path / "b.npz", **data, mated=r.pose[:, 0] > 2.0)
    np.testing.assert_array_equal(Rollout.load_file(tmp_path / "b.npz").mode, r.mode)
    np.savez(tmp_path / "c.npz", **data)
    with pytest.raises(ValueError, match="mated"):
        Rollout.load_file(tmp_path / "c.npz")


def test_windows_do_not_cross_trials_or_gaps() -> None:
    a, b = trial(0), trial(1)
    b.pose[90] = np.nan
    pool = Pool([a, b], 50, 10, "cpu")
    ends = set(pool.ends.tolist())
    assert ends == {*range(49, 150), *range(160 + 49, 160 + 80), *range(160 + 91, 160 + 150)}
    g = torch.Generator().manual_seed(0)
    w, q_cmd, _, truth = pool.draw(torch.tensor([49, 160 + 60]), Errors().none(), g)
    np.testing.assert_allclose(w.q[1], b.signals["q"][11:61], atol=1e-6)
    np.testing.assert_allclose(q_cmd[1], b.signals["q_cmd"][61:71], atol=1e-6)
    np.testing.assert_allclose(truth.way[1, -1], b.pose[70] - b.pose[60], atol=1e-3)


@pytest.mark.parametrize("holder", ["fixture", "left"])
def test_it_learns(arms: frames.Arms, holder: str) -> None:
    torch.manual_seed(0)
    learn, check = (
        Pool([trial(s, holder) for s in seeds], 50, 10, "cpu")
        for seeds in (range(12), range(20, 24))
    )
    cfg = Training(steps=150, batch=128, rate=5e-3)
    said: list[str] = []
    model = fit(arms, learn, check, Setup(holder), SMALL, cfg, Errors(), About(), said.append)
    r = examine.examine(model, check, Errors(), 400)
    way = r["way"]["s mm"]
    assert way["model"][-1] < 0.5 * way["nothing"][-1]
    assert r["load"]["force N"][-1] < 0.6 * r["load"]["nothing"][0]
    assert 0.5 < r["doubt"]["mean"] < 2.0
    assert len(said) == 8
    far = examine.long(model, check, Errors(), 100, rounds=3)
    assert len(far["model"]["s mm"]) == 3
    # A recording knows no load: it must be learned from all the same.
    for x in (known := [trial(s, holder) for s in range(30, 34)]):
        x.load[:] = np.nan
    real = Pool(known, 50, 10, "cpu")
    again = fit(
        arms, learn, check, Setup(holder), SMALL, replace(cfg, steps=8, hide=0.0), Errors(),
        About(), said.append, start=model, real=real,
    )  # fmt: skip
    assert all(torch.isfinite(p).all() for p in again.parameters())


# ---------------------------------------------------------------- how the arm is told to move


def test_a_correction_keeps_to_its_limits() -> None:
    c = Correction(without=0.0)
    x = c.draw(np.random.default_rng(0), 800, 100.0)
    assert np.all(np.abs(x) <= np.array(c.size) + 1e-9)
    step = np.abs(np.diff(x, axis=0)).max(0)
    assert np.all(step <= np.array(c.rate) * c.every + 1e-9) and step.max() > 0
    assert not x[:15].any()


def test_a_hand_that_is_held_back_is_pushed_harder_with_time() -> None:
    kin = ArmKinematics(URDF, "R_tcp")
    body = Body(kin, WORK, 100.0)
    goal = kin.fk(WORK) @ poses.from_mating([5.0, 0, 0, 0, 0, 0])
    ahead = []
    for _ in range(200):  # the arm does not move at all
        q, *_ = body.step(WORK, body.ask(WORK, goal))
        ahead.append(np.abs(q - WORK).max())
    assert ahead[60] > 1.5 * ahead[30] > 0
    assert ahead[-1] < 0.12  # where the lowlevel lets go


# ---------------------------------------------------------------- files


@pytest.mark.parametrize("name", ["peg", "nut", "nut_left"])
def test_the_files_can_be_read(name: str) -> None:
    r = settings.load(REPO / f"contact_model/{name}.toml")
    assert (r.setup.holder == "left") == (len(r.plan.other) == 7) == (name == "nut_left")


def test_a_misspelt_key_is_found(tmp_path: Path) -> None:
    task = REPO / "real2sim/peg_in_hole.toml"
    (tmp_path / "a.toml").write_text(f"task = '{task.as_posix()}'\n[network]\nmember = 3\n")
    with pytest.raises(ValueError, match="member"):
        settings.load(tmp_path / "a.toml")


def recording(tmp_path: Path, hold: int) -> tuple[Path, task_file.Task]:
    """A nut on its thread in a fixture. The hand stands still, told to turn by 20 deg/s up to
    sample ``hold`` and then to stay where that ends; g7_openarm_contact calls all of it jammed."""
    task = task_file.load(REPO / "real2sim/m16_nut.toml")
    right, n = ArmKinematics(URDF, TIPS[1]), 200
    q = np.tile(np.concatenate([LEFT, WORK]), (n, 1))
    told = q.copy()
    told[:, 11] += np.radians(20.0) * np.minimum(np.arange(n), hold) / 100.0
    # The nut points where joint 5 does.
    turning = right.jacobian(WORK)[3:, 4]
    tcp = right.fk(WORK)
    in_hand = poses.frame(tcp[:3, :3].T @ turning, tcp[:3, :3].T @ turning * 0.06)
    bolt = tcp @ in_hand @ poses.inv(poses.from_mating([4.0, 0, 0, 0, 0, 30.0]))
    o, two = np.zeros((n, 14)), np.zeros((n, 2))
    ones = np.ones((n, 1))
    data = {
        "t": np.arange(n) / 100.0,
        "nut_pose": ones * poses.to_pose(tcp @ in_hand),
        "bolt_pose": ones * poses.to_pose(bolt),
        "nut_in_right": ones * poses.to_pose(in_hand),
        "mode": np.full(n, 3, np.int8),
        **{"state_q": q, "state_dq": o, "state_tau": o, "state_grip": two},
        **{"cmd_q": told, "cmd_dq": o, "cmd_tau": o, "cmd_kp": o + 50.0, "cmd_kd": o + 1.0},
    }
    path = tmp_path / "nut.npz"
    np.savez(path, info=np.array('{"mark_offset_mm": 0.0}'), **data)
    return path, task


def test_recording_is_jammed_only_while_it_is_told_to_turn(tmp_path: Path) -> None:
    path, task = recording(tmp_path, 120)
    kin = {
        hand: ArmKinematics(URDF, tip) for hand, tip in zip(("left", "right"), TIPS, strict=True)
    }
    (found,) = recorded.rollouts([path], task, kin)
    np.testing.assert_allclose(found.pose[50], [4.0, 0, 0, 0, 0, 30.0], atol=1e-6)
    assert (found.mode[:115] == labels.STUCK).all()
    assert (found.mode[130:] == labels.UNKNOWN).all()
    assert np.isnan(found.load).all()
    assert found.info["holder"] == "fixture"
