"""Recordings to a dataset: the right picture, state and action at every step."""

import json

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
from demo_trials import START, T0, decoded, film, trial

from g7_openarm_contact import recording
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_policy import cli
from g7_openarm_policy.episodes import FIXED_BASE, Unusable, build, longest_run, read_times
from g7_openarm_policy.evaluate import Dataset, describe
from g7_openarm_policy.layout import ACTION, CAMERAS, STATE, from_9d, modality, slices, to_9d
from g7_openarm_utils.hardware_link import STATUS_CMD_HOLD

FPS = 30


@pytest.fixture(scope="module")
def kinematics():
    return TcpKinematics()


@pytest.fixture(scope="module")
def session(tmp_path_factory, kinematics):
    """Three trials, one of them of another task."""
    out = tmp_path_factory.mktemp("recordings")
    trial(out, "nut-1", kinematics, seed=1)
    trial(out, "nut-2", kinematics, seed=2)
    trial(out, "cup-1", kinematics, seed=3, task="把杯子放到盤子上")
    return out


@pytest.fixture(scope="module")
def dataset(session):
    out = session.parent / "dataset"
    cli.main(["convert", str(session), "--out", str(out), "--holdout", "3"])
    return out


def make(session, name, kinematics, **more):
    return build(session / f"{name}.npz", session / "video", CAMERAS, FPS, kinematics, **more)


def frames(path):
    capture, out = cv2.VideoCapture(str(path)), []
    while (got := capture.read())[0]:
        out.append(got[1])
    return out


def test_nine_numbers_are_a_pose_even_when_a_network_wrote_them():
    T = se3.from_pose([0.1, -0.2, 0.3, 0.5, 0.5, -0.5, 0.5])
    np.testing.assert_allclose(from_9d(to_9d(T)), T, atol=1e-12)
    assert to_9d(T)[3:].tolist() == [*T[0, :3], *T[1, :3]]
    bent = from_9d(to_9d(T) * 1.1 + 0.02)
    np.testing.assert_allclose(bent[:3, :3] @ bent[:3, :3].T, np.eye(3), atol=1e-12)
    assert np.linalg.det(bent[:3, :3]) == pytest.approx(1.0)


def test_steps_hold_what_had_arrived_by_then(session, kinematics):
    episode = make(session, "nut-1", kinematics, trim=False)
    rec = recording.load(session / "nut-1.npz", every_body=True)
    seen = {name: read_times(session / "video" / "nut-1" / f"{name}.csv") for name in CAMERAS}
    streams = [rec.state.t, rec.cmd.t, rec.extra["target_t"], rec.extra["odom_t"], *seen.values()]
    grid = max(t[0] for t in streams) + np.arange(len(episode)) / FPS
    for name, t in seen.items():
        shown = t[episode.frames[name]]
        assert np.all(shown <= grid) and np.all(t[episode.frames[name] + 1][:-1] > grid[:-1])
    row = np.searchsorted(rec.state.t, grid, side="right") - 1
    state = {k: episode.state[:, s] for k, s in slices(STATE).items()}
    np.testing.assert_allclose(state["right_arm"], rec.state.data["q"][row, 7:], atol=1e-6)
    np.testing.assert_allclose(state["left_torque"], rec.state.data["tau"][row, :7], atol=1e-6)
    hand = to_9d(kinematics.tcp("right", rec.state.data["q"][row, 7:]))
    np.testing.assert_allclose(state["right_eef"], hand, atol=1e-6)


def test_actions_are_the_followed_targets_seen_from_the_base(session, kinematics):
    episode = make(session, "nut-1", kinematics)
    action = {k: episode.action[:, s] for k, s in slices(ACTION).items()}
    for side in ("left", "right"):  # the odom frame of the recording is turned and moved
        hand = kinematics.tcp(side, action[f"{side}_arm"])
        # The joint command arrived 2 ms after the target, a hundredth of a second at most.
        assert np.abs(to_9d(hand) - action[f"{side}_eef"]).max() < 0.02
    assert set(action["left_gripper"].ravel().round(3).tolist()) == {
        np.float32(0.9),
        np.float32(0.1),
    }
    assert episode.notes == [] and episode.task == "turn the nut onto the bolt"


def test_still_ends_are_cut_but_not_to_the_last_step(session, kinematics):
    whole = make(session, "nut-1", kinematics, trim=False)
    cut = make(session, "nut-1", kinematics)
    assert len(whole) > 7.8 * FPS
    assert 4.0 + 0.2 + 1.2 < len(cut) / FPS < 4.0 + 0.2 + 1.6  # moving, before, after
    np.testing.assert_allclose(cut.state[0, slices(STATE)["left_arm"]], START, atol=0.01)


def test_without_targets_the_hand_poses_come_from_the_joint_command(tmp_path, kinematics):
    rec = trial(tmp_path, "old", kinematics, targets=False)
    episode = build(tmp_path / "old.npz", tmp_path / "video", CAMERAS, FPS, kinematics, trim=False)
    assert any("joint angles in rt/lowcmd" in note for note in episode.notes)
    left = from_9d(episode.action[:, slices(ACTION)["left_eef"]])
    wanted = kinematics.tcp("left", rec.cmd.data["q"][[0, -1], :7])
    np.testing.assert_allclose(left[0], wanted[0], atol=1e-5)
    np.testing.assert_allclose(left[-1], wanted[-1], atol=1e-3)


def test_without_odometry_the_base_stands_where_the_wheels_being_off_puts_it(tmp_path, kinematics):
    rec = trial(tmp_path, "a", kinematics, base=np.array(FIXED_BASE))
    with_odom = build(tmp_path / "a.npz", tmp_path / "video", CAMERAS, FPS, kinematics)
    del rec.extra["odom_t"], rec.extra["odom_pose"]
    rec.save(tmp_path / "a.npz")
    without = build(tmp_path / "a.npz", tmp_path / "video", CAMERAS, FPS, kinematics)
    np.testing.assert_allclose(without.action, with_odom.action, atol=1e-6)
    assert any("no rt/odom" in note for note in without.notes)


def test_only_the_longest_stretch_with_every_stream_is_used(tmp_path, kinematics):
    rec = trial(tmp_path, "gap", kinematics)
    times = read_times(tmp_path / "video/gap/left_wrist.csv")
    film(tmp_path / "video/gap/left_wrist", times[(times < T0 + 2.0) | (times > T0 + 3.0)])
    held = (rec.state.t > T0 + 7.0) & (rec.state.t < T0 + 7.2)
    rec.extra["state_status"][held] = STATUS_CMD_HOLD
    rec.save(tmp_path / "gap.npz")
    episode = build(tmp_path / "gap.npz", tmp_path / "video", CAMERAS, FPS, kinematics, trim=False)
    assert len(episode) == pytest.approx(4.0 * FPS, abs=2)
    assert "left out" in episode.notes[0]


def test_longest_run():
    assert longest_run(np.array([1, 1, 0, 1, 1, 1, 0], bool)) == slice(3, 6)
    assert longest_run(np.zeros(4, bool)) == slice(0, 0)


@pytest.mark.parametrize("what", ["video", "task", "short", "still"])
def test_what_cannot_be_used_is_refused_with_a_reason(tmp_path, kinematics, what):
    seconds = {"short": 1.5}.get(what, 8.0)
    task = "" if what == "task" else "x"
    cameras = CAMERAS[1:] if what == "video" else CAMERAS
    rec = trial(tmp_path, "a", kinematics, seconds, task=task, cameras=cameras)
    if what == "still":
        for name in ("target_left", "target_right", "target_grip"):
            rec.extra[name][:] = rec.extra[name][0]
        rec.save(tmp_path / "a.npz")
    reason = {"video": "no video of head", "task": "no task", "short": "only 1", "still": "move"}
    with pytest.raises(Unusable, match=reason[what]):
        build(tmp_path / "a.npz", tmp_path / "video", CAMERAS, FPS, kinematics)


def test_dataset_on_disk(session, dataset, kinematics):
    train, held = Dataset(dataset / "train"), Dataset(dataset / "holdout")
    assert [e["trial"] for e in train.episodes] == ["cup-1", "nut-1"]
    assert [e["trial"] for e in held.episodes] == ["nut-2"]
    assert train.info["total_frames"] == sum(e["length"] for e in train.episodes)
    assert list(train.tasks.values()) == ["把杯子放到盤子上", "turn the nut onto the bolt"]
    assert json.loads((dataset / "train/meta/modality.json").read_text()) == modality()

    episode = make(session, "nut-1", kinematics)
    state, action = train.numbers(1)
    np.testing.assert_array_equal(state, episode.state)
    np.testing.assert_array_equal(action, episode.action)
    for name in CAMERAS:
        images = frames(train.video(1, name))
        assert images[0].shape == (256, 342, 3)
        assert [decoded(image) for image in images] == episode.frames[name].tolist()
    table = pq.read_table(dataset / "train/data/chunk-000/episode_000001.parquet")
    first = train.episodes[0]["length"]
    assert table["index"].to_pylist() == list(range(first, first + len(episode)))
    assert set(table["task_index"].to_pylist()) == {1}
    assert table["timestamp"].to_pylist()[3] == pytest.approx(0.1)
    text = describe(train)
    assert "2 episodes" in text and "head 342x256" in text and "1 x 把杯子放到盤子上" in text


def test_convert_leaves_other_folders_alone(session, dataset, tmp_path, capsys):
    with pytest.raises(SystemExit, match="--replace"):
        cli.main(["convert", str(session), "--out", str(dataset)])
    (tmp_path / "thesis.txt").write_text("x")
    with pytest.raises(SystemExit, match="not touched"):
        cli.main(["convert", str(session), "--out", str(tmp_path), "--replace"])
    assert (tmp_path / "thesis.txt").exists()


def test_a_video_shorter_than_its_times_leaves_nothing_behind(tmp_path, kinematics, capsys):
    trial(tmp_path / "in", "bad", kinematics)
    trial(tmp_path / "in", "good", kinematics)
    csv = tmp_path / "in/video/bad/right_wrist.csv"
    film(csv.with_suffix(""), read_times(csv)[:100])
    times = read_times(tmp_path / "in/video/good/right_wrist.csv")
    csv.write_text(
        "frame,arrived_s,taken_s\n" + "".join(f"{i},{t},\n" for i, t in enumerate(times))
    )
    cli.main(["convert", str(tmp_path / "in"), "--out", str(tmp_path / "out"), "--holdout", "0"])
    assert "right_wrist.mp4 ends at frame 100" in capsys.readouterr().out
    assert [e["trial"] for e in Dataset(tmp_path / "out/train").episodes] == ["good"]
    assert not (tmp_path / "out/holdout").exists()
