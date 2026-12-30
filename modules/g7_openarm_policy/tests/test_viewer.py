"""The dataset viewer's side of things: recordings read as a LeRobot dataset, and the server.
LeRobot's page itself is not started here; `scripts/dataset_viewer.py --prepare` builds it."""

# ruff: noqa: RUF001 (the page is in Chinese)
import http.client
import io
import json
import os
import threading
from urllib.parse import quote

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
from demo_trials import T0, decoded, film, trial
from scipy.spatial.transform import Rotation

from g7_openarm_contact import recording
from g7_openarm_contact.recording import BodyTrack, RawRecording
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.calibration import Calibration
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_policy.episodes import read_times
from g7_openarm_policy.viewer import retime
from g7_openarm_policy.viewer import trials as viewer
from g7_openarm_policy.viewer.library import Library, Recorded
from g7_openarm_policy.viewer.server import CSP, _range, serve
from g7_openarm_policy.viewer.site import PATCH
from g7_openarm_policy.viewer.trials import FPS, Reader, tidy, turned_deg

CUP = "把杯子放到盤子上"
HEAD = "videos/observation.images.head/episode_000000.mp4"


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    out, kinematics = tmp_path_factory.mktemp("recordings"), TcpKinematics()
    trial(out, "nut-1", kinematics, seconds=3.0, seed=1)
    trial(out, "nut-2", kinematics, seconds=4.0, seed=2, cameras=("head",))
    trial(out, "cup-1", kinematics, seconds=3.0, seed=3, task=CUP, cameras=(), targets=False)
    (out / "console").mkdir()
    rows = [{"trial": "nut-2", "problems": ["head camera: 9 frames dropped"], "kept": True}]
    (out / "console" / "trials.json").write_text(json.dumps(rows))
    (out / "broken.npz").write_bytes(b"not a recording")
    return out


@pytest.fixture(scope="module")
def library(folder, tmp_path_factory):
    out = Library([folder], Reader(tmp_path_factory.mktemp("cache")))
    out.scan()
    return out


def table(library, name, episode):
    data = library.file("recordings", name, f"data/episode_{episode:06d}.parquet")
    return pq.read_table(io.BytesIO(data))


def shown(path):
    """(when, the number in the picture) of every picture of a video."""
    video, out = cv2.VideoCapture(str(path)), []
    while (got := video.read())[0]:
        out.append((video.get(cv2.CAP_PROP_POS_MSEC) / 1e3, decoded(got[1])))
    return out


def column(found, name):
    return np.array(found[name].to_pylist(), dtype=float)


def turning(angles, axis, where):
    """(N, 4, 4): at one place, turned by each angle about the axis."""
    T = np.tile(np.eye(4), (len(angles), 1, 1))
    T[:, :3, :3] = Rotation.from_rotvec(np.outer(angles, axis)).as_matrix()
    T[:, :3, 3] = where
    return T


def test_one_dataset_per_task_and_an_unreadable_file_is_named(library):
    sets = {dataset.name: dataset for dataset in library.scan()}
    assert set(sets) == {"turn-the-nut-onto-the-bolt", CUP}
    assert [t.name for t in sets["turn-the-nut-onto-the-bolt"].trials] == ["nut-1", "nut-2"]
    assert sets["turn-the-nut-onto-the-bolt"].cameras == ("head", "left_wrist", "right_wrist")
    assert sets[CUP].cameras == ()
    assert set(library.unreadable) == {"broken.npz"}


def test_every_file_agrees_with_the_description_of_the_dataset(library):
    name = "turn-the-nut-onto-the-bolt"
    info = json.loads(library.file("recordings", name, "meta/info.json"))
    lines = library.file("recordings", name, "meta/episodes.jsonl").decode().splitlines()
    lengths = [json.loads(line)["length"] for line in lines]
    assert info["total_episodes"] == 2 and info["total_frames"] == sum(lengths)
    for i, length in enumerate(lengths):
        found = table(library, name, i)
        assert len(found) == length
        for key, feature in info["features"].items():
            if feature["dtype"] == "video":
                path = library.file("recordings", name, f"videos/{key}/episode_{i:06d}.mp4")
                pictures = shown(path)
                assert pictures[0][0] == 0.0  # the page starts every video together
                assert abs(pictures[-1][0] - length / FPS) < 0.15
            elif feature["names"]:
                assert len(feature["names"]) == len(found[key][0])
    assert library.file("recordings", name, "data/episode_000002.parquet") is None
    assert (
        library.file("recordings", name, "videos/observation.images.x/episode_000000.mp4") is None
    )
    assert library.file("recordings", name, "stats.json") is None


def test_what_the_console_said_stands_above_the_curves(library):
    text = table(library, "turn-the-nut-onto-the-bolt", 1)["language_instruction"][0].as_py()
    assert text.splitlines() == [
        "turn the nut onto the bolt",
        "注意：head camera: 9 frames dropped",
    ]


def test_the_curves_hold_what_had_arrived_by_then(folder, library):
    rec = recording.load(folder / "nut-1.npz", every_body=True)
    found = table(library, "turn-the-nut-onto-the-bolt", 0)
    step = 40
    now = rec.state.t[0] + step / FPS
    newest = np.searchsorted(rec.state.t, now, side="right") - 1
    np.testing.assert_allclose(
        column(found, "observation.state")[step, :14],
        np.degrees(rec.state.data["q"][newest]),
        atol=1e-3,
    )
    hand = TcpKinematics().tcp("left", rec.state.data["q"][newest : newest + 1, :7])
    np.testing.assert_allclose(
        column(found, "hand.from_joints")[step, :3], 1e3 * hand[0, :3, 3], atol=1e-2
    )
    # demo_trials gives the target as the hand of the commanded angles, seen from the odometry
    asked = TcpKinematics().tcp("left", np.radians(column(found, "action")[step : step + 1, :7]))
    np.testing.assert_allclose(
        column(found, "hand.target")[step, :3], 1e3 * asked[0, :3, 3], atol=2.0
    )


def test_a_video_shows_the_picture_of_its_moment(folder, library):
    path = library.file("recordings", "turn-the-nut-onto-the-bolt", HEAD)
    times = read_times(folder / "video" / "nut-1" / "head.csv") - T0
    pictures = shown(path)
    assert [number for _, number in pictures] == list(range(len(times)))
    np.testing.assert_allclose([at for at, _ in pictures][1:], times[1:], atol=0.0135)


def test_pictures_that_came_late_or_not_at_all_are_shown_late(tmp_path):
    times = 0.02 + np.arange(150) / 30 + np.random.default_rng(0).uniform(0.0, 0.02, 150)
    times[60:] += 1.5  # the camera was away
    times[100:104] = times[104] - 0.002 * np.arange(4, 0, -1)  # held up, then all at once
    video, goal = tmp_path / "鎖 螺帽" / "head.mp4", tmp_path / "out.mp4"
    film(video.with_suffix(""), times)
    assert retime.copy(video, times, times[-1], goal)
    pictures = shown(goal)
    assert [number for _, number in pictures] == list(range(150))
    np.testing.assert_allclose([at for at, _ in pictures][1:], times[1:], atol=0.02)
    assert "," not in retime.setts(retime.lines(times), 0.0, 1 / 30)  # ffmpeg 4.4 stops there
    # That file is no longer at an even rate, as the recorder's are: which picture is which?
    assert not retime.copy(goal, times, times[-1], tmp_path / "again.mp4")


def test_a_camera_that_stopped_early_is_encoded_again_to_the_full_length(tmp_path):
    rec = trial(tmp_path, "short", TcpKinematics(), seconds=3.0, cameras=("head", "left_wrist"))
    video = tmp_path / "video" / "short" / "head"
    times = read_times(video.with_suffix(".csv"))
    film(video, times[:40])
    library = Library([tmp_path], Reader(tmp_path / "cache"))
    dataset = library.scan()[0]
    pictures = shown(library.file("recordings", dataset.name, HEAD))
    assert len(pictures) == dataset.trials[0].frames
    assert pictures[-1][1] == 39 and rec.state.t[-1] > times[40]


def test_a_stream_that_was_silent_leaves_a_gap(tmp_path):
    rec = trial(tmp_path, "gap", TcpKinematics(), seconds=3.0, cameras=())
    keep = (rec.state.t < T0 + 1.0) | (rec.state.t > T0 + 2.0)
    rec.state.t = rec.state.t[keep]
    rec.state.data = {k: v[keep] for k, v in rec.state.data.items()}
    rec.save(tmp_path / "gap.npz")
    library = Library([tmp_path], Reader(tmp_path / "cache"))
    library.scan()
    q = column(table(library, "turn-the-nut-onto-the-bolt", 0), "observation.state")[:, 0]
    assert np.isnan(q[round(1.2 * FPS) : round(1.9 * FPS)]).all()
    assert np.isfinite(q[: FPS - 1]).all() and np.isfinite(q[round(2.1 * FPS) :]).all()


def test_a_signal_this_trial_does_not_have_is_left_out_not_empty(tmp_path):
    trial(tmp_path, "with", TcpKinematics(), seconds=2.0, cameras=())
    trial(tmp_path, "without", TcpKinematics(), seconds=2.0, cameras=(), targets=False)
    library = Library([tmp_path], Reader(tmp_path / "cache"))
    names = [t.name for t in library.scan()[0].trials]
    nulls = {
        name: table(library, "turn-the-nut-onto-the-bolt", i)["hand.target"].null_count
        for i, name in enumerate(names)
    }
    assert nulls["with"] == 0 and nulls["without"] == 60


def test_optitrack_in_the_base_and_against_the_joints(tmp_path, monkeypatch):
    """A base somewhere in the room, a gripper's body that sits crooked on it, and an object."""
    kinematics = TcpKinematics()
    rec = trial(tmp_path, "mocap", kinematics, seconds=3.0, cameras=())
    t = rec.state.t
    room = se3.from_pose([1.0, 2.0, 0.1, np.cos(0.4), 0.0, 0.0, np.sin(0.4)])
    marker = se3.from_rotvec([0.1, 0.2, 0.0], [0.03, 0.0, 0.02])
    shake = np.random.default_rng(0).normal(0.0, 1e-5, (len(t), 7))
    mocap = {"base": np.tile(se3.to_pose(room), (len(t), 1))}
    for side, part in (("left", slice(0, 7)), ("right", slice(7, 14))):
        hand = kinematics.tcp(side, rec.state.data["q"][:, part])
        off = se3.from_rotvec([0.0, 0.0, 0.0], [0.0, 0.0, 0.004 if side == "right" else 0.0])
        mocap[side] = se3.to_pose(room @ off @ hand @ marker)
    turns = np.linspace(0.0, 3 * np.pi, len(t))  # one and a half turns about the base's x
    nut = turning(turns, [1.0, 0.0, 0.0], [0.4, 0.0, 0.7])
    mocap["nut"] = se3.to_pose(room @ nut)
    rec.mocap = {name: BodyTrack(t, pose + shake) for name, pose in mocap.items()}
    lost = (t > T0 + 1.0) & (t < T0 + 1.5)
    rec.mocap["nut"].pose[lost] = rec.mocap["nut"].pose[np.argmax(lost)]
    rec.save(tmp_path / "mocap.npz")
    calibration = Calibration(np.eye(4), {"left": marker, "right": marker})
    calibration.save(tmp_path / "calibration.json")
    monkeypatch.setattr(viewer, "DEFAULT_CALIBRATION", tmp_path / "calibration.json")

    library = Library([tmp_path], Reader(tmp_path / "cache"))
    (dataset,) = library.scan()
    found = table(library, dataset.name, 0)
    error = column(found, "optitrack_minus_joints")
    assert np.nanmax(error[:, 0]) < 0.3 and abs(np.nanmedian(error[:, 1]) - 4.0) < 0.3
    nut = column(found, "optitrack.nut")
    np.testing.assert_allclose(np.nanmedian(nut[:, :3], axis=0), [400.0, 0.0, 700.0], atol=0.3)
    assert abs(nut[-1, 3] - 540.0) < 8.0 and np.nanmax(np.abs(nut[:, 4:])) < 1.0
    assert np.isnan(nut[round(1.2 * FPS) : round(1.45 * FPS)]).all()


def test_turns_add_up_past_half_a_turn_and_over_a_hole():
    angle = np.radians(np.linspace(0.0, -800.0, 200))
    T = turning(angle, [0.0, 0.6, 0.8], [0.0, 0.0, 0.0])
    T[50:55] = np.nan
    turned = turned_deg(T)
    assert np.isnan(turned[50:55]).all()
    np.testing.assert_allclose(turned[-1], [0.0, -480.0, -640.0], atol=1e-6)


def test_turns_do_not_jump_when_the_axis_tilts():
    """The nut makes two turns on a bolt that the left hand does not hold quite still."""
    t = np.linspace(0.0, 1.0, 600)
    nut = turning(4.0 * np.pi * t, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    tilt = turning(0.1 * np.sin(9.0 * t), [0.0, 0.6, 0.8], [0.0, 0.0, 0.0])
    turned = turned_deg(tilt @ nut)
    assert np.abs(np.diff(turned, axis=0)).max() < 2.0
    assert abs(turned[-1, 0] - 720.0) < 5.0 and np.abs(turned[:, 1:]).max() < 90.0


def test_only_optitrack_was_recorded(tmp_path):
    t = T0 + np.arange(0.0, 2.0, 0.01)
    pose = np.tile([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], (len(t), 1))
    RawRecording({"trial": "x"}, {"cup": BodyTrack(t, pose)}).save(tmp_path / "x.npz")
    library = Library([tmp_path], Reader(tmp_path / "cache"))
    (dataset,) = library.scan()
    assert dataset.name == "trial" and len(table(library, "trial", 0)) == dataset.trials[0].frames


def test_ranges():
    assert _range(None, 10) is None
    assert _range("bytes=2-4", 10) == (2, 5)
    assert _range("bytes=2-", 10) == (2, 10)
    assert _range("bytes=-3", 10) == (7, 10)
    assert _range("bytes=0-99", 10) == (0, 10)
    with pytest.raises(ValueError):
        _range("bytes=10-", 10)


class NoSite:
    def ask(self, method, path, headers):
        return 200, {"Content-Type": "text/html", "Transfer-Encoding": "chunked"}, b"page"


@pytest.fixture(scope="module")
def ask(library):
    server = serve(library, NoSite(), "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path, method="GET", **headers):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
        connection.request(method, path, headers=headers)
        answer = connection.getresponse()
        return answer, answer.read()

    yield get
    server.shutdown()
    server.server_close()


def test_the_list_links_to_every_trial(ask):
    answer, body = ask("/")
    text = body.decode()
    assert answer.status == 200
    for name in ("nut-1", "nut-2", "cup-1", "broken.npz", "head camera: 9 frames dropped"):
        assert name in text
    assert f"/recordings/{quote(CUP)}/episode_0" in text


def test_files_in_pieces(ask, library):
    path = "/files/datasets/recordings/turn-the-nut-onto-the-bolt/resolve/main/"
    whole = ask(path + "data/episode_000000.parquet")[1]
    answer, piece = ask(path + "data/episode_000000.parquet", Range="bytes=-8")
    assert answer.status == 206 and piece == whole[-8:] and piece.endswith(b"PAR1")
    assert (
        answer.headers["Content-Range"] == f"bytes {len(whole) - 8}-{len(whole) - 1}/{len(whole)}"
    )
    answer, body = ask(path + "data/episode_000000.parquet", "HEAD")
    assert body == b"" and int(answer.headers["Content-Length"]) == len(whole)
    video = path + "videos/observation.images.head/episode_000000.mp4"
    answer, body = ask(video, Range="bytes=4-7")
    assert (
        answer.status == 206 and body == b"ftyp" and answer.headers["Content-Type"] == "video/mp4"
    )
    for name in (CUP, quote(CUP)):  # LeRobot's page encodes the name once more
        answer, body = ask(f"/files/datasets/recordings/{quote(name)}/resolve/main/meta/info.json")
        assert answer.status == 200 and json.loads(body)["total_episodes"] == 1


def test_nothing_leaves_and_only_known_addresses_answer(ask):
    for path in ("/", "/recordings/x/episode_0", "/nothing", "/files/datasets/a/b/resolve/main/c"):
        assert ask(path)[0].headers["Content-Security-Policy"] == CSP
    assert "http" not in CSP
    assert ask("/recordings/x/episode_0")[1] == b"page"
    for path in ("/api/proxy/whoami", "/files/api/datasets/a/b/tree/main/scores", "/../etc/passwd"):
        assert ask(path)[0].status == 404
    assert ask("/", Host="evil.example")[0].status == 403
    assert ask("/", "POST")[0].status == 501


def test_a_converted_dataset_is_served_and_nothing_around_it(tmp_path):
    root = tmp_path / "nut" / "train"
    (root / "meta").mkdir(parents=True)
    info = {"total_episodes": 1, "total_frames": 90, "fps": 30, "features": {}}
    (root / "meta" / "info.json").write_text(json.dumps(info | {"codebase_version": "v2.1"}))
    rows = '{"episode_index": 0, "length": 90, "trial": "nut-1", "notes": []}\n'
    (root / "meta" / "episodes.jsonl").write_text(rows)
    (tmp_path / "secret").write_text("x")
    library = Library([tmp_path], Reader(tmp_path / "cache"))
    (dataset,) = library.scan()
    assert (dataset.org, dataset.name) == ("datasets", "nut-train")
    assert library.file("datasets", "nut-train", "meta/info.json") == root / "meta" / "info.json"
    assert library.file("datasets", "nut-train", "../../secret") is None
    names = json.loads(library.file("datasets", "nut-train", "meta/trials.json"))["names"]
    assert names == ["nut-1"]


def test_new_and_discarded_trials_show_up_without_a_restart(tmp_path):
    kinematics = TcpKinematics()
    trial(tmp_path, "a", kinematics, seconds=2.5, cameras=())
    library = Library([tmp_path], Reader(tmp_path / "cache"))
    assert len(library.scan()[0].trials) == 1
    trial(tmp_path, "b", kinematics, seconds=2.5, cameras=())
    name = library.scan()[0].name
    info = json.loads(library.file("recordings", name, "meta/info.json"))
    assert info["total_episodes"] == 2 and info["total_videos"] == 0
    (tmp_path / "a.npz").unlink()
    (dataset,) = library.scan()
    assert isinstance(dataset, Recorded) and [t.name for t in dataset.trials] == ["b"]


def test_old_videos_are_forgotten_used_ones_stay(tmp_path):
    for name in ("old", "new"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "head.mp4").write_bytes(b"x")
    now = (tmp_path / "new" / "head.mp4").stat().st_mtime
    os.utime(tmp_path / "old" / "head.mp4", (now - 100, now - 100))
    tidy(tmp_path, 50, now)
    assert [p.name for p in tmp_path.iterdir()] == ["new"]


def test_the_patch_is_complete():
    text = PATCH.read_text()
    for file in ("next.config.ts", "dataProcessing.ts", "side-nav.tsx", "trialNames.ts"):
        assert f"{file}\n" in text
