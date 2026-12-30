"""Cameras on another computer: both ends on this one, with test pictures."""

import csv
import http.client
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from g7_openarm_monitor.task import cameras, remote_cameras
from g7_openarm_monitor.task.remote_cameras import DONE, HEADER, Copying, Line, OtherClock, Refused

HERE = Path(__file__).parent
AHEAD = 0.25  # s, the other computer's clock


def wait(for_what, seconds=15.0):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if got := for_what():
            return got
        time.sleep(0.02)
    raise AssertionError("it did not happen in time")


class Thor:
    def __init__(self, folder):
        self.folder = folder
        command = [sys.executable, str(HERE / "run_thor_cameras.py"), str(folder), str(AHEAD)]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
        self.port = int(self.process.stdout.readline())

    def stop(self):
        self.process.kill()
        self.process.wait()


class Here:
    """The console's end."""

    def __init__(self, folder, port):
        self.folder, self.lines, self.shown = folder, queue.Queue(), folder / "shown"
        out = folder / "recordings" / "video"
        self.far = remote_cameras.Remote("127.0.0.1", out, port, self.shown)
        self.thread = threading.Thread(target=self.far.run, args=(self.lines,))
        self.thread.start()

    def status(self):
        return cameras.read_status(self.folder / "shown") or {"cameras": {}, "problem": None}

    def good(self):
        states = [one["state"] for one in self.status()["cameras"].values()]
        return states == ["ok"] * 3

    def finished(self, trial):
        return (self.status().get("last") or {}).get("trial") == trial

    def stop(self):
        self.lines.put(None)
        self.thread.join()


@pytest.fixture
def thor(tmp_path):
    one = Thor(tmp_path / "thor")
    yield one
    one.stop()


@pytest.fixture
def here(tmp_path, thor):
    one = Here(tmp_path / "here", thor.port)
    yield one
    one.stop()


def test_a_trial_is_filmed_there_and_arrives_with_this_computers_times(thor, here):
    wait(here.good)
    began = time.time()
    here.lines.put("start trial-1")
    time.sleep(1.5)
    assert here.status()["cameras"]["head"]["recording"] > 20
    assert here.status()["copying"] is None
    here.lines.put("stop")
    ended = time.time()
    wait(lambda: here.finished("trial-1"))
    videos = here.status()["last"]["videos"]
    assert set(videos) == set(cameras.NAMES)
    folder = here.folder / "recordings" / "video" / "trial-1"
    wait(lambda: folder.exists() and not here.status()["copying"])
    for name, video in videos.items():
        assert not video["error"] and not video["dropped"] and video["frames"] > 30
        rows = list(csv.DictReader((folder / f"{name}.csv").open()))
        assert len(rows) == video["frames"]
        times = [float(row["arrived_s"]) for row in rows]
        # On this clock, although the other one is a quarter of a second ahead.
        assert began - 0.01 < times[0] < began + 0.15 and ended - 0.1 < times[-1] < ended + 0.15
        assert video["start"] == pytest.approx(times[0], abs=1e-5)
        assert float(rows[-1]["clock_ahead_s"]) == pytest.approx(AHEAD, abs=0.005)
        assert float(rows[5]["taken_s"]) == pytest.approx(times[5], abs=0.03)
        there = thor.folder / "video" / "trial-1" / f"{name}.mp4"
        assert (folder / f"{name}.mp4").read_bytes() == there.read_bytes()
    assert not (folder / DONE).exists()
    # It stays there, and is not sent again.
    assert (thor.folder / "video" / "trial-1" / "copied").exists()
    assert json.loads(Line("127.0.0.1", thor.port).get("/waiting")) == []


def test_pictures_come_only_while_somebody_looks_and_videos_always(thor, here, monkeypatch):
    monkeypatch.setattr(cameras, "WATCHED_S", 0.5)
    wait(here.good)
    pictures = lambda: [*here.shown.glob("*.jpg"), *(thor.folder / "shown").glob("*.jpg")]  # noqa: E731
    time.sleep(0.5)
    assert not pictures()
    first = wait(lambda: cameras.picture("head", here.shown))
    assert first[:2] == b"\xff\xd8" and wait(lambda: len(pictures()) == 6)
    assert wait(lambda: cameras.picture("head", here.shown) not in (None, first))  # it moves
    here.lines.put("start trial-1")
    wait(lambda: not pictures())
    time.sleep(1.0)
    here.lines.put("stop")
    wait(lambda: here.finished("trial-1"))
    assert all(video["frames"] > 30 for video in here.status()["last"]["videos"].values())
    assert cameras.picture("status", here.shown) is None and not pictures()


def test_only_one_console_and_the_cameras_are_free_without_one(tmp_path, thor, here):
    wait(here.good)
    second = Here(tmp_path / "second", thor.port)
    try:
        wait(lambda: second.status()["problem"] == "another console uses the cameras")
        second.lines.put("start mine")
        time.sleep(0.5)
        assert not (thor.folder / "video" / "mine").exists()
        second.lines.put("stop")
        here.lines.put(None)
        here.thread.join()
        assert not list((here.folder / "shown").iterdir())
        wait(lambda: second.good() and second.status()["problem"] == "")
    finally:
        second.stop()
    wait(lambda: not list((thor.folder / "shown").glob("*")))  # closed: a policy may have them


def test_a_console_that_vanishes_leaves_a_whole_video(tmp_path, thor, here):
    wait(here.good)
    here.lines.put("start cut-off")
    wait(lambda: (here.status()["cameras"].get("head", {}).get("recording") or 0) > 10)
    here.far._ask = lambda line: (_ for _ in ()).throw(OSError("the cable"))
    wait(lambda: (thor.folder / "video" / "cut-off" / DONE).exists())
    wait(lambda: "cannot reach" in here.status()["problem"] and not here.status()["cameras"])
    del here.far._ask
    wait(here.good)  # the trial still runs here, and is not begun a second time
    time.sleep(0.5)
    assert here.status()["cameras"]["head"]["recording"] is None
    here.lines.put("stop")
    assert here.finished("cut-off")
    folder = here.folder / "recordings" / "video" / "cut-off"
    wait(lambda: (folder / "head.mp4").exists() and not here.status()["copying"])


def test_without_the_other_program_the_page_is_told_and_it_may_be_started(tmp_path):
    asked = []

    def start():
        asked.append(1)
        return "" if len(asked) > 1 else "no such host"

    far = remote_cameras.Remote("127.0.0.1", tmp_path / "video", 9, tmp_path / "shown", start)
    far._heard -= 10
    far._silent(OSError("Connection refused"))
    far._tell()
    status = cameras.read_status(tmp_path / "shown")
    assert status["cameras"] == {} and "no such host" in status["problem"]
    far._silent(OSError("Connection refused"))
    assert len(asked) == 1  # not again and again
    far._started -= 60
    far._silent(OSError("Connection refused"))
    assert len(asked) == 2 and far._problem == remote_cameras.STARTING


# -------------------------------------------------------------------------- copying


@pytest.fixture
def shelf(tmp_path):
    """A service whose disk already has trials; no camera is ever opened."""

    def never(*_):
        raise AssertionError

    service = remote_cameras.Service(never, tmp_path / "thor", "127.0.0.1", 0, tmp_path / "shown")
    yield tmp_path / "thor", Line("127.0.0.1", service.port)
    service.close()


def film(shelf, trial, size=300_000):
    folder = shelf / trial
    folder.mkdir(parents=True)
    (folder / "head.mp4").write_bytes(bytes(range(250)) * (size // 250))
    (folder / "head.csv").write_text("frame\n")
    (folder / DONE).write_text("{}")
    return folder


def test_videos_go_where_their_trial_is(tmp_path, shelf):
    disk, line = shelf
    film(disk, "good")
    film(disk, "bad")
    (film(disk, "running") / DONE).unlink()  # still being recorded
    out = tmp_path / "recordings" / "video"
    (out.parent / "discarded").mkdir(parents=True)
    (out.parent / "discarded" / "bad.npz").touch()
    copying = Copying(line, out, lambda: True)
    assert copying.round() == 2 and copying.round() == 0
    assert sorted(p.name for p in (out / "good").iterdir()) == ["head.csv", "head.mp4"]
    assert (out / "discarded" / "bad" / "head.mp4").exists() and not (out / "bad").exists()
    assert not (out / "running").exists() and copying.state() is None


def test_copying_waits_for_a_trial_and_goes_on_where_it_was(tmp_path, shelf):
    disk, line = shelf
    size = 3_000_000
    source = film(disk, "long", size) / "head.mp4"
    out, looks = tmp_path / "recordings" / "video", []

    def may():
        looks.append(1)
        return len(looks) != 8  # a trial begins

    copying = Copying(line, out, may)
    assert copying.round() == 0
    part = out / ".coming" / "long" / "head.mp4"
    had = part.stat().st_size
    assert 0 < had < size and copying.state()["trials"] == ["long"]
    began = time.monotonic()
    assert copying.round() == 1
    took = time.monotonic() - began
    assert (out / "long" / "head.mp4").read_bytes() == source.read_bytes()
    # Slowly: the arms' signals share the cable.
    assert took > 0.7 * (size - had) / remote_cameras.VIDEO_RATE


def test_a_damaged_copy_is_not_kept(tmp_path, shelf):
    disk, line = shelf
    film(disk, "one")
    out = tmp_path / "recordings" / "video"
    part = out / ".coming" / "one" / "head.mp4"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"something else")
    copying = Copying(line, out, lambda: True)
    with pytest.raises(OSError, match="damaged"):
        copying.round()
    assert not (out / "one").exists() and copying.round() == 1


# ----------------------------------------------------------------------- the service


def test_the_service_hands_out_nothing_else(tmp_path, shelf):
    disk, line = shelf
    film(disk, "one")
    (tmp_path / "secret.mp4").write_text("x")
    for path in (
        "/video/../secret.mp4",
        "/video/one/done.json",
        "/video/one/..",
        "/picture/x",
        "/",
    ):
        with pytest.raises(Refused):
            line.get(path)
        line.close()
    for asked in ({}, {"who": "a", "trial": "../x"}, [], {"who": 3}):
        with pytest.raises(Refused):
            line.post("/ask", asked)
        line.close()
    http_ = http.client.HTTPConnection(line._address, line._port, timeout=2)
    http_.request("GET", "/waiting")  # as a web page could ask
    assert http_.getresponse().status == 400
    http_.close()
    assert HEADER


def test_the_answer_that_came_back_fastest_tells_the_time():
    clock = OtherClock()
    assert clock.best() is None
    clock.add(100.0, 100.254, 100.255, 100.009)  # held up on the way back
    clock.add(100.1, 100.3503, 100.3504, 100.1008)
    clock.add(100.2, 100.456, 100.457, 100.214)
    ahead, way = clock.best()
    assert ahead == pytest.approx(0.25, abs=1e-4) and way == pytest.approx(7e-4, abs=1e-6)
    clock.add(100.4, 100.6315, 100.6316, 100.403)  # one of them was set: no older answer counts
    assert clock.best()[0] == pytest.approx(0.23, abs=1e-3)
    for i in range(6):  # nor does the best one for ever
        clock.add(102.0 + i, 102.2325 + i, 102.2325 + i, 102.005 + i)
    assert clock.best()[1] == pytest.approx(5e-3)
