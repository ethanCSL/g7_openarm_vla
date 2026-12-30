"""The console: the order of a session, the programs it may start, the cameras' files, and
who may ask for any of it. Nothing here reaches a robot, a camera or OptiTrack."""

import gzip
import http.client
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest

from g7_openarm_contact import config, recording
from g7_openarm_monitor.task import cameras, console, demo, feed, programs, server, settings, video
from g7_openarm_monitor.task.monitor import Monitor
from g7_openarm_monitor.task.recorder import Recorder, Status, read_status, slug
from g7_openarm_monitor.task.session import Session, SessionError, Trials
from g7_openarm_monitor.task.sources import ReplaySource
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.kinematics import TcpKinematics

HERE = Path(__file__).parent
ROOT = HERE.parents[2]


@pytest.fixture(scope="module")
def made():
    """A made-up recording with two objects, and the arms' calibration that fits it."""
    (rec,), arms = demo.recordings(["free"], 3, ROOT / "contact_data.toml", jobs=1)
    return rec, arms


@pytest.fixture
def asked():
    return settings.load(ROOT / "console.toml")


def wait(until, seconds=10.0):
    end = time.monotonic() + seconds
    while not (value := until()):
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)
    return value


# ------------------------------------------------------------------- settings


def test_settings_that_would_change_a_command_line_are_refused(tmp_path):
    text = (ROOT / "console.toml").read_text()
    file = tmp_path / "console.toml"
    for old, new in (
        ('ssh = "ubuntu@192.168.0.102"', 'ssh = "-oProxyCommand=x"'),
        ('directory = "~/g7_openarm_vla"', 'directory = "~; rm -r x"'),
        ("fps = 30", "fps = 0"),
        ("fps = 30", "speed = 30"),
    ):
        assert old in text
        file.write_text(text.replace(old, new, 1))
        with pytest.raises(ValueError, match=r"console\.toml"):
            settings.load(file)


# -------------------------------------------------------------------- session


class Lab:
    """A session with a pretended recorder, cameras and clock."""

    def __init__(self, folder, defaults, trials=3, trial_s=10, reset_s=5, **more):
        self.now, self.told, self.filmed = 0.0, [], []
        self.recorder = {"state": "ready", "trial": None, "refused": None, "last": None}
        self.missing, self.checks, self.cameras = {}, [], {"last": None}
        self.gap, self.unplugged, self.arms = 0.0, {}, None
        self.raw, self.videos = folder / "raw", folder / "video"
        self.raw.mkdir()
        self.trials = Trials(folder / "console", self.raw, self.videos)
        self.session = Session(
            defaults,
            self.trials,
            self.tell,
            self.filmed.append,
            lambda: ["cup"],
            lambda: self.now,
        )
        self.settings = {"trials": trials, "trial_s": trial_s, "reset_s": reset_s} | more

    def tell(self, line):
        self.told.append(line)
        word, _, rest = line.partition(" ")
        if word == "start":
            self.name = f"trial-{len(self.told)}"  # names are by the second, too few here
            self.asked = json.loads(rest)
            self.session._trial = self.name
            if self.missing:
                self.recorder["refused"] = {"trial": self.name, "missing": self.missing}
            else:
                self.recorder |= {"state": "recording", "trial": self.name}
        elif self.recorder["state"] == "recording":
            (self.raw / f"{self.name}.npz").write_text("data")
            (self.videos / self.name).mkdir(parents=True)
            (self.videos / self.name / "head.mp4").write_text("film")
            film = {"frames": 9, "dropped": 0, "start": 5.0, "error": "", "gap": self.gap}
            self.cameras["last"] = {
                "trial": self.name,
                "videos": {"head": film},
                "missing": self.unplugged,
            }
            last = {"file": f"{self.name}.npz", "trial": self.name, "seconds": 8.0}
            self.recorder |= {"state": "ready", "last": last | {"checks": self.checks}}

    def wait(self, seconds):
        for _ in range(round(seconds / 0.2)):
            self.now = round(self.now + 0.2, 3)
            snap = {"t": self.now, "recorder": self.recorder}
            self.session.step(snap, lambda: {"kind": "live"}, self.cameras, self.arms)
        return self.session.phase

    def files(self):
        return sorted(str(p.relative_to(self.raw)) for p in self.raw.rglob("*.npz"))


@pytest.fixture
def lab(tmp_path, asked):
    return lambda **more: Lab(tmp_path, asked.session, **more)


def test_trials_follow_one_another_until_the_session_is_full(lab):
    one = lab(trials=2, task="pour the cup", note="slow")
    one.session.begin(one.settings)
    assert one.wait(0.4) == "recording"
    assert one.filmed == ["start trial-1"]
    assert re.fullmatch(r"pour-the-cup-\d{8}-\d{6}", one.asked["trial"])
    assert (one.asked["task"], one.asked["note"]) == ("pour the cup", "slow")
    assert one.asked["need"] == ["cup"]
    assert one.wait(9.0) == "recording"
    assert one.wait(1.4) == "reset"  # after trial_s, without a key
    assert one.wait(4.0) == "reset"
    assert one.wait(1.4) == "recording"  # after reset_s
    one.session.next()  # the trial went well: do not wait for its end
    assert one.wait(0.2) == "idle"
    state = one.session.state()
    assert state["done"] == 2 and state["message"] == {"code": "done", "count": 2}
    a, b = one.trials.list
    assert a["kept"] and b["kept"] and a["videos"] == {"head": 5.0}
    assert (a["task"], a["note"]) == ("pour the cup", "slow")
    review = json.loads(gzip.decompress(one.trials.review(a["trial"])))
    assert len(review["snaps"]) == 51 and review["hello"] == {"kind": "live", "trial": "trial-1"}


def test_a_trial_done_again_is_moved_and_not_counted(lab):
    one = lab()
    one.session.begin(one.settings)
    one.wait(2.0)
    one.session.redo()  # while it runs
    assert one.wait(0.2) == "reset"
    assert one.session.done == 0 and one.files() == [f"discarded/{one.name}.npz"]
    one.session.next()
    one.wait(2.0)
    one.session.next()
    one.wait(0.2)
    second = one.name
    assert one.session.done == 1 and one.session.last == second
    one.session.redo()  # after it, when it is seen to be bad
    assert one.session.done == 0 and one.session.last is None
    assert f"discarded/{second}.npz" in one.files()
    assert one.trials.video(second, "head").is_file()  # still to be looked at
    one.session.keep(second, True)  # and taken back
    assert f"{second}.npz" in one.files() and one.trials.video(second, "head").is_file()
    with pytest.raises(SessionError):
        one.session.keep("../x", False)


def test_pause_stops_the_clock_between_trials_only(lab):
    one = lab()
    one.session.begin(one.settings)
    one.wait(1.0)
    one.session.pause(True)
    assert one.wait(2.0) == "recording"  # no hole in a file
    one.session.next()
    assert one.wait(60.0) == "reset"
    one.session.pause(False)
    assert one.wait(4.0) == "reset"
    one.session.pause(True)
    left = one.session.state()["left"]
    one.wait(60.0)
    assert one.session.state()["left"] == left < 5
    one.session.pause(False)
    assert one.wait(2.0) == "recording"


def test_a_session_that_is_stopped_keeps_the_running_trial(lab):
    one = lab()
    one.session.begin(one.settings)
    one.wait(1.0)
    one.session.finish()
    assert one.wait(0.2) == "idle"
    assert one.files() == [f"{one.name}.npz"]


def test_a_missing_stream_holds_the_session_until_somebody_looks(lab):
    one = lab()
    one.missing = {"cup": "nothing arrives"}
    one.session.begin(one.settings)
    assert one.wait(60.0) == "reset"
    state = one.session.state()
    assert state["paused"] and state["message"]["missing"] == one.missing
    assert not one.trials.list
    one.missing = {}
    one.session.next()
    assert one.wait(0.4) == "recording"


def test_a_marker_that_is_hidden_for_a_moment_does_not_stop_the_session(lab):
    one = lab()
    one.missing = {"cup": "not tracked in Motive"}
    one.session.begin(one.settings)
    assert one.wait(1.0) == "starting"
    one.missing = {}
    assert one.wait(1.2) == "recording"
    assert len(one.told) <= 4 and not one.session.paused


def test_bad_checks_and_lost_frames_are_told(lab):
    one = lab(trials=1)
    one.checks = ["WARNING cup: tracked 80%, longest dropout 0.5 s", "OptiTrack delay +9 ms"]
    one.session.begin(one.settings)
    one.wait(1.0)
    one.session.next()
    one.wait(0.2)
    assert one.trials.list[0]["problems"] == ["cup: tracked 80%, longest dropout 0.5 s"]
    assert one.trials.list[0]["notes"] == ["OptiTrack delay +9 ms"]


def test_a_camera_that_was_gone_is_told(lab):
    one = lab(trials=1)
    one.gap, one.unplugged = 3.1, {"left_wrist": "No device connected"}
    one.session.begin(one.settings)
    one.wait(1.0)
    one.session.next()
    one.wait(0.2)
    assert one.trials.list[0]["problems"] == [
        "head camera: no picture for 3.1 s",
        "left_wrist camera: not recorded, No device connected",
    ]


def following(ready="ready", mode="TRACKING", stop="none"):
    return {"mode": mode, "source": "vr", "ready": ready, "stop": stop}


@pytest.mark.parametrize(
    ("happens", "told"),
    [
        (following(), []),
        (following(ready="waiting"), ["vr sent nothing at 2 s"]),
        (
            following(mode="HOLD", stop="target timeout"),
            ["the arms stopped following at 2 s (target timeout)"],
        ),
    ],
)
def test_arms_that_stop_following_are_told(lab, happens, told):
    one = lab(trials=1)
    one.arms = following()
    one.session.begin(one.settings)
    one.wait(2.2)
    one.arms = happens
    one.wait(1.0)
    one.arms = following()
    one.session.next()
    one.wait(0.2)
    assert one.trials.list[0]["problems"] == told


@pytest.mark.parametrize(
    ("arms", "told"),
    [
        (following(mode="POSE", stop="operator hold"), ["the arms never followed (POSE)"]),
        (None, []),  # started in a terminal: nothing is known of them
    ],
)
def test_arms_that_never_followed_are_told(lab, arms, told):
    one = lab(trials=1)
    one.arms = arms
    one.session.begin(one.settings)
    one.wait(3.0)
    one.session.next()
    one.wait(0.2)
    assert one.trials.list[0]["problems"] == told


@pytest.mark.parametrize(
    "wrong", [{"trials": 0}, {"trial_s": "60"}, {"task": "x" * 501}, {"note": 3}]
)
def test_settings_from_the_page_are_checked(lab, wrong):
    one = lab(**wrong)
    with pytest.raises(SessionError):
        one.session.begin(one.settings)
    assert not one.told


# ------------------------------------------------------------------- programs


@pytest.fixture
def started(tmp_path, asked, monkeypatch):
    """Programs with the arms' stand-in; every other command line is the real one."""
    all_ = programs.Programs(asked, 98, tmp_path)
    real = all_.command

    def command(name, options):
        made = real(name, options)
        return [sys.executable, str(HERE / "fake_operator.py")] if name == "arms" else made

    monkeypatch.setattr(all_, "command", command)
    yield all_
    all_.close()


def test_the_page_picks_from_a_list_and_cannot_write_a_command(tmp_path, asked):
    all_ = programs.Programs(asked, 98, tmp_path)
    assert all_.command("arms", {})[1:] == ["scripts/real_vr.py", "--remote-hardware"]
    assert all_.command("cameras", {})[1:] == ["scripts/task_monitor.py", "cameras", "--console"]
    for name, options in (
        ("rm", {}),
        ("arms", {"script": "../x.py"}),
        ("arms", {"more": "--x"}),
        ("link", {"minutes": "5"}),
        ("recorder", {"task": "x; ls"}),
    ):
        with pytest.raises(programs.ProgramError):
            all_.command(name, options)
    with pytest.raises(programs.ProgramError, match="Thor"):
        all_.command("robot", {})  # no ssh address is set
    with pytest.raises(programs.ProgramError):
        all_.command_arms("quit")


def test_ssh_start_survives_the_connection(tmp_path, asked):
    robot = replace(asked.robot, ssh="thor")
    all_ = programs.Programs(replace(asked, robot=robot), 98, tmp_path)
    command = all_.command("robot", {})
    assert command[0] == "ssh" and "BatchMode=yes" in command and command[-2] == "thor"
    assert "nohup setsid" in command[-1]
    assert subprocess.run(["bash", "-n", "-c", command[-1]], check=False).returncode == 0


@pytest.fixture
def thor(tmp_path, asked, monkeypatch):
    """A robot computer that is this one: `ssh` runs its last argument here, and what is there
    of real_robot.py only prints. Returns a maker of consoles."""
    ssh, there = tmp_path / "ssh", tmp_path / "thor"
    ssh.write_text(f'#!/bin/bash\n[ -e {tmp_path}/off ] && exit 255\nexec bash -c "${{@: -1}}"\n')
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    (there / "scripts").mkdir(parents=True)
    (there / ".venv/bin").mkdir(parents=True)
    (there / ".venv/bin/python").symlink_to(sys.executable)
    (there / "scripts/real_robot.py").write_text(
        "import os, time\nprint('up', os.environ.get('G7_CONTROL_MODE'), flush=True)\n"
        "time.sleep(60)\n"
    )
    # A real one that runs on this computer has nothing to do with this.
    monkeypatch.setattr(
        programs.Programs,
        "_REMOTE_ANY",
        rf"^{there}/.*python[^ ]* (-[^ ]+ )*scripts/real_robot\.py",
    )
    monkeypatch.setattr(programs, "_elsewhere", lambda own: {})  # Thor is another computer
    robot = replace(asked.robot, ssh="thor", directory=str(there))
    made = []

    def console():
        made.append(programs.Programs(replace(asked, robot=robot), 98, tmp_path / "logs"))
        return made[-1]

    yield console
    (tmp_path / "off").unlink(missing_ok=True)
    pid = there / "logs/console/robot.pid"
    if pid.exists() and made[0]._remote_alive():
        os.kill(int(pid.read_text()), 9)


def test_the_robots_program_outlives_the_console_and_is_found_again(thor, tmp_path, monkeypatch):
    first = thor()
    first.start("robot", {"mode": "base-only"})
    wait(lambda: "up base-only" in first.output("robot"))
    pid = (tmp_path / "thor/logs/console/robot.pid").read_text()
    first.close()  # only the connection to it
    second = thor()
    second.find_robot()
    assert second.running("robot") and second.state()["robot"]["startable"]
    assert (tmp_path / "thor/logs/console/robot.pid").read_text() == pid

    monkeypatch.setattr(programs, "SEEK_S", 0.1)
    (tmp_path / "off").touch()  # the cable is out: ssh ends, the program does not
    second._children["robot"].process.kill()
    wait(lambda: not second.running("robot"))
    monkeypatch.setattr(programs.Child, "code", property(lambda c: c.process.poll() and 255))
    for _ in range(3):
        time.sleep(0.15)
        assert second.state()["robot"]["state"] == "failed"
    (tmp_path / "off").unlink()
    wait(lambda: second.state()["robot"]["state"] == "running")
    second.stop("robot")
    assert second._remote_alive() is False and second.state()["robot"]["state"] == "off"
    third = thor()
    third.find_robot()
    assert third.state()["robot"]["state"] == "off"


def test_a_second_program_never_drives_the_same_motors(thor, tmp_path):
    there = tmp_path / "thor"
    command = [there / ".venv/bin/python", "scripts/real_robot.py", "--base-only"]
    other = subprocess.Popen(command, cwd=there, stdout=subprocess.DEVNULL)
    try:
        page = thor()
        page.start("robot")
        state = wait(lambda: (s := page.state()["robot"])["state"] == "failed" and s)
        assert "Ctrl+C" in state["line"] and other.poll() is None
        assert not (there / "logs/console/robot.pid").exists()
    finally:
        other.kill()
        other.wait()


def test_console_toml_names_the_robot_computer(as_written):
    assert as_written(ROOT / "console.toml").robot.ssh == "ubuntu@192.168.0.102"


def test_a_robot_program_that_does_not_end_is_told(tmp_path, asked, monkeypatch):
    ssh = tmp_path / "ssh"  # runs its last argument here
    ssh.write_text('#!/bin/bash\nexec bash -c "${@: -1}"\n')
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    robot = replace(asked.robot, ssh="thor", directory=str(tmp_path))
    all_ = programs.Programs(replace(asked, robot=robot), 98, tmp_path)
    (tmp_path / "logs/console").mkdir(parents=True)
    assert not all_._remote_alive()
    left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "real_robot.py"])
    (tmp_path / "logs/console/robot.pid").write_text(str(left.pid))
    try:
        assert wait(all_._remote_alive)
        all_._children["robot"] = programs.Child(["true"], tmp_path / "log", None, None)
        monkeypatch.setattr(programs.Child, "code", None)
        monkeypatch.setattr(all_, "_remote_stop", lambda: None)
        with pytest.raises(programs.ProgramError, match="還沒結束"):
            all_.stop("robot")
    finally:
        left.kill()
        left.wait()
    assert not all_._remote_alive()


def test_the_arms_console_is_asked_shown_and_stopped(started):
    started.start("arms")
    with pytest.raises(programs.ProgramError):
        started.start("arms")
    status = wait(lambda: started.state()["arms"].get("status"))
    assert status["mode"] == "HOLD" and status["source"] == "vr"
    started.command_arms("wbc start")
    wait(lambda: started.state()["arms"]["status"]["mode"] == "TRACKING")
    started.command_arms("hold")
    wait(lambda: started.state()["arms"]["status"]["mode"] == "HOLD")
    output = started.output("arms")
    assert output[0].startswith("hardware found") and not any("WBC age" in x for x in output)
    started.stop("arms")
    assert started.output("arms")[-1] == "stopped"  # it was asked to quit, not killed
    assert started.state()["arms"]["state"] == "off"


def test_a_program_that_fails_says_why(started, monkeypatch):
    monkeypatch.setattr(
        started, "command", lambda *_: [sys.executable, "-c", "raise SystemExit('no CAN')"]
    )
    started.start("link")
    state = wait(lambda: (s := started.state()["link"])["state"] == "failed" and s)
    assert state["code"] == 1 and state["line"] == "no CAN"


def test_programs_of_another_terminal_are_found_and_left_alone(tmp_path, started):
    script = tmp_path / "real.py"
    script.write_text("import time; print('up', flush=True); time.sleep(60)")
    other = subprocess.Popen(
        [sys.executable, str(script)], stdout=subprocess.PIPE, start_new_session=True
    )
    try:
        other.stdout.readline()
        with pytest.raises(programs.ProgramError, match=r"real\.py"):
            started.start("arms")
        started._look(force=True)
        assert started.state()["arms"] == {"state": "outside", "what": "real.py"}
        with pytest.raises(programs.ProgramError):
            started.command_arms("hold")
        with pytest.raises(programs.ProgramError):
            started.stop("arms")
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


# -------------------------------------------------------------------- cameras


class Unplugged:
    def __init__(self):
        raise RuntimeError("No device connected\nmore")


def test_every_camera_is_filmed_and_a_missing_one_does_not_stop_the_others(tmp_path):
    good = [
        cameras.Station(name, "fake", lambda name=name: cameras.Fake(name, (320, 240), 30), 30)
        for name in ("head", "left_wrist")
    ]
    station = cameras.Station("right_wrist", "realsense", Unplugged, 30)
    all_ = cameras.Cameras([*good, station], tmp_path / "video", tmp_path / "show")
    lines = queue.Queue()
    try:
        wait(lambda: all(s.status()["state"] == "ok" for s in good) and station.status()["error"])
        for line in ("start ../x", "start trial-1"):
            lines.put(line)
        lines.put(None)
        all_.run(lines)
        assert cameras.picture("head", tmp_path / "show") is None  # nobody has asked before
        all_.show()
        time.sleep(1.0)
        all_.stop()
        status = cameras.read_status(tmp_path / "show")
        assert status["cameras"]["right_wrist"]["error"] == "No device connected"
        assert (tmp_path / "show" / "head.jpg").read_bytes()[:2] == b"\xff\xd8"
        assert not (tmp_path / "show" / "right_wrist.jpg").exists()
        videos = status["last"]["videos"]
        assert set(videos) == {"head", "left_wrist"}
        assert status["last"]["missing"] == {"right_wrist": "No device connected"}
        import cv2

        for name, told in videos.items():
            assert not told["error"] and not told["dropped"] and 20 <= told["frames"] <= 40
            assert told["gap"] < 0.5
            rows = (tmp_path / "video" / "trial-1" / f"{name}.csv").read_text().splitlines()[1:]
            film = cv2.VideoCapture(str(tmp_path / "video" / "trial-1" / f"{name}.mp4"))
            assert len(rows) == told["frames"] == film.get(cv2.CAP_PROP_FRAME_COUNT)
            assert float(rows[0].split(",")[1]) == pytest.approx(told["start"], abs=1e-5)
    finally:
        all_.close()
    assert cameras.read_status(tmp_path / "show") is None


def test_a_camera_that_hangs_upside_down_is_turned():
    image = np.zeros((2, 3, 3), np.uint8)
    image[0, 0] = 255
    assert cameras.upright(image, 180)[1, 2].all() and cameras.upright(image, 0)[0, 0].all()
    assert cameras.upright(image, 0) is not image
    assert cameras.upright(image, 90).shape == (3, 2, 3) and cameras.upright(image, 90)[0, 1].all()
    assert cameras.upright(image, 270)[2, 0].all()


@pytest.mark.skipif(video.packer() == "mp4v", reason="mp4v has no such setting")
def test_cameras_yaml_says_how_small_a_video_becomes(tmp_path):
    dice, sizes = np.random.default_rng(0), []
    pictures = [dice.integers(0, 255, (240, 320, 3), np.uint8) for _ in range(10)]
    for compression in (20, 40):
        film = video.Video(tmp_path / f"{compression}.mp4", (320, 240), 30, compression=compression)
        for picture in pictures:
            film.add(picture, time.time(), None)
        assert film.finish()["error"] == ""
        sizes.append(film.path.stat().st_size)
    assert sizes[1] < 0.7 * sizes[0]


class Loose:
    """Its cable is out for a moment after a few pictures."""

    where = {}  # noqa: RUF012

    def __init__(self, out_until):
        self.fake, self.left, self.out_until = cameras.Fake("head", (320, 240), 30), 5, out_until

    def read(self):
        if not self.left:
            raise RuntimeError("Frame didn't arrive within 1000")
        self.left -= 1
        return self.fake.read()

    def close(self):
        pass


def test_a_hole_in_a_video_is_noticed(tmp_path, monkeypatch):
    monkeypatch.setattr(cameras, "RETRY_S", 0.8)
    station = cameras.Station("head", "fake", lambda: Loose(0), 30)
    try:
        wait(lambda: station.status()["state"] == "ok", 5)
        assert station.start(tmp_path) == ""
        time.sleep(1.2)
        video = station.finish()
        assert 0.6 < video["gap"] < 1.2 and not video["error"]
    finally:
        station.close()


# ----------------------------------------------------------------------- feed


def test_the_drawn_arm_is_the_robots():
    kin, rng = TcpKinematics(), np.random.default_rng(0)

    def turn(axis, angle):
        x, y, z = axis
        k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k

    for arm in ("left", "right"):
        for q in rng.uniform(-1, 1, (5, 7)):
            at, R = np.zeros(3), np.eye(3)
            for (offset, axis), angle in zip(feed.CHAIN[arm], q, strict=True):
                at = at + R @ offset
                R = R @ turn(axis, angle)
            at = at + R @ np.asarray(feed.TCP[arm])
            np.testing.assert_allclose(at, kin.tcp(arm, q)[:3, 3], atol=1e-5)


def test_mocap_and_joints_agree_in_the_feed(made):
    trial, arms = made
    one = feed.Feed(arms)
    start = trial.state.t[0]
    one.update(trial, start + 1.0, start)
    out = one.update(trial, start + 1.2, start)
    assert out["t"] == [1.05, 1.1, 1.15, 1.2]
    assert all(len(out[key]) == 4 for key in ("q", "lag", "tau", "grip"))
    for arm in ("left", "right"):
        far, angle = out["off"][arm]
        assert far < 25 and angle < 3  # OptiTrack's delay is not removed here
        pose = next(p for p in out["pose"][arm] if p)
        assert np.isfinite(se3.from_pose(np.array([pose]))).all()


# --------------------------------------------------------------------- server


@pytest.fixture
def served(tmp_path, asked, made):
    page = console.Console(
        asked,
        programs.Programs(asked, 98, tmp_path / "logs"),
        tmp_path / "recordings",
        tmp_path / "recorder.json",
        tmp_path / "show",
    )
    monitor = Monitor(ReplaySource(made[0]))
    monitor.needed = page.needs
    reports, http_server = server.serve(monitor, "127.0.0.1", 0, page)
    yield page, reports, http_server.server_address[1]
    http_server.shutdown()
    page.close()


def request(port, method, path, body=None, key=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request(method, path, body, {server.KEY_HEADER: key} if key else {})
    response = connection.getresponse()
    return response.status, response.read() if path != "/events" else response


def test_only_the_key_can_ask_for_something(served):
    page, _, port = served
    stop = json.dumps({"action": "finish"})
    assert request(port, "POST", "/do", stop)[0] == 403
    assert request(port, "POST", "/do", stop, "guess")[0] == 403
    assert request(port, "POST", "/do", stop, page.key)[0] == 200
    assert request(port, "POST", "/elsewhere", stop, page.key)[0] == 400
    for body in ("no json", "[1]"):
        assert request(port, "POST", "/do", body, page.key)[0] == 400
    for wrong in (
        {"action": "x"},
        {"action": "start", "program": "sh"},
        {"action": "start", "program": "arms", "options": {"script": "sh"}},
        {"action": "start", "program": "arms", "options": ["x"]},
        {"action": "arms", "command": "hold"},  # it does not run
        {"action": "keep", "trial": "../x", "kept": False},
        {"action": "need", "body": "nobody", "on": False},
    ):
        status, answer = request(port, "POST", "/do", json.dumps(wrong), page.key)
        assert status == 409 and json.loads(answer)["problem"]
    assert not any(page.programs.running(name) for name in programs.NAMES)


def test_no_file_can_be_asked_for_by_its_path(served, tmp_path):
    _, _, port = served
    (tmp_path / "recordings" / "console").mkdir(parents=True)
    (tmp_path / "secret.mp4").write_text("x")
    for path in (
        "/video/../../secret/x",
        "/video/..%2F../secret",
        "/trial/..%2F..%2Fsecret.mp4",
        "/camera/..%2F..%2Fsecret",
        "/camera/head",
        "/output/..",
    ):
        status, body = request(port, "GET", path)
        assert status == 404 or json.loads(body) == []


def test_a_browser_hears_what_the_console_does(served):
    _, reports, port = served
    reports.update()
    status, stream = request(port, "GET", "/events")
    assert status == 200
    names = []
    for _ in range(3):
        names.append(stream.readline().decode().removeprefix("event: ").strip())
        data = json.loads(stream.readline().decode().removeprefix("data: "))
        stream.readline()
        if names[-1] == "console":
            assert data["session"]["phase"] == "idle" and set(data["programs"]) == set(
                programs.NAMES
            )
            assert "real_robot.py" in data["terminal"]["robot"]
    assert names == ["hello", "console", "snaps"]


def test_a_body_that_is_not_needed_stays_so(served, asked, tmp_path):
    page, reports, port = served
    reports.update()
    assert page.needs("object_1")
    off = json.dumps({"action": "need", "body": "object_1", "on": False})
    assert request(port, "POST", "/do", off, page.key)[0] == 200
    assert not page.needs("object_1") and page.needs("object_2")
    assert page.state()["ignored"] == ["object_1"]
    assert page.session._need() == ["base", "left", "right", "object_2"]
    again = console.Console(asked, page.programs, tmp_path / "recordings", tmp_path / "r")
    assert not again.needs("object_1")  # the next day too
    page.act({"action": "need", "body": "object_1", "on": True})
    assert page.needs("object_1")


def test_each_task_has_its_own_list_of_bodies(served, asked, tmp_path):
    page, reports, _ = served
    reports.update()
    for task, body in (("插孔", "object_2"), ("接頭", "object_1")):
        page.act({"action": "task", "task": task})
        page.act({"action": "need", "body": "object_1", "on": True})
        page.act({"action": "need", "body": "object_2", "on": True})
        page.act({"action": "need", "body": body, "on": False})
    assert (page.state()["task"], page.state()["ignored"]) == ("接頭", ["object_1"])
    page.act({"action": "task", "task": " 插孔 "})
    assert (page.state()["task"], page.state()["ignored"]) == ("插孔", ["object_2"])
    page.act({"action": "task", "task": "扣齒"})  # a new one begins as the last one was
    assert page.state()["ignored"] == ["object_2"]
    assert page.state()["tasks"] == ["插孔", "接頭", "扣齒"]
    again = console.Console(asked, page.programs, tmp_path / "recordings", tmp_path / "r")
    assert again.state()["task"] == "扣齒" and not again.needs("object_2")
    for wrong in (None, 3, "x" * 501):
        with pytest.raises(SessionError):
            page.act({"action": "task", "task": wrong})


# ------------------------------------------------------------------- recorder


class Rows:
    """The streams of the recorder, from a made-up recording."""

    def __init__(self, rec):
        self.rec, self.wrong, self.recorded = rec, {}, []
        self.bodies = {body: body for body in rec.mocap}

    def look(self):
        pass

    def objects(self):
        return ["object_1", "object_2"]

    def status(self):
        return dict.fromkeys(["state", "cmd", *self.bodies], "") | self.wrong

    def status_line(self):
        return ""

    def seconds(self):
        return 43.0

    def start(self):
        self.recorded.append("start")

    def stop(self, meta):
        rec = self.rec
        return recording.RawRecording(meta, rec.mocap, rec.state, rec.cmd, extra=rec.extra)


@pytest.fixture
def record(tmp_path, made):
    cfg = config.load(ROOT / "contact_data.toml")
    streams = Rows(made[0])

    def run(*lines):
        """Types the lines; the status file after each of them."""
        seen, left = [], list(lines)

        def typed(timeout):
            seen.append(read_status(tmp_path / "status.json"))
            if not left:
                raise EOFError
            return left.pop(0)

        Recorder(streams, cfg, tmp_path, Status(tmp_path / "status.json"), "stir").run(typed)
        return seen[1:]

    return streams, run


def test_a_trial_of_any_task_is_recorded_with_every_body(record, tmp_path):
    _, run = record
    begin = {"trial": "pour-1", "task": "倒水", "note": "慢", "need": ["object_1"]}
    going, again, done = run(f"start {json.dumps(begin)}", "start {}", "stop")
    assert going["state"] == again["state"] == "recording" and going["trial"] == "pour-1"
    assert done["state"] == "ready" and done["last"]["file"] == "pour-1.npz"
    rec = recording.load(tmp_path / "pour-1.npz", every_body=True)
    assert set(rec.mocap) == {"base", "left", "right", "object_1", "object_2"}
    assert (rec.meta["task"], rec.meta["note"], rec.meta["need"]) == ("倒水", "慢", ["object_1"])
    assert read_status(tmp_path / "status.json") is None  # it has quit


def test_only_a_missing_body_that_is_needed_stops_a_recording(record, tmp_path):
    streams, run = record
    streams.wrong = {"object_2": "not tracked in Motive"}
    (no,) = run('start {"trial": "a", "need": ["object_2"]}')
    assert no["state"] == "ready"
    assert no["refused"] == {"trial": "a", "missing": {"object_2": "not tracked in Motive"}}
    (yes, _) = run('start {"trial": "b", "need": ["object_1"]}', "")
    assert yes["state"] == "recording"
    (no,) = run("")  # at a terminal, every body counts
    assert no["refused"]["trial"].startswith("stir-")
    (no,) = run('start {"trial": "../c"}')
    assert no["state"] == "ready" and no["trial"] is None  # not a name for a file
    streams.wrong = {"cmd": "nothing arrives"}
    assert run('start {"trial": "d", "need": []}')[0]["refused"]["trial"] == "d"
    assert sorted(p.name for p in tmp_path.glob("*.npz")) == ["b.npz"]


def test_a_closed_input_saves_the_trial(record, tmp_path):
    record[1]('start {"trial": "a", "need": []}')
    assert (tmp_path / "a.npz").is_file()


def test_a_task_makes_a_file_name():
    assert slug("pour / the cup!") == "pour-the-cup" and slug("鎖 螺帽") == "鎖-螺帽"
    assert slug("../") == slug("") == "trial" and len(slug("a" * 99)) == 40


# ---------------------------------------------------------------- all of it


def test_a_trial_is_collected_from_the_page(tmp_path, made):
    """The real console, recorder and camera program with a pretended robot, over loopback."""
    for name in ("config.toml", "contact_data.toml", "console.toml", "scripts", "modules"):
        (tmp_path / name).symlink_to(ROOT / name)
    made[0].save(tmp_path / "source.npz")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    run = [sys.executable, "-u", HERE / "run_live.py", "93", "94", "console", "--port", "0"]
    fake = ROOT / "modules/g7_openarm_contact/tests/fake_dds.py"
    page = subprocess.Popen(run, cwd=tmp_path, stdout=subprocess.PIPE, text=True, env=env)
    robot = None
    try:
        lines = iter(page.stdout.readline, "")
        port, key = next(m.groups() for x in lines if (m := re.search(r":(\d+)/#key=(\S+)", x)))
        robot = subprocess.Popen(
            [sys.executable, fake, tmp_path / "source.npz", "93", "94", "60"], env=env
        )

        def do(**asked):
            return request(int(port), "POST", "/do", json.dumps(asked), key)

        def state():
            _, stream = request(int(port), "GET", "/events")
            for line in iter(stream.readline, b""):
                if line == b"event: console\n":
                    return json.loads(stream.readline().removeprefix(b"data: "))
            raise AssertionError("the console is gone")

        assert do(action="start", program="cameras")[0] == 200
        wait(
            lambda: all(
                c["state"] == "ok" for c in (state()["cameras"] or {"": {"state": 0}}).values()
            )
        )
        wait(lambda: state()["programs"]["recorder"]["state"] == "running")
        wait(lambda: do(action="need", body="object_2", on=False)[0] == 200)
        begin = {"trials": 1, "trial_s": 4, "reset_s": 0, "task": "倒水"}
        assert do(action="begin", settings=begin)[0] == 200
        done = wait(lambda: (s := state())["session"]["phase"] == "idle" and s["trials"] and s, 40)
        (trial,) = done["trials"]
        assert trial["kept"] and trial["seconds"] > 3.5 and len(trial["videos"]) == 3
        name = trial["trial"]
        assert name.startswith("倒水-") and trial["task"] == "倒水"
        rec = recording.load(tmp_path / f"logs/recordings/{name}.npz", every_body=True)
        assert set(rec.mocap) == {"base", "left", "right", "object_1", "object_2"}
        assert rec.meta["need"] == ["base", "left", "right", "object_1"]
        assert request(int(port), "GET", f"/video/{quote(name)}/head")[1][4:8] == b"ftyp"
        review = json.loads(gzip.decompress(request(int(port), "GET", f"/trial/{quote(name)}")[1]))
        assert len(review["snaps"]) >= 15
    finally:
        if robot:
            robot.kill()
            robot.wait()
        page.send_signal(2)
        page.wait(30)
    assert page.returncode == 0
    shutil.rmtree(tmp_path / "logs")
