"""Calibration from the page, with pretended arms and markers. Nothing here moves a robot."""

import queue
import re
import shutil
import sys
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from g7_openarm_contact.recording import BodyTrack, RawRecording, RobotStream
from g7_openarm_lowlevel.poses import default_pose_file, load_poses
from g7_openarm_monitor.task import calibrate, console, programs, server, settings
from g7_openarm_monitor.task.calibrate import Calibrator
from g7_openarm_monitor.task.monitor import LOST, OK
from g7_openarm_monitor.task.programs import ProgramError
from g7_openarm_monitor.task.session import SessionError
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.calibration import Calibration
from g7_openarm_optitrack.kinematics import TcpKinematics

ROOT = Path(__file__).parents[3]
ARMS = ("left", "right")
KIN = TcpKinematics()
TICK, HZ = 0.2, 50


def wait(until, seconds=20.0):
    end = time.monotonic() + seconds
    while not (value := until()):
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)
    return value


class Room:
    """The arms' operator console, the arms, their markers and OptiTrack, with a pretended
    clock. Each move takes a second."""

    def __init__(self, folder: Path) -> None:
        rng = np.random.default_rng(5)
        self.s, self.rng = 100.0, rng
        self.poses = np.concatenate([np.zeros((1, 14)), load_poses(default_pose_file())])
        self.poses[0, [3, 10]] = np.radians(-90)
        self.q = self.origin = self.goal = self.poses[0] + 0.2
        self.arrives, self.stop_there = 0.0, ""
        self.world, *where = (
            se3.from_rotvec(rng.normal(size=3), rng.uniform(-0.1, 0.1, 3)) for _ in range(4)
        )
        self.where = dict(zip(("base", *ARMS), where, strict=True))
        self.zeros = np.zeros(14)  # true minus reported joint angles
        self.hidden: set[str] = set()
        self.said: list[str] = []
        self.on, self.mode, self.stop = False, "HOLD", "none"
        self.jam = ""  # what the arms stop with, instead of arriving
        self.settings = SimpleNamespace(robot=SimpleNamespace(directory="~/g7_openarm_vla"))
        self.hurry = False
        self.t: list[float] = []
        self.seen_q: list[np.ndarray] = []
        self.seen: dict[str, list[np.ndarray]] = {role: [] for role in self.where}
        self.file = folder / "calibration.json"
        self.used: list[Calibration] = []
        self.calibrator = Calibrator(
            self, self, ARMS, {role: f"{role}_body" for role in self.where}, self.file, self.now
        )
        self.calibrator.on_new = self.used.append

    def now(self) -> float:
        return self.s

    # -- as Programs

    def running(self, name):
        return name != "arms" or self.on

    def start(self, name, options=None):
        if name != "arms":
            raise ProgramError("runs already")
        assert options == {"script": "real.py"}  # no Quest
        self.on = True

    def arms_now(self):
        status = {"mode": self.mode, "stop": self.stop, "feedback": "fresh"}
        return status if self.on else None

    def arms_after(self, moment):
        return self.arms_now()

    def output(self, name):
        return ["a line", "the last line"]

    def say(self, name, line):
        assert name == "arms"
        if not self.on:
            raise ProgramError("not running")
        self.said.append(line)
        if line == "hold":
            self.mode, self.stop, self.goal = "HOLD", "operator hold", self.q
            return
        n = 0 if line == "home" else int(line.removeprefix("pose "))
        self.origin, self.goal, self.arrives = self.q, self.poses[n], self.s + 1.0
        self.mode = "HOME" if line == "home" else "POSE"
        self.stop_there = (
            "default pose reached"
            if line == "home"
            else f"reached pose {n}/28 after 1.0 s (worst joint L5 0.2 deg off)"
            if n
            else "reached pose 0 (initial_pos)"
        )

    # -- as a source

    def window(self, now, seconds):
        n = round(seconds * HZ)
        t = np.array(self.t[-n:])
        mocap = {role: BodyTrack(t, np.array(rows[-n:])) for role, rows in self.seen.items()}
        return RawRecording({}, mocap, RobotStream(t, {"q": np.array(self.seen_q[-n:])}))

    # -- time

    def pass_time(self) -> None:
        if self.mode in ("HOME", "POSE"):
            if self.jam:
                self.mode, self.stop, self.goal = "HOLD", self.jam, self.q
            elif self.s >= self.arrives:
                self.q, self.mode, self.stop = self.goal, "HOLD", self.stop_there
            else:
                part = 1.0 - (self.arrives - self.s)
                self.q = self.origin + part * (self.goal - self.origin)
        true = self.q + self.zeros
        bodies = {"base": self.world @ self.where["base"]}
        for arm, half in (("left", true[:7]), ("right", true[7:])):
            bodies[arm] = bodies["base"] @ KIN.tcp(arm, half) @ self.where[arm]
        for k in range(round(TICK * HZ)):
            self.t.append(self.s + k / HZ)
            self.seen_q.append(self.q)
            for role, body in bodies.items():
                pose = se3.to_pose(body)
                pose[:3] += self.rng.normal(scale=5e-5, size=3)
                lost = role in self.hidden and self.seen[role]
                self.seen[role].append(self.seen[role][-1] if lost else pose)
        self.s = round(self.s + TICK, 3)

    def snap(self):
        level = {name: LOST if name in self.hidden else OK for name in ("state", *self.where)}
        return {
            "streams": {name: {"level": level[name]} for name in level},
            "arms": {"q": np.degrees(self.q).tolist()},
        }

    def tick(self) -> dict:
        self.pass_time()
        self.calibrator.step(self.snap())
        return self.calibrator.state()

    def until(self, *phases, seconds=600.0) -> dict:
        end = self.s + seconds
        while (state := self.tick())["phase"] not in phases:
            if state["phase"] == "solving":
                time.sleep(0.05)
            else:
                assert self.s < end and state["phase"] != "idle", state["message"]
        return state

    def begin(self, poses=12) -> None:
        self.tick()
        self.calibrator.act("begin", {"poses": poses})


@pytest.fixture
def room(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # recordings go to logs/optitrack
    monkeypatch.setattr(calibrate, "default_pose_file", lambda: ROOT / "optitrack_poses.toml")
    return Room(tmp_path)


# ------------------------------------------------------------------------ runs


def test_markers_that_moved_are_found_and_only_the_calibration_changes(room, monkeypatch):
    config = room.file.with_name("config.toml")
    shutil.copy(ROOT / "config.toml", config)
    monkeypatch.setattr(calibrate, "this_config", lambda: (config, {}))
    room.begin()
    first = room.until("review")
    assert room.said == ["home", *(f"pose {n}" for n in range(1, 13)), "pose 0"]
    assert first["result"]["poses"] == 12 and first["result"]["moved"] is None
    assert first["result"]["good"] and first["result"]["zeros"] is None
    assert not room.file.exists()  # nothing is used unasked
    room.calibrator.act("accept", {})
    assert room.calibrator.state()["message"] == {"code": "accepted"}

    room.where["right"] = room.where["right"] @ se3.from_rotvec([0, 0, 0.1], [0.012, 0, 0])
    old = room.file.read_text()
    room.begin()
    moved = room.until("review")["result"]["moved"]
    assert moved["right"] == pytest.approx([12.0, np.degrees(0.1)], abs=0.5)
    assert max(moved["left"][0], moved["base"][0]) < 0.5
    room.calibrator.act("discard", {})
    assert room.file.read_text() == old and len(room.used) == 1
    room.begin()
    room.until("review")
    room.calibrator.act("accept", {})
    assert len(room.used) == 2 and Calibration.load(room.file).bodies["left"] == "left_body"
    (kept,) = room.file.parent.glob("*-replaced.calib.json")
    assert kept.read_text() == old
    assert config.read_text() == (ROOT / "config.toml").read_text()


def test_joint_zeros_that_are_off_are_written_when_asked_for(room, monkeypatch):
    config = room.file.with_name("config.toml")
    shutil.copy(ROOT / "config.toml", config)
    before = tomllib.loads(config.read_text())["hardware"]
    monkeypatch.setattr(calibrate, "this_config", lambda: (config, before))
    room.zeros[[1, 10]] = np.radians([1.5, -1.5])  # left J2, right J4
    room.begin(28)
    found = room.until("review")["result"]
    assert found["zeros"]["verdict"] == "off"
    joints = {j["joint"]: j["deg"] for j in found["zeros"]["joints"]}
    assert joints[1] == pytest.approx(1.5, abs=0.1) and joints[10] == pytest.approx(-1.5, abs=0.1)
    room.calibrator.act("zeros", {})
    state = room.calibrator.state()
    assert state["phase"] == "idle" and state["message"] == {"code": "zeros_written"}
    after = tomllib.loads(config.read_text())["hardware"]
    change = np.degrees(np.subtract(after["left_arm_offset"], before["left_arm_offset"]))
    assert abs(change[1]) == pytest.approx(1.5, abs=0.1) and abs(change[6:]).max() == 0
    assert "sed" in state["zeros_command"] and "~/g7_openarm_vla" in state["zeros_command"]
    assert not room.file.exists() and not room.used  # it is calibrated again after the change


def test_a_pose_where_a_marker_is_hidden_is_left_out(room):
    room.begin()
    while room.calibrator.state()["pose"] != 3:
        room.tick()
    room.hidden = {"left"}
    while room.calibrator.state()["pose"] != 4:
        room.tick()
    room.hidden = set()
    state = room.until("review")
    assert state["skipped"] == [{"pose": 3, "code": "hidden", "bodies": ["left"]}]
    assert state["result"]["poses"] == 11 and state["result"]["good"]


def test_markers_that_stay_hidden_stop_the_arms_until_somebody_looks(room):
    room.begin()
    while room.calibrator.state()["pose"] != 2:
        room.tick()
    room.hidden = {"right"}
    state = room.until("paused")
    assert state["message"] == {"code": "hidden", "bodies": ["right"]} and state["pose"] == 4
    assert [s["pose"] for s in state["skipped"]] == [2, 3] and room.said[-1] == "hold"
    room.hidden = set()
    room.calibrator.act("go", {})
    assert room.said[-1] == "pose 4"  # this one again
    assert room.until("review")["taken"] == 10


@pytest.mark.parametrize(
    ("stop", "told"),
    [
        (
            "stopped on the way to pose 2/28: R4 is 6.3 deg from its reference (limit 6)",
            {"code": "blocked", "joint": 10, "value": 6.3},
        ),
        ("feedback lost", {"code": "feedback"}),
        ("operator hold", {"code": "error", "text": "the last line"}),
    ],
)
def test_arms_that_do_not_arrive_are_told(room, stop, told):
    room.begin()
    while room.calibrator.state()["pose"] != 2:
        room.tick()
    room.jam = stop
    state = room.until("paused")
    assert state["message"] == told and room.said[-1] == "hold"
    room.jam = ""
    room.calibrator.act("go", {})
    assert room.until("still")["pose"] == 2


def test_pause_and_stop(room):
    room.begin()
    room.until("still")
    room.calibrator.act("pause", {})
    assert room.said[-1] == "hold"
    told = list(room.said)
    for _ in range(50):
        assert room.tick()["phase"] == "paused"
    assert room.said == told
    room.calibrator.act("stop", {})
    assert room.calibrator.state()["message"] == {"code": "stopped"}  # too few to fit
    room.begin()
    while room.calibrator.state()["taken"] < 9:
        room.tick()
    room.calibrator.act("stop", {})
    assert room.said[-1] == "hold"
    assert room.until("review")["result"]["poses"] == 9


def test_arms_whose_program_ends_or_that_never_answer(room):
    room.begin()
    room.until("still")
    room.on = False
    assert room.tick()["message"] == {"code": "arms_ended", "text": "the last line"}
    room.hidden = {"base"}
    room.begin()
    state = room.until("idle")
    assert state["message"] == {"code": "not_ready", "missing": ["base"]}
    assert room.said.count("home") == 1  # they were not moved the second time


def test_whatever_goes_wrong_the_arms_hold(room, monkeypatch):
    room.begin()
    room.until("still")
    monkeypatch.setattr(room.calibrator._captures, "still", lambda: 1 / 0)
    state = room.tick()
    assert state["phase"] == "idle" and "ZeroDivisionError" in state["message"]["text"]
    assert room.said[-1] == "hold"


def test_what_is_refused(room):
    act = room.calibrator.act
    room.hidden = {"state"}
    room.tick()
    with pytest.raises(SessionError, match="Thor"):
        act("begin", {"poses": 12})
    room.hidden = set()
    room.tick()
    for what, asked in (
        ("begin", {"poses": 13}),
        ("begin", {}),
        ("go", {}),
        ("pause", {}),
        ("stop", {}),
        ("accept", {}),
        ("zeros", {}),
        ("_solve", {}),
    ):
        with pytest.raises(SessionError):
            act(what, asked)
    room.on, room.mode = True, "TRACKING"
    with pytest.raises(SessionError, match="停住"):
        act("begin", {"poses": 12})
    room.mode = "HOLD"
    act("begin", {"poses": 12})
    with pytest.raises(SessionError, match="已經"):
        act("begin", {"poses": 12})
    room.until("review")
    with pytest.raises(SessionError):  # 12 poses say nothing of the zeros
        act("zeros", {})
    assert room.calibrator.state()["phase"] == "review"


def test_only_what_was_seen_is_used(room):
    for _ in range(5):
        room.tick()
    room.hidden = {"left"}  # its last pose is sent again and again
    for _ in range(5):
        room.tick()
    at = np.arange(room.s - 2.0, room.s - 0.02, 1 / HZ)
    found = calibrate.samples(room.window(room.s, 2.0), ARMS, at)
    assert 0.9 < found[-1].t - at[0] < 1.05
    assert calibrate.samples(room.window(room.s, 0.5), ARMS, at) == []


# ------------------------------------------------------------ with the console


@pytest.fixture
def page(room, tmp_path):
    return console.Console(
        settings.load(ROOT / "console.toml"),
        room,
        tmp_path / "recordings",
        tmp_path / "recorder.json",
        "realsense",
        tmp_path / "show",
        calibrator=room.calibrator,
    )


def test_nothing_else_moves_the_arms_meanwhile(room, page):
    room.command_arms = room.said.append
    room.tick()
    page.act({"action": "calibrate", "what": "begin", "poses": 12})
    room.until("still")
    for asked in (
        {"action": "arms", "command": "wbc start"},
        {"action": "arms", "command": "home"},
        {"action": "begin", "settings": {}},
    ):
        with pytest.raises(SessionError, match="正在校正"):
            page.act(asked)
    page.act({"action": "arms", "command": "hold"})
    assert room.said[-1] == "hold" and room.calibrator.phase == "paused"
    page.act({"action": "arms", "command": "hold"})  # once more does no harm
    assert room.said[-2:] == ["hold", "hold"] and room.calibrator.phase == "paused"
    page.act({"action": "calibrate", "what": "stop"})
    page.act({"action": "arms", "command": "home"})
    assert room.said[-1] == "home"
    page.session.phase = "recording"
    with pytest.raises(SessionError, match="收資料"):
        page.act({"action": "calibrate", "what": "begin", "poses": 12})


def test_the_page_goes_on_with_the_new_calibration(room, page):
    old, new = object(), object()
    monitor = SimpleNamespace(
        arms=old,
        source=SimpleNamespace(now=lambda: 5.0),
        step=lambda now: {"streams": {}, "arms": None},
        hello=lambda: {"arms": "new" if monitor.arms is new else "old"},
        recalibrate=lambda arms: setattr(monitor, "arms", arms),
    )
    reports = server.Reports(monitor, None)
    reports._past.append({"off": 30})
    reports._use(new)
    listener = queue.Queue()
    reports._listeners.append(listener)
    reports.update()
    assert monitor.arms is new and {"off": 30} not in reports._past
    assert "new" in listener.get_nowait()


def test_an_answer_from_before_a_command_is_not_taken_for_its_result(tmp_path, monkeypatch):
    all_ = programs.Programs(settings.load(ROOT / "console.toml"), 98, "lo", tmp_path)
    fake = [sys.executable, str(Path(__file__).with_name("fake_operator.py"))]
    monkeypatch.setattr(all_, "command", lambda *_: fake)
    all_.hurry = True
    try:
        all_.start("arms", {"script": "real.py"})
        wait(lambda: all_.state() and all_.arms_now())
        moment = time.monotonic()
        all_.say("arms", "home")
        assert all_.arms_after(moment) is None and all_.arms_now()["mode"] == "HOLD"
        assert wait(lambda: all_.state() and all_.arms_after(moment))["mode"] == "HOME"
    finally:
        all_.close()


def test_the_scripts_of_the_page_do_not_share_a_name():
    """They share one scope: a name declared twice stops the second script altogether."""
    top = r"^(?:const|let|(?:async )?function) +([\w$]+)"
    names = [
        name
        for script in server.SCRIPTS
        for name in re.findall(top, (server.PAGE / script).read_text(), re.MULTILINE)
    ]
    assert len(names) > 50 and len(names) == len(set(names))
