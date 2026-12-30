"""Driving the base from the page, with a pretended base program. Nothing here moves a robot."""

import http.client
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from g7_openarm_contact.recording import STATE_FIELDS, RawRecording, RobotStream
from g7_openarm_monitor.task import console, drive, programs, server, settings
from g7_openarm_monitor.task.drive import DRIVING, ENDING, HELD, IDLE, STARTING, Driver
from g7_openarm_monitor.task.monitor import OK, Monitor
from g7_openarm_monitor.task.programs import ProgramError
from g7_openarm_monitor.task.session import SessionError
from g7_openarm_utils.hardware_link import GROUP_BASE, GROUP_LEFT_ARM, GROUP_RIGHT_ARM

ROOT = Path(__file__).parents[3]
TICK = 0.1


def wait(until, seconds=20.0):
    end = time.monotonic() + seconds
    while not (value := until()):
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)
    return value


class Floor:
    """The base's operator console and Thor, with a pretended clock."""

    def __init__(self) -> None:
        self.s, self.at = 50.0, [1.0, 2.0, 90.0]
        self.drives: list[str] | None = ["base"]
        self.on, self.mode, self.why, self.ready = False, "HOLD", "none", "ready"
        self.follows = True
        self.hurry = False
        self.said: list[str] = []
        self.started: list[dict[str, str]] = []
        self.settings = SimpleNamespace(robot=SimpleNamespace(directory="~/g7_openarm_vla"))
        self.driver = Driver(self, lambda: self.s)

    # -- as Programs

    def running(self, name):
        return name != "arms" or self.on

    def options(self, name):
        return self.started[-1] if self.started else {}

    def start(self, name, options=None):
        self.on = True
        self.started.append(options)

    def stop(self, name):
        self.on = False

    def output(self, name):
        return ["a line", "the last line"]

    def arms_now(self):
        return {"mode": self.mode, "stop": self.why, "feedback": "fresh", "ready": self.ready}

    def arms_after(self, moment):
        return self.arms_now()

    def say(self, name, line):
        if not self.on:
            raise ProgramError("not running")
        self.said.append(line)
        if line == "hold":
            self.mode, self.why = "HOLD", "operator hold"
        elif line == "wbc start":
            self.mode = "TRACKING" if self.follows else "WAITING"

    # -- as the page

    def tick(self, seconds=TICK):
        self.s += seconds
        base = {"at": self.at, "velocity": [0.0, 0.0, 0.0]}
        self.driver.step({"drives": self.drives, "base": base if self.on else None})

    def begin(self, page="mine"):
        self.tick()
        self.driver.act("begin", {"page": page})
        self.until(DRIVING)

    def until(self, phase, ticks=1000):
        for _ in range(ticks):
            if self.driver.phase == phase:
                return
            self.tick()
        raise AssertionError(f"{self.driver.phase}, not {phase}")

    def hold(self, keys, page="mine", late=0.0, **more):
        asked = {"page": page, "beat": self.s - late, "keys": keys} | more
        return self.driver.keys(asked)["driving"]


@pytest.fixture
def floor():
    return Floor()


def test_it_starts_only_the_program_of_the_base(floor):
    floor.begin()
    assert floor.started == [{"script": "control_base.py", "mode": "base-only"}]
    assert floor.said == ["wbc start"]
    assert floor.driver.state()["moved"] == [0.0, 0.0, 0.0]
    floor.at = [1.0, 2.3, 80.0]  # it looks along y at the start
    floor.tick()
    assert floor.driver.state()["moved"] == [0.3, 0.0, -10.0]


@pytest.mark.parametrize(
    ("drives", "mode"),
    [
        (["base", "left arm", "right arm"], "wbc"),
        (["base", "left arm", "right arm", "head"], "wbc"),
        (["base", "right arm"], "right-arm"),
        (["base", "head"], "base-only"),
    ],
)
def test_the_mode_is_the_one_thor_runs(floor, drives, mode):
    floor.drives = drives
    floor.begin()
    assert floor.started[0]["mode"] == mode


def test_without_the_base_on_thor_it_does_not_begin(floor):
    for drives, told in ((None, "沒有訊號"), (["left arm", "right arm"], "沒有開底盤")):
        floor.drives = drives
        floor.tick()
        with pytest.raises(SessionError, match=told):
            floor.driver.act("begin", {"page": "mine"})
    floor.drives = ["base"]
    floor.tick()
    floor.start("arms", {"script": "real_vr.py"})
    with pytest.raises(ProgramError, match="手臂控制"):
        floor.driver.act("begin", {"page": "mine"})
    assert floor.driver.phase == IDLE and floor.said == []


def test_held_keys_are_said_while_they_are_held(floor):
    floor.begin()
    floor.said.clear()
    assert floor.hold("w")
    assert floor.hold("ew", speed="fast")
    assert floor.hold("w; quit\nhome", speed="warp")  # only the letters of keys get through
    assert floor.hold("")
    assert floor.hold("")  # said once
    assert floor.said == ["drive w 0.5", "drive we 1", "drive wqe 0.5", "drive -"]


def test_what_is_late_or_from_another_page_moves_nothing(floor):
    floor.begin()
    floor.said.clear()
    assert floor.hold("w", late=0.4)
    assert floor.hold("w", late=0.6)
    assert floor.hold("w", late=-1.0)
    assert floor.driver.keys({"page": "mine", "keys": "w"})["driving"]  # it never had an answer
    assert floor.said == ["drive w 0.5", "drive -"]
    assert not floor.hold("s", page="another")
    assert floor.said == ["drive w 0.5", "drive -"]


def test_no_key_moves_it_before_it_follows_or_after_it_stopped(floor):
    assert not floor.hold("w")
    floor.ready = "waiting"
    floor.tick()
    floor.driver.act("begin", {"page": "mine"})
    floor.tick()
    assert floor.driver.phase == STARTING and not floor.hold("w") and floor.said == []
    floor.ready = "ready"
    floor.until(DRIVING)
    floor.hold("w")
    floor.driver.act("hold", {})
    assert floor.said[-1] == "hold" and floor.driver.phase == HELD
    assert not floor.hold("w") and floor.said[-1] == "hold"
    floor.driver.act("go", {"page": "another"})  # from another page, which has it now
    floor.until(DRIVING)
    assert not floor.hold("w") and floor.hold("w", page="another")


def test_it_holds_when_nobody_is_there(floor):
    floor.begin()
    for _ in range(300):
        floor.hold("")
        floor.tick()
    assert floor.driver.phase == DRIVING  # a page without a key is enough
    floor.until(HELD, ticks=round(drive.ALONE_S / TICK) + 2)
    assert floor.driver.state()["message"] == {"code": "alone"} and floor.said[-1] == "hold"


def test_a_stop_of_the_controller_is_told(floor):
    floor.begin()
    floor.hold("w")
    floor.mode, floor.why = "HOLD", "feedback lost"
    floor.tick()
    state = floor.driver.state()
    assert (state["phase"], state["keys"]) == (HELD, "")
    assert state["message"] == {"code": "stopped", "text": "feedback lost"}


@pytest.mark.parametrize("what", ["ready", "follows"])
def test_what_never_gets_ready_is_held(floor, what):
    setattr(floor, what, "" if what == "ready" else False)
    floor.tick()
    floor.driver.act("begin", {"page": "mine"})
    floor.until(HELD)
    assert floor.driver.state()["message"] == {"code": "not_ready"} and floor.said[-1] == "hold"


def test_the_end_of_the_program_is_told_unless_it_was_asked(floor):
    floor.begin()
    floor.on = False
    floor.tick()
    state = floor.driver.state()
    assert (state["phase"], state["moved"]) == (IDLE, None)
    assert state["message"] == {"code": "ended", "text": "the last line"}
    floor.begin()
    floor.driver.act("end", {})
    assert floor.driver.phase == ENDING and floor.said[-1] == "hold"
    wait(lambda: not floor.on)
    floor.tick()
    assert floor.driver.phase == IDLE and floor.driver.state()["message"] is None


def test_wrong_requests_are_refused(floor):
    for what in ("hold", "go", "end", "_begin", "keys"):
        with pytest.raises(SessionError):
            floor.driver.act(what, {})
    floor.begin()
    with pytest.raises(SessionError, match="已經"):
        floor.driver.act("begin", {"page": "mine"})
    floor.driver.close()
    assert floor.said[-1] == "hold"


# ---------------------------------------------------------- with the programs


@pytest.fixture
def asked():
    return settings.load(ROOT / "console.toml")


def test_the_base_program_gets_the_mode_of_thor(tmp_path, asked):
    all_ = programs.Programs(asked, 98, tmp_path)
    options = {"script": "control_base.py", "mode": "base-only"}
    assert all_.command("arms", options)[1:] == ["scripts/control_base.py", "--remote-hardware"]
    assert all_._env("arms", options)["G7_CONTROL_MODE"] == "base-only"
    assert all_._env("arms", {"script": "real_vr.py"}) is None  # as in config.toml
    with pytest.raises(ProgramError):
        all_.command("arms", {"mode": "x; ls"})
    said = all_.terminal_commands()
    assert said["robot_base"] == f"{said['robot']} --base-only"
    there = programs.Programs(replace(asked, robot=replace(asked.robot, ssh="thor")), 98, tmp_path)
    assert "G7_CONTROL_MODE=base-only nohup" in there.command("robot", {"mode": "base-only"})[-1]
    assert "G7_CONTROL_MODE" not in there.command("robot", {})[-1]


@pytest.fixture
def page(tmp_path, asked, monkeypatch):
    all_ = programs.Programs(asked, 98, tmp_path / "logs")
    fake = [sys.executable, str(Path(__file__).with_name("fake_operator.py"))]
    monkeypatch.setattr(all_, "command", lambda *_: fake)
    calibrator = SimpleNamespace(busy=False, state=lambda: None, step=lambda _: None)
    calibrator.act, calibrator.close = lambda *_: None, lambda: None
    made = console.Console(
        asked,
        all_,
        tmp_path / "recordings",
        tmp_path / "recorder.json",
        "realsense",
        tmp_path / "show",
        calibrator=calibrator,
    )
    yield made
    made.close()


def follow(page, phase):
    def seen():
        page.programs.state()
        page.driver.step({"drives": ["base"], "base": None})
        return page.driver.phase == phase

    wait(seen)


def test_the_whole_way_to_the_typed_line(page):
    page.driver.step({"drives": ["base"], "base": None})
    page.act({"action": "drive", "what": "begin", "page": "mine"})
    follow(page, DRIVING)
    beat = page.driver.keys({"page": "mine"})["beat"]
    page.driver.keys({"page": "mine", "beat": beat, "keys": "wq"})
    wait(lambda: "drive wq 0.5" in page.programs.output("arms"))
    page.act({"action": "arms", "command": "hold"})  # the H of every page
    assert page.driver.phase == HELD
    page.act({"action": "stop", "program": "arms"})
    assert page.driver.phase == ENDING
    follow(page, IDLE)
    assert page.state()["drive"]["message"] is None


def test_nothing_else_uses_the_robot_meanwhile(page):
    begin = {"action": "drive", "what": "begin", "page": "mine"}
    page.driver.step({"drives": ["base"], "base": None})
    page.calibrator.busy = True
    with pytest.raises(SessionError, match="正在校正"):
        page.act(begin)
    page.calibrator.busy = False
    page.session.phase = "recording"
    with pytest.raises(SessionError, match="正在收資料"):
        page.act(begin)
    page.session.phase = "idle"
    page.act(begin)
    for other in (
        {"action": "arms", "command": "home"},
        {"action": "arms", "command": "wbc start"},
        {"action": "begin", "settings": {}},
        {"action": "calibrate", "what": "begin", "poses": 12},
    ):
        with pytest.raises(SessionError, match="正在控制底盤"):
            page.act(other)


def test_keys_need_the_key_of_the_console(page):
    source = SimpleNamespace(now=lambda: 0.0, kind="live")
    monitor = SimpleNamespace(source=source, hello=dict, step=lambda now: {}, needed=None)
    _, http_server = server.serve(monitor, "127.0.0.1", 0, page)
    try:
        for key, status in ((None, 403), ("guess", 403), (page.key, 200)):
            link = http.client.HTTPConnection("127.0.0.1", http_server.server_address[1], timeout=5)
            link.request("POST", "/keys", "{}", {server.KEY_HEADER: key} if key else {})
            answer = link.getresponse()
            assert answer.status == status
        told = json.loads(answer.read())
        assert told["driving"] is False and told["beat"] > 0
    finally:
        http_server.shutdown()


# ----------------------------------------------------------- what is reported


def test_the_base_is_reported_and_silent_arms_are_not():
    t = np.arange(300) / 100
    n, turn = len(t), np.radians(30) / 2
    pose = np.tile([1.0, -0.5, 0.0, np.cos(turn), 0.0, 0.0, np.sin(turn)], (n, 1))
    twist = np.tile([0.05, -0.01, 0.0, 0.0, 0.0, 0.2], (n, 1))
    robot = RobotStream(t, {name: np.zeros((n, wide)) for name, wide in STATE_FIELDS.items()})

    def look(groups, now=3.0):
        extra = {"odom_t": t, "odom_pose": pose, "odom_twist": twist}
        source = SimpleNamespace(
            kind="live",
            now=lambda: now,
            objects=list,
            groups=lambda: groups,
            window=lambda _: RawRecording({}, {}, robot, robot, extra=extra),
        )
        return Monitor(source).step(now)

    snap = look(GROUP_BASE)
    assert snap["drives"] == ["base"] and snap["arms"] is None
    assert snap["base"] == {"at": [1.0, -0.5, 30.0], "velocity": [0.05, -0.01, 11.5]}
    assert snap["streams"]["state"]["level"] == OK  # Thor is there all the same
    snap = look(GROUP_BASE | GROUP_LEFT_ARM | GROUP_RIGHT_ARM)
    assert snap["drives"] == ["base", "left arm", "right arm"] and snap["arms"]
    assert look(GROUP_LEFT_ARM | GROUP_RIGHT_ARM)["base"] is None
    assert look(None)["drives"] is None
    assert look(GROUP_BASE, now=9.0)["base"] is None  # an old place is no place
