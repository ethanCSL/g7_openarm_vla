"""Choosing rigid bodies on the page: the driver's file, Motive's list, the driver again.
Motive and the driver are pretended (fake_motive.py)."""

import base64
import http.client
import json
import os
import re
import signal
import struct
import subprocess
import sys
import time
import zlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import fake_motive
import pytest

from g7_openarm_contact import config
from g7_openarm_monitor import driver_file
from g7_openarm_monitor.task import bodies, console, motive, programs, server, settings
from g7_openarm_monitor.task.session import SessionError
from g7_openarm_monitor.task.sources import LiveSource
from g7_openarm_optitrack.config import OptiTrackConfig

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
OPTI_DOMAIN = 92  # nothing else uses it
ROLES = {"base": "base_link", "left": "openarm_left", "right": "openarm_right"}


def wait(until, seconds=20.0):
    end = time.monotonic() + seconds
    while not (value := until()):
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)
    return value


# ----------------------------------------------------------------------- file


def test_the_list_is_changed_and_nothing_else():
    text = fake_motive.FILE.format(port=1510)
    assert driver_file.with_only(text, driver_file.rigid_bodies(text)) == text
    names = ["base_link", "openarm_left", "openarm_right", "nut", "big box"]
    changed = driver_file.with_only(text, names)
    assert driver_file.rigid_bodies(changed) == names
    assert changed.startswith(text[: text.index("      4:")])
    assert driver_file.rigid_bodies(driver_file.with_only(changed, ["nut"])) == ["nut"]
    behind = text + "    other: 3\n"
    assert driver_file.without_bodies(behind, ["bolt"]).endswith('"openarm_right"\n    other: 3\n')
    assert driver_file.with_only(text.rstrip(), names) == changed
    with pytest.raises(ValueError):
        driver_file.with_only(text, [])


@pytest.mark.parametrize("name", ["bolt", "M16_nut", "big box", "_x", "a" * 64])
def test_names_that_the_driver_can_send(name):
    assert not bodies.why_not(name)


@pytest.mark.parametrize(
    "name", ["", " x", "x ", "2nd", "my-box", "a.b", "螺栓", 'x"\n', "a\tb", "a" * 65, None, 3]
)
def test_names_that_would_stop_the_driver_are_refused(name):
    assert bodies.why_not(name)


# --------------------------------------------------------------------- Motive


@pytest.mark.parametrize("version", [(2, 10), (3, 0), (3, 1), (4, 0), (4, 1), (4, 2), (4, 5)])
def test_motives_list_is_read_as_its_own_client_reads_it(version):
    names = ["base_link", "openarm_left", "螺栓", "big box"]
    model = fake_motive.model_of(names, version)
    assert motive.rigid_bodies(model, version) == names
    # OptiTrack's own client is not in the repository.
    client = pytest.importorskip("g7_openarm_natnet.sdk.NatNetClient").NatNetClient()
    unpack = client._NatNetClient__unpack_data_descriptions
    _, theirs = unpack(model, len(model), *version)
    assert [body.sz_name.decode() for body in theirs.rigid_body_list] == names


def test_the_labs_motive_leaves_out_the_sizes():
    model = zlib.decompress(base64.b64decode(fake_motive.REAL_MODEL))
    there = ["base_link", "box", "openarm_left", "openarm_right"]
    assert motive.rigid_bodies(model, (4, 5)) == there
    motives = fake_motive.Motive(there, version=(4, 5), packs=(4, 0))
    try:
        assert motive.ask("127.0.0.1", motives.port, "127.0.0.1") == there
    finally:
        motives.close()
    for cut in (3, 60, 200, 700):
        with pytest.raises((ValueError, struct.error)):
            motive.rigid_bodies(model[:cut], (4, 5))


def test_motive_is_asked_again_when_a_question_gets_lost():
    there = fake_motive.Motive(["base_link", "nut"], deaf=1)
    try:
        assert motive.ask("127.0.0.1", there.port, "127.0.0.1") == ["base_link", "nut"]
        assert there.heard == [0, 0, 4]  # no more than it takes
    finally:
        there.close()


def test_no_list_says_why():
    there = fake_motive.Motive([], deaf=99)
    try:
        with pytest.raises(motive.MotiveError, match="沒有回應"):
            motive.ask("127.0.0.1", there.port, seconds=0.3)
    finally:
        there.close()
    with pytest.raises(motive.MotiveError, match="不是這台電腦"):
        motive.ask("127.0.0.1", 1510, "192.0.2.1", seconds=0.3)
    with pytest.raises(ValueError):
        motive.rigid_bodies(fake_motive.model_of(["nut"])[:60], (4, 1))


# ------------------------------------------------------------------- together


class Lab:
    """A built workspace with a pretended driver, a pretended Motive, and the console."""

    def __init__(self, folder, monkeypatch, live):
        self.live = live
        self.motive = fake_motive.Motive([*ROLES.values(), "bolt", "nut", "my-box"])
        made = fake_motive.Workspace(folder, self.motive)
        self.source, self.installed, self.ros2 = made.source, made.installed, made.ros2
        asked = settings.load(ROOT / "console.toml")
        asked = replace(asked, mocap=replace(asked.mocap, setup=(str(made.setup),)))
        self.elsewhere = {}
        # Never a driver that really runs on this computer.
        find = programs._elsewhere
        monkeypatch.setattr(
            programs,
            "_elsewhere",
            lambda own: {
                kind: mine
                for kind, found in find(own).items()
                if (mine := {pid: x for pid, x in found.items() if pid in self.elsewhere})
            },
        )
        self.programs = programs.Programs(asked, OPTI_DOMAIN, folder / "logs")
        real = self.programs.command
        waits = [sys.executable, "-c", "import sys; sys.stdin.read()"]
        monkeypatch.setattr(
            self.programs, "command", lambda n, o: waits if n == "recorder" else real(n, o)
        )
        self.bodies = bodies.Bodies(self.programs, ROLES, live.forget)
        self.console = console.Console(
            asked, self.programs, folder / "rec", folder / "r.json", bodies=self.bodies
        )

    def other_terminal(self, *command):
        driver = [str(self.ros2), "launch", "mocap_optitrack_driver", "optitrack2.launch.py"]
        env = self.programs._env("mocap", {})
        other = subprocess.Popen(command or driver, env=env, start_new_session=True)
        self.elsewhere[other.pid] = other
        return other

    def act(self, what, **more):
        self.console.act({"action": "bodies", "what": what} | more)

    def state(self):
        return self.bodies.state()

    def heard(self):
        """The other bodies that arrive, as the monitor sees them."""
        objects = self.live.objects()
        self.bodies.step(idle=True)
        rows = self.live.window(self.live.now(), 0.5).mocap
        assert set(rows) - {"base", "left", "right"} <= set(objects)
        return objects if set(objects) <= set(rows) else None

    def close(self):
        self.console.close()
        for other in self.elsewhere.values():
            other.kill()
            other.wait()
        self.live.forget(self.motive.bodies)
        self.motive.close()


@pytest.fixture(scope="module")
def live():
    opti = OptiTrackConfig.load()
    dds = replace(opti.dds, domain_id=OPTI_DOMAIN - 1, interface="lo")
    opti = replace(opti, domain_id=OPTI_DOMAIN, interface="lo", dds=dds)
    with pytest.MonkeyPatch.context() as robot:
        # Without the robot's topics: a process has one domain for them, and other tests need it.
        robot.setattr("g7_openarm_utils.ChannelFactoryInitialize", lambda *_: None)
        robot.setattr("g7_openarm_utils.build_sub", lambda *_: SimpleNamespace(Close=lambda: None))
        source = LiveSource(opti, config.load(ROOT / "contact_data.toml"))
    yield source
    source.close()


@pytest.fixture
def lab(tmp_path, monkeypatch, live):
    made = Lab(tmp_path, monkeypatch, live)
    yield made
    made.close()


def test_a_body_is_added_and_removed_while_the_page_runs_the_driver(lab):
    lab.programs.start("mocap")
    wait(lambda: lab.heard() == ["bolt"])
    lab.act("look")
    state = wait(lambda: (s := lab.state())["motive"] and s)
    assert state["listed"] == [*ROLES.values(), "bolt"]
    assert "nut" in state["motive"] and list(state["refused"]) == ["my-box"]

    before = lab.installed.read_text()
    lab.act("set", names=[*ROLES.values(), "bolt", "nut", "lid"])
    with pytest.raises(SessionError, match="重啟"):
        lab.act("set", names=[*ROLES.values()])
    wait(lambda: lab.heard() == ["bolt", "nut"])
    state = lab.state()
    assert not state["busy"] and not state["behind"] and not state["problem"]
    assert state["unknown"] == ["lid"]  # the driver says that Motive does not have it
    assert lab.source.read_text() == lab.installed.read_text() != before
    assert lab.installed.with_suffix(".yaml.before").read_text() == before

    lab.programs.start("recorder")
    began = lab.programs.since("recorder")
    lab.act("set", names=[*ROLES.values(), "nut"])
    wait(lambda: lab.heard() == ["nut"])
    # It would miss the bolt in every trial.
    wait(lambda: (lab.programs.since("recorder") or 0) > began and not lab.state()["busy"])
    lab.act("set", names=[*ROLES.values(), "nut", "bolt"])  # and it can come back
    wait(lambda: sorted(lab.heard() or []) == ["bolt", "nut"])


def test_a_driver_of_another_terminal_goes_on_until_the_page_takes_it_over(lab):
    other = lab.other_terminal()
    wait(lambda: lab.heard() == ["bolt"])
    assert wait(lambda: lab.programs.outside("mocap"))
    assert not lab.state()["behind"]
    lab.act("set", names=[*ROLES.values(), "nut"])
    state = lab.state()
    assert state["behind"] and not state["busy"] and other.poll() is None
    assert lab.heard() == ["bolt"]  # still sent, so still watched
    lab.act("restart")
    wait(lambda: lab.heard() == ["nut"])
    assert other.wait(5) == 0 and lab.programs.running("mocap")
    state = lab.state()
    assert not state["behind"] and not state["problem"]


def test_a_driver_that_is_stopped_in_its_terminal_reads_the_file_next_time(lab):
    other = lab.other_terminal()
    wait(lambda: lab.heard() == ["bolt"])
    wait(lambda: lab.programs.outside("mocap"))
    lab.act("set", names=[*ROLES.values(), "nut"])
    other.send_signal(signal.SIGINT)
    other.wait(5)
    wait(lambda: lab.live.objects() == [] or lab.bodies.step(idle=True))
    lab.programs.start("mocap")
    wait(lambda: lab.heard() == ["nut"])


def test_a_driver_that_does_not_let_go_is_told(lab, monkeypatch):
    monkeypatch.setattr(programs, "LET_GO_S", 0.5)
    lab.other_terminal()
    wait(lambda: lab.programs.outside("mocap"))
    with monkeypatch.context() as deaf:
        deaf.setattr(programs.os, "kill", lambda *_: None)
        lab.act("restart")
        wait(lambda: not lab.state()["busy"])
    assert "Ctrl+C" in lab.state()["problem"] and lab.programs.outside("mocap")


def test_a_driver_that_is_left_over_ends_when_the_console_starts(lab):
    lab.programs.end_leftover_mocap()
    assert lab.programs.state()["mocap"]["other"] is None  # none runs
    other = lab.other_terminal()
    wait(lambda: lab.heard() == ["bolt"])
    lab.programs.end_leftover_mocap()
    assert other.wait(5) == 0
    state = lab.programs.state()["mocap"]
    assert state["state"] == "off" and state["other"]["state"] == "ended"
    assert abs(state["other"]["since"] - time.time()) < 30
    lab.programs.start("mocap")
    assert lab.programs.state()["mocap"]["other"] is None


def test_a_driver_that_something_records_with_goes_on(lab, tmp_path):
    other = lab.other_terminal()
    wait(lambda: lab.heard() == ["bolt"])
    script = tmp_path / "task_monitor.py"
    script.write_text("import sys; print(flush=True); sys.stdin.read()")
    recorder = subprocess.Popen(
        [sys.executable, script, "record"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    recorder.stdout.readline()
    lab.elsewhere[recorder.pid] = recorder
    lab.programs.end_leftover_mocap()
    kept = lab.programs.state()["mocap"]
    assert kept["state"] == "outside" and other.poll() is None
    assert kept["other"]["state"] == "kept" and kept["other"]["users"] == ["錄檔程式"]
    lab.console.act({"action": "stop", "program": "mocap"})  # the person knows better
    assert other.wait(5) == 0
    wait(lambda: lab.programs.state()["mocap"] == {"state": "off", "other": None})


def test_the_setting_leaves_a_driver_alone(lab):
    other = lab.other_terminal()
    asked = lab.programs.settings
    lab.programs.settings = replace(asked, mocap=replace(asked.mocap, end_others=False))
    lab.programs.end_leftover_mocap()
    state = lab.programs.state()["mocap"]
    assert state["state"] == "outside" and state["other"] is None and other.poll() is None


def test_a_driver_that_ignores_ctrl_c_is_asked_more_firmly(lab, monkeypatch):
    monkeypatch.setattr(programs, "LET_GO_S", 1.0)
    script = "import signal, time; signal.signal(2, signal.SIG_IGN); time.sleep(60)"
    other = lab.other_terminal(sys.executable, "-c", script, "launch", "mocap_optitrack_driver")
    time.sleep(0.5)
    lab.programs.end_leftover_mocap()
    assert other.wait(1) == -signal.SIGTERM
    assert lab.programs.state()["mocap"]["other"]["state"] == "ended"


# ------------------------------------------------------ the end of the console


@pytest.fixture
def page(tmp_path):
    """The real console as a program of its own, with the pretended driver running."""
    there = fake_motive.Motive([*ROLES.values(), "bolt"])
    made = fake_motive.Workspace(tmp_path, there)
    for name in ("config.toml", "contact_data.toml", "console.toml", "scripts", "modules"):
        (tmp_path / name).symlink_to(ROOT / name)
    env = dict(os.environ, OMP_NUM_THREADS="1", G7_PRETENDED_DRIVER=str(tmp_path))
    env["G7_PRETENDED_QUIT_S"] = "2"
    domains = (str(OPTI_DOMAIN - 1), str(OPTI_DOMAIN))
    run = [sys.executable, "-u", HERE / "run_live.py", *domains, "console", "--port", "0"]
    command = [made.ros2, "launch", "mocap_optitrack_driver", "optitrack2.launch.py"]
    left = subprocess.Popen(
        command, env=env | {"ROS_DOMAIN_ID": domains[1]}, start_new_session=True
    )
    console = subprocess.Popen(
        run, cwd=tmp_path, stdout=subprocess.PIPE, text=True, env=env, start_new_session=True
    )
    lines = iter(console.stdout.readline, "")
    port, key = next(m.groups() for x in lines if (m := re.search(r":(\d+)/#key=(\S+)", x)))
    assert left.wait(20) == 0  # nobody at this page could have stopped it

    def do(**asked):
        line = http.client.HTTPConnection("127.0.0.1", int(port), timeout=10)
        line.request("POST", "/do", json.dumps(asked), {server.KEY_HEADER: key})
        assert line.getresponse().status == 200

    def drivers():
        return [
            int(p.name)
            for p in Path("/proc").glob("[0-9]*")
            if str(made.ros2) in (words := programs._words(int(p.name))) and "launch" in words
        ]

    do(action="start", program="mocap")
    wait(drivers)
    yield SimpleNamespace(process=console, do=do, drivers=drivers)
    for pid in drivers():
        os.kill(pid, signal.SIGKILL)
    console.kill()
    console.wait()
    console.stdout.close()
    there.close()


def test_the_driver_ends_with_a_console_that_is_killed(page):
    time.sleep(1.0)  # it handles signals by now
    page.process.kill()
    wait(lambda: not page.drivers(), 10)


@pytest.mark.parametrize("again", [signal.SIGINT, signal.SIGHUP])
def test_asked_twice_to_end_the_console_still_stops_everything(page, again):
    page.do(action="start", program="arms")
    time.sleep(1.0)
    page.process.send_signal(signal.SIGINT)
    for _ in range(3):
        time.sleep(0.2)
        page.process.send_signal(again)
    assert page.process.wait(40) == 0
    assert not page.drivers()


def test_what_the_page_may_not_ask_for(lab):
    names = [*ROLES.values(), "bolt"]
    before = lab.installed.read_text()
    for wrong in (
        names[1:],  # the base
        names,  # as it is
        [*names, "2nd"],
        [*names, 'x"\n  evil: 1'],
        [*names, "a b", "a_b"],
        [*names, *(f"n{i}" for i in range(100))],
        "nut",
        None,
    ):
        with pytest.raises(SessionError):
            lab.act("set", names=wrong)
    for wrong in ("x", ""):
        with pytest.raises(SessionError):
            lab.act(wrong)
    with pytest.raises(programs.ProgramError):
        lab.act("restart")  # none runs
    lab.console.session.phase = "recording"
    with pytest.raises(SessionError, match="收資料"):
        lab.act("set", names=[*names, "nut"])
    lab.console.session.phase = "idle"
    assert lab.installed.read_text() == before

    lab.act("set", names=[*names, "nut"])  # no driver runs: kept for when it does
    state = lab.state()
    assert state["listed"][-1] == "nut" and not state["busy"] and not state["behind"]


def test_without_the_drivers_file_the_page_says_so(tmp_path):
    asked = settings.load(ROOT / "console.toml")
    asked = replace(asked, mocap=replace(asked.mocap, setup=(str(tmp_path / "setup.bash"),)))
    page = bodies.Bodies(programs.Programs(asked, 98, tmp_path), ROLES)
    assert page.state()["listed"] is None
    with pytest.raises(programs.ProgramError, match=r"console\.toml"):
        page.act("look", {})
