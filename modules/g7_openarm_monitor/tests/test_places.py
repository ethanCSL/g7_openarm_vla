"""Choosing on the page which camera is where: the camera program does it, on this computer or
on another one. The cameras are pretended, and as the real ones can be open only once."""

import json
import queue
import threading
import time
from types import SimpleNamespace

import pytest

from g7_openarm_config import cameras as layout
from g7_openarm_config.cameras import Plugged
from g7_openarm_monitor.task import cameras, console, remote_cameras, settings
from g7_openarm_monitor.task.programs import Programs
from g7_openarm_monitor.task.session import SessionError

HEAD = Plugged("realsense", "D435I", "4-1", "111", "3.2")
LEFT = Plugged("realsense", "D435I", "2-1", "222", "3.2")
RIGHT = Plugged("realsense", "D435I", "2-3", "333", "2.1")
FILE = """# written by hand
address: 127.0.0.1
compression: 24
cameras:
  head: {kind: realsense, port: 4-1, rotate: 180}
  left_wrist: {kind: realsense, port: '', serial: ''}
  right_wrist: {kind: realsense, port: '', serial: '999'}
"""


def wait(for_what, seconds=15.0):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if got := for_what():
            return got
        time.sleep(0.02)
    raise AssertionError("it did not happen in time")


class Rig:
    """The computer with the cameras."""

    def __init__(self, folder, monkeypatch):
        self.plugged, self.open, self.twice = [HEAD, LEFT, RIGHT], {}, []
        self.file, self.shown, self.out = folder / "cameras.yaml", folder / "shown", folder / "out"
        folder.mkdir()
        self.file.write_text(FILE)
        monkeypatch.setattr(layout, "plugged", lambda *_: list(self.plugged))
        monkeypatch.setattr(cameras, "_open", self._open)
        monkeypatch.setattr(cameras, "RETRY_S", 0.2)

    def _open(self, place, size, fps):
        found = layout.choose(place, self.plugged)
        if found.serial in self.open:
            self.twice.append(found.serial)
            raise RuntimeError("Device or resource busy")
        self.open[found.serial] = place.rotate
        camera = cameras.Fake("head", size, fps)
        camera.where = {"port": found.port, "serial": found.serial, "note": ""}
        camera.close = lambda: self.open.pop(found.serial)
        return camera

    def cameras(self, ahead=lambda: 0.0, finished=None):
        placed = cameras.Placed(self.file, (160, 120), 30, ahead)
        more = {"finished": finished} if finished else {}
        return cameras.Cameras(placed.stations(), self.out, self.shown, placed, **more)


@pytest.fixture(params=["here", "on Thor"])
def rig(request, tmp_path, monkeypatch):
    """What the console has in either case: lines to say, and the files that it reads."""
    made = Rig(tmp_path / "thor", monkeypatch)
    lines = queue.Queue()
    if request.param == "here":
        running, service, shown = made.cameras(), None, made.shown
    else:
        service = remote_cameras.Service(made.cameras, made.out, "127.0.0.1", 0, made.shown)
        monkeypatch.setattr(remote_cameras, "LEASE_S", 1.0)
        threading.Thread(target=service.run, daemon=True).start()
        shown = tmp_path / "here"
        running = remote_cameras.Remote("127.0.0.1", tmp_path / "copied", service.port, shown)
    thread = threading.Thread(target=running.run, args=(lines,))
    thread.start()
    made.say, made.served = lines.put, service
    made.status = lambda: cameras.read_status(shown) or {}
    made.setup = lambda: made.status().get("setup") or {}
    made.picture = lambda name: cameras.picture(name, shown) is not None
    wait(lambda: made.status().get("cameras", {}).get("head", {}).get("state") == "ok")
    yield made
    lines.put(None)
    thread.join()
    if service:
        wait(lambda: not made.open)
        service.close()
    else:
        running.close()


def place(serial="", rotate=0, kind="realsense", port=""):
    return {"kind": kind, "port": port, "serial": serial, "rotate": rotate}


def test_the_cameras_without_a_place_are_shown_while_somebody_chooses(rig, monkeypatch):
    before = rig.setup()
    assert before["plugged"] is None and not before["local"] and before["compression"] == 24
    assert set(before["places"]) == {"head", "right_wrist"} and set(rig.open) == {"111"}
    monkeypatch.setattr(cameras, "LOOKING_S", 1.5)
    rig.say("look")
    found = wait(lambda: rig.setup()["plugged"])
    assert [(c["serial"], c["place"], c["usb"]) for c in found] == [
        ("111", "head", "3.2"),
        ("222", None, "3.2"),
        ("333", None, "2.1"),
    ]
    named = wait(lambda: (p := rig.setup()["plugged"]) and all(c["picture"] for c in p) and p)
    assert [c["picture"] for c in named] == ["head", "spare_1", "spare_2"]
    wait(lambda: rig.picture("spare_2") and rig.status()["spares"]["spare_1"]["state"] == "ok")
    wait(lambda: rig.setup()["plugged"] is None)  # nobody asks any more
    wait(lambda: set(rig.open) == {"111"} and not rig.picture("spare_1"))
    assert not rig.twice


def test_a_choice_is_kept_beside_the_file_and_holds_at_once(rig):
    rig.say("look")
    wait(lambda: len(rig.open) == 3)
    asked = {
        "compression": 30,
        "cameras": {"head": place("222", 90), "left_wrist": place("111"), "right_wrist": place()},
    }
    rig.say(f"layout {json.dumps(asked)}")
    wait(lambda: rig.setup()["local"] and rig.open.get("222") == 90)
    wait(lambda: rig.status()["cameras"].get("left_wrist", {}).get("state") == "ok")
    said = rig.setup()
    assert said["compression"] == 30 and not said["error"] and not rig.twice
    assert set(said["places"]) == set(rig.status()["cameras"]) == {"head", "left_wrist"}
    assert rig.file.read_text() == FILE  # it is in git
    assert layout.read(rig.file).places["head"].serial == "222"  # as HoMMI asks for it

    rig.plugged[1] = Plugged("realsense", "D435I", "1-4", "222", "3.2")  # put into another port
    rig.say("look")
    wait(lambda: any(c["port"] == "1-4" and c["place"] == "head" for c in rig.setup()["plugged"]))

    rig.say("layout null")
    wait(lambda: not rig.setup()["local"] and rig.open.get("111") == 180)
    assert not (rig.file.parent / layout.LOCAL_FILENAME).exists()


def test_nothing_changes_while_a_trial_is_filmed(rig):
    rig.say("look")
    wait(lambda: len(rig.open) == 3)
    rig.say("start trial-1")
    wait(lambda: set(rig.open) == {"111"})  # the others are in nobody's way
    rig.say(f"layout {json.dumps({'cameras': {'head': place('222')}})}")
    rig.say("look")
    time.sleep(1.0)
    assert set(rig.open) == {"111"} and not rig.setup()["local"]
    rig.say("stop")
    wait(lambda: (rig.status().get("last") or {}).get("trial") == "trial-1")
    assert not rig.status()["last"]["videos"]["head"]["dropped"]


def test_a_choice_that_makes_no_sense_changes_nothing(rig):
    rig.say(f"layout {json.dumps({'cameras': {'nose': place('1')}})}")
    wait(lambda: "nose" in rig.setup()["error"])
    rig.say("layout {")
    time.sleep(0.3)
    assert not rig.setup()["local"] and set(rig.setup()["places"]) == {"head", "right_wrist"}
    if rig.served:
        line = remote_cameras.Line("127.0.0.1", rig.served.port)
        for said in ("stop", "start x", "look\nstop", ""):
            with pytest.raises(remote_cameras.Refused):
                line.post("/tell", {"who": rig.served._holder, "line": said})
        with pytest.raises(remote_cameras.Refused):
            line.post("/tell", {"who": "somebody", "line": "layout null"})


def test_an_older_program_on_the_other_computer_is_left_alone_until_it_ends(tmp_path, monkeypatch):
    asked = []

    class Old(remote_cameras.Service):
        def ask(self, said, heard):
            asked.append(said)
            return super().ask(said, heard) | {"version": "1"}

    made = Rig(tmp_path / "thor", monkeypatch)
    old = Old(made.cameras, made.out, "127.0.0.1", 0, made.shown)
    far = remote_cameras.Remote("127.0.0.1", tmp_path / "out", old.port, tmp_path / "here")
    lines = queue.Queue()
    thread = threading.Thread(target=far.run, args=(lines,))
    thread.start()
    try:
        wait(lambda: any(said.get("bye") for said in asked))
        time.sleep(0.6)
        assert len(asked) == 2 and old._holder is None
        assert "another version" in cameras.read_status(tmp_path / "here")["problem"]
    finally:
        lines.put(None)
        thread.join(5)
        old.close()
    assert not thread.is_alive()


# ------------------------------------------------------------------- the page


@pytest.fixture
def page(tmp_path, monkeypatch):
    programs = Programs(settings.load(), 98, tmp_path)
    said, running = [], set()
    monkeypatch.setattr(programs, "running", lambda name: name in running)
    monkeypatch.setattr(programs, "start", lambda name, options=None: running.add(name))
    monkeypatch.setattr(programs, "say", lambda name, line: said.append((name, line)))
    made = console.Console(programs.settings, programs, tmp_path, tmp_path / "r.json", tmp_path)
    return SimpleNamespace(console=made, said=said, running=running)


def test_the_page_starts_the_cameras_to_look_and_passes_a_choice_on(page):
    act = page.console.act
    act({"action": "cameras", "what": "look"})
    assert page.running == {"cameras"} and page.said == [("cameras", "look")]
    asked = {"compression": 27, "cameras": {"head": place("111", 180)}}
    act({"action": "cameras", "what": "set", "choice": asked})
    act({"action": "cameras", "what": "reset"})
    (_, line), (_, reset) = page.said[1:]
    assert json.loads(line.removeprefix("layout ")) == asked and reset == "layout null"
    for wrong in (
        None,
        {"cameras": {"head": place("1 2")}},
        {"cameras": {"head": place("1"), "left_wrist": place("1")}},
        {"cameras": {"head": place("1", 45)}},
        {"cameras": {"head": place("1")}, "compression": 99},
        {"cameras": {"left_wrist": place(kind="zed2", port="1-1")}},
    ):
        with pytest.raises(SessionError, match="不能用"):
            act({"action": "cameras", "what": "set", "choice": wrong})
    with pytest.raises(SessionError):
        act({"action": "cameras", "what": "x"})
    page.console.session.phase = "recording"
    for what in ("look", "set", "reset"):
        with pytest.raises(SessionError, match="收資料"):
            act({"action": "cameras", "what": what, "choice": asked})
    assert len(page.said) == 3
