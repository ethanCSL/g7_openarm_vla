"""The check on arrival: what it says about files, networks and streams that are wrong.
Other programs (ping, ip, ssh) are pretended."""

import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from g7_openarm_config.cameras import Layout, Place, Plugged
from g7_openarm_monitor import arrival
from g7_openarm_monitor.arrival import BAD, GOOD, UNSURE, Found
from g7_openarm_monitor.task import demo
from g7_openarm_optitrack.config import OptiTrackConfig

# As in the driver's repository, with the comments and quotes people leave.
DRIVER_YAML = """/mocap_optitrack_driver_node:
  ros__parameters:
    connection_type: "Unicast"
    server_address: "192.168.1.10"
    local_address: "192.168.1.20"
    rigid_bodies:
      1:
        name: "base"
      2:
        name: left   # the gripper
"""


def levels(found):
    return [f.level for f in found]


@pytest.fixture
def computer(monkeypatch):
    """A computer with one card on the robot's network; ``there``: who answers a ping."""
    there = {"192.168.0.101", "192.168.1.10"}
    monkeypatch.setattr(
        arrival, "addresses", lambda: {"192.168.0.102": "eno1", "192.168.1.20": "enp5s0"}
    )
    monkeypatch.setattr(
        arrival,
        "unreachable",
        lambda address, fix: None if address in there else Found(BAD, f"{address}: no answer", fix),
    )
    return there


def test_a_computer_without_ip_or_ping(monkeypatch):
    monkeypatch.setattr(arrival, "ran", lambda *command, seconds=0: (127, "ip: not found"))
    for address, card in arrival.addresses().items():
        assert address.count(".") == 3 and card in [name for _, name in socket.if_nameindex()]
    assert arrival.unreachable("192.168.0.101", "").level == UNSURE


def test_network_is_right_and_every_way_it_can_be_wrong(computer, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("g7_openarm_config.network.present", lambda: ["lo", "eno1", "enp5s0"])
    config = {"dds": {"peers": ["192.168.0.101", "192.168.0.102"]}}
    assert levels(arrival.network(config, {"G7_DDS_INTERFACE": "eno1"})) == [GOOD, GOOD]

    nothing = next(arrival.network(config, {}))
    assert (nothing.level, nothing.fix) == (BAD, "plug it in, or write eno1 into network.yaml")
    cards = "interfaces:\n  other: enx1\n  this: {}\n"
    (tmp_path / "network.yaml").write_text(cards.format("eno1"))
    assert levels(arrival.network(config, {})) == [GOOD, GOOD]
    (tmp_path / "network.yaml").write_text(cards.format("enp5s0"))
    wrong = next(arrival.network(config, {}))
    assert (wrong.level, wrong.fix) == (BAD, "write eno1 into network.yaml")
    wrong = next(arrival.network(config, {"G7_DDS_INTERFACE": "enp5s0"}))
    assert (wrong.level, wrong.fix) == (BAD, "unset G7_DDS_INTERFACE")
    assert next(arrival.network(config, {"G7_DDS_INTERFACE": "wlan0"})).level == BAD

    computer.clear()
    assert levels(arrival.network(config, {"G7_DDS_INTERFACE": "eno1"})) == [GOOD, BAD]
    elsewhere = {"dds": {"peers": ["10.0.0.1"]}}
    assert BAD in levels(arrival.network(elsewhere, {"G7_DDS_INTERFACE": "eno1"}))


def test_same_settings_same_number():
    config = {
        "general": {"control_mode": "arm-only", "head_enabled": False},
        "hardware": {"left_arm_offset": [0.0]},
        "dds": {"peers": []},
        "vr": {"start_from_hands": True},
    }
    one = list(arrival.settings(config))
    assert levels(one) == [GOOD]
    assert list(arrival.settings(config | {"vr": {}})) == one  # not shared with Thor
    other = list(arrival.settings(config | {"hardware": {"left_arm_offset": [0.1]}}))
    assert other[0].what != one[0].what
    head = config | {"general": {"control_mode": "arm-only", "head_enabled": True}}
    assert levels(arrival.settings(head)) == [GOOD, UNSURE]


def test_rigid_bodies_are_read_and_added():
    assert arrival.rigid_bodies(DRIVER_YAML) == ["base", "left"]
    assert arrival.rigid_bodies("connection_type: x\n") == []
    more = arrival.with_bodies(DRIVER_YAML, ["bolt", "nut"])
    assert arrival.rigid_bodies(more) == ["base", "left", "bolt", "nut"]
    assert more.startswith(DRIVER_YAML)
    assert '      4:\n        name: "nut"\n' in more
    # Something after the list, and no line end at the end of the file.
    behind = DRIVER_YAML.rstrip("\n").replace("    rigid_bodies:", "    rigid_bodies:", 1)
    assert arrival.rigid_bodies(arrival.with_bodies(behind, ["nut"])) == ["base", "left", "nut"]
    with pytest.raises(ValueError):
        arrival.with_bodies("rigid_bodies:\n", ["nut"])


@pytest.fixture
def workspace(tmp_path):
    """A built ROS workspace of the driver, and console.toml's [mocap] for it."""
    source = tmp_path / "src/x/mocap_optitrack_driver/config/params.yaml"
    share = tmp_path / "install/mocap_optitrack_driver/share/mocap_optitrack_driver"
    for path in (source, share / "config/params.yaml"):
        path.parent.mkdir(parents=True)
        path.write_text(DRIVER_YAML)
    (tmp_path / "install/setup.bash").write_text("")
    return tmp_path, {"setup": [str(tmp_path / "install/setup.bash")]}


def test_bodies_missing_from_the_driver_are_found_and_added(workspace, computer):
    folder, mocap = workspace
    need = ["base", "left", "nut"]
    (found,) = arrival.driver(mocap, need)
    assert found.level == BAD and "nut" in found.what and "bodies --add" in found.fix
    assert levels(arrival.bodies(mocap, need, add=False)) == [BAD, BAD]
    assert levels(arrival.driver(mocap, need)) == [BAD]  # nothing was written
    assert levels(arrival.bodies(mocap, need, add=True)) == [GOOD, GOOD]
    assert levels(arrival.driver(mocap, need)) == [GOOD]
    before = folder / "src/x/mocap_optitrack_driver/config/params.yaml.before"
    assert before.read_text() == DRIVER_YAML


def test_bodies_installed_as_a_link_are_added_once(workspace):
    folder, mocap = workspace
    source = folder / "src/x/mocap_optitrack_driver/config/params.yaml"
    share = "install/mocap_optitrack_driver/share/mocap_optitrack_driver/config/params.yaml"
    installed = folder / share
    installed.unlink()
    installed.symlink_to(source)
    assert levels(arrival.bodies(mocap, ["nut"], add=True)) == [GOOD]
    assert arrival.rigid_bodies(installed.read_text()) == ["base", "left", "nut"]
    assert installed.is_symlink()


def test_the_drivers_addresses(workspace, computer, monkeypatch):
    _, mocap = workspace
    computer.discard("192.168.1.10")
    assert levels(arrival.driver(mocap, ["base"])) == [GOOD, BAD]  # Motive does not answer
    monkeypatch.setattr(arrival, "addresses", lambda: {"192.168.0.102": "eno1"})
    assert levels(arrival.driver(mocap, ["base"])) == [GOOD, BAD, BAD]


def test_a_driver_that_is_not_there(tmp_path):
    assert levels(arrival.driver({"setup": [str(tmp_path / "install/setup.bash")]}, [])) == [BAD]


def test_ports_that_are_taken():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("0.0.0.0", 0))
        with pytest.MonkeyPatch.context() as m:
            m.setattr(arrival, "QUEST_PORT", s.getsockname()[1])
            m.setattr(arrival, "PAGE_PORT", 0)
            assert levels(arrival.ports()) == [BAD, GOOD]
            assert arrival.quest_rate(0.1) is None


def test_calibrations_that_are_missing_or_old(tmp_path):
    file = tmp_path / "calibration.json"
    assert levels(arrival.calibration({"arms": file})) == [UNSURE]
    file.write_text("{}")
    made = file.stat().st_mtime
    assert levels(arrival.calibration({"arms": file}, now=made + 3600)) == [GOOD]
    assert levels(arrival.calibration({"arms": file}, now=made + 3 * 86400)) == [UNSURE]


def test_the_model_for_the_residual_correction(tmp_path):
    (missing,) = arrival.residual_model(tmp_path)
    assert missing.level == UNSURE and "g7_isaac_import.zip" in missing.fix
    path = tmp_path / arrival.ROBOT_MODEL
    path.parent.mkdir(parents=True)
    path.write_text("<robot/>")
    assert levels(arrival.residual_model(tmp_path)) == [GOOD]


def streams(hz_arms=100.0, hz_mocap=120.0):
    def times(hz):
        return np.arange(0.0, 5.0, 1.0 / hz)

    bodies = {name: SimpleNamespace(t=times(hz_mocap)) for name in ("base", "left", "right", "nut")}
    return SimpleNamespace(state=SimpleNamespace(t=times(hz_arms)), mocap=bodies)


def test_what_only_the_base_needs(tmp_path, monkeypatch):
    monkeypatch.setattr(arrival, "ran", lambda *command: (int(command[-1] != "can_base"), ""))
    hub = tmp_path / "1-1"
    hub.mkdir()
    for number, name in (("0403", "idVendor"), ("6001", "idProduct")):
        (hub / name).write_text(number + "\n")
    look = lambda *asked: levels(arrival.driving(*asked, usb=tmp_path))  # noqa: E731
    assert look("can_base", True) == [GOOD, UNSURE]
    assert look("can_other", True) == [BAD, UNSURE]
    assert look("can_other", False) == [UNSURE, UNSURE]  # the arms do without it
    (hub / "idProduct").write_text("d38b\n")
    assert look("can_base", False) == [GOOD, GOOD]


def test_files_that_were_changed_have_their_whole_names(monkeypatch, tmp_path):
    said = {"log": "abc 2026-12-30 x", "status": " M modules/a.py\n M config.toml\nA  b.py"}

    def run(command, **_):
        return SimpleNamespace(returncode=0, stdout=said[command[3]] + "\n", stderr="")

    monkeypatch.setattr(arrival.subprocess, "run", run)
    found = [f.what for f in arrival.repository(tmp_path)]
    assert "changed and not committed: modules/a.py, b.py" in found


HEAD = Plugged("realsense", "D435I", "4-1", "111", "3.2")
PLACES = {
    "head": Place("head", "realsense", "4-1", ""),
    "left_wrist": Place("left_wrist", "realsense", "2-1", ""),
}


def test_cameras_on_this_computer(monkeypatch):
    monkeypatch.setattr(arrival, "videos", lambda: iter([Found(GOOD, "videos")]))
    monkeypatch.setattr(arrival, "plugged", lambda: [HEAD])
    found = list(arrival.cameras(Layout("", PLACES), {"ssh": ""}))
    assert levels(found) == [GOOD, BAD, UNSURE, GOOD]
    assert "4-1 D435I 111" in found[0].what and "USB port 2-1" in found[1].what
    slow = replace(HEAD, port="2-1", usb="2.1")
    monkeypatch.setattr(arrival, "plugged", lambda: [HEAD, slow])
    assert levels(arrival.cameras(Layout("", PLACES), {"ssh": ""})) == [GOOD, BAD, UNSURE, GOOD]


def test_cameras_on_the_other_computer(tmp_path, monkeypatch):
    from g7_openarm_monitor.task import remote_cameras

    # Nothing listens on this one.
    away = Layout("192.0.2.1", PLACES)
    monkeypatch.setattr(remote_cameras, "ANSWER_S", 0.2)
    (told,) = arrival.cameras(away, {"ssh": ""})
    assert told.level == UNSURE and "on Thor: uv run" in told.fix
    (told,) = arrival.cameras(away, {"ssh": "user@thor"})
    assert told.level == GOOD and "the page starts it" in told.what

    (tmp_path / "one").mkdir()
    (tmp_path / "one" / remote_cameras.DONE).write_text("{}")
    service = remote_cameras.Service(None, tmp_path, "127.0.0.1", 0)
    monkeypatch.setattr(remote_cameras, "PORT", service.port)
    monkeypatch.setattr(arrival, "is_here", lambda address: False)
    try:
        found = list(arrival.cameras(Layout("127.0.0.1", PLACES), {"ssh": ""}))
    finally:
        service.close()
    assert levels(found) == [GOOD, UNSURE] and "1 trials" in found[1].what


def test_streams_that_are_missing_slow_or_not_tracked():
    need = ["base", "left", "right", "nut"]
    fine = dict.fromkeys(["state", "cmd", *need], "")
    assert levels(arrival.judge_streams(streams(), fine, need)) == [GOOD] * 5
    assert levels(arrival.judge_streams(streams(hz_arms=60), fine, need))[0] == BAD
    assert levels(arrival.judge_streams(streams(hz_mocap=30), fine, need)) == [GOOD] + [BAD] * 4
    hidden = fine | {"nut": "not tracked for 2.0 s"}
    assert levels(arrival.judge_streams(streams(), hidden, need)) == [GOOD] * 4 + [BAD]
    gone = {k: v for k, v in fine.items() if k != "nut"}
    *_, last = arrival.judge_streams(streams(), gone, need)
    assert last.level == BAD and "nothing arrives" in last.what
    silent = SimpleNamespace(state=None, mocap={})
    nothing = arrival.judge_streams(silent, dict.fromkeys(["state", "cmd"], "x"), need)
    assert levels(nothing) == [BAD] * 5


def test_live_streams_of_a_pretended_robot(tmp_path, monkeypatch):
    """Over loopback, on DDS domains that nothing else uses."""
    root = Path(__file__).parents[3]
    (trial,), _ = demo.recordings(["free"], 3, root / "contact_data.toml", jobs=1)
    trial.save(tmp_path / "source.npz")
    cfg = OptiTrackConfig.load()
    dds = replace(cfg.dds, domain_id=99, interface="lo")
    cfg = replace(cfg, domain_id=100, interface="lo", dds=dds)
    monkeypatch.setattr(OptiTrackConfig, "load", classmethod(lambda cls: cfg))
    monkeypatch.setattr(arrival, "quest_rate", lambda: 72.0)
    fake = Path(__file__).parents[2] / "g7_openarm_contact/tests/fake_dds.py"
    robot = subprocess.Popen([sys.executable, fake, tmp_path / "source.npz", "99", "100", "40"])
    try:
        found = {
            f.what.split(":")[0]: f for f in arrival.live(["object_1", "peg"], tmp_path / "no")
        }
    finally:
        robot.kill()
        robot.wait()
    assert {k: f.level for k, f in found.items()} == {
        **dict.fromkeys(("arms", "base", "left", "right", "object_1", "object_2", "Quest"), GOOD),
        "peg": BAD,
    }


def test_one_check_that_fails_does_not_hide_the_others(capsys):
    def broken():
        yield Found(GOOD, "never printed")
        raise RuntimeError("no such library")

    wrong = arrival.report({"a": broken(), "b": iter([Found(BAD, "cable", "plug it in")])})
    said = capsys.readouterr().out
    assert wrong == 1
    assert "no such library" in said and "-> plug it in" in said and "1 to fix, 1 to look" in said


def test_it_runs_in_the_repository(capsys, monkeypatch):
    monkeypatch.chdir(Path(__file__).parents[3])
    monkeypatch.setattr(arrival, "unreachable", lambda address, fix: Found(BAD, address, fix))
    assert arrival.main([]) in (0, 1)
    said = capsys.readouterr().out
    for title in ("version", "network", "OptiTrack driver", "cameras", "calibrations"):
        assert f"\n{title}\n" in said
