"""cameras.yaml: which camera is where, and what is told when it is not there."""

import sys
import types
from pathlib import Path

import pytest

from g7_openarm_config import cameras
from g7_openarm_config.cameras import CameraError, Place, Plugged
from g7_openarm_config.loader import ConfigError, load_config_file

ROOT = Path(__file__).parents[3]
THOR = "/sys/devices/platform/bus@0/a808400000.pcie/pci0001:00/0001:00:00.0/0001:01:00.0"
HEAD = Plugged("realsense", "D435I", "4-1", "349622071134", "3.2")
WRIST = Plugged("realsense", "D435I", "2-3.1", "0135", "2.1")
ZED = Plugged("zed2", "ZED 2", "2-1", "", "3")


def layout(folder, text):
    (folder / "cameras.yaml").write_text(text)
    return cameras.read(folder / "cameras.yaml")


def test_the_file_of_the_repository_can_be_read():
    found = cameras.read(ROOT / "cameras.yaml")
    assert found.address and found.places["head"].port
    assert "camera_serial" not in (ROOT / "config.toml").read_text()  # there is one truth


def test_a_place_has_a_port_or_a_serial_number_or_no_camera(tmp_path):
    found = layout(
        tmp_path,
        "address: 192.168.0.102 # Thor\ncameras:\n"
        "  head: {kind: zed2, port: 2-1, rotate: 180}\n"
        "  left_wrist:\n    kind: realsense\n    port:\n    serial: 01350724\n"  # not a number
        "  right_wrist: {kind: realsense, port: '', serial: ''}\n",
    )
    assert found.address == "192.168.0.102" and found.head == "zed2"
    assert found.places == {
        "head": Place("head", "zed2", "2-1", "", 180),
        "left_wrist": Place("left_wrist", "realsense", "", "01350724"),
    }
    assert cameras.read(tmp_path / "none.yaml") == cameras.Layout("", {})
    assert found.compression == cameras.COMPRESSION
    assert layout(tmp_path, "compression: 21\ncameras: {}").compression == 21


def test_what_the_page_has_chosen_holds_instead_and_is_not_in_git(tmp_path):
    shared = "address: 192.168.0.102\ncameras: {head: {kind: realsense, port: 4-1, rotate: 180}}"
    before = layout(tmp_path, shared)
    path = tmp_path / "cameras.yaml"
    asked = {"cameras": {"left_wrist": {"kind": "realsense", "serial": "0135", "rotate": 90}}}
    cameras.choose_places(path, asked)
    found = cameras.read(path)
    assert found.local and found.address == "192.168.0.102" and path.read_text() == shared
    assert found.places == {"left_wrist": Place("left_wrist", "realsense", "", "0135", 90)}
    assert f"/{cameras.LOCAL_FILENAME}" in (ROOT / ".gitignore").read_text().split("\n")
    for wrong in (
        {},
        {"cameras": {"head": {"kind": "webcam"}}},
        {"cameras": {"head": {"port": {}}}},
    ):
        with pytest.raises(ValueError):
            cameras.choose_places(path, wrong)
    assert cameras.read(path) == found
    cameras.choose_places(path, None)
    cameras.choose_places(path, None)
    assert cameras.read(path) == before


@pytest.mark.parametrize(
    "text",
    [
        "",
        "cameras: 3",
        "cameras: {head: 4-1}",
        "cameras: {nose: {kind: realsense}}",
        "cameras: {head: {kind: webcam}}",
        "cameras: {left_wrist: {kind: zed2, port: 1-1}}",
        "cameras: {head: {kind: realsense, port: usb4}}",
        "cameras: {head: {kind: realsense, port: [4-1]}}",
        "cameras: {head: {kind: realsense, ports: 4-1}}",
        "cameras: {head: {kind: realsense, port: 4-1, rotate: 45}}",
        "compression: 0\ncameras: {}",
        "compression: fine\ncameras: {}",
        "cameras: {head: {kind: realsense, serial: a/b}}",
        "address: a b\ncameras: {head: {kind: realsense}}",
        "cameras: {head: {kind: realsense, port: 4-1}, left_wrist: {kind: realsense, port: 4-1}}",
        "a: [",
    ],
)
def test_a_file_that_makes_no_sense_is_told(tmp_path, text):
    with pytest.raises(ValueError, match=r"cameras\.yaml"):
        layout(tmp_path, text)


def test_the_kind_of_head_camera_reaches_hommi(tmp_path):
    (tmp_path / "config.toml").write_text("[hommi]\nhz = 20.0\n")
    load_config_file.cache_clear()
    assert "head_camera" not in load_config_file(tmp_path / "config.toml")["hommi"]
    layout(tmp_path, "cameras: {head: {kind: zed2}}")
    load_config_file.cache_clear()
    assert load_config_file(tmp_path / "config.toml")["hommi"]["head_camera"] == "zed2"
    (tmp_path / "cameras.yaml").write_text("cameras: 1")
    load_config_file.cache_clear()
    with pytest.raises(ConfigError, match=r"cameras\.yaml"):
        load_config_file(tmp_path / "config.toml")
    load_config_file.cache_clear()


def test_a_camera_is_found_by_its_port_or_wherever_it_is():
    here = [HEAD, WRIST, ZED]
    assert cameras.choose(Place("head", "realsense", "4-1", ""), here) is HEAD
    moved = Place("head", "realsense", "2-3.1", HEAD.serial)
    assert cameras.choose(moved, here) is HEAD
    assert cameras.remark(moved, HEAD) == "it is in port 4-1, cameras.yaml says 2-3.1"
    assert "USB 2.1" in cameras.remark(Place("left_wrist", "realsense", "2-3.1", ""), WRIST)
    assert cameras.remark(Place("head", "realsense", "4-1", ""), HEAD) == ""
    assert cameras.choose(Place("head", "zed2", "2-1", ""), here) is ZED
    # Another camera in its port is not taken for it.
    with pytest.raises(CameraError, match=r"999 is not .*4-1 D435I 349622071134"):
        cameras.choose(Place("head", "realsense", "4-1", "999"), here)
    with pytest.raises(CameraError, match=r"no realsense in USB port 2-1 .*ZED 2"):
        cameras.choose(Place("head", "realsense", "2-1", ""), here)
    with pytest.raises(CameraError, match="cameras here: none"):
        cameras.choose(Place("head", "realsense", "2-1", ""), [])


def usb(folder, port, **files):
    (folder / port).mkdir(parents=True)
    for name, text in files.items():
        (folder / port / name).write_text(text + "\n")


def test_the_port_is_what_usb_calls_it(tmp_path):
    video = "4-1:1.0/video4linux/video0"
    assert cameras.usb_port(f"{THOR}/usb4/4-1/{video}") == "4-1"
    assert cameras.usb_port("/sys/devices/x/usb2/2-3/2-3.1/2-3.1:1.0/video4linux/video2") == "2-3.1"
    # Built another way, the library has no such path. USB knows the camera by another number.
    usb(tmp_path, "2-1", serial="254343060105")
    usb(tmp_path, "2-1:1.0")
    assert cameras.usb_port("2-1-7", "254343060105", tmp_path) == "2-1"
    assert cameras.usb_port("", "", tmp_path) == ""


def pretend_library(monkeypatch, devices):
    names = ("name", "serial_number", "physical_port", "asic_serial_number", "usb_type_descriptor")

    class Device:
        def __init__(self, *values):
            self.values = dict(zip(names, values, strict=True))

        def supports(self, what):
            return self.values[what] is not None

        def get_info(self, what):
            return self.values[what]

    library = types.ModuleType("pyrealsense2")
    library.camera_info = types.SimpleNamespace(**{name: name for name in names})
    library.context = lambda: types.SimpleNamespace(
        query_devices=lambda: [Device(*values) for values in devices]
    )
    monkeypatch.setitem(sys.modules, "pyrealsense2", library)


def test_what_is_plugged_in_is_listed_with_its_place(tmp_path, monkeypatch):
    pretend_library(
        monkeypatch,
        [
            (
                "Intel RealSense D435I",
                HEAD.serial,
                f"{THOR}/usb4/4-1/4-1:1.0/video4linux/video0",
                "254343060105",
                "3.2",
            )
        ],
    )
    usb(tmp_path, "2-1", idVendor="2b03", idProduct="f780", speed="5000")
    usb(tmp_path, "1-4", idVendor="2639", idProduct="0301", speed="12")
    found = cameras.plugged(tmp_path)
    assert found == [ZED, HEAD]
    places = {
        "head": Place("head", "realsense", "4-1", ""),
        "left_wrist": Place("left_wrist", "realsense", "2-1", ""),
    }
    lines = cameras.table(cameras.Layout("", places), found)
    assert lines[2].split() == ["4-1", "D435I", HEAD.serial, "3.2", "head"]
    assert lines[3].startswith("left_wrist: no realsense in USB port 2-1")
    assert lines[4].startswith("right_wrist: no port and no serial")
    assert cameras.table(cameras.Layout("", {}), [])[0] == "no camera is plugged into this computer"


def test_who_opens_a_camera_by_its_serial_number_is_told_what_is_missing(monkeypatch):
    monkeypatch.setattr(cameras, "plugged", lambda: [HEAD])
    places = {
        "head": Place("head", "realsense", "4-1", "", 180),
        "left_wrist": Place("left_wrist", "realsense", "", "77", 90),
    }
    found = cameras.Layout("", places)
    assert cameras.rotation(HEAD.serial, found) == 180 and cameras.rotation("77", found) == 90
    assert cameras.rotation("88", found) == 0 and cameras.rotation(layout=found) == 0
    assert cameras.serial_of("head", found) == HEAD.serial
    assert cameras.serial_of("left_wrist", found) == "77"
    with pytest.raises(CameraError, match="right_wrist"):
        cameras.serial_of("right_wrist", found)


def test_an_address_is_this_computers_or_not():
    assert cameras.is_here("") and cameras.is_here("127.0.0.1")
    assert not cameras.is_here("203.0.113.9")
