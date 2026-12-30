"""Which camera is where: cameras.yaml.

The file lies next to config.toml and is the same on every computer. It names a USB port or a
serial number per place (head, left_wrist, right_wrist), and the computer that the cameras are
plugged into. The camera program of the operator console, HoMMI and the policy all ask here.

What somebody chooses on the console's page goes into cameras.local.yaml beside it, on the
computer with the cameras, and holds instead of the places in cameras.yaml. That file is not in
git, so a choice never stands in the way of an update.
"""

from __future__ import annotations

import contextlib
import re
import socket
import threading
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

CAMERAS_FILENAME = "cameras.yaml"
LOCAL_FILENAME = "cameras.local.yaml"
PLACES = ("head", "left_wrist", "right_wrist")
KINDS = ("realsense", "zed2")
TURNS = ("0", "90", "180", "270")
COMPRESSION, MOST = 27, 51  # H.264's own scale: 0 loses nothing
USB = Path("/sys/bus/usb/devices")
ZED2_USB_ID = ("2b03", "f780")
_PORT = r"\d+-\d+(?:\.\d+)*"
_asking = threading.Lock()  # three cameras that open at once ask one after the other


class CameraError(RuntimeError):
    """A camera is not where cameras.yaml says it is."""


@dataclass(frozen=True, slots=True)
class Place:
    """One camera as cameras.yaml has it. The serial number wins over the port."""

    name: str
    kind: str
    port: str
    serial: str
    rotate: int = 0  # deg clockwise, until its picture is upright


@dataclass(frozen=True, slots=True)
class Plugged:
    """One camera that is on this computer now."""

    kind: str
    model: str
    port: str
    serial: str
    usb: str  # "3.2"; "" where it is not known

    @property
    def slow(self) -> bool:
        return bool(self.usb) and not self.usb.startswith("3")

    def __str__(self) -> str:
        return " ".join(word for word in (self.port, self.model, self.serial) if word)


@dataclass(frozen=True, slots=True)
class Layout:
    address: str  # of the computer the cameras are plugged into; "" is this one
    places: dict[str, Place]  # without those that have no camera
    head: str = "realsense"  # the kind of the head camera, also while it has no port
    compression: int = COMPRESSION  # of the videos
    local: bool = False  # chosen on the console's page


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be one value")
    return value.strip()


def read(path: Path) -> Layout:
    """cameras.yaml, checked. Without the file no place has a camera."""
    if not path.is_file():
        return Layout("", {})
    shared = _parse(path.read_text(encoding="utf-8"), path)
    address = _text(shared.get("address", ""), f"{path}: address")
    if address and not re.fullmatch(r"[\w.-]+", address):
        raise ValueError(f"{path}: {address!r} is not an address")
    layout = _layout(shared, path, address)
    local = path.with_name(LOCAL_FILENAME)
    if not local.is_file():
        return layout
    chosen = _parse(local.read_text(encoding="utf-8"), local)
    return replace(_layout(chosen, local, address), local=True)


def _parse(text: str, path: Path | str) -> dict[str, Any]:
    try:
        # Everything as text: a serial number with a zero in front is not a number.
        data = yaml.load(text, Loader=yaml.BaseLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"{path} is not valid YAML: {error}") from error
    return data if isinstance(data, dict) else {}


def _layout(data: dict[str, Any], path: Path | str, address: str) -> Layout:
    listed = data.get("cameras")
    if not isinstance(listed, dict) or not all(isinstance(c, dict) for c in listed.values()):
        raise ValueError(f"{path}: `cameras:` must list {', '.join(PLACES)}")
    compression = _text(data.get("compression", ""), f"{path}: compression") or str(COMPRESSION)
    if not compression.isdecimal() or not 1 <= int(compression) <= MOST:
        raise ValueError(f"{path}: compression must be 1 to {MOST}, got {compression!r}")
    places: dict[str, Place] = {}
    for name, one in listed.items():
        if name not in PLACES:
            raise ValueError(f"{path}: {name} is not one of {', '.join(PLACES)}")
        if unknown := set(one) - {"kind", "port", "serial", "rotate"}:
            raise ValueError(f"{path}: {name} has an unknown {', '.join(sorted(unknown))}")
        kind, port, serial = (
            _text(one.get(key, ""), f"{path}: {name}.{key}") for key in ("kind", "port", "serial")
        )
        if kind not in KINDS:
            raise ValueError(f"{path}: {name}.kind must be {' or '.join(KINDS)}, got {kind!r}")
        if kind == "zed2" and name != "head":
            raise ValueError(f"{path}: only the head can be a zed2")
        if port and not re.fullmatch(_PORT, port):
            raise ValueError(f"{path}: {name}.port must look like 4-1 or 2-3.1, got {port!r}")
        if serial and not serial.isalnum():
            raise ValueError(f"{path}: {name}.serial cannot be {serial!r}")
        rotate = _text(one.get("rotate", ""), f"{path}: {name}.rotate") or "0"
        if rotate not in TURNS:
            raise ValueError(f"{path}: {name}.rotate must be {', '.join(TURNS)}, got {rotate!r}")
        if port or serial:
            places[name] = Place(name, kind, port, serial, int(rotate))
    for key in ("port", "serial"):
        used = [value for place in places.values() if (value := getattr(place, key))]
        if twice := {value for value in used if used.count(value) > 1}:
            raise ValueError(f"{path}: two cameras have the {key} {', '.join(sorted(twice))}")
    head = _text(listed.get("head", {}).get("kind", KINDS[0]), "head")
    return Layout(address, places, head, int(compression))


def choice(asked: Any) -> str:
    """The text of cameras.local.yaml for ``{"compression": 27, "cameras": {place: {...}}}``.
    Raises ValueError where it is not a layout."""
    if not isinstance(asked, dict) or not isinstance(asked.get("cameras"), dict):
        raise ValueError("a choice has `compression` and `cameras`")
    data = {"compression": asked.get("compression", COMPRESSION), "cameras": asked["cameras"]}
    try:
        text = yaml.safe_dump(data, sort_keys=False)
    except yaml.YAMLError as error:
        raise ValueError(f"not a choice of cameras: {error}") from error
    _layout(_parse(text, "the choice"), "the choice", "")
    return (
        "# 由操作台的頁面寫入，代替 cameras.yaml 裡的 cameras 和 compression。\n"  # noqa: RUF001
        f"# 不進 git。刪掉這個檔案就回到 cameras.yaml 的設定。\n{text}"
    )


def choose_places(path: Path, asked: Any) -> None:
    """Keeps a choice beside cameras.yaml. None: what cameras.yaml says holds again."""
    local = path.with_name(LOCAL_FILENAME)
    if asked is None:
        local.unlink(missing_ok=True)
        return
    partial = local.with_name(f".{local.name}.partial")
    partial.write_text(choice(asked), encoding="utf-8")
    partial.replace(local)


def load() -> Layout:
    """The file next to the config.toml that is in use."""
    from .loader import find_config_path

    return read(find_config_path().with_name(CAMERAS_FILENAME))


def is_here(address: str) -> bool:
    """Whether an address of cameras.yaml is this computer's own."""
    if not address:
        return True
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.bind((address, 0))
        except OSError:
            return False
    return True


# ---------------------------------------------------------------- what is plugged in


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def usb_port(physical: str, asic_serial: str = "", usb: Path = USB) -> str:
    """The name of a RealSense's port, e.g. 4-1, however the library was built."""
    # .../usb4/4-1/4-1:1.0/video4linux/video0
    if found := re.findall(rf"/({_PORT})(?=[/:])", physical):
        return found[-1]
    # The number in USB's own descriptor is not the serial number that the library uses.
    for device in usb.glob("*-*") if asic_serial else ():
        if ":" not in device.name and _read(device / "serial") == asic_serial:
            return device.name
    return ""


def plugged(usb: Path = USB) -> list[Plugged]:
    """Every camera on this computer that these programs can use."""
    found = []
    for device in sorted(usb.glob("*-*")):
        if (_read(device / "idVendor"), _read(device / "idProduct")) == ZED2_USB_ID:
            fast = _read(device / "speed") not in ("", "1.5", "12", "480")
            found.append(Plugged("zed2", "ZED 2", device.name, "", "3" if fast else "2"))
    try:
        import pyrealsense2 as rs
    except ImportError:
        return found
    info = rs.camera_info
    with _asking:
        for device in rs.context().query_devices():

            def told(what: Any, device: Any = device) -> str:
                return device.get_info(what) if device.supports(what) else ""

            port = usb_port(told(info.physical_port), told(info.asic_serial_number), usb)
            model = told(info.name).replace("Intel ", "").replace("RealSense ", "")
            serial = told(info.serial_number)
            found.append(Plugged("realsense", model, port, serial, told(info.usb_type_descriptor)))
    return sorted(found, key=lambda camera: camera.port)


def choose(place: Place, cameras: Iterable[Plugged]) -> Plugged:
    """The camera of a place. Raises CameraError with what is there instead."""
    cameras = list(cameras)
    here = "; ".join(map(str, cameras)) or "none"
    of_kind = [camera for camera in cameras if camera.kind == place.kind]
    if place.serial and place.kind == "realsense":
        for camera in of_kind:
            if camera.serial == place.serial:
                return camera
        raise CameraError(f"camera {place.serial} is not plugged in (cameras here: {here})")
    for camera in of_kind:
        if camera.port == place.port or not place.port:
            return camera
    raise CameraError(f"no {place.kind} in USB port {place.port} (cameras here: {here})")


def remark(place: Place, camera: Plugged) -> str:
    """What the person should know about a camera that works."""
    if camera.slow:
        return f"port {camera.port} runs at USB {camera.usb}, use a USB 3 port and cable"
    if place.port and camera.port and camera.port != place.port:
        return f"it is in port {camera.port}, cameras.yaml says {place.port}"
    return ""


def serial_of(name: str, layout: Layout | None = None) -> str:
    """The serial number of the RealSense at a place. Raises CameraError where there is none."""
    layout = load() if layout is None else layout
    if (place := layout.places.get(name)) is None:
        raise CameraError(f"{CAMERAS_FILENAME} has no port and no serial for {name}")
    if place.kind != "realsense":
        raise CameraError(f"{CAMERAS_FILENAME} has a {place.kind} at {name}, not a realsense")
    return place.serial or choose(place, plugged()).serial


def rotation(serial: str = "", layout: Layout | None = None) -> int:
    """How cameras.yaml turns the RealSense with this serial number, or without one the ZED 2."""
    layout = load() if layout is None else layout
    for place in layout.places.values():
        with contextlib.suppress(CameraError):
            if place.kind == "zed2" and not serial:
                return place.rotate
            if place.kind == "realsense" and serial and serial_of(place.name, layout) == serial:
                return place.rotate
    return 0


def table(layout: Layout, cameras: list[Plugged]) -> list[str]:
    """What is plugged in and where it belongs, for a person who fills in cameras.yaml."""
    chosen: dict[Plugged, str] = {}
    problems = []
    for name in PLACES:
        if (place := layout.places.get(name)) is None:
            problems.append(f"{name}: no port and no serial in {CAMERAS_FILENAME}, not used")
            continue
        try:
            camera = choose(place, cameras)
        except CameraError as error:
            problems.append(f"{name}: {error}")
            continue
        chosen[camera] = f"{chosen[camera]}, {name}" if camera in chosen else name
        if told := remark(place, camera):
            problems.append(f"{name}: {told}")
    rows = [("port", "camera", "serial", "USB", "place")]
    rows += [(c.port or "?", c.model, c.serial or "-", c.usb, chosen.get(c, "-")) for c in cameras]
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    lines = [
        "  ".join(word.ljust(w) for word, w in zip(row, [*widths, 0], strict=True)).rstrip()
        for row in rows
    ]
    if not cameras:
        lines = ["no camera is plugged into this computer"]
    if layout.local:
        problems.append(f"places: as chosen on the console's page ({LOCAL_FILENAME})")
    return lines + problems
