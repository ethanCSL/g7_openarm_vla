"""Is everything ready for today? Run it first thing in the lab, on both computers.

    uv run scripts/lab_check.py                 on the controller, with nothing running
    uv run scripts/lab_check.py thor            on Thor
    uv run scripts/lab_check.py live            on the controller, with Thor, the OptiTrack
                                                driver and the Quest running
    uv run scripts/lab_check.py bodies --add    write missing rigid bodies into the driver's file

It only looks. Nothing is sent to the arms, and only `bodies --add` changes a file. What is
wrong comes with what to do about it. `--parts hole peg` names other parts than bolt and nut.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from g7_openarm_config.cameras import (
    CAMERAS_FILENAME,
    PLACES,
    CameraError,
    Layout,
    choose,
    is_here,
    plugged,
    read,
    remark,
)

GOOD, UNSURE, BAD = "ok", "?", "NO"
QUEST_PORT, PAGE_PORT = 5006, 8765
FREE_GB = 30.0  # three cameras and the streams take about 25 MB a minute
OLD_DAYS = 1.0  # markers get knocked: a calibration older than this deserves a look
LIVE_S, DISCOVERY_S = 5.0, 2.0
LEAST_HZ = {"state": 90.0, "mocap": 60.0, "quest": 30.0}
LATE_MS = 100.0
DRIVER = "mocap_optitrack_driver"
MODELS = Path("~/g7_openarm_isaac")  # where scripts/residual_rl.py looks for the robot
ROBOT_MODEL = "g7_isaac_import/model/urdf/g7_openarm_isaac.urdf"
USB = Path("/sys/bus/usb/devices")
XSENS, XSENS_ADAPTER = "2639", ("0403", "d38")  # their own number, and their FTDI converters
SIOCGIFADDR = 0x8915  # linux/sockios.h


@dataclass(frozen=True)
class Found:
    level: str
    what: str
    fix: str = ""


Check = Callable[[], Iterator[Found]]


def ran(*command: str, seconds: float = 10.0) -> tuple[int, str]:
    """Exit code and output; 127 when there is no such program, 124 when it took too long."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=seconds)
    except FileNotFoundError:
        return 127, f"{command[0]}: not found"
    except subprocess.TimeoutExpired:
        return 124, f"{command[0]}: no answer within {seconds:.0f} s"
    return done.returncode, (done.stdout + done.stderr).rstrip()  # git's lines begin with a space


# --------------------------------------------------------------- both computers


def repository(root: Path) -> Iterator[Found]:
    code, commit = ran("git", "-C", str(root), "log", "-1", "--format=%h %cd %s", "--date=short")
    if code:
        yield Found(UNSURE, "this folder is not a git repository: compare the versions by hand")
    else:
        yield Found(GOOD, f"commit {commit}  <- must be the same on both computers")
        changed = ran("git", "-C", str(root), "status", "--porcelain", "-uno")[1].splitlines()
        # After a calibration config.toml is changed on purpose.
        others = [line[3:] for line in changed if line[3:] != "config.toml"]
        if others:
            yield Found(UNSURE, f"changed and not committed: {', '.join(others)}")
    if not any((root / "third_party" / "unitree_sdk2_python").glob("*")):
        fix = "git submodule update --init --recursive"
        yield Found(BAD, "the submodule third_party/unitree_sdk2_python is empty", fix)


def settings(config: dict[str, Any]) -> Iterator[Found]:
    """What both computers must agree on, as one short number to compare by eye."""
    shared = {k: config[k] for k in ("general", "hardware", "dds")}
    digest = hashlib.sha256(json.dumps(shared, sort_keys=True).encode()).hexdigest()[:6]
    yield Found(GOOD, f"config.toml: {digest}  <- must be the same on both computers")
    general = config["general"]
    if general["control_mode"] != "arm-only" or general["head_enabled"]:
        yield Found(
            UNSURE,
            f"control_mode {general['control_mode']}, head_enabled {general['head_enabled']}",
            'the plan of the first day is control_mode = "arm-only", head_enabled = false',
        )


def addresses() -> dict[str, str]:
    """IPv4 address -> network card, of the cards that are up."""
    code, text = ran("ip", "-br", "-4", "addr")
    if code:
        return _first_addresses()
    out = {}
    for line in text.splitlines():
        card, _, *found = line.split()
        out |= {address.split("/")[0]: card for address in found if card != "lo"}
    return out


def _first_addresses() -> dict[str, str]:
    """Without the `ip` command: only the first address of every card."""
    out = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        for _, card in socket.if_nameindex():
            try:
                told = fcntl.ioctl(s, SIOCGIFADDR, struct.pack("256s", card.encode()[:15]))
            except OSError:
                continue
            if card != "lo":
                out[socket.inet_ntoa(told[20:24])] = card
    return out


def unreachable(address: str, fix: str) -> Found | None:
    """What is wrong with another computer, None when it answers."""
    code, _ = ran("ping", "-c", "1", "-W", "1", address, seconds=4)
    if code == 127:
        return Found(UNSURE, f"{address}: no ping here to try it with", "apt install iputils-ping")
    return Found(BAD, f"{address} does not answer", fix) if code else None


def network(config: dict[str, Any], env: dict[str, str] | None = None) -> Iterator[Found]:
    from g7_openarm_config.config import INTERFACE_ENV
    from g7_openarm_config.network import NETWORK_FILENAME, card_here

    env, mine = dict(os.environ) if env is None else env, addresses()
    peers = [p for p in config["dds"].get("peers", []) if p]
    typed = env.get(INTERFACE_ENV, "")
    card = typed or card_here(Path(NETWORK_FILENAME)) or ""
    source = INTERFACE_ENV if typed else NETWORK_FILENAME
    names = ", ".join(f"{c} {a}" for a, c in mine.items()) or "none has an address"
    here = [a for a in peers if a in mine]
    right = mine[here[0]] if here else "<card>"
    correct = f"unset {INTERFACE_ENV}" if typed else f"write {right} into {source}"
    if not card:
        yield Found(
            BAD, f"{source} names no card of this computer ({names})", f"plug it in, or {correct}"
        )
    elif card not in mine.values():
        yield Found(BAD, f"{card} of {source} has no address here ({names})", "plug the cable in")
    elif here and mine[here[0]] != card:
        yield Found(BAD, f"{source} says {card}, but the robot's network is on {right}", correct)
    else:
        yield Found(GOOD, f"network card {card} (from {source})")
    if not peers:
        yield Found(UNSURE, "[dds] peers is empty: multicast, which this switch drops at times")
        return
    if not here:
        yield Found(
            BAD,
            f"none of [dds] peers {peers} is this computer ({names})",
            "correct [dds] peers in config.toml, on both computers",
        )
    for peer in peers:
        if peer in mine:
            continue
        yield unreachable(peer, "other computer on? cable? right address?") or Found(
            GOOD, f"{peer} answers"
        )


def disk(folder: Path) -> Iterator[Found]:
    folder = next(p for p in (folder, *folder.parents) if p.exists())
    free = shutil.disk_usage(folder).free / 1e9
    if free < FREE_GB:
        yield Found(BAD, f"{free:.0f} GB free", f"make room for the recordings: {FREE_GB:.0f} GB")
    else:
        yield Found(GOOD, f"{free:.0f} GB free")


# ---------------------------------------------------------------- the controller


def rigid_bodies(text: str) -> list[str]:
    """The names under rigid_bodies: in the driver's parameter file."""
    _, found, rest = text.partition("rigid_bodies:")
    names = re.findall(r"^\s+name:\s*[\"']?([^\"'#\n]+?)[\"']?\s*(?:#.*)?$", rest, re.M)
    return names if found else []


def with_bodies(text: str, names: list[str]) -> str:
    """The parameter file with more rigid bodies at the end of its list."""
    entry = re.compile(r"^(\s+)(\d+):[^\n]*\n(\s+)name:[^\n]*(?:\n|$)", re.M)
    start = text.index("rigid_bodies:")
    entries = list(entry.finditer(text, start))
    if not entries:
        raise ValueError("rigid_bodies: has no entry to copy the layout from")
    last = entries[-1]
    outer, inner, number = last[1], last[3], max(int(m[2]) for m in entries)
    more = "".join(
        f'{outer}{number + i}:\n{inner}name: "{name}"\n' for i, name in enumerate(names, 1)
    )
    head = text[: last.end()]
    return head + ("" if head.endswith("\n") else "\n") + more + text[last.end() :]


def parameter_files(mocap: dict[str, Any]) -> tuple[list[Path], list[Path]]:
    """The driver's yaml files with a rigid_bodies: list: installed ones, sources."""
    workspaces = {
        Path(os.path.expanduser(p)).parents[1]
        for p in mocap["setup"]
        if Path(p).name.startswith("setup.") and Path(p).parent.name == "install"
    }
    installed, sources = [], []
    for ws in workspaces:
        share = ws / "install" / DRIVER / "share" / DRIVER
        installed += [p for p in share.glob("**/*.yaml") if "rigid_bodies:" in p.read_text()]
        sources += [
            p
            for p in (ws / "src").glob(f"**/{DRIVER}/config/*.yaml")
            if "rigid_bodies:" in p.read_text()
        ]
    return installed, sources


def driver(mocap: dict[str, Any], need: list[str]) -> Iterator[Found]:
    for file in mocap["setup"]:
        if not Path(os.path.expanduser(file)).exists():
            yield Found(BAD, f"{file} is not there", "correct [mocap] setup in console.toml")
            return
    installed, _ = parameter_files(mocap)
    if not installed:
        yield Found(UNSURE, "no parameter file with rigid_bodies: found, look at it yourself")
        return
    for path in installed:
        text = path.read_text()
        listed = rigid_bodies(text)
        if missing := [name for name in need if name not in listed]:
            yield Found(
                BAD,
                f"the driver will not publish {', '.join(missing)} (it lists {', '.join(listed)})",
                "uv run scripts/lab_check.py bodies --add",
            )
        else:
            yield Found(GOOD, f"the driver publishes {', '.join(listed)}")
        local = re.search(r"^\s*local_address:\s*[\"']?([\d.]+)", text, re.M)
        server = re.search(r"^\s*server_address:\s*[\"']?([\d.]+)", text, re.M)
        if local and local[1] not in addresses() | {"127.0.0.1": "lo"}:
            yield Found(
                BAD,
                f"local_address {local[1]} in {path.name} is not this computer",
                f"one of {', '.join(addresses()) or 'none'}; then colcon build",
            )
        if server and (
            wrong := unreachable(
                server[1], "the Motive computer: on, on this network, its firewall off?"
            )
        ):
            yield wrong


def bodies(mocap: dict[str, Any], need: list[str], add: bool) -> Iterator[Found]:
    """Writes to the sources and to what is installed, so no build is needed."""
    installed, sources = parameter_files(mocap)
    if not installed + sources:
        yield Found(BAD, "no parameter file with rigid_bodies: found", "[mocap] in console.toml")
    done = set()
    for path in [*sources, *installed]:
        if path.resolve() in done:  # colcon build --symlink-install
            continue
        done.add(path.resolve())
        text = path.read_text()
        missing = [name for name in need if name not in rigid_bodies(text)]
        if not missing:
            yield Found(GOOD, f"{path}: {', '.join(rigid_bodies(text))}")
        elif not add:
            yield Found(BAD, f"{path} lacks {', '.join(missing)}", "again with --add")
        else:
            shutil.copy2(path, path.with_suffix(".yaml.before"))
            path.resolve().write_text(with_bodies(text, missing))
            yield Found(GOOD, f"{path}: added {', '.join(missing)}; restart the driver")


def cameras(layout: Layout, robot: dict[str, Any], elsewhere: str = "Thor") -> Iterator[Found]:
    """Those of cameras.yaml, where they are plugged into this computer; else whether the
    program on the other one answers."""
    if not is_here(layout.address):
        yield from _remote_cameras(layout, robot, elsewhere)
        return
    try:
        import pyrealsense2  # noqa: F401
    except ImportError as e:
        yield Found(BAD, f"the RealSense library does not work: {e}", "uv sync --all-packages")
        return
    here = plugged()
    for name in PLACES:
        place = layout.places.get(name)
        if place is None:
            fix = "if there is one, write its USB port into cameras.yaml"
            yield Found(UNSURE, f"no {name} camera in cameras.yaml", fix)
            continue
        try:
            camera = choose(place, here)
        except CameraError as e:
            yield Found(BAD, f"{name}: {e}", "its cable, or its port in cameras.yaml")
            continue
        told = remark(place, camera)
        level = BAD if camera.slow else UNSURE if told else GOOD
        yield Found(level, f"{name} camera {camera}, USB {camera.usb}" + (told and f": {told}"))
    yield from videos()


def _remote_cameras(layout: Layout, robot: dict[str, Any], elsewhere: str) -> Iterator[Found]:
    from g7_openarm_monitor.task import remote_cameras

    line = remote_cameras.Line(layout.address, remote_cameras.PORT)
    try:
        waiting = json.loads(line.get("/waiting"))
        lines = json.loads(line.get("/plugged"))
    except (OSError, remote_cameras.Refused):
        what = f"the camera program on {elsewhere} ({layout.address}) does not run"
        if robot["ssh"]:
            yield Found(GOOD, f"{what}: the page starts it")
        else:
            fix = f"on {elsewhere}: uv run scripts/task_monitor.py cameras"
            yield Found(UNSURE, what, fix)
        return
    yield Found(
        GOOD, f"the camera program on {elsewhere} runs; it sees\n      " + "\n      ".join(lines)
    )
    if waiting:
        fix = "the console copies them; or: uv run scripts/task_monitor.py cameras --fetch"
        yield Found(UNSURE, f"the videos of {len(waiting)} trials are still there", fix)


def videos() -> Iterator[Found]:
    from g7_openarm_monitor.task.video import packer

    if (what := packer()) == "mp4v":
        yield Found(
            UNSURE, "nothing here packs H.264: videos become MPEG-4", "sudo apt install ffmpeg"
        )
    else:
        yield Found(GOOD, f"videos are packed as H.264 by {what.split()[0]}")


def ports() -> Iterator[Found]:
    for kind, port, who in (
        (socket.SOCK_DGRAM, QUEST_PORT, "the Quest's hands arrive there"),
        (socket.SOCK_STREAM, PAGE_PORT, "the console's page"),
    ):
        with socket.socket(socket.AF_INET, kind) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, int(kind == socket.SOCK_STREAM))
            try:
                s.bind(("0.0.0.0", port))
            except OSError:
                yield Found(
                    BAD,
                    f"port {port} is taken ({who})",
                    f"another console? ss -lntup | grep {port}",
                )
                continue
        yield Found(GOOD, f"port {port} is free ({who})")


def screen(env: dict[str, str] | None = None) -> Iterator[Found]:
    env = dict(os.environ) if env is None else env
    if not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        yield Found(
            BAD, "no screen here: the view of the arms cannot open", "work at the computer itself"
        )


def thor_login(robot: dict[str, Any]) -> Iterator[Found]:
    if not robot["ssh"]:
        yield Found(GOOD, "Thor's program is started on Thor ([robot] ssh is empty)")
        return
    ssh = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", robot["ssh"])
    code, text = ran(*ssh, "sudo -n true", seconds=15)
    if code:
        yield Found(
            BAD,
            f"cannot start programs on {robot['ssh']}: {text.splitlines()[-1] if text else code}",
            'ssh and sudo must work there without a password; or ssh = "" in console.toml',
        )
    else:
        yield Found(GOOD, f"{robot['ssh']} can be started from the page")


def calibration(files: dict[str, Path], now: float | None = None) -> Iterator[Found]:
    now = time.time() if now is None else now
    for what, path in files.items():
        if not path.exists():
            yield Found(UNSURE, f"no {what} yet ({path})", "the first-day steps say how")
            continue
        days = (now - path.stat().st_mtime) / 86400
        level = UNSURE if days > OLD_DAYS else GOOD
        fix = "check it, or make a new one if a marker was touched" if level != GOOD else ""
        yield Found(level, f"{what} is {days:.1f} days old", fix)


def residual_model(folder: Path = MODELS) -> Iterator[Found]:
    """Not in the repository, and without it the residual correction does not start."""
    path = folder.expanduser() / ROBOT_MODEL
    if path.exists():
        yield Found(GOOD, f"the robot's model is in {folder}")
        return
    fix = f"only for the residual correction: unpack g7_isaac_import.zip into {folder}"
    yield Found(UNSURE, f"no robot model in {folder}", fix)


# -------------------------------------------------------------------------- Thor


def can(*names: str, missing: str = BAD) -> Iterator[Found]:
    for name in names:
        code, _ = ran("ip", "-br", "link", "show", name)
        if code:
            yield Found(
                missing, f"no CAN interface {name}", "the USB-CAN adapter's cable and udev rule"
            )
        else:
            yield Found(GOOD, f"CAN interface {name}")


def driving(base_can: str, drives: bool, usb: Path = USB) -> Iterator[Found]:
    """What only the base needs. ``drives``: Thor is set to drive it."""
    yield from can(base_can, missing=BAD if drives else UNSURE)
    for device in usb.glob("*"):
        vendor, product, maker = (
            file.read_text().strip().lower() if (file := device / name).exists() else ""
            for name in ("idVendor", "idProduct", "manufacturer")
        )
        if vendor == XSENS or "xsens" in maker or (vendor, product[:3]) == XSENS_ADAPTER:
            yield Found(GOOD, "an Xsens device on USB, probably the IMU")
            return
    fix = "plug it into Thor's USB; `uv run g7-imu-probe` tries it without moving anything"
    yield Found(UNSURE, "no Xsens IMU seen on USB: the base does not start without it", fix)


def may_sudo() -> Iterator[Found]:
    if ran("sudo", "-n", "true")[0]:
        yield Found(UNSURE, "sudo asks for a password: real_robot.py will ask for it at the start")
    else:
        yield Found(GOOD, "sudo without a password")


# -------------------------------------------------------------------------- live


def quest_rate(seconds: float = 2.0) -> float | None:
    """Packets a second from the Quest, None when another program listens already."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.bind(("0.0.0.0", QUEST_PORT))
        except OSError:
            return None
        s.settimeout(0.2)
        count, until = 0, time.monotonic() + seconds
        while time.monotonic() < until:
            try:
                s.recv(4096)
                count += 1
            except TimeoutError:
                continue
        return count / seconds


def judge_streams(rec: Any, status: dict[str, str], need: list[str]) -> Iterator[Found]:
    """``rec``: some seconds of everything; ``status``: what is wrong with each stream now."""
    import numpy as np

    def rate(t: np.ndarray) -> float:
        return (len(t) - 1) / max(t[-1] - t[0], 1e-3) if len(t) > 1 else 0.0

    if status.get("state") or rec.state is None:
        yield Found(
            BAD,
            "nothing from the arms (rt/lowstate)",
            "real_robot.py on Thor running? same [dds] peers and domain? scripts/dds_link_check.py",
        )
    else:
        hz = rate(rec.state.t)
        fix = "" if hz >= LEAST_HZ["state"] else "scripts/dds_link_check.py shows the gaps"
        yield Found(BAD if fix else GOOD, f"arms: {hz:.0f} Hz", fix)
    for name in need:
        problem = status.get(name, "nothing arrives")
        if problem == "nothing arrives":
            yield Found(
                BAD,
                f"{name}: nothing arrives",
                "driver running? listed (lab_check.py bodies)? same name in Motive, streaming on?",
            )
        elif problem:
            yield Found(
                BAD, f"{name}: {problem}", "markers hidden or moved? body ticked in Motive?"
            )
        else:
            hz = rate(rec.mocap[name].t)
            low = hz < LEAST_HZ["mocap"]
            fix = "Motive's camera rate, and the network between" if low else ""
            yield Found(BAD if low else GOOD, f"{name}: {hz:.0f} Hz, tracked", fix)
    for name in sorted(set(status) - {"state", "cmd", *need}):
        if not status[name]:
            yield Found(GOOD, f"{name}: also there, and recorded with the rest")


def live(need: list[str], arms_file: Path) -> Iterator[Found]:
    from g7_openarm_contact import config as contact_config
    from g7_openarm_optitrack.config import OptiTrackConfig

    from .task.sources import ROLES, Streams

    opti = OptiTrackConfig.load()
    streams = Streams(opti, contact_config.load())
    try:
        until = time.monotonic() + DISCOVERY_S
        while time.monotonic() < until:
            streams.look()
            time.sleep(0.2)
        streams.start()
        time.sleep(LIVE_S)
        status = streams.status()
        rec = streams.stop({"trial": "live"})
    finally:
        streams.close()
    yield from judge_streams(rec, status, [*ROLES, *need])
    if arms_file.exists() and rec.state is not None and all(not status.get(r) for r in ROLES):
        yield from _apart(rec, arms_file)
    rate = quest_rate()
    if rate is None:
        yield Found(UNSURE, "another program listens to the Quest: not counted")
    elif rate < LEAST_HZ["quest"]:
        yield Found(
            BAD,
            f"Quest: {rate:.0f} packets a second",
            f"its app must send to this computer ({', '.join(addresses())}), UDP {QUEST_PORT}",
        )
    else:
        yield Found(GOOD, f"Quest: {rate:.0f} packets a second")


def _apart(rec: Any, arms_file: Path) -> Iterator[Found]:
    """OptiTrack's hands against the joint angles', with the calibration in use."""
    import numpy as np

    from g7_openarm_optitrack import se3
    from g7_openarm_optitrack.calibration import Calibration
    from g7_openarm_optitrack.kinematics import TcpKinematics

    cal, kin = Calibration.load(arms_file), TcpKinematics()
    base = se3.from_pose(np.median(rec.mocap["base"].pose, axis=0))
    for i, arm in enumerate(("left", "right")):
        q = np.median(rec.state.data["q"][:, 7 * i : 7 * i + 7], axis=0)
        by_joints = kin.tcp(arm, cal.model_q(arm, q)[None])[0]
        seen = se3.from_pose(np.median(rec.mocap[arm].pose, axis=0))
        by_mocap = se3.inv(base @ cal.base_link_in_base_marker) @ seen
        by_mocap = by_mocap @ se3.inv(cal.marker_in_tcp[arm])
        mm = float(np.linalg.norm(by_joints[:3, 3] - by_mocap[:3, 3])) * 1e3
        yield Found(
            GOOD if mm < 5 else BAD,
            f"{arm} hand: OptiTrack and joint angles are {mm:.1f} mm apart",
            "" if mm < 5 else "a marker was moved or a zero changed: calibrate again",
        )


# ----------------------------------------------------------------------- program


def report(checks: dict[str, Iterator[Found]]) -> int:
    """Prints what every check finds. Returns how many things are wrong."""
    wrong = unsure = 0
    for name, check in checks.items():
        print(f"\n{name}")
        try:
            found = list(check)
        except Exception as e:  # one check that fails must not hide the others
            found = [Found(UNSURE, f"could not be checked: {type(e).__name__}: {e}")]
        for one in found:
            print(f"  {one.level:>2}  {one.what}" + (f"\n      -> {one.fix}" if one.fix else ""))
            wrong += one.level == BAD
            unsure += one.level == UNSURE
    print(f"\n{wrong} to fix, {unsure} to look at" if wrong or unsure else "\nready")
    return wrong


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "where", nargs="?", choices=("controller", "thor", "live", "bodies"), default="controller"
    )
    parser.add_argument("--parts", nargs="*", default=["bolt", "nut"], help="default: bolt nut")
    parser.add_argument("--add", action="store_true", help="with `bodies`: write them down")
    args = parser.parse_args(argv)

    root = Path.cwd()
    if not (root / "config.toml").exists():
        raise SystemExit("run this in the repository's folder, where config.toml is")
    config = tomllib.loads((root / "config.toml").read_text())
    console = tomllib.loads((root / "console.toml").read_text())
    layout = read(root / CAMERAS_FILENAME)
    opti = config["optitrack"]
    need = [opti[f"{role}_body"] for role in ("base", "left", "right")] + args.parts
    logs = root / "logs"
    arms_file = logs / "optitrack" / "calibration.json"
    parts = f"{args.parts[-1]}.json" if args.parts[-1:] not in ([], ["nut"]) else "thread.json"
    checks: dict[str, Iterator[Found]]
    if args.where == "live":
        checks = {"streams": live(args.parts, arms_file)}
    elif args.where == "bodies":
        checks = {"rigid bodies of the driver": bodies(console["mocap"], need, args.add)}
    else:
        checks = {
            "version": repository(root),
            "settings": settings(config),
            "network": network(config),
            "disk": disk(logs),
        }
        if args.where == "thor":
            hardware = config["hardware"]
            mode = os.environ.get("G7_CONTROL_MODE") or config["general"]["control_mode"]
            drives = not mode.endswith("arm-only")
            checks |= {
                "motors": can(hardware["left_arm_can"], hardware["right_arm_can"]),
                "driving the base": driving(hardware["base_can"], drives),
                "cameras": cameras(layout, console["robot"], "the console's computer"),
                "sudo": may_sudo(),
            }
        else:
            checks |= {
                "OptiTrack driver": driver(console["mocap"], need),
                "cameras": cameras(layout, console["robot"]),
                "ports": ports(),
                "screen": screen(),
                "Thor from the page": thor_login(console["robot"]),
                "calibrations": calibration(
                    {
                        "arm calibration": arms_file,
                        f"calibration of {' and '.join(args.parts)}": logs / "contact" / parts,
                    }
                ),
                "residual correction": residual_model(),
            }
    return 1 if report(checks) else 0


if __name__ == "__main__":
    sys.exit(main())
