"""Makes the folder in which the lab's own commands meet pretended devices.

    <folder>/lab.toml            what the pretended lab is like
    <folder>/controller/         the controller computer: this repository, its own config.toml
    <folder>/thor/               the robot computer
    <folder>/mocap_ws/install/   the OptiTrack driver's workspace, with its parameter file

Both computers' folders hold links to the repository and copies of what a rehearsal may change.
`source env.sh` in either puts the pretended library, `ros2`, `ssh` and `sudo` first in line.
"""

from __future__ import annotations

import fcntl
import os
import re
import shutil
import socket
import struct
import sys
from pathlib import Path

import numpy as np

from .driver import MOTIVE, PARAMETER_FILE, PARAMETERS, marker_frames
from .lab import CAMERA_PORTS, LAB_ENV, LAB_FILE, LOWEST_DOMAIN, TASKS, load, set_faults

REPOSITORY = Path(__file__).resolve().parents[4]
FAKES = Path(__file__).resolve().parent / "fakes"
# What a rehearsal may write or change is copied; the rest is the repository's.
COPIED = ("config.toml", "console.toml", "contact_data.toml", "network.yaml", "cameras.yaml")
CAMERAS = ("111111111111", "222222222222", "013333333333")  # serial numbers: head and wrists
LEFT_OUT = ("logs", ".git", "uv.lock", ".venv", "pyproject.toml")
ROBOT_DOMAIN, MOTIVE_DOMAIN = 87, 88  # residual_rl.py rehearse has 77
TYPED = ("G7_DDS_INTERFACE", "G7_DDS_PEERS", "G7_CONTROL_MODE")  # the files decide, as in the lab
PATIENCE_S = 0.4  # instead of the 50 ms after which the real programs hold the arms


def network_card() -> tuple[str, str]:
    """The first card with an IPv4 address that is not the loopback."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        for _, name in socket.if_nameindex():
            try:
                raw = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))
            except OSError:
                continue
            if name != "lo":
                return name, socket.inet_ntoa(raw[20:24])
    raise SystemExit("no network card with an address: DDS between two programs needs one")


def replace(text: str, section: str, key: str, value: str) -> str:
    """One value of a TOML file, the comments around it left alone."""
    pattern = rf"(^\[{re.escape(section)}\]\n(?:(?!^\[).*\n)*?^{re.escape(key)}\s*=\s*)([^#\n]*)"
    changed, count = re.subn(pattern, lambda m: m[1] + value + " ", text, count=1, flags=re.M)
    if count != 1:
        raise ValueError(f"[{section}] {key} not found")
    return changed


def _cameras_yaml(address: str) -> str:
    """Two that are found by their port, and one by its serial number."""
    return f"""address: {address}
cameras:
  head: {{kind: realsense, port: {CAMERA_PORTS[0]}}}
  left_wrist: {{kind: realsense, port: {CAMERA_PORTS[1]}}}
  right_wrist: {{kind: realsense, serial: {CAMERAS[2]}}}
"""


def _computer(folder: Path, config: str, console: str, card: str, address: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for entry in REPOSITORY.iterdir():
        target = folder / entry.name
        if entry.name in LEFT_OUT or entry.name.startswith(".") or entry.name in COPIED:
            continue
        if not target.exists():
            target.symlink_to(entry)
    for name in COPIED:
        (folder / name).unlink(missing_ok=True)  # never through a link into the repository
        shutil.copy(REPOSITORY / name, folder / name)
    (folder / "config.toml").write_text(config)
    (folder / "console.toml").write_text(console)
    (folder / "network.yaml").write_text(f"interfaces:\n  both: {card}\n")
    (folder / "cameras.yaml").write_text(_cameras_yaml(address))
    venv = folder / ".venv"
    if not venv.exists():
        venv.symlink_to(Path(sys.prefix))


def _lab_toml(task: str, held_by: str, seed: int, serials: list[str]) -> str:
    rng = np.random.default_rng(seed)
    errors = {arm: np.round(rng.uniform(-1.5, 1.5, 7), 2).tolist() for arm in ("left", "right")}
    tilt = np.round(rng.uniform(-1.0, 1.0, 2), 1).tolist()
    return f"""# The pretended lab. The robot reads this when it starts, the others too.
seed = {seed}

[robot]
left_zero_error = {errors["left"]}   # deg, true minus reported, until config.toml is corrected
right_zero_error = {errors["right"]}
base_tilt = {tilt}   # deg, roll and pitch: what a spirit level would show

[parts]
task = "{task}"      # {", ".join(TASKS)}
held_by = "{held_by}"   # what holds the {TASKS[task]["fixed"]}: left, or fixture

[mocap]
hz = 90.0            # per rigid body, as measured in the lab
latency = 0.012      # s
noise_mm = 0.05
noise_deg = 0.02

[cameras]
serials = {serials}
"""


def _parameters(bodies: list[str]) -> str:
    listed = "".join(f'      {i}:\n        name: "{b}"\n' for i, b in enumerate(bodies, 1))
    return (
        "mocap_optitrack_driver_node:\n  ros__parameters:\n"
        '    connection_type: "Unicast"\n    server_address: "127.0.0.1"\n'
        '    local_address: "127.0.0.1"\n    pub_PoseStamped_topics: true\n'
        f"    rigid_bodies:\n{listed}"
    )


def make(folder: Path, task: str = "bolt", held_by: str = "left", seed: int = 1) -> None:
    import tomllib

    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    card, address = network_card()
    config = (REPOSITORY / "config.toml").read_text()
    config = config.replace("# domain_id = 0\n", f"domain_id = {ROBOT_DOMAIN}\n", 1)
    config = replace(config, "dds", "peers", f'["{address}"]')
    config = replace(config, "optitrack", "domain_id", str(MOTIVE_DOMAIN))
    config = replace(config, "optitrack", "interface", f'"{card}"')
    # The view of the arms only copies them; a graphics card may be missing.
    config = replace(replace(config, "mujoco", "hz", "100.0"), "mujoco", "fps", "5.0")
    # Robot, cameras and controllers share one computer here, which is not always in time.
    for section, key in (
        ("hardware", "cmd_timeout"),
        ("lowlevel", "wbclowcmd_timeout"),
        ("lowlevel", "lowstate_timeout"),
    ):
        config = replace(config, section, key, str(PATIENCE_S))
    if tomllib.loads(config)["dds"]["domain_id"] < LOWEST_DOMAIN:
        raise SystemExit("config.toml does not take the rehearsal's DDS domain")

    ws = folder / "mocap_ws" / "install"
    console = (REPOSITORY / "console.toml").read_text()
    console = replace(console, "mocap", "setup", f'["{ws / "setup.bash"}"]')
    console = replace(console, "mocap", "end_others", "false")  # it may be the real one
    console = replace(console, "robot", "ssh", '"pretended-thor"')
    console = replace(console, "robot", "directory", f'"{folder / "thor"}"')

    # Three films at full rate take a computer of their own.
    console = replace(console, "cameras", "fps", "10")

    (folder / LAB_FILE).write_text(_lab_toml(task, held_by, seed, list(CAMERAS)))
    (folder / "zeros.json").unlink(missing_ok=True)
    set_faults(folder, {})
    for computer in ("controller", "thor"):
        _computer(folder / computer, config, console, card, address)
    if task != "bolt":  # what the person measures on the parts
        ahead = -1e3 * float(marker_frames(load(folder))[TASKS[task]["moving"]][2, 3])
        settings = (REPOSITORY / f"contact_{task}.toml").read_text()
        settings = replace(settings, "insertion", "origin_to_face", f"{ahead:.0f}.0")
        settings = replace(settings, "insertion", "depth", str(TASKS[task]["depth"]))
        measured = folder / "controller" / f"contact_{task}.toml"
        measured.unlink(missing_ok=True)
        measured.write_text(settings)
    parameters = folder / PARAMETERS / PARAMETER_FILE
    parameters.parent.mkdir(parents=True, exist_ok=True)
    kind = TASKS[task]
    parameters.write_text(_parameters([*MOTIVE, kind["fixed"], kind["moving"]]))
    tools = f'export {LAB_ENV}="{folder}"\nexport PATH="{FAKES / "bin"}:$PATH"\n'
    (ws / "setup.bash").write_text(f'{tools}export REHEARSAL_PYTHON="{sys.executable}"\n')
    (folder / "env.sh").write_text(
        f"# source this in <folder>/controller or <folder>/thor\n{tools}"
        f'export REHEARSAL_PYTHON="{sys.executable}"\n'
        f'export PYTHONPATH="{FAKES}"\nunset {" ".join(TYPED)}\n'
    )


def environment(folder: Path) -> dict[str, str]:
    """env.sh, for a program started from Python."""
    env = {k: v for k, v in os.environ.items() if k not in TYPED}
    return env | {
        LAB_ENV: str(folder.resolve()),
        "PATH": f"{FAKES / 'bin'}{os.pathsep}{env.get('PATH', '')}",
        "REHEARSAL_PYTHON": sys.executable,
        "PYTHONPATH": str(FAKES),
    }
