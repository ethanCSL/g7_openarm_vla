"""`task_monitor.py live` or `console` on loopback domains nothing else uses. Tests only.

``python run_live.py robot_domain optitrack_domain live|console|record [arguments]``

`console` starts the recorder on the same domains, cameras with test pictures, and a
stand-in for the arms' controller, so none of it can reach a robot. Its OptiTrack driver is the
one of fake_motive.Workspace in the folder $G7_PRETENDED_DRIVER; it sees no other.
"""

import os
import sys
from dataclasses import replace
from pathlib import Path

from g7_openarm_monitor.task import cli, programs, settings
from g7_openarm_monitor.task.programs import Programs
from g7_openarm_optitrack.config import OptiTrackConfig

robot, opti = int(sys.argv[1]), int(sys.argv[2])
assert robot >= 50 and opti >= 50, "not a domain a robot could be on"
cfg = OptiTrackConfig.load()
cfg = replace(
    cfg, domain_id=opti, interface="lo", dds=replace(cfg.dds, domain_id=robot, interface="lo")
)
OptiTrackConfig.load = classmethod(lambda cls: cfg)
load = settings.load


find = programs._elsewhere
folder = os.environ.get("G7_PRETENDED_DRIVER")


def pretended(*args):
    """console.toml names the real robot computer and the real driver."""
    loaded = load(*args)
    setup = (f"{folder}/ws/install/setup.bash",)
    mocap = replace(loaded.mocap, setup=setup, end_others=bool(folder))
    return replace(loaded, robot=replace(loaded.robot, ssh=""), mocap=mocap)


def pretended_only(own):
    found = find(own)
    mocap = found.pop("mocap", {})
    ours = {p: x for p, x in mocap.items() if folder and folder in " ".join(programs._words(p))}
    found.pop("listener", None)
    return found | ({"mocap": ours} if ours else {})


settings.load, programs._elsewhere = pretended, pretended_only
command = Programs.command
HERE = Path(__file__).parent


def stand_ins(self, name, options):
    real = command(self, name, options)  # refuses what the page may not ask for
    if name == "recorder":
        return [sys.executable, __file__, sys.argv[1], sys.argv[2], *real[2:]]
    if name == "cameras":
        return [*real, "--fake"]
    if name == "mocap" and folder:
        return real
    if name == "arms":
        return [sys.executable, str(HERE / "fake_operator.py")]
    raise AssertionError(f"{name} has no stand-in")


Programs.command = stand_ins
cli.main(sys.argv[3:])
