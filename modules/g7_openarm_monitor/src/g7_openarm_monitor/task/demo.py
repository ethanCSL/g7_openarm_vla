"""Made-up recordings to try the page with: no robot, no OptiTrack.

The motions are those of g7_openarm_contact's synthetic two-arm trials, with what they
handle called object_1 and object_2, and with the troubles that OptiTrack and a real robot
bring put into them. What happens in the trials is not the point here.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from g7_openarm_contact import config, synthetic
from g7_openarm_contact.recording import BodyTrack, RawRecording
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.calibration import Calibration
from g7_openarm_optitrack.kinematics import TcpKinematics

NAMES = {"bolt": "object_1", "nut": "object_2"}


def _hidden(rec: RawRecording) -> None:
    """object_2 is out of the cameras' sight for a while: Motive repeats its last pose."""
    track = rec.mocap["object_2"]
    lost = (track.t > track.t[0] + 14.0) & (track.t < track.t[0] + 17.0)
    track.pose[lost] = track.pose[np.argmax(lost)]


def _knocked(rec: RawRecording) -> None:
    """Somebody bumps into the right gripper's markers, which stay bent."""
    track = rec.mocap["right"]
    bent = np.eye(4)
    bent[:3, 3] = (0.035, 0.0, 0.02)
    after = (track.t > track.t[0] + 15.0) & np.any(track.pose[:, 3:] != 0.0, axis=1)
    track.pose[after] = se3.to_pose(se3.from_pose(track.pose[after]) @ bent)


# name: the trial of synthetic.py, what its left arm does, and the trouble
TRIALS: dict[str, tuple[str, str, Callable[[RawRecording], None] | None]] = {
    "together": ("success", "counter", None),
    "hidden": ("success", "travel", _hidden),
    "knocked": ("success", "still", _knocked),
    "blocked": ("bolt_jam", "travel", None),
    "free": ("free", "travel", None),
}


def make(name: str, seed: int, world: synthetic.World, thread: config.ThreadConfig) -> RawRecording:
    scenario, support, trouble = TRIALS[name]
    rec = synthetic.make_trial(scenario, seed, world, TcpKinematics(), thread, support=support)
    rec.mocap = {
        NAMES.get(body, body): BodyTrack(track.t, track.pose.copy())
        for body, track in rec.mocap.items()
    }
    rec.meta = {"trial": name, "task": "", "note": "", "synthetic": True}
    if trouble:
        trouble(rec)
    return rec


def _one(job: tuple[str, int, synthetic.World, config.ThreadConfig]) -> RawRecording:
    return make(*job)


def recordings(
    names: list[str], seed: int, cfg_file: Path, jobs: int = 4
) -> tuple[list[RawRecording], Calibration]:
    thread = config.load(cfg_file).thread
    world = synthetic.make_world(np.random.default_rng(seed), TcpKinematics(), thread)
    with ProcessPoolExecutor(jobs) as pool:
        recs = list(pool.map(_one, [(name, seed, world, thread) for name in names]))
    return recs, synthetic.arm_calibration(world)
