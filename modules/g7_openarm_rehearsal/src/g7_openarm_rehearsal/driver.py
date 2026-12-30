"""Stands in for the OptiTrack driver: `ros2 launch mocap_optitrack_driver optitrack2.launch.py`.

Like the real one it publishes geometry_msgs/PoseStamped on /pose_stamped/<body>, only for the
bodies listed under rigid_bodies: in its parameter file, stamped with the driver's time minus
the latency. Where the markers sit on the parts, and where OptiTrack's world is, is drawn from
lab.toml's seed: the calibrations have to find it.
"""

from __future__ import annotations

import os
import re
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from cyclonedds.domain import Domain, DomainParticipant
from cyclonedds.pub import DataWriter
from cyclonedds.qos import Policy, Qos
from cyclonedds.topic import Topic
from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Point_, Pose_, PoseStamped_, Quaternion_
from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.config import OptiTrackConfig
from g7_openarm_optitrack.stream import _domain_xml

from .byhand import ByHand
from .lab import LOWEST_DOMAIN, Faults, Lab, lab_folder, load
from .world import Truth, pose_of, start_phase

PARAMETERS = "mocap_ws/install/mocap_optitrack_driver/share/mocap_optitrack_driver/config"
PARAMETER_FILE = "mocap_optitrack_driver_params.yaml"
MOTIVE = ("base_link", "openarm_left", "openarm_right")  # and the two parts
KNOCKED = se3.from_rotvec(np.radians([0.0, 0.0, 6.0]), np.array([0.015, 0.0, 0.0]))


def listed_bodies(text: str) -> list[str]:
    """The names under rigid_bodies: in the driver's parameter file."""
    _, found, rest = text.partition("rigid_bodies:")
    return (
        re.findall(r"^\s+name:\s*[\"']?([^\"'#\n]+?)[\"']?\s*(?:#.*)?$", rest, re.M)
        if found
        else []
    )


def marker_frames(lab: Lab) -> dict[str, np.ndarray]:
    """The rigid body of Motive in the thing it is stuck to, and "world": base_link in Motive."""
    rng = np.random.default_rng(lab.seed + 2)

    def pose(angle: float, offset: float) -> np.ndarray:
        axis = rng.normal(size=3)
        axis *= rng.uniform(0.3, 1.0) * angle / np.linalg.norm(axis)
        return se3.from_rotvec(axis, rng.uniform(-1, 1, 3) * offset)

    kind = lab.kind
    frames = {"world": pose(np.pi, 1.5), "base_link": pose(np.pi, 0.2)}
    frames |= {name: pose(np.pi, 0.07) for name in MOTIVE[1:]}
    # The parts' bodies are drawn alike for every task, so that a new task moves nothing else.
    frames |= {name: pose(np.pi, 0.05) for name in (kind["fixed"], kind["moving"])}
    return frames


class Driver:
    def __init__(self, lab: Lab, bodies: list[str], domain: int) -> None:
        self.lab, self._faults = lab, Faults()
        self._frames = marker_frames(lab)
        self._rng = np.random.default_rng(lab.seed + 3)
        config = OptiTrackConfig.load()
        self._domain = Domain(domain, _domain_xml(config.interface))
        participant = DomainParticipant(domain)
        qos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(10))
        prefix = f"rt/{config.topic_prefix.strip('/')}/"
        self._writers = {
            body: DataWriter(participant, Topic(participant, prefix + body, PoseStamped_), qos)
            for body in bodies
        }
        self._truth, self._by_hand = Truth("mocap"), ByHand(lab, start_phase(lab))
        self._seen: deque[tuple[float, dict]] = deque(maxlen=60)
        self._last: dict[str, list[float]] = {}

    def listen(self) -> None:
        while True:
            if (told := self._truth.next()) is not None:
                self._seen.append((told["t"], told))

    def _at(self, t: float) -> dict[str, np.ndarray] | None:
        by_hand = self._by_hand.parts(t)
        told = next((told for then, told in reversed(self._seen.copy()) if then <= t), None)
        if told is None:  # Thor is off: OptiTrack works without it
            return {"base_link": np.eye(4), **by_hand} if by_hand else None
        hands = told["hands"]
        things = {"openarm_left": hands["left"], "openarm_right": hands["right"], **told["parts"]}
        poses = {name: se3.from_pose(pose) for name, pose in things.items()}
        poses |= {"base_link": np.eye(4)} | by_hand
        x, y, yaw = told["base"]  # everything rides on it
        base = se3.from_rotvec(np.array([0.0, 0.0, yaw]), np.array([x, y, 0.0]))
        return {name: base @ pose for name, pose in poses.items()}

    def measure(self, body: str, thing: np.ndarray) -> list[float]:
        lab, rng = self.lab, self._rng
        x, y, z = np.radians(lab.noise_deg) * rng.standard_normal(3)
        noise = np.eye(4)  # turned so little that this is a rotation
        noise[:3, :3] += [[0, -z, y], [z, 0, -x], [-y, x, 0]]
        noise[:3, 3] = lab.noise_mm / 1e3 * rng.standard_normal(3)
        knocked = KNOCKED if body in self._faults.of("moved") else np.eye(4)
        return pose_of(self._frames["world"] @ thing @ self._frames[body] @ knocked @ noise)

    def run(self, stop: threading.Event) -> None:
        threading.Thread(target=self.listen, daemon=True).start()
        due = time.monotonic()
        while not stop.is_set():
            due += 1.0 / self.lab.mocap_hz
            stop.wait(max(due - time.monotonic(), 0.0))
            taken = time.time() - self.lab.latency
            seen = self._at(taken)
            if seen is None:
                continue
            for body, writer in self._writers.items():
                # A body Motive does not know is never in its stream.
                if body not in seen or body in self._faults.of("unlisted"):
                    continue
                if body not in self._faults.of("untracked") or body not in self._last:
                    self._last[body] = self.measure(body, seen[body])
                p = self._last[body]
                stamp = Time_(int(taken), int((taken % 1) * 1e9))
                writer.write(
                    PoseStamped_(
                        Header_(stamp, "optitrack"),
                        Pose_(Point_(*p[:3]), Quaternion_(p[4], p[5], p[6], p[3])),
                    )
                )


def main() -> None:
    domain = int(os.environ.get("ROS_DOMAIN_ID", 0))
    if domain < LOWEST_DOMAIN:
        raise SystemExit(f"refused: a pretended OptiTrack on ROS_DOMAIN_ID {domain}")
    parameters = lab_folder() / PARAMETERS / PARAMETER_FILE
    bodies = listed_bodies(Path(parameters).read_text())
    print("PRETENDED OPTITRACK: this is a rehearsal", flush=True)
    print(f"[mocap_optitrack_driver_main]: rigid bodies {', '.join(bodies)}", flush=True)
    stop = threading.Event()
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stop.set())
    Driver(load(), bodies, domain).run(stop)
    os._exit(0)  # the listening thread waits for a robot that may be gone


if __name__ == "__main__":
    sys.exit(main())
