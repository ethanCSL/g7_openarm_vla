"""Stand-ins for Motive and for the OptiTrack driver. Tests only: loopback, and a DDS domain
nothing else uses.

As a program this is `ros2 launch mocap_optitrack_driver ...`: it sends the bodies that its
parameter file lists and Motive has, as they are when it starts."""

import os
import signal
import socket
import struct
import sys
import threading
import time
from pathlib import Path

NATNET = (4, 1)


def model_of(bodies, version=NATNET, others=True):
    """NAT_MODELDEF with these rigid bodies between Motive's other things."""

    def text(value):
        return value.encode() + b"\0"

    def number(value):
        return struct.pack("<i", value)

    def body(i, name):
        out = text(name) + number(i) + number(-1) + struct.pack("<3f", 0.1, 0.2, 0.3)
        if version >= (4, 2):
            out += struct.pack("<4f", 0, 0, 0, 1)
        if version >= (3, 0):
            out += number(3) + struct.pack("<9f", *range(9)) + struct.pack("<3i", 0, 0, 0)
        if version >= (4, 0):
            out += b"".join(text(f"Marker{k}") for k in range(3))
        return out

    parts = [(0, text(name) + number(1) + text("Marker1")) for name in (*bodies, "all")]
    parts += [(1, body(i, name)) for i, name in enumerate(bodies, 1)]
    if others:
        parts.append((5, text("Prime 13 #1") + struct.pack("<7f", 1, 2, 3, 0, 0, 0, 1)))
    out = number(len(parts))
    for kind, part in parts:
        out += number(kind) + (number(len(part)) if version >= (4, 1) else b"") + part
    return out


class Motive(threading.Thread):
    """Answers as Motive does, and sends frames that nobody asked for in between."""

    def __init__(self, bodies, version=NATNET, deaf=0):
        super().__init__(daemon=True)
        self.bodies, self.version, self.deaf, self.heard = list(bodies), version, deaf, []
        self.line = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.line.bind(("127.0.0.1", 0))
        self.port = self.line.getsockname()[1]
        self.start()

    def run(self):
        while True:
            try:
                asked, sender = self.line.recvfrom(4096)
            except OSError:
                return
            kind, size = struct.unpack_from("<HH", asked)
            assert len(asked) == 4 + size
            self.heard.append(kind)
            if len(self.heard) <= self.deaf:
                continue
            answers = [(7, b"a frame of mocap data")]
            if kind == 0:
                name = b"Motive".ljust(256, b"\0")
                answers.append((1, name + bytes([3, 1, 0, 0]) + bytes([*self.version, 0, 0])))
            elif kind == 4:
                answers.append((5, model_of(self.bodies, self.version)))
            for number, body in answers:
                self.line.sendto(struct.pack("<HH", number, len(body)) + body, sender)

    def close(self):
        self.line.close()


def drive() -> None:
    from cyclonedds.domain import Domain, DomainParticipant
    from cyclonedds.pub import DataWriter
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.topic import Topic
    from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
    from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Point_, Pose_, PoseStamped_, Quaternion_
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_

    from g7_openarm_monitor.driver_file import rigid_bodies
    from g7_openarm_optitrack.stream import _domain_xml

    number = int(os.environ["ROS_DOMAIN_ID"])
    assert number >= 50, "not a domain a robot could be on"
    share = Path(sys.argv[0]).parents[1] / "share/mocap_optitrack_driver"
    listed = rigid_bodies((share / "config/mocap_optitrack_driver_params.yaml").read_text())
    known = (share / "motive.txt").read_text().split("\n")
    for name in listed:
        if name not in known:
            print(f"[WARN] Unable to find '{name}' on NatNet server. Check Assets tab in Motive.")
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    domain = Domain(number, _domain_xml("lo"))  # noqa: F841 (keeps it open)
    participant = DomainParticipant(number)
    qos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(16))
    writers = []
    for name in set(listed) & set(known):
        topic = Topic(participant, f"rt/pose_stamped/{name.replace(' ', '_')}", PoseStamped_)
        writers.append(DataWriter(participant, topic, qos=qos))
    print("[INFO] Activated!", flush=True)
    while not stop.wait(0.01):
        now = time.time()
        pose = Pose_(Point_(now % 1, 0.0, 1.0), Quaternion_(0.0, 0.0, 0.0, 1.0))
        for writer in writers:
            stamp = Time_(int(now), int(now % 1 * 1e9))
            writer.write(PoseStamped_(Header_(stamp, "world"), pose))


if __name__ == "__main__":
    drive()
