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


# The lab's Motive 3.5.1.1, NatNet 4.5, answering ``motive.ask`` on 2026-12-30.
REAL_MODEL = """
eNrjZ2BgYATipMTi1PiczLxsBjYg7z8QMCABViA22HXL9oHwO5szF3tsX3Btsv3gu9vmwU7BvWu4Fu9l8Nq+e4n6ElsGpzN7
Debv3+PC3ruX4XD2HocPu/d4aJntZcACfBOLslOLFAwMDBFMIwTTGME0QTBNwVoRjmUl3yCwr/MrGNix+JcZRBhe38OQscwy
4qmfrQcfy16GG9ssL9hs2HNgWb4twwK9XQ963+4hyT8MUAuZiVEMcl1+QWpeYlFufE5qWgkDC45oYWDZu7vh3/PdyUWBexmY
620Zarts5kSX73GYfXHPgZAim8lbLGwbehftPuC3w8ZgudmeA21X9iT8dtjbZsdiS+VoQXEvhTEDM6soMz2jhIEDl+dFv+9J
UPfYoxDQtqeA03mvguLdPRlMfLYHVHbYNNQJ7zbIYNjLYNMocyM9z3bBB6G9CUZOtgLanXsC6jxo5XmIg1kpMywxJ4dBCDmh
xyMZhkXQCJugMTZBE2yCpqB0iWIFMtcIlWuMEs/IurCLG+EQx2WOCQ5xU9QgxmYxmoQRLgljXBImuCRMwTEaUJSZmxqhYGgc
rqBsaGxgZGnMkLr3h331QheHbXz/9951a9p3pV7NPvnMKrvzUkr2WLVYMLS4yR7Q43Bx+Lcx1+5hXfe+BfGK+282J+8r0DdE
1QLWYWxpxKBZz+vQfdDV4YJ9nIPyo3n7EuSC7M7PULTL1MrCqsOYwUbqgr2ynpODh3bWAdFoib22N3Lsi35E2LVILLDDpsOE
4ZyY/oFcdSeHk/3BBwru39775njKfp629n3Wehux6jBlSLTjPsC939Vh8cwSB/OmkH3162L2ZVz22yezN88eAINs8Ao=
"""


class Motive(threading.Thread):
    """Answers as Motive does, and sends frames that nobody asked for in between."""

    def __init__(self, bodies, version=NATNET, deaf=0, packs=None):
        """``packs``: the version whose layout its answer has, if not its own."""
        super().__init__(daemon=True)
        self.bodies, self.version, self.deaf, self.heard = list(bodies), version, deaf, []
        self.packs = packs or version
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
                answers.append((5, model_of(self.bodies, self.packs)))
            for number, body in answers:
                self.line.sendto(struct.pack("<HH", number, len(body)) + body, sender)

    def close(self):
        self.line.close()


FILE = """mocap_optitrack_driver_node:
  ros__parameters:
    connection_type: "Unicast" # Unicast / Multicast
    server_address: "127.0.0.1" # "192.168.112.1"
    local_address: "127.0.0.1"
    server_command_port: {port}
    server_data_port: 1511
    rb_parent_frame_name: "optitrack"
    rigid_bodies:
      1:
        name: "base_link"
      2:
        name: openarm_left   # the gripper
      3:
        name: "openarm_right"
      4:
        name: "bolt"
"""


class Workspace:
    """What colcon leaves of the driver, with this file as its program."""

    def __init__(self, folder: Path, motive: Motive) -> None:
        install = folder / "ws/install"
        share = install / "mocap_optitrack_driver/share/mocap_optitrack_driver"
        name = "mocap_optitrack_driver_params.yaml"
        self.source = folder / "ws/src/x/mocap_optitrack_driver/config" / name
        self.installed = share / "config" / name
        for path in (self.source, self.installed):
            path.parent.mkdir(parents=True)
            path.write_text(FILE.format(port=motive.port))
        # As the real one: started by Python, and beside the file that it reads.
        self.ros2 = install / "mocap_optitrack_driver/bin/ros2"
        self.ros2.parent.mkdir()
        self.ros2.write_text(f"#!{sys.executable}\n" + Path(__file__).read_text())
        self.ros2.chmod(0o755)
        (share / "motive.txt").write_text("\n".join(motive.bodies))
        self.setup = install / "setup.bash"
        self.setup.write_text(f'export PATH="{self.ros2.parent}:$PATH"\n')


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
