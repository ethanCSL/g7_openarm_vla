"""Plays a recording back over DDS as the robot and the OptiTrack driver would send it.

Tests only: loopback interface and DDS domains nothing else uses, so this can never
reach a robot. ``python fake_dds.py recording.npz robot_domain optitrack_domain seconds``
"""

import sys
import time

import numpy as np

from g7_openarm_contact import recording


def play(path: str, robot_domain: int, opti_domain: int, seconds: float) -> None:
    from cyclonedds.domain import Domain, DomainParticipant
    from cyclonedds.pub import DataWriter
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.topic import Topic
    from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
    from unitree_sdk2py.idl.default import (
        HGLowCmd_,
        HGLowState_,
        unitree_hg_msg_dds__LowCmd_,
        unitree_hg_msg_dds__LowState_,
    )
    from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import (
        Point_,
        Pose_,
        PoseStamped_,
        Quaternion_,
    )
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_

    from g7_openarm_config.config import Topics
    from g7_openarm_idl import Odom, Odom_default, Target, array_to_pose
    from g7_openarm_optitrack.stream import _domain_xml
    from g7_openarm_utils import ChannelFactoryInitialize, build_pub
    from g7_openarm_utils.layout.control_layout import ARM_JOINT, Joint, low_idx

    assert robot_domain >= 50 and opti_domain >= 50, "not a domain a robot could be on"
    rec = recording.load(path, every_body=True)
    arm = [low_idx(j) for j in ARM_JOINT]
    grip = [low_idx(Joint.L8), low_idx(Joint.R8)]
    ChannelFactoryInitialize(robot_domain, "lo")
    state_pub = build_pub(Topics.lowstate, HGLowState_)
    cmd_pub = build_pub(Topics.lowcmd, HGLowCmd_)
    target_pub = build_pub(Topics.wbctarget, Target)
    odom_pub = build_pub(Topics.odom, Odom)
    domain = Domain(opti_domain, _domain_xml("lo"))  # noqa: F841 (keeps it open)
    participant = DomainParticipant(opti_domain)
    qos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(16))
    names = {"base": "base_link", "left": "openarm_left", "right": "openarm_right"}
    writers = {
        body: DataWriter(
            participant,
            Topic(participant, f"rt/pose_stamped/{names.get(body, body)}", PoseStamped_),
            qos=qos,
        )
        for body in rec.mocap
    }

    def send_state(i: int) -> None:
        msg, d = unitree_hg_msg_dds__LowState_(), rec.state.data
        for joints, q, dq, tau in ((arm, "q", "dq", "tau"), (grip, "grip", "grip_dq", "grip_tau")):
            for k, j in enumerate(joints):
                motor = msg.motor_state[j]
                motor.q, motor.dq = float(d[q][i, k]), float(d[dq][i, k])
                motor.tau_est = float(d[tau][i, k])
        msg.tick = i
        msg.reserve[1] = 3
        msg.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
        state_pub.Write(msg)

    def send_cmd(i: int) -> None:
        msg, d = unitree_hg_msg_dds__LowCmd_(), rec.cmd.data
        for k, j in enumerate(arm):
            for name in ("q", "dq", "tau", "kp", "kd"):
                setattr(msg.motor_cmd[j], name, float(d[name][i, k]))
        for k, j in enumerate(grip):
            msg.motor_cmd[j].q = float(d["grip"][i, k])
        msg.reserve[0] = i
        cmd_pub.Write(msg)

    def send_target(i: int) -> None:
        left, right = (array_to_pose(rec.extra[f"target_{side}"][i]) for side in ("left", "right"))
        grips = map(float, rec.extra["target_grip"][i])
        target_pub.Write(Target(left, right, *grips, Point_(0.0, 0.0, 0.0)))

    def send_odom(i: int) -> None:
        msg, pose = Odom_default(), array_to_pose(rec.extra["odom_pose"][i])
        msg.position, msg.quaternion = pose.position, pose.orientation
        odom_pub.Write(msg)

    def send_pose(body: str, i: int) -> None:
        stamp = zero + rec.mocap[body].t[i]
        x, y, z, qw, qx, qy, qz = map(float, rec.mocap[body].pose[i])
        header = Header_(Time_(int(stamp), int(stamp % 1 * 1e9)), "world")
        pose = Pose_(Point_(x, y, z), Quaternion_(qx, qy, qz, qw))
        writers[body].write(PoseStamped_(header, pose))

    # The driver's stamp says when, and a frame arrives 6 ms after it.
    events = [
        (t + 0.006, send_pose, (b, i)) for b, x in rec.mocap.items() for i, t in enumerate(x.t)
    ]
    if rec.state is not None:
        events += [(t, send_state, (i,)) for i, t in enumerate(rec.state.t)]
        events += [(t, send_cmd, (i,)) for i, t in enumerate(rec.cmd.t)]
        for name, send in (("target_left", send_target), ("odom_pose", send_odom)):
            if name in rec.extra:
                events += [(t, send, (i,)) for i, t in enumerate(rec.cmd.t)]
    events.sort(key=lambda e: e[0])
    time.sleep(1.0)  # discovery
    zero = time.time() - events[0][0]
    for t, send, what in events:
        if t > seconds:
            break
        wait = zero + t - time.time()
        if wait > 0:
            time.sleep(wait)
        send(*what)


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    play(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))
