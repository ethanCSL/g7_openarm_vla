"""Where the hands go when tracking starts, and when the Quest goes silent and comes back."""

import socket
import time

import numpy as np
import pytest
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_

from g7_openarm_idl.odom import Odom_default
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_rehearsal.quest import packet
from g7_openarm_utils.layout import ARM_JOINT, low_idx
from g7_openarm_vr import robot_hands
from g7_openarm_vr.reference import SILENT_S, HandReference
from g7_openarm_vr.robot_hands import RobotHands
from g7_openarm_vr.udp_receiver import JsonUdpReceiver

STILL = np.array([1.0, 0.0, 0.0, 0.0])
DOWN = tuple(np.r_[0.0, y, 0.2, STILL] for y in (0.2, -0.2))  # every joint at zero
HOME = tuple(np.r_[0.35, y, 0.6, STILL] for y in (0.15, -0.15))


def held(x=0.0, z=1.0):
    """Both controllers, somewhere in the room."""
    return tuple(np.r_[x, y, z, STILL] for y in (0.3, -0.3))


def places(poses):
    return np.array([p[:3] for p in poses])


def forward(x):
    return np.array([x, 0.0, 0.0])


@pytest.fixture
def said():
    return []


@pytest.fixture
def reference(said):
    return HandReference(held(), DOWN, lambda: HOME, said.append)


def test_tracking_starts_where_the_hands_are(reference):
    # The person walks about before `wbc start`: nothing of that reaches the hands.
    for x in (0.0, 0.4, 0.8):
        targets = reference.step(held(x=x), 0.01, tracking=False)
        np.testing.assert_allclose(places(targets), places(HOME), atol=1e-9)
    targets = reference.step(held(x=0.8), 0.01, tracking=True)
    np.testing.assert_allclose(places(targets), places(HOME), atol=1e-9)
    targets = reference.step(held(x=0.9), 0.01, tracking=True)
    np.testing.assert_allclose(places(targets), places(HOME) + forward(0.1), atol=1e-9)


def test_a_quest_that_was_silent_does_not_make_the_hands_jump(reference, said):
    reference.step(held(), 0.01, tracking=False)
    before = reference.step(held(x=0.1), 0.01, tracking=True)
    during = reference.step(held(x=0.1), SILENT_S + 0.1, tracking=True)
    assert reference.silent
    np.testing.assert_allclose(places(during), places(before))
    # The headset lay on the table meanwhile: the controllers are elsewhere now.
    after = reference.step(held(x=0.7, z=0.4), 0.01, tracking=True)
    assert not reference.silent
    np.testing.assert_allclose(places(after), places(before), atol=1e-9)
    after = reference.step(held(x=0.75, z=0.4), 0.01, tracking=True)
    np.testing.assert_allclose(places(after), places(before) + forward(0.05), atol=1e-9)
    assert len(said) == 2 and "silent" in said[0] and "back" in said[1]


def test_without_word_from_the_robot_it_is_as_upstream(said):
    reference = HandReference(held(), DOWN, lambda: None, said.append)
    targets = reference.step(held(x=0.1), 0.01, tracking=False)
    np.testing.assert_allclose(places(targets), places(DOWN) + forward(0.1), atol=1e-9)


def test_robot_hands_agree_with_the_kinematics(monkeypatch):
    monkeypatch.setattr(robot_hands, "build_sub", lambda *_: None)
    hands = RobotHands()
    assert hands.hands() is None
    state, q = unitree_hg_msg_dds__LowState_(), np.linspace(-0.3, 0.5, 14)
    for joint, angle in zip(ARM_JOINT, q, strict=True):
        state.motor_state[low_idx(joint)].q = float(angle)
    hands._on_lowstate(state)
    assert hands.hands() is None  # the place of the base is not known yet
    odom = Odom_default()
    odom.position.x, odom.position.y, odom.quaternion.w = 1.0, 2.0, 1.0
    hands._on_odom(odom)
    left, right = hands.hands()
    kin = TcpKinematics()
    apart = kin.tcp("right", q[None, 7:])[0][:3, 3] - kin.tcp("left", q[None, :7])[0][:3, 3]
    np.testing.assert_allclose(right[:3] - left[:3], apart, atol=2e-3)


def test_the_age_of_the_newest_packet():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    receiver = JsonUdpReceiver("127.0.0.1", port)
    try:
        assert receiver.age() > 1e6  # nothing yet
        data = packet(dict(zip(("left", "right"), held(), strict=True)), {"left": 0, "right": 0})
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.sendto(data, ("127.0.0.1", port))
        until = time.monotonic() + 2.0
        while receiver.age() > 1.0 and time.monotonic() < until:
            time.sleep(0.01)
        young = receiver.age()
        time.sleep(0.1)
        assert young < 1.0 and receiver.age() >= young + 0.09
    finally:
        receiver.close()
