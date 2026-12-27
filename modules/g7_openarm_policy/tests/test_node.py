"""The policy node between a server and the WBC, both stood in for."""

import math
import time
from dataclasses import replace
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest
from stand_in_server import HORIZON, StandIn, stay

from g7_openarm_config.config import Topics
from g7_openarm_hommi.trajectory import TargetPoint
from g7_openarm_idl import pose_to_array
from g7_openarm_optitrack import se3
from g7_openarm_policy import node as node_module
from g7_openarm_policy.client import PolicyClient, ServerError, pack, unpack
from g7_openarm_policy.config import Config, LimitConfig, PolicyConfig, ServerConfig, load
from g7_openarm_policy.episodes import FIXED_BASE
from g7_openarm_policy.layout import CAMERAS, from_9d, in_odom
from g7_openarm_policy.node import ARM, GRIPS, Limiter, PolicyNode, apart, decode

Q = np.tile([-0.301, 0.0, 0.0, -2.268, 0.0, 0.0, -0.931], 2)
LIMITS = LimitConfig(0.25, 90.0, 3.0, 0.10, 45.0)


def config(port, **policy):
    settings = {"task": "turn the nut", "fps": 30.0, "image_height": 256, "replan_s": 0.1}
    settings |= {"speed": 1.0} | policy
    return Config(ServerConfig("127.0.0.1", port, 0.5), PolicyConfig(**settings), LIMITS)


class Bus:
    """rt/lowstate and rt/odom in, targets out, without DDS."""

    def __init__(self, monkeypatch):
        self.sent, self.handlers, self.wbc = {}, {}, True
        monkeypatch.setattr(node_module, "build_pub", self._pub)
        monkeypatch.setattr(node_module, "build_sub", self._sub)

    def _pub(self, topic, _):
        self.sent[topic] = []
        return SimpleNamespace(Write=lambda m: self.sent[topic].append((time.monotonic(), m)))

    def _sub(self, topic, _, handler):
        self.handlers[topic] = handler
        return SimpleNamespace(Close=lambda: None)

    def feed(self, q=Q, grip=(0.9, 0.3), asked=(0.8, 0.2)):
        motors = [SimpleNamespace(q=0.0, tau_est=0.0) for _ in range(40)]
        for i, value in zip([*ARM, *GRIPS], [*q, *grip], strict=True):
            motors[i].q = float(value)
        self.handlers[Topics.lowstate](SimpleNamespace(motor_state=motors))
        commands = [SimpleNamespace(q=0.0) for _ in range(40)]
        for i, value in zip(GRIPS, asked, strict=True):
            commands[i].q = value
        self.handlers[Topics.lowcmd](SimpleNamespace(motor_cmd=commands))
        if self.wbc:
            self.handlers[Topics.wbctarget](None)
        x, y, z, w, i, j, k = FIXED_BASE
        self.handlers[Topics.odom](
            SimpleNamespace(
                position=SimpleNamespace(x=x, y=y, z=z),
                quaternion=SimpleNamespace(w=w, x=i, y=j, z=k),
            )
        )


class StillEye:
    def __init__(self, name):
        self.name, self.broken = name, False

    def look(self):
        if self.broken:
            raise node_module.NotReady(f"camera {self.name}: silent")
        return np.zeros((256, 342, 3), np.uint8)

    def close(self):
        pass


@pytest.fixture
def rig(monkeypatch):
    """Starts nodes and keeps feeding them the arms' state while a test waits."""
    bus, made = Bus(monkeypatch), []

    def start(answer=stay, **policy):
        server = StandIn(answer)
        run = get_context("spawn").Value("q", 0)
        eyes = []

        def open_(names, height):
            eyes.extend(StillEye(name) for name in names)
            return eyes

        node = PolicyNode(config(server.port, **policy), "rt/x/policy", run, open_, 100.0)
        made.append((node, server))
        bus.feed()
        node.prepare()
        return SimpleNamespace(node=node, server=server, run=run, eyes=eyes, bus=bus, wait=wait)

    def wait(seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            bus.feed()
            time.sleep(0.01)

    yield start
    for node, server in made:
        node.close()
        server.close()


def hand(message, side="left"):
    return pose_to_array(getattr(message, f"{side}_target"))


def test_wire_format_is_the_one_of_groot():
    array = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
    raw = msgpack.unpackb(pack({"x": array}), raw=False, strict_map_key=False)
    assert raw["x"][b"nd"] is True and raw["x"][b"type"] == "<f4" and raw["x"][b"kind"] == b""
    np.testing.assert_array_equal(unpack(pack({"x": array}))["x"], array)
    with pytest.raises(ValueError, match="refused"):
        unpack(msgpack.packb({b"nd": True, b"type": "|O", b"data": b"", b"shape": [1]}))


def test_client_survives_a_slow_and_a_failing_server():
    def answer(seen):
        if len(server.seen) == 1:
            time.sleep(0.5)
        if len(server.seen) == 2:
            raise RuntimeError("no such state")
        return stay(seen)

    server = StandIn(answer)
    client = PolicyClient("127.0.0.1", server.port, 0.2)
    widths = {"left_eef": 9, "right_eef": 9, "left_gripper": 1, "right_gripper": 1}
    seen = {"state": {k: np.zeros((1, 1, w), np.float32) for k, w in widths.items()}}
    with pytest.raises(TimeoutError):
        client.action(seen)
    time.sleep(0.4)
    with pytest.raises(ServerError, match="no such state"):
        client.action(seen)
    assert client.action(seen)["left_eef"].shape == (HORIZON, 9)
    client.close()
    server.close()


def test_a_chunk_goes_to_the_odom_frame_and_is_due_from_when_it_was_seen():
    base = np.array([1.0, 2.0, 0.16, math.cos(0.3), 0.0, 0.0, math.sin(0.3)])
    eef = np.tile([0.3, 0.1, 0.2, 1.0, 0, 0, 0, 1.0, 0], (4, 1))
    eef[:, 0] += 0.01 * np.arange(4)
    grip = np.array([[-0.1], [0.5], [1.2], [1.0]])
    action = {"left_eef": eef, "right_eef": eef, "left_gripper": grip, "right_gripper": grip}
    points = decode(action, base, 50.0, 1 / 30, (1.0, 0.0, 1.0), None)
    assert [p.execute_at for p in points] == pytest.approx([50 + k / 30 for k in range(4)])
    np.testing.assert_allclose(points[2].left_pose7, in_odom(from_9d(eef[2]), base), atol=1e-12)
    assert [p.left_gripper_openness for p in points] == [0.0, 0.5, 1.0, 1.0]
    action["left_eef"] = eef * np.nan
    with pytest.raises(ValueError, match="finite"):
        decode(action, base, 50.0, 1 / 30, (1.0, 0.0, 1.0), None)


def test_limits_hold_for_distance_turn_and_gripper():
    here = TargetPoint(0.0, (0, 0, 0, 1, 0, 0, 0), (0, 0, 0, 1, 0, 0, 0), 0.0, 1.0, (1, 0, 1))
    far = replace(
        here,
        left_pose7=(1.0, 0, 0, 1, 0, 0, 0),
        right_pose7=(0, 0, 0, math.cos(1.0), math.sin(1.0), 0, 0),
        left_gripper_openness=1.0,
        right_gripper_openness=0.99,
    )
    limiter = Limiter(LIMITS)
    limiter.last = here
    points = [here] + [limiter.step(far, 0.01) for _ in range(100)]
    for a, b in pairwise(points):
        assert apart(a.left_pose7, b.left_pose7)[0] <= 0.25 * 0.01 + 1e-9
        assert apart(a.right_pose7, b.right_pose7)[1] <= 90 * 0.01 + 1e-6
        assert abs(b.left_gripper_openness - a.left_gripper_openness) <= 0.03 + 1e-9
    assert points[-1].left_pose7[0] == pytest.approx(0.25)
    assert points[1].right_gripper_openness == 0.99
    assert limiter.step(points[-1], 0.01) == points[-1]


def test_silent_until_started_and_after_hold_and_the_mirror_topic_is_the_same(rig):
    r = rig()
    sent = r.bus.sent["rt/x/policy"]
    r.wait(0.3)
    assert sent == []
    r.run.value = 1
    r.wait(0.6)
    assert len(sent) > 30
    assert [m for _, m in sent] == [m for _, m in r.bus.sent[Topics.policytarget]]
    # The policy says "stay": the hands stay, and the grippers go from what was commanded.
    start = hand(sent[0][1])
    np.testing.assert_allclose(hand(sent[-1][1]), start, atol=2e-3)
    assert sent[0][1].left_gripper == pytest.approx(0.8, abs=0.04)
    assert sent[-1][1].left_gripper == pytest.approx(0.9, abs=0.01)
    r.run.value = 0
    r.wait(0.05)
    count = len(sent)
    r.wait(0.3)
    assert len(sent) == count
    r.run.value = 2
    r.wait(0.4)
    assert len(sent) > count
    r.node.check()


def test_the_policy_sees_what_it_was_trained_on(rig):
    seen = rig().server.seen[0]
    assert sorted(seen["video"]) == sorted(CAMERAS)
    assert seen["video"]["head"].shape == (1, 1, 256, 342, 3)
    assert seen["state"]["left_eef"].shape == (1, 1, 9)
    np.testing.assert_allclose(seen["state"]["right_arm"][0, 0], Q[7:], atol=1e-6)
    assert seen["state"]["left_gripper"][0, 0, 0] == pytest.approx(0.9)
    assert seen["language"] == {"annotation.human.task_description": [["turn the nut"]]}


def test_a_far_first_target_is_refused(rig):
    def away(seen):
        out = stay(seen)
        out["right_eef"][..., 0] += 0.2
        return out

    r = rig(away)
    r.run.value = 1
    r.wait(0.4)
    with pytest.raises(RuntimeError, match="right hand 20 cm"):
        r.node.check()
    assert r.bus.sent["rt/x/policy"] == []


def test_moves_at_the_speed_of_the_demonstrations_or_slower(rig):
    began = []

    def forward(seen):  # 6 cm/s, wherever the hand is said to be
        began.append(time.monotonic())
        out = stay(seen)
        t = began[-1] - began[1] if len(began) > 1 else 0.0
        out["left_eef"][0, :, 0] += 0.06 * (t + np.arange(HORIZON) / 30)
        return out

    r = rig(forward)
    r.run.value = 1
    r.wait(1.2)
    sent = r.bus.sent["rt/x/policy"]
    late = [(t, hand(m)[0]) for t, m in sent if t > sent[0][0] + 0.4]
    speed = np.polyfit(*np.array(late).T, 1)[0]
    assert speed == pytest.approx(0.06, rel=0.15)
    r.node.check()


def test_the_hands_wait_until_the_wbc_follows(rig):
    def forward(seen):
        out = stay(seen)
        out["left_eef"][0, :, 0] += 0.002 * np.arange(HORIZON)
        return out

    r = rig(forward)
    r.bus.wbc = False
    r.run.value = 1
    r.wait(0.7)
    sent = r.bus.sent["rt/x/policy"]
    assert len(sent) > 30
    np.testing.assert_allclose(hand(sent[-1][1]), hand(sent[0][1]), atol=1e-9)
    r.bus.wbc = True
    r.wait(0.5)
    assert hand(sent[-1][1])[0] > hand(sent[0][1])[0] + 0.005


def test_a_lost_camera_stops_new_chunks_and_then_the_node(rig, monkeypatch):
    monkeypatch.setattr(node_module, "STARVED_S", 0.5)
    r = rig()
    r.run.value = 1
    r.wait(0.3)
    r.eyes[1].broken = True
    r.wait(0.3)
    r.node.check()  # a short gap is bridged by the last chunk
    r.wait(0.6)
    with pytest.raises(RuntimeError, match="left_wrist"):
        r.node.check()


def test_the_last_target_of_a_failing_node_is_where_the_hands_are(rig, monkeypatch):
    monkeypatch.setattr(node_module, "STARVED_S", 0.3)

    def into_the_part(seen):  # wants the hand 5 cm on, but it is blocked
        out = stay(seen)
        out["left_eef"][..., 0] += 0.05
        return out

    r = rig(into_the_part)
    r.run.value = 1
    r.wait(0.6)
    r.eyes[0].broken = True
    r.wait(0.8)
    sent = [m for _, m in r.bus.sent["rt/x/policy"]]
    blocked = in_odom(r.node._kinematics.tcp("left", Q[:7]), np.array(FIXED_BASE))
    assert hand(sent[-2])[0] - blocked[0] == pytest.approx(0.05, abs=2e-3)
    np.testing.assert_allclose(hand(sent[-1]), blocked, atol=1e-6)
    assert sent[-1].left_gripper == pytest.approx(0.8)  # what it held, it still holds


def test_policy_toml_is_complete_and_the_task_must_be_filled_in(monkeypatch):
    cfg = load()
    assert cfg.server.port == 5555 and cfg.policy.image_height == 256
    Bus(monkeypatch)
    with pytest.raises(ValueError, match="task"):
        PolicyNode(cfg, "rt/x", None, lambda *_: [], 100.0)


@pytest.mark.parametrize(
    "change",
    [
        ("speed = 1.0", "speed = 2.0"),
        ("port = 5555", 'port = "a"'),
        ("fps = 30 ", "fbs = 30 "),
        ("hand_m_s = 0.25", "hand_m_s = 0"),
    ],
)
def test_wrong_settings_are_named(tmp_path, change):
    text = Path("policy.toml").read_text(encoding="utf-8")
    assert change[0] in text
    path = tmp_path / "policy.toml"
    path.write_text(text.replace(*change), encoding="utf-8")
    with pytest.raises(ValueError, match=change[1].split(" ")[0].replace("fbs", "missing")):
        load(path)


def test_apart():
    a = se3.to_pose(se3.from_pose([0, 0, 0, 1, 0, 0, 0])).tolist()
    assert apart(tuple(a), (0.3, 0.4, 0, math.cos(0.5), 0, 0, math.sin(0.5))) == pytest.approx(
        (0.5, math.degrees(1.0))
    )
