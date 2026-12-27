"""robot.Corrector on DDS. Listens to the policy's hand targets, rt/lowstate, rt/lowcmd and rt/odom
and publishes hand targets; it never talks to a motor.

It is quiet until the policy speaks. After a stop it goes on telling the hands to stay where they
are, for as long as it knows where that is. ``wbc start`` in the operator console sets it going
again, and so does a policy that comes back after a pause.
"""

from __future__ import annotations

import json
import signal
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from g7_openarm_real2sim import poses

from . import network as networks
from . import robot, settings
from .contact import Contact
from .robot import HZ, MODES, Corrector, State, Wanted
from .settings import find


def to_pose_message(message: Any, T: np.ndarray) -> None:
    x, y, z, qw, qx, qy, qz = (float(v) for v in poses.to_pose(T))
    message.position.x, message.position.y, message.position.z = x, y, z
    o = message.orientation
    o.w, o.x, o.y, o.z = qw, qx, qy, qz


def from_pose_message(position: Any, o: Any) -> np.ndarray:
    return poses.from_pose(np.array([position.x, position.y, position.z, o.w, o.x, o.y, o.z]))


class Writer:
    """100 Hz rows in memory, one file per run: the policy's request, the correction, the final
    target and the robot's own signals, apart from each other."""

    MOST = 60_000  # rows, ten minutes

    def __init__(self, folder: Path, about: dict[str, Any]) -> None:
        self.folder, self.about = folder, about
        self.rows: list[dict[str, Any]] = []

    def add(self, row: dict[str, Any]) -> None:
        if len(self.rows) < self.MOST:
            self.rows.append(row)

    def save(self, **about: Any) -> Path | None:
        rows, self.rows = self.rows, []
        if not rows:
            return None
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / time.strftime("correction_%Y%m%d_%H%M%S.npz")
        columns = {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}
        np.savez_compressed(path, **{"about": np.array(json.dumps(self.about | about)), **columns})  # type: ignore[arg-type]
        return path


class Listener:
    """The last message of every topic, and the robot's state out of them."""

    def __init__(self, policy_topic: str | None) -> None:
        from unitree_sdk2py.idl.default import HGLowCmd_, HGLowState_

        from g7_openarm_config.config import Topics
        from g7_openarm_idl import Odom, Target
        from g7_openarm_pinnzoo import PinnZooModel, pinnzoo_vdot_idx
        from g7_openarm_utils import build_sub
        from g7_openarm_utils.layout.control_layout import ARM_JOINT, Joint, low_idx

        self.arms = [low_idx(j) for j in ARM_JOINT]
        self.grips = [low_idx(Joint.L8), low_idx(Joint.R8)]
        self.model = PinnZooModel(None)
        self.at = [pinnzoo_vdot_idx(j) for j in ARM_JOINT]
        self.lock = threading.Lock()
        self.last: dict[str, tuple[float, Any]] = {}
        topics = [
            ("state", Topics.lowstate, HGLowState_),
            ("command", Topics.lowcmd, HGLowCmd_),
            ("odom", Topics.odom, Odom),
        ]
        if policy_topic:
            topics.append(("policy", policy_topic, Target))
        self.missing = [name for name, _, _ in topics]
        self.subs = [
            build_sub(topic, kind, lambda m, name=name: self._keep(name, m))
            for name, topic, kind in topics
        ]

    def _keep(self, name: str, message: Any) -> None:
        with self.lock:
            self.last[name] = (time.monotonic(), message)

    def now(self) -> dict[str, tuple[float, Any]]:
        """Empty until every topic has been heard."""
        with self.lock:
            last = dict(self.last)
        self.missing = [name for name in self.missing if name not in last]
        return {} if self.missing else last

    def state(self, last: dict[str, tuple[float, Any]]) -> State:
        from g7_openarm_pinnzoo import build_lib_x, inverse_dynamics

        at, low = last["state"]
        command_at, sent = last["command"]
        odom = last["odom"][1]
        motors, orders = low.motor_state, sent.motor_cmd
        x = build_lib_x(self.model, low, odom)
        gravity = np.asarray(inverse_dynamics(self.model, x, np.zeros(self.model.nv)))[self.at]
        return State(
            at=at,
            q=np.array([motors[i].q for i in self.arms]),
            dq=np.array([motors[i].dq for i in self.arms]),
            tau=np.array([motors[i].tau_est for i in self.arms]),
            grip=np.array([motors[i].q for i in self.grips]),
            gravity=gravity,
            command={
                k: np.array([getattr(orders[i], k) for i in self.arms])
                for k in ("q", "dq", "tau", "kp", "kd")
            },
            command_at=command_at,
            base=from_pose_message(odom.position, odom.quaternion),
        )


class CorrectionNode:
    """``policy_topic``: what the policy publishes; ``target_topic``: what the WBC follows."""

    def __init__(
        self,
        corrector: Corrector,
        policy_topic: str,
        target_topic: str,
        writer: Writer | None = None,
    ) -> None:
        from g7_openarm_idl import Target
        from g7_openarm_utils import build_pub

        if policy_topic == target_topic:
            raise ValueError("the policy and the WBC must be on different topics")
        self.corrector, self.writer = corrector, writer
        self.listener = Listener(policy_topic)
        self.pub = build_pub(target_topic, Target)
        self.running, self.said, self.paused, self.sent = False, "", False, 0

    def start(self, mode: str | None = None, scale: float | None = None) -> None:
        """A new run: from the next target of the policy on, with nothing left of the last one."""
        self.corrector.start(mode, scale)
        self.running, self.said, self.paused = False, "", False

    def step(self) -> None:
        """Once every 10 ms."""
        now, last = time.monotonic(), self.listener.now()
        if not last:
            return
        heard, message = last["policy"]
        fresh = now - heard < self.corrector.setup.guard.late
        if not self.running:
            if not fresh:
                return
            self.start()
            self.running = True
        wanted = Wanted(
            heard,
            np.stack(
                [
                    from_pose_message(m.position, m.orientation)
                    for m in (message.left_target, message.right_target)
                ]
            ),
            np.array([message.left_gripper, message.right_gripper]),
        )
        state = self.listener.state(last)
        out, about = self.corrector.tick(now, state, wanted)
        stopped = self.corrector.stopped
        if stopped:
            if stopped != self.said:
                self.said = stopped
                print(f"[correction] stopped: {stopped}", flush=True)
            self.paused |= not fresh
            if self.paused and fresh and "policy" in stopped:
                self.running = False  # a policy that paused starts anew
                return
            blind = now - state.at > self.corrector.setup.guard.late
            if self.corrector.mode == "shadow" or blind:
                return
        to_pose_message(message.left_target, out.hand[0])
        to_pose_message(message.right_target, out.hand[1])
        message.left_gripper, message.right_gripper = (float(g) for g in out.grip)
        self.pub.Write(message)
        self.sent += 1
        if self.writer is not None:
            c = state.command
            row = {"t": now, "policy_age": now - wanted.at, "state_age": now - state.at, **about}
            row |= {"q": state.q, "dq": state.dq, "tau": state.tau, "grip": state.grip}
            row |= {"gravity": state.gravity, "kp": c["kp"], "kd": c["kd"], "base": state.base}
            row |= {"q_cmd": c["q"], "dq_cmd": c["dq"], "tau_cmd": c["tau"]}
            row |= {"grip_cmd": out.grip, "policy_hand": wanted.hand, "target_hand": out.hand}
            self.writer.add(row)


def kinematics_of(setup: settings.Setup, folders: list[Path]) -> robot.Kinematics:
    urdf, arms = find(setup.task.robot.urdf, folders), setup.task.robot.hands
    return robot.ArmKinematics(urdf, arms["left"]), robot.ArmKinematics(urdf, arms["right"])


def main(
    setup: str,
    axis: str,
    net: str | None,
    policy_topic: str,
    target_topic: str,
    mode: str | Any = "shadow",
    scale: float | Any = 1.0,
    run_number: Any = None,
    ready: Any = None,
    logs: str = "logs/residual_rl",
    folders: Sequence[str] = (".", "~/g7_openarm_isaac"),
    network: tuple[int, str] | None = None,
    outcome: Any = None,
) -> None:
    """``mode`` and ``scale`` may be shared values of the operator console. They, the axis and
    the network are looked at again whenever ``run_number`` goes up: with every ``wbc start``.
    While it is 0 the operator has the robot on hold and nothing is corrected or written.
    ``network``: DDS domain and interface, else the robot's. ``outcome``: shared index into
    finetune.OUTCOMES, how the run that just ended went; written into its log."""
    from g7_openarm_config import dds_config
    from g7_openarm_utils import ChannelFactoryInitialize

    def value(x: Any) -> Any:
        return x.value if hasattr(x, "value") else x

    def mode_now() -> str:
        m = value(mode)
        return m if isinstance(m, str) else MODES[int(m)]

    ChannelFactoryInitialize(*(network or (dds_config.domain_id, dds_config.interface)))
    loaded = settings.load(setup)
    brain, about = _brain(net, loaded)
    corrector = Corrector(
        loaded,
        brain,
        robot.load_axis(Path(axis), loaded),
        kinematics_of(loaded, [Path(f).expanduser() for f in folders]),
        mode_now(),
        float(value(scale)),
        Contact.load(loaded, 1, [Path(f).expanduser() for f in folders]),
        robot.load_miss(Path(axis)),
    )
    corrector.explore = float(about.get("explore", 0.0))
    writer = Writer(Path(logs), {"setup": loaded.name, "net": net, "axis": axis, "about": about})
    node = CorrectionNode(corrector, policy_topic, target_topic, writer)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    seen, said = value(run_number), 0.0
    if ready is not None:
        ready.set()
    print(f"[correction] {loaded.name}: {corrector.mode}, scale {corrector.scale}", flush=True)
    following = time.monotonic()
    try:
        while not stop.is_set():
            if value(run_number) != seen:
                seen = value(run_number)
                _save(node, outcome)
                corrector.axis = robot.load_axis(Path(axis), loaded)
                corrector.miss = robot.load_miss(Path(axis))
                corrector.brain, node_about = _brain(net, loaded)
                corrector.explore = float(node_about.get("explore", 0.0))
                writer.about["about"] = node_about
                node.start(mode_now(), float(value(scale)))
                print(f"[correction] {corrector.mode}, scale {corrector.scale}", flush=True)
            if run_number is None or seen:  # 0: the operator has the robot on hold
                node.step()
            following += 1.0 / HZ
            wait = following - time.monotonic()
            if wait < -0.1:
                following = time.monotonic()
            if node.listener.missing and time.monotonic() - said > 5.0:
                said = time.monotonic()
                print(f"[correction] waiting for: {', '.join(node.listener.missing)}", flush=True)
            stop.wait(max(wait, 0.0))
    except KeyboardInterrupt:
        pass
    finally:
        _save(node, outcome)


def _brain(net: str | None, setup: settings.Setup) -> tuple[networks.Brain | None, dict[str, Any]]:
    if net is None:
        return None, {}
    actor, about, _ = networks.load(net)
    if about.get("setup") != setup.name:
        raise ValueError(f"{net} was trained for {about.get('setup')}, not {setup.name}")
    return actor.brain(), about


def _save(node: CorrectionNode, outcome: Any = None) -> None:
    from .finetune import OUTCOMES

    c = node.corrector
    about = {"mode": c.mode, "scale": c.scale, "stopped": c.stopped}
    about["axis_pose"] = [float(x) for x in poses.to_pose(c.axis)]  # the file may change later
    about["miss"] = [float(x) for x in np.broadcast_to(c.miss, 6)]
    if outcome is not None:
        about["outcome"] = OUTCOMES[int(outcome.value)]
        outcome.value = 0
    if node.writer and (path := node.writer.save(**about)):
        print(f"[correction] wrote {path}", flush=True)
