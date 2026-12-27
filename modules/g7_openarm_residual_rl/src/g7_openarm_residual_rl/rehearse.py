"""The whole robot side at its real speed on one computer, without the robot: a simulated robot
and the scripted policy on one end, the node that runs in the laboratory on the other, DDS on the
loopback interface in between.

    this process    rt/lowstate, rt/lowcmd, rt/odom and the policy's Target, 100 a second; the
                    WBC and the lowlevel of chain.py follow the Target that comes back
    node.py         as it runs on the robot, in a process of its own

What goes wrong here (a topic, a late message, a node that is too slow) would have gone wrong
there. ``trouble`` makes something go wrong on purpose.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from g7_openarm_real2sim import poses

from . import node, robot
from .env import REASONS, Episodes
from .finetune import OUTCOMES
from .robots import HZ
from .settings import Setup

DOMAIN = 77  # nothing real is ever on it
POLICY, TARGET = "rt/rehearsal/policy", "rt/rehearsal/target"
TROUBLE = ("", "policy", "state")


class _Robot:
    """Episodes with one robot whose guard and correction sit in another process."""

    def __init__(self, setup: Setup, folders: Sequence[Path]) -> None:
        from unitree_sdk2py.idl.default import (
            HGLowCmd_,
            HGLowState_,
            unitree_hg_msg_dds__LowCmd_,
            unitree_hg_msg_dds__LowState_,
        )

        from g7_openarm_config.config import Topics
        from g7_openarm_idl import Odom, Odom_default, Target, Target_default
        from g7_openarm_utils import build_pub, build_sub
        from g7_openarm_utils.layout.control_layout import ARM_JOINT, Joint, low_idx

        self.env = Episodes(setup, 1, folders)
        self.arms = [low_idx(j) for j in ARM_JOINT]
        self.grips = [low_idx(Joint.L8), low_idx(Joint.R8)]
        self.state, self.order = unitree_hg_msg_dds__LowState_(), unitree_hg_msg_dds__LowCmd_()
        self.odom, self.wish = Odom_default(), Target_default()
        # The robot is somewhere in the room.
        self.base = poses.from_mating([0.0, 1200.0, -400.0, 0.0, 0.0, 35.0])
        x, y, z, qw, qx, qy, qz = (float(v) for v in poses.to_pose(self.base))
        self.odom.position.x, self.odom.position.y, self.odom.position.z = x, y, z
        o = self.odom.quaternion
        o.w, o.x, o.y, o.z = qw, qx, qy, qz
        self.pubs = [
            build_pub(Topics.lowstate, HGLowState_),
            build_pub(Topics.lowcmd, HGLowCmd_),
            build_pub(Topics.odom, Odom),
            build_pub(POLICY, Target),
        ]
        self.heard: tuple[float, Any] | None = None
        self.sub = build_sub(TARGET, Target, self._hear)

    def _hear(self, message: Any) -> None:
        self.heard = (time.monotonic(), message)

    def speak(self, policy: bool = True, state: bool = True) -> None:
        env, x = self.env, self.env.sensed
        for n, i in enumerate(self.arms):
            motor, order = self.state.motor_state[i], self.order.motor_cmd[i]
            motor.q, motor.dq, motor.tau_est = (float(v[0, n]) for v in (x.q, x.dq, x.tau))
            for k, v in zip(("q", "dq", "tau", "kp", "kd"), x.command.rows(), strict=True):
                setattr(order, k, float(v[0, n]))
        for n, i in enumerate(self.grips):
            self.state.motor_state[i].q = float(x.grip[0, n])
        hand = self.base @ env.wanted[0]
        node.to_pose_message(self.wish.left_target, hand[0])
        node.to_pose_message(self.wish.right_target, hand[1])
        grip = [0.0, 0.0]
        grip[env.arm] = 0.0 if env.told[0] else 1.0
        self.wish.left_gripper, self.wish.right_gripper = grip
        said = (state, True, True, policy)
        for pub, message, now in zip(
            self.pubs, (self.state, self.order, self.odom, self.wish), said, strict=True
        ):
            if now:
                pub.Write(message)

    def target(self) -> tuple[np.ndarray, np.ndarray] | None:
        """(1, 2, 4, 4) in the base and (1,) closed, what the WBC follows; None: nothing yet."""
        if self.heard is None:
            return None
        m = self.heard[1]
        hand = [node.from_pose_message(p.position, p.orientation) for p in self._poses(m)]
        grip = (m.left_gripper, m.right_gripper)[self.env.arm]
        return (poses.inv(self.base) @ np.stack(hand))[None], np.array([grip < 0.5])

    @staticmethod
    def _poses(message: Any) -> tuple[Any, Any]:
        return message.left_target, message.right_target


def rehearse(
    setup: Setup,
    setup_file: Path,
    net: Path | None,
    folders: Sequence[Path],
    out: Path,
    mode: str = "live",
    scale: float = 1.0,
    episodes: int = 5,
    size: float = 0.5,
    seed: int = 30_000,
    trouble: str = "",
) -> list[dict[str, Any]]:
    """``trouble``: "policy" or "state" makes that one fall silent for good after 2 s."""
    from g7_openarm_utils import ChannelFactoryInitialize

    ChannelFactoryInitialize(DOMAIN, "lo")
    player = _Robot(setup, folders)
    env = player.env
    draws = env.reach.draws(episodes, seed, size)
    axis = out / "axis.json"
    ctx = mp.get_context("spawn")
    reports = []
    env.queue = list(draws)
    env.reset()
    robot.save_axis(axis, setup, env.observer.axis[0], source="rehearsal")
    run, outcome, ready = ctx.Value("i", 1), ctx.Value("i", 0), ctx.Event()
    child = ctx.Process(
        target=node.main,
        kwargs={
            "setup": str(setup_file),
            "axis": str(axis),
            "net": None if net is None else str(net),
            "policy_topic": POLICY,
            "target_topic": TARGET,
            "mode": mode,
            "scale": scale,
            "run_number": run,
            "ready": ready,
            "logs": str(out / "logs"),
            "folders": [str(f) for f in folders],
            "network": (DOMAIN, "lo"),
            "outcome": outcome,
        },
        daemon=True,
    )
    child.start()
    if not ready.wait(60):
        raise RuntimeError("the node did not start")
    try:
        for _ in draws:
            reports.append(_episode(player, trouble, child))
            ended = {"assembled": "success", "time": "time"}.get(reports[-1]["why"], "failure")
            outcome.value = OUTCOMES.index(ended)  # what the operator types
            if env.live.any():  # the fixed part stands somewhere else now
                robot.save_axis(axis, setup, env.observer.axis[0], source="rehearsal")
                run.value += 1  # like `wbc start`
                time.sleep(0.5)
    finally:
        child.terminate()
        child.join(5)
    return reports


def _episode(player: _Robot, trouble: str, child: Any) -> dict[str, Any]:
    env, dt = player.env, 1.0 / HZ
    player.heard, k = None, 0
    late: list[float] = []
    waiting = time.monotonic()
    while player.target() is None:  # nothing moves before the node speaks
        player.speak()
        time.sleep(dt)
        if time.monotonic() - waiting > 20 or not child.is_alive():
            raise RuntimeError("the node says nothing")
    following = time.monotonic()
    truth = env.robots.truth()
    still = env.robots.hand.copy()
    reward, ended = np.zeros(1), np.zeros(1, dtype=bool)
    why = np.zeros(1, dtype=int)
    while not ended[0]:
        off = trouble and k * dt >= 2.0
        player.speak(
            policy=not (off and trouble == "policy"), state=not (off and trouble == "state")
        )
        got = player.target()
        assert got is not None and player.heard is not None
        late.append(time.monotonic() - player.heard[0])
        target, closed = got
        env.robots.tick(target, closed, env.live)
        env.closed, env.was_closed = closed, closed
        env.time += dt
        env._look()
        k += 1
        if k % env.every == 0:
            truth = env.robots.truth()
            _, ended, why = env._judge(truth, reward, ended, why, dt * env.every)
        if off and k * dt >= 5.0:
            break
        following += dt
        wait = following - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        elif wait < -0.05:
            following = time.monotonic()  # this computer is too slow for real time
    report = env._report(0, REASONS[why[0]], truth)
    moved = np.linalg.norm(env.robots.hand[0, :, :3, 3] - still[0, :, :3, 3], axis=1)
    report |= {
        "target_age_ms": [round(1e3 * float(np.percentile(late, p)), 1) for p in (50, 95, 100)],
        "seconds": k * dt,
        "last_push": env.view.push[0].round(1).tolist(),
        "moved_mm": (1e3 * moved).round(1).tolist(),
    }
    env._begin(0)
    if env.live.any():
        env._look()
    return report
