"""The learned policy as a source of the operator console: pictures and joint angles to a
policy server, its predicted hand poses to the WBC.

    cameras, rt/lowstate, rt/odom  ->  server (GR00T)  ->  chunk of hand poses  ->  Target

It takes the place of the Quest: it writes the same ``Target``, so the WBC, the lowlevel and
all their limits stay as they are. The server answers a few times a second; between two
answers the predicted steps are played at the WBC's rate. A chunk starts at the time its
pictures were taken, so the steps that passed while the model was thinking are skipped.

Nothing is sent before ``wbc start`` and after ``hold``. The WBC takes a second or two to start;
until it reports the target it follows (rt/wbctarget), the target is where the hands are, so
that it does not begin with a jump. When no new chunk comes the hands
finish the last one and stay there. After STARVED_S the node gives up, which makes the console
hold. The WBC follows the last target it got until then, so the last one sent is where the
hands are: one inside a part would be pushed at harder and harder.
"""

from __future__ import annotations

import contextlib
import math
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import cv2
import numpy as np
from unitree_sdk2py.idl.default import HGLowCmd_, HGLowState_

from g7_openarm_config.config import Topics
from g7_openarm_hommi.operator import ConsoleOperator, OperatorState
from g7_openarm_hommi.trajectory import AtomicTrajectory, TargetPoint, interpolate_target
from g7_openarm_idl import Odom, Target, array_to_point, array_to_pose
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_utils import ChannelFactoryInitialize, build_pub, build_sub
from g7_openarm_utils.layout.control_layout import ARM_JOINT, Joint, low_idx

from .client import PolicyClient, ServerError, observation
from .config import Config, LimitConfig, load
from .layout import CAMERAS, JOINTS, SIDES, FloatArray, from_9d, in_odom, resized, state_parts

FRESH_S = 0.3  # a picture or a joint angle older than this is not shown to the policy
STARVED_S = 3.0  # without a new chunk for this long, give up
SETUP_S = 30.0
ARM, GRIPS = [low_idx(j) for j in ARM_JOINT], [low_idx(Joint.L8), low_idx(Joint.R8)]


class NotReady(RuntimeError):
    """Something the policy needs is missing now; it may come back."""


# ------------------------------------------------------------------- targets


def decode(
    action: dict[str, FloatArray],
    base: FloatArray,
    began: float,
    step_s: float,
    look_at: tuple[float, float, float],
    kinematics: TcpKinematics,
) -> list[TargetPoint]:
    """A chunk in the base frame as targets in the odom frame. Step k is due at began + k."""
    if not all(np.isfinite(values).all() for values in action.values()):
        raise ValueError("the policy answered with numbers that are not finite")
    hands, grips = [], []
    for side in SIDES:
        if f"{side}_eef" in action:
            T = from_9d(action[f"{side}_eef"])
        else:
            T = kinematics.tcp(side, action[f"{side}_arm"])
        hands.append(in_odom(T, base))
        grips.append(np.clip(action[f"{side}_gripper"][:, 0], 0.0, 1.0))
    return [
        TargetPoint(began + k * step_s, tuple(left), tuple(right), float(gl), float(gr), look_at)
        for k, (left, right, gl, gr) in enumerate(
            zip(hands[0].tolist(), hands[1].tolist(), *grips, strict=True)
        )
    ]


def apart(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float]:
    """Between two poses: metres and degrees."""
    A, B = se3.from_pose(a), se3.from_pose(b)
    return math.dist(a[:3], b[:3]), float(se3.angle_deg(A @ se3.inv(B)))


class Limiter:
    """Follows the wanted target no faster than the limits; the hands and grippers separately."""

    def __init__(self, limits: LimitConfig) -> None:
        self._limits = limits
        self.last: TargetPoint | None = None

    def step(self, wanted: TargetPoint, dt: float) -> TargetPoint:
        last, limits = self.last, self._limits
        if last is not None:
            poses, grips = [], []
            for key in ("left_pose7", "right_pose7"):
                metres, degrees = apart(getattr(last, key), getattr(wanted, key))
                far = max(metres / limits.hand_m_s, degrees / limits.hand_deg_s) / dt
                part = min(1.0, 1.0 / far) if far > 0 else 1.0
                between = interpolate_target(
                    replace(last, execute_at=0.0), replace(wanted, execute_at=1.0), part
                )
                poses.append(getattr(between, key))
            for key in ("left_gripper_openness", "right_gripper_openness"):
                now, most = getattr(last, key), limits.gripper_per_s * dt
                grips.append(now + min(max(getattr(wanted, key) - now, -most), most))
            wanted = replace(
                wanted,
                left_pose7=poses[0],
                right_pose7=poses[1],
                left_gripper_openness=grips[0],
                right_gripper_openness=grips[1],
            )
        self.last = wanted
        return wanted


def to_message(point: TargetPoint) -> Target:
    return Target(
        array_to_pose(point.left_pose7),
        array_to_pose(point.right_pose7),
        point.left_gripper_openness,
        point.right_gripper_openness,
        array_to_point(point.look_at_point),
    )


# ------------------------------------------------------------------- pictures


class Eye:
    """One camera: its newest picture, RGB, and when it arrived."""

    def __init__(self, name: str, open_: Callable[[], Any], height: int) -> None:
        self.name, self._open, self._height = name, open_, height
        self._lock = threading.Lock()
        self._newest: tuple[np.ndarray, float] | None = None
        self._error = "no picture yet"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            camera = None
            try:
                camera = self._open()
                while not self._stop.is_set():
                    image, _ = camera.read()
                    now = time.monotonic()
                    small = cv2.cvtColor(resized(image, self._height), cv2.COLOR_BGR2RGB)
                    with self._lock:
                        self._newest = small, now
            except Exception as e:  # unplugged: the others go on, and it is opened again
                self._error = str(e) or type(e).__name__
            finally:
                if camera is not None:
                    camera.close()
            self._stop.wait(1.0)

    def look(self) -> np.ndarray:
        with self._lock:
            newest = self._newest
        if newest is None or time.monotonic() - newest[1] > FRESH_S:
            raise NotReady(f"camera {self.name}: {self._error if newest is None else 'silent'}")
        return newest[0]

    def close(self) -> None:
        self._stop.set()
        self._thread.join(2.0)


def open_eyes(names: list[str], height: int, fake: bool) -> list[Eye]:
    """The cameras as the console records them, so the policy sees what it was trained on."""
    from g7_openarm_monitor.task import cameras
    from g7_openarm_monitor.task.settings import load as load_console

    if unknown := set(names) - set(CAMERAS):
        raise ValueError(f"the model wants cameras we do not have: {', '.join(sorted(unknown))}")
    ours, theirs = load_console().cameras, cameras.hommi_section()
    kinds = dict.fromkeys(names, "realsense")
    if "head" in kinds:
        kinds["head"] = theirs.get("head_camera", "realsense")

    def opener(name: str) -> Callable[[], Any]:
        if fake:
            return lambda: cameras.Fake(name, ours.size, ours.fps)
        if kinds[name] == "zed2":
            return lambda: cameras.Zed2(ours.fps)
        serial = str(theirs.get(f"{name}_camera_serial", ""))
        return lambda: cameras.RealSense(serial, ours.size, ours.fps)

    return [Eye(name, opener(name), height) for name in names]


# ----------------------------------------------------------------------- node


class PolicyNode:
    def __init__(
        self,
        cfg: Config,
        target_topic: str,
        run_number: Any,
        eyes: Callable[[list[str], int], list[Any]],
        publish_hz: float,
    ) -> None:
        if not cfg.policy.task.strip():
            raise ValueError("policy.task in policy.toml is empty: write the demonstrated task")
        self._cfg, self._step_s = cfg, 1.0 / (cfg.policy.fps * cfg.policy.speed)
        self._publish_s = 1.0 / publish_hz
        self._operator = ConsoleOperator(run_number)
        self._kinematics = TcpKinematics()
        self._lock = threading.Lock()
        self._state: tuple[HGLowState_, float] | None = None
        self._odom: Odom | None = None
        self._grips: tuple[float, float] | None = None  # as last commanded
        self._followed = 0.0  # when the WBC last followed a target
        self._look_at = self._default_look_at()

        self._client = PolicyClient(cfg.server.host, cfg.server.port, cfg.server.timeout_s)
        try:
            wants = self._client.modality()
        except TimeoutError as e:
            raise RuntimeError(f"{e}: is the policy server running?") from e
        self._state_keys = wants["state"]["modality_keys"]
        self.horizon = len(wants["action"]["delta_indices"])
        if len(wants["video"]["delta_indices"]) != 1:
            raise ValueError("the model wants earlier pictures too, which this node does not keep")

        self._trajectory = AtomicTrajectory()
        self._limiter = Limiter(cfg.limits)
        self._playing = 0  # the run number the trajectory belongs to
        self._since = 0.0  # when that run began
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self.latency_s = 0.0
        self._publishers = [build_pub(t, Target) for t in (target_topic, Topics.policytarget)]
        self._subs = [
            build_sub(Topics.lowstate, HGLowState_, self._on_state),
            build_sub(Topics.lowcmd, HGLowCmd_, self._on_cmd),
            build_sub(Topics.odom, Odom, self._on_odom),
            build_sub(Topics.wbctarget, Target, self._on_followed),
        ]
        self._eyes = eyes(wants["video"]["modality_keys"], cfg.policy.image_height)
        self._threads = [
            threading.Thread(target=self._guard, args=(loop,), daemon=True)
            for loop in (self._think, self._publish)
        ]

    @staticmethod
    def _default_look_at() -> tuple[float, float, float]:
        from g7_openarm_mujoco.mujoco_node import load_hand_default_pose

        point = load_hand_default_pose().look_at_point  # the head does not move, as with the Quest
        return point.x, point.y, point.z

    # --------------------------------------------------------------- messages

    def _on_state(self, msg: HGLowState_) -> None:
        self._state = msg, time.monotonic()

    def _on_odom(self, msg: Odom) -> None:
        self._odom = msg

    def _on_cmd(self, msg: HGLowCmd_) -> None:
        self._grips = msg.motor_cmd[GRIPS[0]].q, msg.motor_cmd[GRIPS[1]].q

    def _on_followed(self, _: Target) -> None:
        self._followed = time.monotonic()

    # --------------------------------------------------------------- thinking

    def _measure(self) -> tuple[dict[str, FloatArray], FloatArray, TargetPoint]:
        """The parts of the state, the base pose, and a target that keeps the hands in place."""
        state, odom = self._state, self._odom
        if state is None or odom is None or time.monotonic() - state[1] > FRESH_S:
            raise NotReady("rt/lowstate or rt/odom does not arrive")
        msg, arrived = state
        q = np.array([[msg.motor_state[i].q for i in ARM]])
        tau = np.array([[msg.motor_state[i].tau_est for i in ARM]])
        grip = np.array([[msg.motor_state[i].q for i in GRIPS]])
        p, o = odom.position, odom.quaternion
        base = np.array([p.x, p.y, p.z, o.w, o.x, o.y, o.z])
        hands = [in_odom(self._kinematics.tcp(s, q[0, JOINTS[s]]), base).tolist() for s in SIDES]
        # What a gripper holds, it holds by a command that is more closed than it can get.
        grips = self._grips or grip[0].tolist()
        here = TargetPoint(arrived, tuple(hands[0]), tuple(hands[1]), *grips, self._look_at)
        return state_parts(self._kinematics, q, tau, grip), base, here

    def _observe(self) -> tuple[dict[str, Any], FloatArray, TargetPoint]:
        """What the policy is shown, the base pose, and where the hands are now."""
        images = {eye.name: eye.look()[None] for eye in self._eyes}
        parts, base, here = self._measure()
        now = {key: parts[key][0] for key in self._state_keys}
        return observation(images, now, self._cfg.policy.task.strip()), base, here

    def _ask(self) -> tuple[list[TargetPoint], TargetPoint]:
        shown, base, here = self._observe()
        began = time.monotonic()
        action = self._client.action(shown)
        self.latency_s = time.monotonic() - began
        step, look = self._step_s, self._look_at
        return decode(action, base, began, step, look, self._kinematics), here

    def prepare(self) -> None:
        """Waits for the streams, and asks once: a model's first answer is its slowest."""
        deadline = time.monotonic() + SETUP_S
        while True:
            try:
                self._ask()
                break
            except (NotReady, TimeoutError) as e:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"not ready after {SETUP_S:.0f} s: {e}") from e
                self._stop.wait(0.2)
        for thread in self._threads:
            thread.start()

    def _begin(self, run: int, chunk: list[TargetPoint], here: TargetPoint, now: float) -> None:
        """The first chunk of a run is reached from where the hands are, or refused."""
        limits = self._cfg.limits
        at = min(max(round((now - chunk[0].execute_at) / self._step_s), 0), len(chunk) - 1)
        for side in SIDES:
            metres, degrees = apart(
                getattr(chunk[at], f"{side}_pose7"), getattr(here, f"{side}_pose7")
            )
            if metres > limits.start_m or degrees > limits.start_deg:
                raise RuntimeError(
                    f"not started: the policy wants the {side} hand {metres * 100:.0f} cm and "
                    f"{degrees:.0f} deg from where it is; bring it to where the trials began"
                )
        self._trajectory.hold(here, now=now)
        self._limiter.last = here
        self._playing, self._since = run, now

    def _think(self) -> None:
        run, fed, problem, told = 0, 0.0, "", False
        while not self._stop.is_set():
            began = time.monotonic()
            if self._operator.state is not OperatorState.RUNNING:
                run = 0
                self._stop.wait(0.02)
                continue
            if self._operator.generation != run:
                run, fed, problem, told = self._operator.generation, began, "", False
            try:
                chunk, here = self._ask()
            except (NotReady, TimeoutError, ServerError) as e:
                problem = str(e)
                print(f"no chunk: {problem}", flush=True)
                if time.monotonic() - fed > STARVED_S:
                    raise RuntimeError(f"no answer for {STARVED_S:.0f} s: {problem}") from e
                self._stop.wait(0.1)
                continue
            with self._lock:
                now = time.monotonic()
                if self._operator.generation != run:
                    continue  # stopped while the model was thinking
                if self._playing != run:
                    self._begin(run, chunk, here, now)
                following = self._followed > self._since
                late = 0
                if following:
                    late = self._trajectory.replace(chunk, now=now, latency_compensation=True)
            fed = now
            if late >= len(chunk):
                print(f"all {late} steps were over when the answer came", flush=True)
            if not following and not told and now - self._since > STARVED_S:
                told = True
                print("the hands wait: rt/wbctarget does not arrive from the WBC", flush=True)
            pause = self._cfg.policy.replan_s if following else 0.0
            self._stop.wait(max(began + pause - time.monotonic(), 0.02))

    def _send(self, point: TargetPoint) -> None:
        message = to_message(point)
        for publisher in self._publishers:
            publisher.Write(message)

    def _publish(self) -> None:
        due = last = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            with self._lock:
                running = self._playing and self._playing == self._operator.generation
                wanted = self._trajectory.sample(now=now) if running else None
                if wanted is not None:
                    point = self._limiter.step(wanted, min(max(now - last, 1e-3), 0.05))
                    self._send(point)
            last = now
            due = max(due + self._publish_s, now)
            self._stop.wait(max(due - time.monotonic(), 0.0))

    # ------------------------------------------------------------------- life

    def _guard(self, loop: Callable[[], None]) -> None:
        try:
            loop()
        except BaseException as e:
            self._error = self._error or e
            self._stop.set()
            self._stay()

    def _stay(self) -> None:
        """The last thing sent when the node fails while the hands follow it."""
        with self._lock:
            if self._playing and self._playing == self._operator.generation:
                self._playing = 0
                with contextlib.suppress(NotReady):
                    self._send(self._measure()[2])

    def check(self) -> None:
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        self._stop.set()
        for thread in self._threads:
            if thread.is_alive():
                thread.join(self._cfg.server.timeout_s + 1.0)
        for sub in self._subs:
            sub.Close()
        for eye in self._eyes:
            eye.close()
        self._client.close()


def main(target_topic: str, run_number: Any, ready: Any = None, fake_cameras: bool = False) -> None:
    from g7_openarm_hommi.config import config as hommi

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    ChannelFactoryInitialize(hommi.dds.domain_id, hommi.dds.interface)
    node = PolicyNode(
        load(),
        target_topic,
        run_number,
        lambda names, height: open_eyes(names, height, fake_cameras),
        hommi.publish_hz,
    )
    try:
        node.prepare()
        print(
            f"policy ready: {node.horizon} steps in {node.latency_s * 1e3:.0f} ms; wbc start",
            flush=True,
        )
        if ready is not None:
            ready.set()
        while not stop.wait(0.2):
            node.check()
    finally:
        node.close()
