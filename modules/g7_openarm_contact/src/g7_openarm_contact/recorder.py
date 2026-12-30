"""Records the raw streams of one trial from DDS (recording.py has the format).

    robot domain       rt/lowstate, rt/lowcmd and the topics of OPTIONAL, stamped when they arrive
    OptiTrack domain   one PoseStamped per rigid body, with the driver's own stamp

This only listens: it never publishes, so it cannot move the robot. Every message
is kept as it came, untracked frames included; `process` sorts them out. Besides
the format's streams a recording holds under ``extra_``:

    state_tick, state_status   the hardware's cycle counter and status bits (hardware_link.py)
    state_imu                  base orientation from the IMU, w x y z
    cmd_tick                   the cycle a command was computed from
    mocap_<body>_arrival       when each frame arrived here, on this computer's clock
    target_t, target_left, target_right, target_grip, target_look_at
                               the hand poses the WBC followed (x y z qw qx qy qz in the odom
                               frame), the openness of the grippers and the head's look-at point
    policy_*                   the same as a policy asked for it, before any correction
    odom_t, odom_pose, odom_twist   the base in the odom frame, and its velocity

The last three are there only while something sends them; no recording needs them.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from g7_openarm_utils.hardware_link import (
    CMD_TICK_SLOT,
    STATUS_CMD_HOLD,
    STATUS_MOTOR_LOST,
    STATUS_SLOT,
)

from .clean import valid_frames
from .config import ContactConfig
from .recording import CMD_FIELDS, STATE_FIELDS, BodyTrack, RawRecording, RobotStream
from .smoothing import runs

if TYPE_CHECKING:
    from g7_openarm_optitrack.config import OptiTrackConfig

ROBOT_HZ = 100.0  # what the arms' streams should run at
# Motive runs at up to 120 Hz, and in the lab 90 frames per second arrive of every rigid body.
MOCAP_LEAST_HZ = 60.0
STALE_S = 0.5  # a stream this long silent is not there
LOST_REPEATS = 12  # frames (0.1 s) with the same pose: not a short dropout any more
RATE_WINDOW_S = 1.0
MAX_LATENCY_S = 0.08  # a stamp this far or less behind the arrival is on this clock
MAX_STAMP_SPREAD_S = 0.05  # stamps that wander more than this against the arrival are no clock
OPTIONAL = ("target", "policy", "odom")  # streams that may be missing


@dataclass
class _Stream:
    """What one topic sent: (arrival, values) of a recording, and arrivals for the status."""

    rows: list[tuple] = field(default_factory=list)
    recent: deque[float] = field(default_factory=lambda: deque(maxlen=400))
    repeats: int = 0  # how often a rigid body's pose has now been the same bit for bit
    last: tuple = ()

    def rate(self, now: float) -> float:
        return sum(now - t < RATE_WINDOW_S for t in list(self.recent)) / RATE_WINDOW_S

    def alive(self, now: float) -> bool:
        return bool(self.recent) and now - self.recent[-1] < STALE_S


class TrialStreams:
    """Subscribes to every stream; keeps what arrives between ``start`` and ``stop``."""

    def __init__(
        self,
        opti: OptiTrackConfig,
        cfg: ContactConfig,
        robot: bool = True,
        hands: bool = True,
        bodies: Mapping[str, str] | None = None,
    ) -> None:
        """``robot``: also the robot's topics. ``hands``: also base and grippers.
        ``bodies``: these instead, as name in the recording -> rigid body in Motive."""
        from cyclonedds.core import Listener
        from cyclonedds.domain import Domain, DomainParticipant
        from cyclonedds.qos import Policy, Qos
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
        from unitree_sdk2py.idl.default import HGLowCmd_, HGLowState_
        from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import PoseStamped_

        from g7_openarm_config.config import Topics
        from g7_openarm_idl import Odom, Target
        from g7_openarm_optitrack.stream import _domain_xml
        from g7_openarm_utils import ChannelFactoryInitialize, build_sub
        from g7_openarm_utils.layout.control_layout import ARM_JOINT, Joint, low_idx

        self.opti = opti
        if bodies is None:
            bodies = {role: opti.body(role) for role in ("base", "left", "right")} if hands else {}
            bodies |= {"bolt": cfg.record.bolt_body, "nut": cfg.record.nut_body}
        self.bodies: dict[str, str] = {}
        self._lock = threading.Lock()
        self._recording = False
        self._started = 0.0
        self._streams: dict[str, _Stream] = {}
        self._arm = [low_idx(joint) for joint in ARM_JOINT]
        self._grip = [low_idx(Joint.L8), low_idx(Joint.R8)]
        self._subs = []
        if robot:
            self._streams |= {name: _Stream() for name in ("state", "cmd", *OPTIONAL)}
            ChannelFactoryInitialize(opti.dds.domain_id, opti.dds.interface)
            self._subs = [
                build_sub(Topics.lowstate, HGLowState_, self._on_state),
                build_sub(Topics.lowcmd, HGLowCmd_, self._on_cmd),
                build_sub(Topics.wbctarget, Target, partial(self._on_target, "target")),
                build_sub(Topics.policytarget, Target, partial(self._on_target, "policy")),
                build_sub(Topics.odom, Odom, self._on_odom),
            ]

        self._domain = None
        if not robot or opti.domain_id != opti.dds.domain_id:
            self._domain = Domain(opti.domain_id, _domain_xml(opti.interface))
        self._participant = DomainParticipant(opti.domain_id)
        qos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(256))
        self._readers: dict[str, Any] = {}

        def read(body: str, name: str) -> None:
            topic = Topic(self._participant, self._topic(name), PoseStamped_)
            listener = Listener(on_data_available=self._pose_handler(body, PoseStamped_))
            self._readers[body] = DataReader(self._participant, topic, qos, listener=listener)

        self._read = read
        for body, name in bodies.items():
            self.add_body(body, name)

    def add_body(self, body: str, name: str) -> None:
        """Also subscribes to the rigid body ``name`` in Motive, recorded as ``body``."""
        with self._lock:
            robot = {k: v for k, v in self._streams.items() if not k.startswith("mocap_")}
            seen = {k: v for k, v in self._streams.items() if k not in robot}
            self._streams = seen | {f"mocap_{body}": _Stream()} | robot
        self.bodies[body] = name
        self._read(body, name)

    def remove_body(self, body: str) -> None:
        """Forgets a rigid body that nobody sends any more. Not while a trial is recorded."""
        self._readers.pop(body, None)  # unsubscribes
        with self._lock:
            self._streams = {k: v for k, v in self._streams.items() if k != f"mocap_{body}"}
        self.bodies = {k: v for k, v in self.bodies.items() if k != body}

    def _topic(self, name: str) -> str:
        return f"rt/{self.opti.topic_prefix.strip('/')}/{name.strip('/')}"

    def describe(self) -> str:
        names = ", ".join(f"/{self._topic(n).removeprefix('rt/')}" for n in self.bodies.values())
        lines = [
            f"OptiTrack: {names} on ROS_DOMAIN_ID {self.opti.domain_id} "
            f"via '{self.opti.interface or 'auto'}'"
        ]
        if "state" in self._streams:
            dds = self.opti.dds
            lines.append(
                f"robot: rt/lowstate, rt/lowcmd on DDS domain {dds.domain_id} via '{dds.interface}'"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------- messages

    def _keep(self, name: str, arrival: float, row: tuple) -> None:
        if (stream := self._streams.get(name)) is None:
            return  # of a body that was removed a moment ago
        stream.recent.append(arrival)
        with self._lock:
            if self._recording:
                stream.rows.append((arrival, *row))

    def _on_state(self, msg: Any) -> None:
        now = time.time()
        motors = [msg.motor_state[i] for i in self._arm + self._grip]
        self._keep(
            "state",
            now,
            (
                *(m.q for m in motors),
                *(m.dq for m in motors),
                *(m.tau_est for m in motors),
                msg.tick,
                msg.reserve[STATUS_SLOT],
                *msg.imu_state.quaternion,
            ),
        )

    def _on_cmd(self, msg: Any) -> None:
        now = time.time()
        motors = [msg.motor_cmd[i] for i in self._arm]
        self._keep(
            "cmd",
            now,
            (
                *(m.q for m in motors),
                *(m.dq for m in motors),
                *(m.tau for m in motors),
                *(m.kp for m in motors),
                *(m.kd for m in motors),
                *(msg.motor_cmd[i].q for i in self._grip),
                msg.reserve[CMD_TICK_SLOT],
            ),
        )

    def _on_target(self, name: str, msg: Any) -> None:
        now = time.time()
        look = msg.look_at_point
        hands = (*_pose(msg.left_target), *_pose(msg.right_target))
        grips = (msg.left_gripper, msg.right_gripper)
        self._keep(name, now, (*hands, *grips, look.x, look.y, look.z))

    def _on_odom(self, msg: Any) -> None:
        now = time.time()
        p, o, v, w = msg.position, msg.quaternion, msg.velocity, msg.angular_velocity
        self._keep("odom", now, (p.x, p.y, p.z, o.w, o.x, o.y, o.z, v.x, v.y, v.z, w.x, w.y, w.z))

    def _pose_handler(self, body: str, kind: Any) -> Callable[[Any], None]:
        name = f"mocap_{body}"
        stream = self._streams[name]

        def handle(reader: Any) -> None:
            now = time.time()
            for msg in reader.take(N=256):
                if not isinstance(msg, kind):
                    continue
                pose = _pose(msg.pose)
                stream.repeats = stream.repeats + 1 if pose == stream.last else 0
                stream.last = pose
                stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                self._keep(name, now, (stamp, *pose))

        return handle

    # --------------------------------------------------------------- status

    def status(self) -> dict[str, str]:
        """What is wrong with each stream now, "" when nothing is."""
        now, out = time.time(), {}
        for name, stream in self._streams.items():
            problem = ""
            if name in OPTIONAL and not stream.alive(now):
                continue
            if not stream.alive(now):
                problem = "nothing arrives"
            elif name.startswith("mocap_") and (
                stream.repeats >= LOST_REPEATS or not any(stream.last[:3])
            ):
                problem = "not tracked in Motive"
            out[name.removeprefix("mocap_")] = problem
        return out

    def status_line(self) -> str:
        """Problems first: a terminal may cut the end off."""
        now = time.time()
        by_problem: dict[str, list[str]] = {}
        for name, problem in self.status().items():
            by_problem.setdefault(problem, []).append(name)
        fine = by_problem.pop("", [])
        rates = {k.removeprefix("mocap_"): s.rate(now) for k, s in self._streams.items()}
        parts = [f"{problem.upper()}: {', '.join(names)}" for problem, names in by_problem.items()]
        if fine:
            parts.append("Hz: " + " ".join(f"{name} {rates[name]:.0f}" for name in fine))
        return " | ".join(parts)

    # ------------------------------------------------------------ recording

    def start(self) -> None:
        with self._lock:
            for stream in self._streams.values():
                stream.rows = []
            self._started = time.time()
            self._recording = True

    def seconds(self) -> float:
        return time.time() - self._started if self._recording else 0.0

    def stop(self, meta: dict[str, Any]) -> RawRecording:
        with self._lock:
            self._recording = False
            rows = {name: stream.rows for name, stream in self._streams.items()}
            for stream in self._streams.values():
                stream.rows = []
        return assemble(rows, meta)

    def close(self) -> None:
        for sub in self._subs:
            sub.Close()
        self._readers.clear()


def _pose(msg: Any) -> tuple[float, ...]:
    p, o = msg.position, msg.orientation
    return p.x, p.y, p.z, o.w, o.x, o.y, o.z


# --------------------------------------------------------- rows to a recording


def mocap_times(stamps: list[np.ndarray], arrivals: list[np.ndarray]) -> tuple[str, float]:
    """How to time OptiTrack frames, one way for all bodies: ("stamp", seconds to add to the
    driver's stamps) or ("arrival", 0).

    The stamps are better, they do not carry the jitter of the network. A driver on
    another computer may have another clock; its offset is then taken from the arrivals.
    What is left is a constant that ``process`` measures anyway (sync.py).
    """
    if not stamps or not sum(map(len, stamps)):
        return "arrival", 0.0
    late = np.concatenate(arrivals) - np.concatenate(stamps)
    low, middle, high = np.percentile(late, [5, 50, 95])
    if high - low > MAX_STAMP_SPREAD_S or any(np.median(np.diff(s)) <= 0 for s in stamps):
        return "arrival", 0.0
    return "stamp", 0.0 if -0.005 <= middle <= MAX_LATENCY_S else float(middle)


def _columns(rows: list[tuple], widths: dict[str, int]) -> dict[str, np.ndarray]:
    data = np.array(rows, dtype=np.float64).reshape(len(rows), sum(widths.values()))
    edges = np.cumsum([0, *widths.values()])
    return {k: data[:, a:b] for k, a, b in zip(widths, edges[:-1], edges[1:], strict=True)}


def assemble(rows: dict[str, list[tuple]], meta: dict[str, Any]) -> RawRecording:
    """The rows TrialStreams kept, as a recording. Streams with nothing in them are left out."""
    extra: dict[str, np.ndarray] = {}
    frames = {
        name.removeprefix("mocap_"): np.array(kept, dtype=np.float64)
        for name, kept in rows.items()
        if name.startswith("mocap_") and len(kept) > 2
    }
    clock, offset = mocap_times(
        [f[:, 1] for f in frames.values()], [f[:, 0] for f in frames.values()]
    )
    mocap = {}
    for body, frame in frames.items():
        t = frame[:, 1] + offset if clock == "stamp" else frame[:, 0]
        # Best-effort frames can overtake each other; drop the late one.
        ahead = np.concatenate([[True], t[1:] > np.maximum.accumulate(t)[:-1]])
        mocap[body] = BodyTrack(t[ahead], frame[ahead, 2:])
        extra[f"mocap_{body}_arrival"] = frame[ahead, 0]
    meta = meta | {"mocap_clock": clock, "mocap_clock_offset_s": offset}

    state = cmd = None
    if len(rows.get("state", [])) > 2:
        both = {"t": 1}
        for key in ("q", "dq", "tau"):
            both |= {key: 14, {"q": "grip", "dq": "grip_dq", "tau": "grip_tau"}[key]: 2}
        c = _columns(rows["state"], both | {"tick": 1, "status": 1, "imu": 4})
        state = RobotStream(c["t"][:, 0], {k: c[k] for k in STATE_FIELDS})
        extra["state_tick"] = c["tick"][:, 0].astype(np.int64)
        extra["state_status"] = c["status"][:, 0].astype(np.int64)
        extra["state_imu"] = c["imu"]
    if len(rows.get("cmd", [])) > 2:
        c = _columns(rows["cmd"], {"t": 1} | CMD_FIELDS | {"tick": 1})
        cmd = RobotStream(c["t"][:, 0], {k: c[k] for k in CMD_FIELDS})
        extra["cmd_tick"] = c["tick"][:, 0].astype(np.int64)
    hands = {"left": 7, "right": 7, "grip": 2, "look_at": 3}
    kinds = {"target": hands, "policy": hands, "odom": {"pose": 7, "twist": 6}}
    for name, widths in kinds.items():
        if len(rows.get(name, [])) > 2:
            c = _columns(rows[name], {"t": 1} | widths)
            extra[f"{name}_t"] = c.pop("t")[:, 0]
            extra |= {f"{name}_{key}": value for key, value in c.items()}
    return RawRecording(meta, mocap, state, cmd, extra=extra)


# -------------------------------------------------------------------- checks


def _gap(t: np.ndarray) -> float:
    return float(np.max(np.diff(t))) if len(t) > 1 else np.inf


def inspect(
    rec: RawRecording,
    cfg: ContactConfig,
    robot: bool,
    hands: bool,
    bodies: Sequence[str] | None = None,
) -> list[str]:
    """What is wrong with a recording, while the trial can still be repeated.
    ``bodies``: the rigid bodies it needs, where it is not one of an assembly."""
    out = []
    if bodies is None:
        bodies = ("bolt", "nut", *(("base", "left", "right") if hands else ()))
    for body in bodies:
        track = rec.mocap.get(body)
        if track is None:
            out.append(f"{body}: no frames")
            continue
        rate = (len(track.t) - 1) / (track.t[-1] - track.t[0])
        if rate < MOCAP_LEAST_HZ:
            out.append(f"{body}: only {rate:.0f} frames per second")
        ok = valid_frames(track, cfg.clean)
        if np.mean(ok) < 0.95:
            longest = max((b - a for a, b in runs(~ok)), default=0) / rate
            out.append(f"{body}: tracked {np.mean(ok):.0%}, longest dropout {longest:.1f} s")
    if rec.meta.get("mocap_clock") == "arrival":
        out.append("the OptiTrack stamps are no clock: frames are timed by their arrival")
    elif rec.meta.get("mocap_clock_offset_s"):
        out.append(
            f"the OptiTrack driver's clock is {-rec.meta['mocap_clock_offset_s']:+.2f} s from "
            "this computer's: taken off; run both on one computer or synchronise them"
        )
    if not robot:
        return out
    for name, stream in (("rt/lowstate", rec.state), ("rt/lowcmd", rec.cmd)):
        if stream is None:
            out.append(f"{name}: no messages")
            continue
        rate = (len(stream.t) - 1) / (stream.t[-1] - stream.t[0])
        if rate < 0.9 * ROBOT_HZ or _gap(stream.t) > cfg.clean.max_gap:
            out.append(f"{name}: {rate:.0f} Hz, longest gap {_gap(stream.t) * 1e3:.0f} ms")
    status = rec.extra.get("state_status", np.zeros(0, dtype=np.int64))
    for bit, text in (
        (STATUS_CMD_HOLD, "the hardware ignored rt/lowcmd and held the joints"),
        (STATUS_MOTOR_LOST, "a motor missed its feedback"),
    ):
        if len(status) and np.any(status & bit):
            out.append(f"{text} for {np.mean((status & bit) != 0):.1%} of the time")
    return out
