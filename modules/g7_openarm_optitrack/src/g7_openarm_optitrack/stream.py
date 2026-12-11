"""Live robot joint angles and OptiTrack poses, read back on one clock.

The robot's rt/lowstate arrives on the robot DDS domain. The mocap4ros2
driver publishes one geometry_msgs/PoseStamped per rigid body on its ROS 2
domain; CycloneDDS reads those directly (ROS 2 topic /x is DDS topic rt/x), so
no rclpy is needed and both domains live in this one process.
"""

from __future__ import annotations

import bisect
import threading
import time
from collections import deque
from collections.abc import Callable

import numpy as np
from cyclonedds.core import Listener
from cyclonedds.domain import Domain, DomainParticipant
from cyclonedds.qos import Policy, Qos
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from unitree_sdk2py.idl.default import HGLowState_
from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import PoseStamped_

from g7_openarm_config.config import Topics
from g7_openarm_utils import ChannelFactoryInitialize, build_sub
from g7_openarm_utils.layout import low_idx

from .config import OptiTrackConfig
from .dataset import Sample
from .kinematics import ARM_JOINTS

HORIZON_S = 3.0  # history kept per stream
MAX_GAP_S = 0.1  # never interpolate across a dropout longer than this
STAMP_TOLERANCE_S = 1.0  # driver stamps further than this from our clock are not trusted
# A rigid body Motive does not track arrives as all zeros or as its last pose repeated
# bit for bit; a tracked body always jitters, so this many identical frames mean untracked.
FROZEN_REPEATS = 12  # 100 ms at 120 Hz
UNTRACKED_HOLD_S = 0.5  # status keeps saying "untracked" this long after a rejected frame


class _Series:
    """Time-stamped vectors from one stream, interpolated at any time in between."""

    def __init__(self, is_pose: bool) -> None:
        self._is_pose = is_pose
        self._t: deque[float] = deque()
        self._v: deque[np.ndarray] = deque()
        self._lock = threading.Lock()
        self._arrivals = 0
        self._rejected_at = -np.inf

    def reject(self) -> None:
        """Note a frame dropped because its rigid body is not tracked."""
        self._rejected_at = time.monotonic()

    def untracked(self) -> bool:
        return time.monotonic() - self._rejected_at < UNTRACKED_HOLD_S

    def append(self, t: float, value: np.ndarray) -> None:
        with self._lock:
            if self._t and t <= self._t[-1]:
                return
            self._t.append(t)
            self._v.append(value)
            self._arrivals += 1
            while self._t and self._t[0] < t - HORIZON_S:
                self._t.popleft()
                self._v.popleft()

    def newest(self) -> float | None:
        with self._lock:
            return self._t[-1] if self._t else None

    def take_arrivals(self) -> int:
        with self._lock:
            n, self._arrivals = self._arrivals, 0
            return n

    def at(self, t: float) -> np.ndarray | None:
        with self._lock:
            times = list(self._t)
            k = bisect.bisect_left(times, t)
            if k < len(times) and times[k] == t:
                return self._v[k].copy()
            if k == 0 or k == len(times) or times[k] - times[k - 1] > MAX_GAP_S:
                return None
            t0, t1 = times[k - 1], times[k]
            v0, v1 = self._v[k - 1], self._v[k]
        a = (t - t0) / (t1 - t0)
        if not self._is_pose:
            return (1.0 - a) * v0 + a * v1
        q0, q1 = v0[3:], v1[3:]
        if np.dot(q0, q1) < 0.0:
            q1 = -q1
        q = (1.0 - a) * q0 + a * q1  # nlerp: frames are ~8 ms apart
        return np.concatenate([(1.0 - a) * v0[:3] + a * v1[:3], q / np.linalg.norm(q)])


def _domain_xml(interface: str) -> str:
    if interface:
        nic = f'<NetworkInterface name="{interface}" priority="default" multicast="default"/>'
    else:
        nic = '<NetworkInterface autodetermine="true" priority="default" multicast="default"/>'
    return (
        '<?xml version="1.0" encoding="UTF-8" ?><CycloneDDS><Domain Id="any"><General>'
        f"<Interfaces>{nic}</Interfaces></General></Domain></CycloneDDS>"
    )


class LiveStreams:
    def __init__(
        self,
        cfg: OptiTrackConfig,
        arms: tuple[str, ...],
        use_stamp: bool = True,
        log: Callable[[str], None] = print,
    ) -> None:
        self.cfg = cfg
        self.arms = arms
        self.roles = ("base", *arms)
        self._use_stamp = use_stamp
        self._log = log
        self._joint_idx = {arm: [low_idx(j) for j in ARM_JOINTS[arm]] for arm in arms}
        self._joints = {arm: _Series(is_pose=False) for arm in arms}
        self._mocap = {role: _Series(is_pose=True) for role in self.roles}
        self._rate_t = time.monotonic()
        self._rates: dict[str, float] = {}

        ChannelFactoryInitialize(cfg.dds.domain_id, cfg.dds.interface)
        self._lowstate_sub = build_sub(Topics.lowstate, HGLowState_, self._on_lowstate)

        if cfg.domain_id == cfg.dds.domain_id:
            self._domain = None  # share the robot's domain (and its network interface)
        else:
            self._domain = Domain(cfg.domain_id, _domain_xml(cfg.interface))
        self._participant = DomainParticipant(cfg.domain_id)
        qos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(64))
        self._readers = []
        for role in self.roles:
            topic = Topic(self._participant, cfg.topic(role), PoseStamped_)
            listener = Listener(on_data_available=self._pose_handler(role))
            self._readers.append(DataReader(self._participant, topic, qos, listener=listener))

    def describe(self) -> str:
        dds = self.cfg.dds
        opti_if = self.cfg.interface or "auto"
        topics = ", ".join("/" + self.cfg.topic(r).removeprefix("rt/") for r in self.roles)
        return (
            f"robot: rt/lowstate on DDS domain {dds.domain_id} via '{dds.interface}'\n"
            f"OptiTrack: {topics} on ROS_DOMAIN_ID {self.cfg.domain_id} via '{opti_if}'"
        )

    def _on_lowstate(self, msg: HGLowState_) -> None:
        t = time.time()
        for arm, idx in self._joint_idx.items():
            self._joints[arm].append(t, np.array([msg.motor_state[i].q for i in idx]))

    def _pose_handler(self, role: str) -> Callable[[DataReader], None]:
        series = self._mocap[role]

        last: list = [None, 0]  # previous pose, how often it repeated

        def handle(reader: DataReader) -> None:
            now = time.time()
            for msg in reader.take(N=256):
                if not isinstance(msg, PoseStamped_):
                    continue
                p, o = msg.pose.position, msg.pose.orientation
                value = np.array([p.x, p.y, p.z, o.w, o.x, o.y, o.z])
                last[1] = last[1] + 1 if np.array_equal(value, last[0]) else 0
                last[0] = value
                if not value[:3].any() or last[1] >= FROZEN_REPEATS:
                    series.reject()
                    continue
                t = now
                if self._use_stamp:
                    stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                    if abs(stamp - now) < STAMP_TOLERANCE_S:
                        t = stamp  # driver time minus Motive's latency
                    else:
                        self._use_stamp = False
                        self._log(
                            f"OptiTrack stamps are {stamp - now:+.2f} s from this clock: "
                            "using arrival time instead"
                        )
                series.append(t, value)

        return handle

    def _all_series(self) -> dict[str, _Series]:
        named = {Topics.lowstate: next(iter(self._joints.values()))}
        named.update({self.cfg.body(role): self._mocap[role] for role in self.roles})
        return named

    def latest_common_time(self) -> float | None:
        """Newest time every stream has reached (interpolation is possible up to here)."""
        newest = [s.newest() for s in (*self._joints.values(), *self._mocap.values())]
        if any(t is None for t in newest):
            return None
        return min(newest)  # type: ignore[type-var]

    def sample_at(self, t: float) -> Sample | None:
        q = {arm: self._joints[arm].at(t) for arm in self.arms}
        mocap = {role: self._mocap[role].at(t) for role in self.roles}
        if any(v is None for v in (*q.values(), *mocap.values())):
            return None
        return Sample(t=t, q=q, mocap=mocap)  # type: ignore[arg-type]

    def status(self) -> list[tuple[str, float, float | None]]:
        """(stream, rate [Hz], age [s] or None) for every stream, rates since the last call."""
        now_mono = time.monotonic()
        elapsed = now_mono - self._rate_t
        if elapsed >= 0.5 or not self._rates:
            self._rate_t = now_mono
            for name, series in self._all_series().items():
                self._rates[name] = series.take_arrivals() / max(elapsed, 1e-3)
        now = time.time()
        out = []
        for name, series in self._all_series().items():
            newest = series.newest()
            out.append((name, self._rates.get(name, 0.0), None if newest is None else now - newest))
        return out

    def snapshot(self) -> list[tuple[str, float | None, bool]]:
        """(stream, age [s] or None, untracked) for every stream; safe from any thread."""
        now = time.time()
        out = []
        for name, series in self._all_series().items():
            newest = series.newest()
            out.append((name, None if newest is None else now - newest, series.untracked()))
        return out

    def status_line(self) -> str:
        parts = []
        series = self._all_series()
        for name, rate, age in self.status():
            if series[name].untracked():
                parts.append(f"{name}: UNTRACKED in Motive")
            elif age is None:
                parts.append(f"{name}: waiting")
            elif age > 0.5:
                parts.append(f"{name}: stale {age:.1f}s")
            else:
                parts.append(f"{name}: {rate:.0f} Hz")
        return " | ".join(parts)


class Sampler(threading.Thread):
    """Calls ``on_sample`` with a synchronised sample at up to ``hz``."""

    def __init__(self, streams: LiveStreams, hz: float, on_sample: Callable[[Sample], None]):
        super().__init__(name="optitrack-sampler", daemon=True)
        self._streams = streams
        self._interval = 1.0 / hz
        self._on_sample = on_sample
        self._stop_event = threading.Event()

    def run(self) -> None:
        last = -np.inf
        while not self._stop_event.wait(self._interval):
            t = self._streams.latest_common_time()
            if t is None or t <= last:
                continue
            sample = self._streams.sample_at(t)
            if sample is not None:
                last = t
                self._on_sample(sample)

    def stop(self) -> None:
        """Stop and wait, so no sample reaches ``on_sample`` after this returns."""
        self._stop_event.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=2.0)
