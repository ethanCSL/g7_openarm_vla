"""Where the streams come from: the running robot and OptiTrack, or a recording played back.

Both hand out the last seconds as a RawRecording, so everything after this is the same.
Nothing here publishes: these are the recorder's own subscribers.

No task is known here. Every rigid body that Motive streams is an object, under the name it
has in Motive; only the base's and the two grippers' have a role of their own.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from collections.abc import Collection
from typing import TYPE_CHECKING, Any

import numpy as np

from g7_openarm_contact.config import ContactConfig
from g7_openarm_contact.recorder import OPTIONAL, STALE_S, TrialStreams, assemble
from g7_openarm_contact.recording import BodyTrack, RawRecording, RobotStream
from g7_openarm_utils.hardware_link import GROUPS_SLOT

if TYPE_CHECKING:
    from g7_openarm_optitrack.config import OptiTrackConfig

ROLES = ("base", "left", "right")
KEEP_S = 7.0  # of the live streams
ROWS_PER_S = 250  # more than any stream sends
MIN_ROWS = 3
LOOK_S = 0.5  # how often to look for new rigid bodies


class Streams(TrialStreams):
    """The robot's topics and every rigid body, also one that is added while this runs."""

    def __init__(self, opti: OptiTrackConfig, cfg: ContactConfig) -> None:
        from cyclonedds.builtin import BuiltinDataReader, BuiltinTopicDcpsPublication

        super().__init__(opti, cfg, bodies={role: opti.body(role) for role in ROLES})
        self._publications = BuiltinDataReader(self._participant, BuiltinTopicDcpsPublication)
        self._looked = 0.0

    def look(self) -> None:
        """Subscribes to the rigid bodies that somebody has begun to send."""
        now = time.monotonic()
        if now - self._looked < LOOK_S:
            return
        self._looked = now
        prefix = self._topic("")
        for sample in self._publications.take(200):
            topic = getattr(sample, "topic_name", None) or ""
            name = topic.removeprefix(prefix)
            if topic == name or name in self.bodies.values() or not re.fullmatch(r"[\w-]+", name):
                continue
            taken = name in (*self.bodies, "state", "cmd", *OPTIONAL)
            self.add_body(f"{name}_object" if taken else name, name)

    def objects(self) -> list[str]:
        return [body for body in self.bodies if body not in ROLES]

    def forget(self, topics: Collection[str]) -> None:
        """Without these rigid bodies, named as their topics are. One that is sent again by a
        driver that starts later is found again."""
        for body in self.objects():
            if self.bodies[body] in topics:
                self.remove_body(body)


class _RollingStreams(Streams):
    """Keeps the last seconds instead of a whole trial."""

    def __init__(self, opti: OptiTrackConfig, cfg: ContactConfig) -> None:
        self._rolling: dict[str, deque[tuple]] = {}
        self._rolling_lock = threading.Lock()
        self._groups: tuple[float, int] = (0.0, 0)
        super().__init__(opti, cfg)

    def _keep(self, name: str, arrival: float, row: tuple) -> None:
        with self._rolling_lock:
            rows = self._rolling.setdefault(name, deque(maxlen=int(KEEP_S * ROWS_PER_S)))
            rows.append((arrival, *row))

    def _on_state(self, msg: Any) -> None:
        self._groups = time.time(), int(msg.reserve[GROUPS_SLOT])
        super()._on_state(msg)

    def remove_body(self, body: str) -> None:
        super().remove_body(body)
        with self._rolling_lock:
            self._rolling.pop(f"mocap_{body}", None)

    def groups(self) -> int | None:
        """The joints that the hardware says it drives, None when it is silent."""
        heard, groups = self._groups
        return groups if time.time() - heard < STALE_S else None

    def rows(self, since: float) -> dict[str, list[tuple]]:
        with self._rolling_lock:
            return {k: [r for r in v if r[0] >= since] for k, v in self._rolling.items()}


class LiveSource:
    """The streams as they arrive."""

    kind = "live"

    def __init__(self, opti: OptiTrackConfig, cfg: ContactConfig) -> None:
        self._streams = _RollingStreams(opti, cfg)

    def describe(self) -> str:
        return self._streams.describe() + "\nand every other rigid body that Motive streams"

    def now(self) -> float:
        return time.time()

    def objects(self) -> list[str]:
        self._streams.look()
        return self._streams.objects()

    def forget(self, topics: Collection[str]) -> None:
        self._streams.forget(topics)

    def groups(self) -> int | None:
        return self._streams.groups()

    def window(self, now: float, seconds: float = KEEP_S) -> RawRecording:
        return assemble(self._streams.rows(now - seconds), {"trial": "live"})

    def close(self) -> None:
        self._streams.close()


def _between(t: np.ndarray, start: float, stop: float) -> slice | None:
    a, b = np.searchsorted(t, [start, stop], side="right")
    return slice(int(a), int(b)) if b - a >= MIN_ROWS else None


class ReplaySource:
    """A recording as it would have looked while it was made, over and over."""

    kind = "replay"

    def __init__(self, rec: RawRecording, speed: float = 1.0) -> None:
        self.rec, self.speed = rec, speed
        times = [track.t for track in rec.mocap.values()]
        times += [stream.t for stream in (rec.state, rec.cmd) if stream]
        self.start = min(t[0] for t in times)
        self.stop = max(t[-1] for t in times)
        self._began = time.monotonic()

    def describe(self) -> str:
        return f"replaying {self.rec.trial}: {self.stop - self.start:.1f} s, speed {self.speed:g}"

    def now(self) -> float:
        """Time in the recording; a pass is over once it is past ``stop``."""
        return self.start + (time.monotonic() - self._began) * self.speed

    def rewind(self) -> None:
        self._began = time.monotonic()

    def objects(self) -> list[str]:
        return [body for body in self.rec.mocap if body not in ROLES]

    def groups(self) -> int | None:
        return None  # not kept in a recording

    def window(self, now: float, seconds: float = KEEP_S) -> RawRecording:
        rec, since = self.rec, now - seconds
        mocap: dict[str, BodyTrack] = {}
        extra: dict[str, np.ndarray] = {}
        for body, track in rec.mocap.items():
            if (part := _between(track.t, since, now)) is not None:
                mocap[body] = BodyTrack(track.t[part], track.pose[part])
        robot: dict[str, RobotStream | None] = {"state": None, "cmd": None}
        for name, stream in (("state", rec.state), ("cmd", rec.cmd)):
            if stream is None or (part := _between(stream.t, since, now)) is None:
                continue
            robot[name] = RobotStream(stream.t[part], {k: v[part] for k, v in stream.data.items()})
            extra |= {k: v[part] for k, v in rec.extra.items() if k.startswith(f"{name}_")}
        return RawRecording(rec.meta, mocap, robot["state"], robot["cmd"], extra=extra)

    def close(self) -> None:
        pass
