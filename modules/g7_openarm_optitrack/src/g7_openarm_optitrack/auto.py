"""Automatic OptiTrack calibration and check: the robot moves itself.

    uv run scripts/optitrack.py auto              # calibrate, check, report
    uv run scripts/optitrack.py dynamic --drive   # check the current calibration, live

Start only Thor's hardware interface (and Motive). ``auto`` then:

1. preflight: starts the OptiTrack driver when no rigid body is heard, waits
   for every body and for Thor's rt/lowstate, refuses to run next to another
   controller (rt/lowcmd already on the bus), then starts its own controller
   like ``real.py --remote-hardware`` (lowlevel, MuJoCo view, odom)
2. calibration poses (optitrack_poses.toml): the lowlevel moves the arms to
   each pose (POSE mode: straight joint-space line at lowlevel.pose_max_speed,
   ends in HOLD), the tool waits until the arms and markers are STILL and
   averages 0.5 s. A pose whose markers are not tracked, or never get still, is
   skipped; a move stopped by lost feedback or a blocked joint is retried
3. fit X, Y and the J2-J6 zero offsets. Per arm the offsets are kept only if
   they cut that arm's held-out error by ARM_GAIN; offsets that are large and
   certain are listed as corrections
4. check poses (optitrack_check_poses.toml, not used in the fit): the arms move
   through them while every sample is recorded, with the live view (errors
   with and without the corrections); then home
5. report: what to correct, the errors before and after, data problems

Line commands in the terminal while the arms move: ``p`` pause (HOLD),
``c`` continue, ``q`` stop. Ctrl+C also stops: the arms HOLD where they are.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import se3
from .calibration import (
    DEFAULT_OFFSET_JOINTS,
    Calibration,
    CalibrationError,
    cross_validate,
    solve,
    tcp_errors,
)
from .dataset import DEFAULT_CALIBRATION, LOG_DIR, CsvLog, load, new_path
from .kinematics import ARM_JOINTS, TcpKinematics

CHECK_POSE_FILE = "optitrack_check_poses.toml"
HOLD_S = 0.5  # averaged per captured pose
STILL_S = 1.0  # STILL this long after a pose is reached before the capture
STILL_TIMEOUT_S = 12.0  # a pose that does not get STILL within this is skipped
TRACK_TIMEOUT_S = 5.0  # a body untracked this long at a pose: the pose is skipped
FEEDBACK_WAIT_S = 15.0  # wait this long for rt/lowstate after a loss
MOVE_ATTEMPTS = 3
HOME_TIMEOUT_S = 120.0
BASE_MOVED_MM = 3.0  # the base marker moved more than this: stop (the robot or base moved)
CHECK_DWELL_S = 2.0  # check run: stay this long at every pose
STALL_S = 0.25  # a stream silent this long counts as a stall
# Offsets are kept for an arm only if they cut its held-out error by this share and
# by at least ARM_GAIN_MM (below that it is OptiTrack noise).
ARM_GAIN = 0.10
ARM_GAIN_MM = 0.5
# A correction is listed when the offset is at least this large and this many
# standard deviations (the larger of the Jacobian and the jackknife one) from 0.
SIGNIFICANT_DEG = 1.0
SIGNIFICANT_SIGMA = 3.0
SIM_INTERFACE = "lo"
# --sim writes here, never to LOG_DIR: its recordings and calibration are made up
# and must not become the newest recording or calibration.json.
SIM_DIR = LOG_DIR / "sim"


class Abort(Exception):
    """The automatic run stops; the arms hold where they are."""


# -- operator keys --------------------------------------------------------------


class Keys:
    """Line commands typed in the terminal: p pause, c continue, q stop."""

    def __init__(self) -> None:
        self.enabled = sys.stdin.isatty()
        self.stop = threading.Event()  # set by the live window or Ctrl+C

    def poll(self) -> str | None:
        if self.stop.is_set():
            return "q"
        if not self.enabled:
            return None
        if select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if not line:
                self.enabled = False
                return None
            return line.strip().lower()[:1] or None
        return None


# -- the controller ---------------------------------------------------------------


def scripts_dir() -> Path:
    from g7_openarm_config.loader import find_config_path

    return find_config_path().parent / "scripts"


def other_controller_running(seconds: float = 1.5) -> bool:
    """True when something already sends rt/lowcmd (real.py, another auto run)."""
    from unitree_sdk2py.idl.default import HGLowCmd_

    from g7_openarm_config.config import Topics
    from g7_openarm_utils import build_sub

    count = [0]

    def seen(_msg) -> None:
        count[0] += 1

    sub = build_sub(Topics.lowcmd, HGLowCmd_, seen)
    time.sleep(seconds)
    if sub is not None:
        sub.Close()
    return count[0] > 0


class RobotDriver:
    """The operator console's controller without its prompt: the lowlevel steps
    through a pose file on ``go(i)``; every move ends in HOLD."""

    def __init__(self, sim: bool, keys: Keys, log: Callable[[str], None] = print) -> None:
        path = str(scripts_dir())
        if path not in sys.path:
            sys.path.insert(0, path)
        from operator_console import Console

        self.keys = keys
        self.log = log
        self.console = Console(sim, not sim, None)
        log(f"controller logs: {self.console.logdir}")
        self.console.boot()

    # status helpers
    def _status(self) -> tuple[str, str, bool]:
        mode, reason, _, _, feedback = self.console.request("status")
        return mode, reason, feedback

    def wait_feedback(self, timeout: float = FEEDBACK_WAIT_S) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self._check_keys(None)
            if self._status()[2]:
                return True
            time.sleep(0.2)
        return False

    def _check_keys(self, resume: Callable[[], None] | None) -> None:
        key = self.keys.poll()
        if key == "q":
            self.hold("operator stop")
            raise Abort("stopped by the operator")
        if key != "p":
            return
        self.hold("operator pause")
        self.log("PAUSED (HOLD): c + Enter continues, q + Enter stops")
        while True:
            key = self.keys.poll()
            if key == "q":
                raise Abort("stopped by the operator")
            if key == "c":
                self.log("continuing")
                if resume is not None:
                    resume()
                return
            time.sleep(0.1)

    def use(self, path: Path) -> int:
        error = self.console.use_poses(path)
        if error:
            raise Abort(error)
        _, info = self.console.pose_info()
        return int(info["count"])

    def _request_pose(self, index: int) -> None:
        for _ in range(2):
            _, _, _, error, _ = self.console.request("pose", index)
            if not error:
                return
            if "feedback" in error and self.wait_feedback():
                continue
            raise Abort(f"pose {index}: {error}")
        raise Abort(f"pose {index}: no fresh feedback from the hardware")

    def go(self, index: int) -> dict[str, Any]:
        """Move to pose ``index`` of the current file; returns the stepper's info."""
        message = ""
        for attempt in range(1, MOVE_ATTEMPTS + 1):
            self.console.halt("auto: next pose")
            self._request_pose(index)
            while True:
                time.sleep(0.1)
                self.console.check_core()
                self._check_keys(lambda: self._request_pose(index))
                mode, info = self.console.pose_info()
                if mode != "POSE" and info.get("state") != "moving":
                    break
            if info.get("reached") == index and not info.get("message", "").startswith("stopped"):
                return info
            message = info.get("message", "") or f"ended in {mode}"
            if "still moving" in message:  # settled slowly; close enough to capture
                return info
            if "feedback lost" in message:
                self.log(
                    f"  pose {index}: {message}; waiting for rt/lowstate "
                    f"({attempt}/{MOVE_ATTEMPTS})"
                )
                if not self.wait_feedback():
                    raise Abort("rt/lowstate did not come back")
            else:
                # A blocked joint (something in the way?) is never pushed again.
                raise Abort(f"pose {index}: {message}")
        raise Abort(f"pose {index}: {message} ({MOVE_ATTEMPTS} attempts)")

    def home(self) -> None:
        self.console.halt("auto: home")
        for _ in range(2):
            _, _, _, error, _ = self.console.request("home")
            if not error:
                break
            if not ("feedback" in error and self.wait_feedback()):
                raise Abort(f"home: {error}")
        end = time.monotonic() + HOME_TIMEOUT_S
        while time.monotonic() < end:
            time.sleep(0.2)
            self.console.check_core()
            self._check_keys(lambda: self.console.request("home"))
            mode, reason, _ = self._status()
            if mode == "HOLD":
                if "default pose reached" in reason:
                    return
                raise Abort(f"home stopped: {reason}")
        raise Abort("home did not finish")

    def hold(self, reason: str) -> None:
        try:
            self.console.halt(reason)
        except Exception as exc:  # the console may already be gone
            self.log(f"hold failed: {exc}")

    def close(self) -> None:
        self.console.close()


# -- streams: health and the OptiTrack driver ---------------------------------------


@dataclass
class StreamEvent:
    stream: str
    kind: str  # "stalled" or "untracked"
    start: float  # monotonic
    duration: float


class Health(threading.Thread):
    """Watches every stream at 10 Hz and records stalls and untracked bodies."""

    def __init__(self, streams) -> None:
        super().__init__(name="optitrack-health", daemon=True)
        self.streams = streams
        self.events: list[StreamEvent] = []
        self._open: dict[tuple[str, str], float] = {}
        self._stop_event = threading.Event()
        self.t0 = time.monotonic()

    def run(self) -> None:
        while not self._stop_event.wait(0.1):
            now = time.monotonic()
            for name, age, untracked in self.streams.snapshot():
                for kind, bad in (
                    ("untracked", untracked),
                    ("stalled", not untracked and (age is None or age > STALL_S)),
                ):
                    key = (name, kind)
                    if bad and key not in self._open:
                        self._open[key] = now
                    elif not bad and key in self._open:
                        start = self._open.pop(key)
                        self.events.append(StreamEvent(name, kind, start, now - start))

    def stop(self) -> None:
        self._stop_event.set()
        if self.is_alive():
            self.join(timeout=1.0)
        now = time.monotonic()
        for (name, kind), start in self._open.items():
            self.events.append(StreamEvent(name, kind, start, now - start))
        self._open.clear()

    def summary(self) -> list[str]:
        out = []
        by_key: dict[tuple[str, str], list[StreamEvent]] = {}
        for e in self.events:
            by_key.setdefault((e.stream, e.kind), []).append(e)
        for (name, kind), events in sorted(by_key.items()):
            total = sum(e.duration for e in events)
            longest = max(e.duration for e in events)
            out.append(
                f"{name} {kind} {len(events)}x, {total:.1f} s in all, longest {longest:.1f} s"
            )
        return out


def all_tracked(streams, roles: tuple[str, ...] | None = None) -> tuple[bool, str]:
    bad = []
    for name, age, untracked in streams.snapshot():
        if roles is not None and name not in roles:
            continue
        if untracked:
            bad.append(f"{name} untracked")
        elif age is None:
            bad.append(f"{name} not heard")
        elif age > 0.5:
            bad.append(f"{name} stale {age:.1f} s")
    return not bad, ", ".join(bad)


def start_driver(cfg, log: Callable[[str], None]) -> subprocess.Popen:
    logdir = Path("logs/optitrack")
    logdir.mkdir(parents=True, exist_ok=True)
    out = open(logdir / "driver.log", "w")  # noqa: SIM115 - kept open for the child
    env = dict(os.environ, ROS_DOMAIN_ID=str(cfg.domain_id))
    log(f"starting the OptiTrack driver (log: {out.name}): {cfg.driver_command}")
    return subprocess.Popen(
        ["bash", "-c", cfg.driver_command],
        env=env,
        stdout=out,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def stop_driver(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, 10.0), (signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(wait)
            return
        except subprocess.TimeoutExpired:
            continue


def preflight(
    streams, cfg, sim: bool, start_driver_ok: bool, log: Callable[[str], None]
) -> subprocess.Popen | None:
    """Wait for rt/lowstate and every rigid body; start the driver if none is heard."""
    driver = None
    end = time.monotonic() + 10.0
    while time.monotonic() < end and not all_tracked(streams, ("rt/lowstate",))[0]:
        time.sleep(0.2)
    ok, why = all_tracked(streams, ("rt/lowstate",))
    if not ok:
        raise Abort(f"no rt/lowstate from the hardware ({why}): is Thor's real_robot.py running?")
    bodies = tuple(name for name, _, _ in streams.snapshot() if name != "rt/lowstate")
    time.sleep(2.0)
    heard = [name for name, age, _ in streams.snapshot() if name in bodies and age is not None]
    if not heard and not sim and start_driver_ok:
        driver = start_driver(cfg, log)
    end = time.monotonic() + (40.0 if driver else 10.0)
    while time.monotonic() < end:
        ok, why = all_tracked(streams, bodies)
        if ok:
            return driver
        if driver is not None and driver.poll() is not None:
            raise Abort(
                f"the OptiTrack driver exited ({driver.returncode}), see logs/optitrack/driver.log"
            )
        time.sleep(0.5)
    stop_driver(driver)
    raise Abort(f"OptiTrack: {why} ({streams.status_line()})")


# -- simulation: OptiTrack made from the simulated joints -----------------------


# What `auto --sim` should find again: true joint = simulated joint + offset.
SIM_TRUE_OFFSETS_DEG = {
    "left": (0.0, 1.5, 0.0, -6.0, 2.5, 0.0, 0.0),
    "right": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
}


class FakeMocap(threading.Thread):
    """Simulation only: publishes the three rigid bodies as the OptiTrack driver
    would, from the simulated joints with SIM_TRUE_OFFSETS_DEG, fixed marker
    placements and noise, so ``auto --sim`` runs the whole pipeline."""

    def __init__(self, cfg, arms: tuple[str, ...], hz: float = 120.0, seed: int = 0) -> None:
        super().__init__(name="fake-mocap", daemon=True)
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.pub import DataWriter
        from cyclonedds.qos import Policy, Qos
        from cyclonedds.topic import Topic
        from unitree_sdk2py.idl.default import HGLowState_
        from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import PoseStamped_

        from g7_openarm_config.config import Topics
        from g7_openarm_utils import build_sub
        from g7_openarm_utils.layout import low_idx

        self.cfg, self.arms, self.period = cfg, arms, 1.0 / hz
        self.rng = np.random.default_rng(seed)
        self.kin = TcpKinematics()
        self._idx = {arm: [low_idx(j) for j in ARM_JOINTS[arm]] for arm in arms}
        self._q: dict[str, np.ndarray] | None = None
        self._lock = threading.Lock()
        self._sub = build_sub(Topics.lowstate, HGLowState_, self._on_lowstate)
        participant = DomainParticipant(cfg.domain_id)
        qos = Qos(Policy.Reliability.BestEffort)
        self._writers = {
            role: DataWriter(participant, Topic(participant, cfg.topic(role), PoseStamped_), qos)
            for role in ("base", *arms)
        }
        # base marker in the world, base_link in the base marker, marker in each TCP
        self.world_base = se3.from_rotvec(np.radians([0.0, 0.0, 30.0]), np.array([1.2, 0.4, 0.95]))
        self.X = se3.from_rotvec(np.radians([2.0, -1.0, 90.0]), np.array([0.05, -0.02, -0.42]))
        self.Y = {
            "left": se3.from_rotvec(np.radians([10.0, 0.0, 45.0]), np.array([0.01, 0.03, 0.06])),
            "right": se3.from_rotvec(np.radians([-10.0, 5.0, -45.0]), np.array([0.0, -0.03, 0.07])),
        }
        self.offsets = {arm: np.radians(SIM_TRUE_OFFSETS_DEG[arm]) for arm in arms}
        self._stop_event = threading.Event()

    def _on_lowstate(self, msg) -> None:
        q = {arm: np.array([msg.motor_state[i].q for i in idx]) for arm, idx in self._idx.items()}
        with self._lock:
            self._q = q

    def _noisy(self, T: np.ndarray) -> np.ndarray:
        noise = se3.from_rotvec(
            np.radians(self.rng.normal(0.0, 0.02, 3)), self.rng.normal(0.0, 0.0001, 3)
        )
        return T @ noise

    def _publish(self, role: str, T: np.ndarray, now: float) -> None:
        from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
        from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import (
            Point_,
            Pose_,
            PoseStamped_,
            Quaternion_,
        )
        from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_

        x, y, z, qw, qx, qy, qz = (float(v) for v in se3.to_pose(T))
        sec = int(now)
        msg = PoseStamped_(
            header=Header_(stamp=Time_(sec=sec, nanosec=int((now - sec) * 1e9)), frame_id="world"),
            pose=Pose_(
                position=Point_(x=x, y=y, z=z), orientation=Quaternion_(x=qx, y=qy, z=qz, w=qw)
            ),
        )
        self._writers[role].write(msg)

    def run(self) -> None:
        while not self._stop_event.wait(self.period):
            with self._lock:
                q = self._q
            if q is None:
                continue
            now = time.time()
            self._publish("base", self._noisy(self.world_base), now)
            for arm in self.arms:
                F = self.kin.tcp(arm, q[arm] + self.offsets[arm])
                self._publish(arm, self._noisy(self.world_base @ self.X @ F @ self.Y[arm]), now)

    def stop(self) -> None:
        self._stop_event.set()
        if self._sub is not None:
            self._sub.Close()


# -- the static part ---------------------------------------------------------------


@dataclass
class PoseRecord:
    index: int
    status: str  # "captured", "skipped"
    reason: str = ""
    arrival_deg: list[float] | None = None  # measured - target, L1..L7 R1..R7


def mean_base_position(streams, seconds: float = 1.0) -> np.ndarray:
    values = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        t = streams.latest_common_time()
        sample = None if t is None else streams.sample_at(t)
        if sample is not None:
            values.append(np.asarray(sample.mocap["base"][:3]))
        time.sleep(0.02)
    if not values:
        raise Abort("no synchronised samples to locate the base marker")
    return np.mean(values, axis=0)


def capture_when_still(session, streams, roles, robot: RobotDriver) -> tuple[bool, str]:
    """Wait until STILL for STILL_S with every body tracked, then capture."""
    start = time.monotonic()
    still_since = None
    untracked_since = None
    while True:
        now = time.monotonic()
        robot._check_keys(None)
        ok, why = all_tracked(streams, roles)
        if not ok:
            still_since = None
            untracked_since = untracked_since or now
            if now - untracked_since > TRACK_TIMEOUT_S:
                return False, f"markers: {why}"
        else:
            untracked_since = None
            still, _ = session.stillness()
            if still.ok:
                still_since = still_since or now
                if now - still_since >= STILL_S:
                    message = session.capture()
                    return message.startswith("captured"), message
            else:
                still_since = None
        if now - start > STILL_TIMEOUT_S:
            still, _ = session.stillness()
            return False, f"never still: {still.text}"
        time.sleep(0.05)


def run_static(
    robot, streams, kin, arms, bodies, poses_path, hz, base0, log, records, files, out_dir=LOG_DIR
):
    """Step through the calibration poses; ``records`` and ``files`` fill as it goes,
    so a run that stops half way still reports what it captured."""
    from .session import StaticSession
    from .stream import Sampler

    session = StaticSession(kin, arms, CsvLog(new_path("static", out_dir)), HOLD_S, hz, bodies)
    files["calibration poses"] = str(session.log.path)
    sampler = Sampler(streams, hz, session.on_sample)
    sampler.start()
    roles = tuple(name for name, _, _ in streams.snapshot() if name != "rt/lowstate")
    n = robot.use(poses_path)
    log(f"calibration: {n} poses from {poses_path} -> {session.log.path}")
    try:
        for i in range(1, n + 1):
            t0 = time.monotonic()
            info = robot.go(i)
            ok, message = capture_when_still(session, streams, roles, robot)
            records.append(
                PoseRecord(i, "captured" if ok else "skipped", message, info.get("arrival_deg"))
            )
            moved = 0.0
            if ok:
                base = np.asarray(session.captures[-1].mocap["base"][:3])
                moved = float(np.linalg.norm(base - base0) * 1000.0)
            fit = ""
            if session.cal is not None:
                fit = "  fit " + ", ".join(
                    f"{a} {s.rms_mm:.1f} mm" for a, s in session.cal.stats.items()
                )
            log(
                f"[{i:2d}/{n}] {'OK  ' if ok else 'SKIP'} {message} "
                f"({time.monotonic() - t0:.0f} s){fit}"
            )
            if moved > BASE_MOVED_MM:
                raise Abort(
                    f"the base marker moved {moved:.1f} mm since the start: "
                    "was the robot or the base rigid body moved?"
                )
    finally:
        sampler.stop()
        session.log.close()
    return session.log.path, records


# -- the fit ---------------------------------------------------------------------------


@dataclass
class AutoFit:
    plain: Calibration
    final: Calibration
    validation: dict[str, Any]  # both arms' offsets vs none, held out
    kept: dict[str, bool]
    recommendations: list[dict[str, Any]] = field(default_factory=list)
    # arm -> held-out RMS [mm] of that arm with every arm's offsets, and with every
    # offset but its own (the shared X carries one arm's error into the other)
    own: dict[str, tuple[float, float]] = field(default_factory=dict)


def fit_and_decide(csv_path: Path, kin: TcpKinematics, log: Callable[[str], None]) -> AutoFit:
    rec = load(csv_path)
    arms = rec.arms()
    q = {arm: rec.q[arm] for arm in arms}
    marker = {arm: rec.marker_in_base_marker(arm) for arm in arms}
    screws = {arm: kin.screws(arm, q[arm]) for arm in arms}
    fk = {arm: screws[arm].fk for arm in arms}
    try:
        plain = solve(fk, marker, q=q)
    except CalibrationError as exc:
        raise Abort(f"no calibration: {exc}") from exc
    groups = np.arange(len(rec))
    validation = cross_validate(fk, marker, groups, screws, DEFAULT_OFFSET_JOINTS)
    # Does an arm need its own offsets? Compare with every offset but its own: the
    # base transform X is shared, so one arm's offsets also lower the other arm's error.
    kept, own = {}, {}
    for arm in arms:
        with_all = validation.get("with_offsets", {}).get(arm, {}).get("rms_mm")
        others = {a: (() if a == arm else DEFAULT_OFFSET_JOINTS) for a in arms}
        if len(arms) > 1:
            ablated = cross_validate(fk, marker, groups, screws, others, without_offsets=False)
            without_own = ablated.get("with_offsets", {}).get(arm, {}).get("rms_mm")
        else:
            without_own = validation.get("without_offsets", {}).get(arm, {}).get("rms_mm")
        kept[arm] = bool(
            with_all is not None
            and without_own is not None
            and with_all <= (1.0 - ARM_GAIN) * without_own
            and without_own - with_all >= ARM_GAIN_MM
        )
        if with_all is not None and without_own is not None:
            own[arm] = (float(with_all), float(without_own))
        log(
            f"  {arm}: held-out {without_own} mm without its own offsets, {with_all} mm with them"
            f" -> {'keep' if kept[arm] else 'drop'}"
        )
    joints = {arm: DEFAULT_OFFSET_JOINTS if kept[arm] else () for arm in arms}
    final_val = validation
    if any(kept.values()):
        final = solve(fk, marker, screws, joints, q=q)
        if not all(kept.values()):
            final_val = cross_validate(fk, marker, groups, screws, joints)
    else:
        final = plain
    for cal in (plain, final):
        cal.sources = [str(csv_path)]
    final.validation = validation
    recs = []
    for arm in arms:
        if not kept[arm]:
            continue
        jack = final_val.get("with_offsets", {}).get(arm, {}).get("offset_jackknife_std_deg", {})
        for j in joints[arm]:
            d = float(np.degrees(final.joint_offsets[arm][j - 1]))
            s_jac = float(np.degrees(final.offset_std[arm][j - 1]))
            s_jk = float(jack.get(f"J{j}", 0.0))
            sigma = max(s_jac, s_jk)
            if abs(d) >= SIGNIFICANT_DEG and abs(d) >= SIGNIFICANT_SIGMA * sigma:
                status = "correct"
            elif abs(d) >= SIGNIFICANT_DEG:
                status = "uncertain"
            else:
                status = "fine"
            recs.append(
                {
                    "arm": arm,
                    "joint": j,
                    "offset_deg": round(d, 2),
                    "std_deg": round(sigma, 2),
                    "status": status,
                }
            )
    return AutoFit(plain, final, validation, kept, recs, own)


def save_fit(
    fit: AutoFit, csv_path: Path, bodies: dict[str, str], extra: dict, set_default: bool = True
) -> Path:
    stamp = csv_path.name.removesuffix("-static.csv")
    plain_path = csv_path.with_name(f"{stamp}-auto-plain.calib.json")
    final_path = csv_path.with_name(f"{stamp}-auto.calib.json")
    for cal in (fit.plain, fit.final):
        cal.bodies = bodies
    fit.plain.save(plain_path)
    fit.final.report = {
        "baseline_calibration": str(plain_path),
        "offsets_kept": fit.kept,
        "recommendations": fit.recommendations,
        **extra,
    }
    fit.final.save(final_path)
    if set_default:
        shutil.copyfile(final_path, DEFAULT_CALIBRATION)
    return final_path


# -- the check run (dynamic) -----------------------------------------------------------


def load_baseline(cal: Calibration | None) -> Calibration | None:
    path = (cal.report or {}).get("baseline_calibration") if cal is not None else None
    if path and Path(path).exists():
        return Calibration.load(Path(path))
    return None


def drive_check(
    robot: RobotDriver,
    check_path: Path,
    session,
    progress: Callable[[str], None],
    dwell: float = CHECK_DWELL_S,
) -> None:
    """Move through the check poses (recording runs elsewhere), then home."""
    n = robot.use(check_path)
    progress(f"check: {n} poses from {check_path}")
    for i in range(1, n + 1):
        progress(f"check pose {i}/{n}: moving")
        robot.go(i)
        progress(f"check pose {i}/{n}: holding {dwell:.0f} s")
        end = time.monotonic() + dwell
        while time.monotonic() < end:
            robot._check_keys(lambda i=i: robot._request_pose(i))
            time.sleep(0.1)
    progress("check: back to initial_pos")
    robot.home()


def evaluate_check(path: Path, cal: Calibration, baseline: Calibration | None) -> dict[str, Any]:
    """Errors of a recording with the calibration and with the baseline (no corrections)."""
    from .session import still_samples

    rec = load(path)
    kin = TcpKinematics()
    arms = tuple(a for a in rec.arms() if a in cal.marker_in_tcp)
    marker = {a: rec.marker_in_base_marker(a) for a in arms}
    still = still_samples(rec.t, {a: rec.q[a] for a in arms}, marker)
    out: dict[str, Any] = {"samples": len(rec), "seconds": float(rec.t[-1] - rec.t[0])}

    def rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(x**2))) if len(x) else float("nan")

    for arm in arms:
        entry: dict[str, Any] = {}
        for name, c in (("corrected", cal), ("baseline", baseline)):
            if c is None or arm not in c.marker_in_tcp:
                continue
            e = tcp_errors(c, arm, kin.tcp(arm, c.model_q(arm, rec.q[arm])), marker[arm])
            entry[name] = {
                "rms_mm": round(rms(e.pos_mm), 1),
                "still_mm": round(rms(e.pos_mm[still]), 1),
                "moving_mm": round(rms(e.pos_mm[~still]), 1),
                "max_mm": round(float(e.pos_mm.max()), 1),
                "rms_deg": round(rms(e.rot_deg), 2),
            }
        outside = cal.outside_range(arm, rec.q[arm])
        if outside is not None:
            entry["outside_calibrated_range"] = round(float(outside.any(axis=1).mean()), 3)
        out[arm] = entry
    return out


# -- the report ---------------------------------------------------------------------------


def hardware_offsets() -> dict[str, dict[str, list[float]]]:
    """The arm offsets [rad] and directions in this computer's config.toml [hardware].

    How the hardware applies them (damiao_can Motor::get_position, then
    g7_openarm_hardware.hardware_node): reported q = direction * (raw + offset).
    So adding d to the reported angle takes offset -> offset + direction * d."""
    from g7_openarm_config import load_config_file

    hw = load_config_file().get("hardware", {})
    return {
        arm: {
            "offset": [float(v) for v in hw.get(f"{arm}_arm_offset", [])],
            "direction": [float(v) for v in hw.get(f"{arm}_arm_direction", [])],
        }
        for arm in ("left", "right")
    }


def correction_lines(recs: list[dict[str, Any]], kept: dict[str, bool]) -> list[str]:
    lines = ["CORRECTIONS (true joint angle = reported angle + offset):"]
    after = (
        "  after changing config.toml: restart real_robot.py on Thor and run auto again; "
        "the joint should then come out below 0.5 deg"
    )
    current = hardware_offsets()
    for arm, keep in kept.items():
        mine = [r for r in recs if r["arm"] == arm]
        if not keep:
            lines.append(f"  {arm}: none - its offsets do not help on poses the fit did not see")
            continue
        for r in mine:
            if r["status"] == "fine":
                continue
            word = "CORRECT" if r["status"] == "correct" else "uncertain (repeat to confirm)"
            lines.append(
                f"  {arm} J{r['joint']}: {r['offset_deg']:+.1f} deg +-{r['std_deg']:.1f}  {word}"
            )
            if r["status"] == "correct":
                d = np.radians(r["offset_deg"])
                i = r["joint"] - 1
                hw = current.get(arm) or {}
                offsets, directions = hw.get("offset", []), hw.get("direction", [])
                now = offsets[i] if len(offsets) > i else 0.0
                target = f"[hardware] {arm}_arm_offset[{i}] in Thor's config.toml"
                if len(directions) > i:
                    sign = directions[i]
                    step = sign * d
                    lines.append(
                        f"      hardware: {target}: now {now:+.4f} rad -> {now + step:+.4f} "
                        f"rad (= now {'+' if step >= 0 else '-'} {abs(step):.4f}; "
                        f"{arm}_arm_direction[{i}] is {sign:+.0f})"
                    )
                else:
                    lines.append(
                        f"      hardware: {target}: now {now:+.4f} rad; add direction[{i}] x "
                        f"{d:+.4f} rad ({arm}_arm_direction is missing from this config.toml)"
                    )
        if not any(r["status"] != "fine" for r in mine):
            lines.append(f"  {arm}: none - every offset is below {SIGNIFICANT_DEG:.0f} deg")
    if any(r["status"] == "correct" and kept.get(r["arm"]) for r in recs):
        lines.append(after)
    return lines


FAR_OFF_DEG = 10.0  # a joint that stops this far from its pose is listed by pose


def arrival_lines(records: list[PoseRecord]) -> list[str]:
    """How far the motors stopped from the commanded poses. Not a correction: the fit uses
    the measured angles, so a joint that stops short costs nothing but coverage."""
    done = [r for r in records if r.arrival_deg is not None]
    if not done:
        return []
    arr = np.array([r.arrival_deg for r in done])
    names = [f"{side}{j}" for side in ("left J", "right J") for j in range(1, 8)]
    parts = []
    for k in range(arr.shape[1]):
        worst = int(np.argmax(np.abs(arr[:, k])))
        if abs(arr[:, k].mean()) >= 1.0 or abs(arr[worst, k]) >= 3.0:
            parts.append(
                f"{names[k]} mean {arr[:, k].mean():+.1f}, worst {arr[worst, k]:+.1f} "
                f"(pose {done[worst].index})"
            )
    lines = [
        "  where the motors stopped vs the commanded pose (measured - target, deg).",
        "  NOT a correction - the fit uses the measured angles; nothing to change for these:",
    ]
    if not parts:
        return [*lines, "    every joint within 1 deg (mean) and 3 deg (worst)"]
    lines += ["    " + p for p in parts]
    for r, row in zip(done, arr, strict=True):
        far = [f"{names[k]} {row[k]:+.1f}" for k in range(len(row)) if abs(row[k]) >= FAR_OFF_DEG]
        if far:
            lines.append(
                f"    pose {r.index}: {', '.join(far)} - stopped far from the pose (a weak joint "
                "near a straight elbow, cable drag, or something in the way: look at the arm)"
            )
    return lines


def report_text(
    fit: AutoFit | None,
    records: list[PoseRecord],
    check: dict[str, Any] | None,
    health: list[str],
    files: dict[str, str],
    planned: int | None = None,
    stopped: str | None = None,
) -> str:
    lines = [f"OptiTrack automatic calibration  {time.strftime('%Y-%m-%d %H:%M')}", ""]
    if stopped:
        lines += [f"STOPPED: {stopped}", ""]
    if records:
        skipped = [r for r in records if r.status != "captured"]
        total = planned if planned else len(records)
        lines.append(
            f"calibration poses: {len(records) - len(skipped)} of {total} captured"
            + (f" (reached pose {records[-1].index} of {total})" if total > len(records) else "")
        )
        for r in skipped:
            lines.append(f"  skipped pose {r.index}: {r.reason}")
    if fit is None and records:
        lines += [
            "",
            "no fit: the run stopped before the end, so there are NO corrections in this report",
            "(nothing to put in config.toml); run auto again for a full set of poses",
        ]
    if fit is not None:
        v = fit.validation
        lines += ["", "fit, on poses held out of it (leave one pose out):"]
        for arm in fit.kept:
            wo = v.get("without_offsets", {}).get(arm, {})
            wi = v.get("with_offsets", {}).get(arm, {})
            if not wo:
                continue
            gain = ""
            if wi:
                gain = f" -> with offsets {wi['rms_mm']:.1f} mm / {wi['rms_deg']:.2f} deg"
            lines.append(
                f"  {arm:5}: marker placement only {wo['rms_mm']:.1f} mm / {wo['rms_deg']:.2f} deg"
                f"{gain}"
            )
            if arm in fit.own:
                with_all, without_own = fit.own[arm]
                lines.append(
                    f"         its own offsets: {without_own:.1f} -> {with_all:.1f} mm "
                    f"({'kept' if fit.kept[arm] else 'dropped'}: kept only if they cut "
                    f"{100 * ARM_GAIN:.0f}% and {ARM_GAIN_MM} mm or more)"
                )
        lines.append("")
        lines += correction_lines(fit.recommendations, fit.kept)
        warn = fit.final.offset_fit.get("warnings", []) if fit.final.offset_fit else []
        for w in warn:
            lines.append(f"  note: {w}")
    if check:
        lines += ["", f"check run (poses not used in the fit, {check['seconds']:.0f} s):"]
        for arm, e in check.items():
            if not isinstance(e, dict) or "corrected" not in e:
                continue
            c, b = e["corrected"], e.get("baseline")
            before = f"{b['rms_mm']:.1f} mm / {b['rms_deg']:.2f} deg -> " if b else ""
            lines.append(
                f"  {arm:5}: {before}{c['rms_mm']:.1f} mm / {c['rms_deg']:.2f} deg "
                f"(still {c['still_mm']:.1f}, moving {c['moving_mm']:.1f}, "
                f"max {c['max_mm']:.1f} mm)"
            )
            share = e.get("outside_calibrated_range")
            if share:
                lines.append(
                    f"         {100 * share:.0f}% of it outside the calibrated joint range"
                )
        residual = [
            e["corrected"]["still_mm"]
            for e in check.values()
            if isinstance(e, dict) and "corrected" in e
        ]
        if residual and max(residual) > 5.0:
            lines.append(
                "  what is left (still) is more than joint zero offsets explain: link lengths, "
                "the arm bending under its weight, or the marker trees moving"
            )
    lines += ["", "data:"]
    lines += [f"  {h}" for h in health] or ["  every stream ran without a stall"]
    lines += arrival_lines(records)
    lines += ["", "files:"] + [f"  {k}: {v}" for k, v in files.items()]
    return "\n".join(lines)


# -- commands -------------------------------------------------------------------------------


def _check_environment(sim: bool) -> None:
    from g7_openarm_config import dds_config

    if sim and dds_config.interface != SIM_INTERFACE:
        raise SystemExit(
            f"--sim needs the simulation's DDS on lo: G7_DDS_INTERFACE={SIM_INTERFACE}"
        )
    if not sim and dds_config.interface == SIM_INTERFACE:
        raise SystemExit(
            "DDS is on 'lo', which cannot reach Thor: set G7_DDS_INTERFACE to this computer's "
            "wired NIC (or add --sim)"
        )
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("G7_MUJOCO_HEADLESS", "1")  # inherited by the controller's processes


def _confirm(text: str, yes: bool) -> None:
    print(text)
    if yes:
        return
    if not sys.stdin.isatty():
        raise SystemExit("not a terminal: pass --yes to start without the prompt")
    answer = input("Enter starts, q + Enter quits: ").strip().lower()
    if answer.startswith("q"):
        raise SystemExit("not started")


def _load_pose_list(path: Path) -> np.ndarray:
    from g7_openarm_lowlevel.poses import load_poses

    return load_poses(path)


def _plan_seconds(path: Path, speed: float, dwell: float) -> float:
    from g7_openarm_lowlevel.initializer import initial_arm_positions

    poses = _load_pose_list(path)
    nodes = np.vstack([initial_arm_positions(), poses, initial_arm_positions()])
    moves = np.abs(np.diff(nodes, axis=0)).max(axis=1) / speed
    return float(np.sum(np.maximum(moves, 1.0)) + len(poses) * dwell)


class _Session:
    """What auto and dynamic --drive share: streams, driver, health, controller."""

    def __init__(self, args, log: Callable[[str], None] = print) -> None:
        from .cli import _open_streams

        _check_environment(args.sim)
        if args.sim:
            from g7_openarm_config import dds_config

            # The made-up OptiTrack must never reach the real driver's domain.
            args.opti_domain, args.opti_interface = dds_config.domain_id, SIM_INTERFACE
        self.args, self.log = args, log
        self.out_dir = SIM_DIR if args.sim else LOG_DIR
        self.keys = Keys()
        self.streams, self.arms, self.bodies = _open_streams(args)
        self.cfg = self.streams.cfg
        self.fake = FakeMocap(self.cfg, self.arms) if args.sim else None
        if self.fake is not None:
            self.fake.start()
            log(
                "simulation: OptiTrack made up from the simulated joints, true offsets "
                f"{SIM_TRUE_OFFSETS_DEG}"
            )
        self.driver = None
        self.robot: RobotDriver | None = None
        self.health = Health(self.streams)

    def start(self, plan: str) -> None:
        sim = self.args.sim
        if not sim:  # Thor's rt/lowstate and the rigid bodies first
            self.driver = preflight(self.streams, self.cfg, sim, not self.args.no_driver, self.log)
        if other_controller_running():
            raise Abort(
                "another controller already sends rt/lowcmd (real.py, sim.py or another auto "
                "run?): stop it first"
            )
        if not sim:
            from g7_openarm_utils.process import prepare_remote_hardware

            prepare_remote_hardware()
        self.robot = RobotDriver(sim, self.keys, self.log)
        if sim:  # the simulation publishes rt/lowstate once the controller runs
            preflight(self.streams, self.cfg, sim, False, self.log)
        self.log(self.streams.status_line())
        _confirm(plan, self.args.yes)
        self.health.start()

    def close(self) -> None:
        self.health.stop()
        if self.robot is not None:
            self.robot.hold("auto: finished")
            self.robot.close()
        if self.fake is not None:
            self.fake.stop()
        stop_driver(self.driver)


def _speed() -> float:
    from g7_openarm_lowlevel.config import config as lowlevel_config

    return float(lowlevel_config.pose_max_speed)


def run_check_live(s: _Session, cal: Calibration, check_path: Path, gui: bool) -> Path:
    """Drive the check poses while recording a dynamic CSV (live view with gui)."""
    from .session import DynamicSession
    from .stream import Sampler

    baseline = load_baseline(cal)
    log_csv = CsvLog(new_path("dynamic", s.out_dir))
    session = DynamicSession(TcpKinematics(), s.arms, log_csv, cal, 10.0, baseline=baseline)
    sampler = Sampler(s.streams, s.args.hz, session.on_sample)
    sampler.start()
    state = {"status": "starting", "error": None}

    def progress(text: str) -> None:
        state["status"] = text
        s.log(text)

    def worker() -> None:
        try:
            drive_check(s.robot, check_path, session, progress)
            progress("check done: close the window (or q)")
        except Abort as exc:
            state["error"] = str(exc)
            progress(f"STOPPED: {exc}")
        except Exception as exc:  # report and hold; the main thread finishes up
            state["error"] = repr(exc)
            progress(f"ERROR: {exc!r}")
            s.robot.hold("auto: error")
        finally:
            session.finished = True

    try:
        if gui:
            from .live import DynamicView

            thread = threading.Thread(target=worker, name="auto-drive", daemon=True)
            thread.start()
            DynamicView(session, s.streams, status=lambda: state["status"]).run()
            s.keys.stop.set()  # window closed: stop driving if it still does
            thread.join()
        else:
            worker()
    finally:
        sampler.stop()
        log_csv.close()
    if state["error"]:
        s.log(f"check run stopped: {state['error']}")
    return log_csv.path


def cmd_auto(args) -> None:
    from .cli import _offline_backend, _use_gui

    gui = _use_gui(args)
    s = _Session(args)
    poses_path = args.poses
    check_path = args.check_poses
    speed = _speed()
    total = _plan_seconds(poses_path, speed, 4.0)
    if not args.skip_check:
        total += _plan_seconds(check_path, speed, CHECK_DWELL_S + 1.0)
    plan = (
        f"\nThe arms will move by themselves through {poses_path} (calibration)"
        + ("" if args.skip_check else f" and {check_path} (check)")
        + f", at {speed} rad/s per joint, about {total / 60:.0f} min.\n"
        "Keep people and objects out of reach of both arms; stay at the emergency stop.\n"
        "While it runs: p + Enter pauses (HOLD), c + Enter continues, q + Enter or Ctrl+C stops."
    )
    records: list[PoseRecord] = []
    fit = None
    check = None
    files: dict[str, str] = {}
    stopped: str | None = None
    try:
        planned: int | None = len(_load_pose_list(poses_path))
    except Exception:  # the controller reports a bad file itself
        planned = None
    try:
        s.start(plan)
        assert s.robot is not None
        base0 = mean_base_position(s.streams)
        s.log("going to initial_pos")
        s.robot.home()
        kin = TcpKinematics()
        static_csv, records = run_static(
            s.robot, s.streams, kin, s.arms, s.bodies, poses_path, args.hz, base0, s.log,
            records, files, s.out_dir,
        )
        s.robot.home()
        s.log("fitting (with a leave-one-pose-out validation)...")
        fit = fit_and_decide(static_csv, kin, s.log)
        cal_path = save_fit(
            fit,
            static_csv,
            s.bodies,
            {"poses": [vars(r) for r in records], "sim": bool(args.sim)},
            set_default=not args.sim,
        )
        files["calibration"] = str(cal_path) + (
            " (simulation: calibration.json untouched)"
            if args.sim
            else f" (also {DEFAULT_CALIBRATION})"
        )
        s.log("\n".join(correction_lines(fit.recommendations, fit.kept)))
        if not args.skip_check:
            check_csv = run_check_live(s, fit.final, check_path, gui)
            files["check run"] = str(check_csv)
            check = evaluate_check(check_csv, fit.final, fit.plain)
    except Abort as exc:
        stopped = str(exc)
        s.log(f"\nSTOPPED: {exc}")
        if s.robot is not None:
            s.robot.hold(f"auto: {exc}")
    except KeyboardInterrupt:
        stopped = "Ctrl+C"
        s.log("\nstopped (Ctrl+C): the arms hold where they are")
    finally:
        s.close()
    text = report_text(fit, records, check, s.health.summary(), files, planned, stopped)
    if records:
        stamp = Path(files.get("calibration poses", "x-static.csv")).name.removesuffix(
            "-static.csv"
        )
        path = s.out_dir / f"{stamp}-auto-report.txt"
        path.write_text(text + "\n")
        if fit is not None:
            report_json = path.with_suffix(".json")
            report_json.write_text(
                json.dumps(
                    {
                        "recommendations": fit.recommendations,
                        "offsets_kept": fit.kept,
                        "validation": fit.validation,
                        "check": check,
                        "poses": [vars(r) for r in records],
                        "health": s.health.summary(),
                        "files": files,
                    },
                    indent=2,
                )
                + "\n"
            )
            _offline_backend(False)
            from .plots import plot_auto

            for figure in plot_auto(fit, files.get("check run"), path.with_suffix("")):
                s.log(f"wrote {figure}")
        text += f"\n  report: {path}"
    print("\n" + text)


def cmd_drive(args, cal: Calibration) -> None:
    """dynamic --drive: the check poses with the live view, then the result."""
    from .cli import _use_gui

    gui = _use_gui(args)
    s = _Session(args)
    check_path = args.check_poses
    plan = (
        f"\nThe arms will move by themselves through {check_path}, at {_speed()} rad/s per "
        f"joint, about {_plan_seconds(check_path, _speed(), CHECK_DWELL_S + 1.0) / 60:.0f} min, "
        "then back to initial_pos.\nKeep people and objects out of reach; stay at the "
        "emergency stop. p + Enter pauses, c + Enter continues, q + Enter or Ctrl+C stops."
    )
    check_csv = None
    try:
        s.start(plan)
        check_csv = run_check_live(s, cal, check_path, gui)
    except Abort as exc:
        s.log(f"\nSTOPPED: {exc}")
    except KeyboardInterrupt:
        s.log("\nstopped (Ctrl+C): the arms hold where they are")
    finally:
        s.close()
    if check_csv is None or load(check_csv).t.size < 2:
        return
    check = evaluate_check(check_csv, cal, load_baseline(cal))
    recs = (cal.report or {}).get("recommendations", [])
    kept = (cal.report or {}).get("offsets_kept", {})
    lines = report_text(None, [], check, s.health.summary(), {"check run": str(check_csv)})
    if recs:
        lines = "\n".join(correction_lines(recs, kept)) + "\n\n" + lines
    print("\n" + lines)
