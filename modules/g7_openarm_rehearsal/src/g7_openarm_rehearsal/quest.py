"""Stands in for the Quest and the person who wears it.

Sends what the Quest app sends: a JSON packet with both controllers' poses in Unity's
coordinates, the triggers and the sticks, 72 times a second to UDP port 5006. The controllers
rest until a recording starts; then they do one trial of lab.toml's task, looking at where the
parts really are, as a person would: wave, hold still, bring the parts together, push or turn,
let go, back off. When the recording has ended the parts are put back into the hands.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from g7_openarm_monitor.task.recorder import read_status
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_real2sim import poses
from g7_openarm_utils import quat_conj, quat_mul, quat_normalize
from g7_openarm_vr.udp_response import VR_RH_TO_MUJOCO_QUAT

from .lab import ARMS, Faults, Lab, lab_folder, load, places
from .world import Truth, ask_put_back, pose_of

HZ = 72.0
PORT = 5006
FIRST = {  # where the person holds the controllers at first; anything will do
    "left": np.array([0.35, 0.25, 1.05, 0.98, 0.10, -0.12, 0.08]),
    "right": np.array([0.35, -0.25, 1.05, 0.97, -0.14, 0.05, -0.17]),
}
APART = -60.0  # mm between the parts before a trial
# And after it: `home` goes straight there joint by joint, and can bring the parts together on
# the way when they are not far enough apart.
WIDE = -160.0
STROKE = 35.0  # deg, the wrist turns a nut this far to either side
TURNING = 20.0  # deg/s; much faster and the hand swings off the thread
RETURNING = 30.0  # deg/s, with the hand open
SEEN = np.array([0.3, 0.3, 0.3, 0.5, 0.5, 1.0])  # mm, deg: a smaller error looks right
MOST = np.array([30.0, 20.0, 20.0, 8.0, 8.0, 15.0])  # mm, deg: how far they correct by eye
FEELS_S = 0.2  # s until they answer what they see and feel
PUSH = 4.0  # mm, how far ahead of the part a person pushes at first
# N at which they push no harder. A real person has only the bending of the arms to go by; the
# arms lean back by centimetres from about 10 N on, because the controller limits their reach.
FIRM = {"helix": 3.0, "free": 8.0, "keyed": 8.0}


def to_unity(pose: np.ndarray) -> dict[str, float]:
    """The inverse of VRControllerPose.as_mujoco_pose."""
    x, y, z = pose[:3]
    w, qx, qy, qz = quat_mul(quat_conj(VR_RH_TO_MUJOCO_QUAT), quat_normalize(pose[3:]))
    numbers = {"x": -y, "y": z, "z": x, "qw": w, "qx": -qx, "qy": -qy, "qz": qz}
    return {k: float(v) for k, v in numbers.items()}


class Controllers:
    """Moves the controllers as the hands are to move, from wherever both are now."""

    def __init__(self) -> None:
        self.now = {arm: np.r_[p[:3], quat_normalize(p[3:])] for arm, p in FIRST.items()}
        self._from: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def hold(self, hands: dict[str, list[float]]) -> None:
        """The robot stands still: these hand poses belong to the controllers as they are."""
        self._from = {arm: (self.now[arm], np.array(hands[arm])) for arm in ARMS}

    def move(self, arm: str, hand: np.ndarray) -> None:
        pose, was = self._from[arm]
        turned = quat_mul(quat_mul(hand[3:], quat_conj(was[3:])), pose[3:])
        self.now[arm] = np.r_[hand[:3] - was[:3] + pose[:3], quat_normalize(turned)]


def packet(poses_: dict[str, np.ndarray], closed: dict[str, float]) -> bytes:
    data = {f"{arm[0]}c": to_unity(poses_[arm]) for arm in ARMS}
    data |= {"lt": closed["left"], "rt": closed["right"]}
    return json.dumps(data | dict.fromkeys(("lsx", "lsy", "rsx", "rsy"), 0.0)).encode()


class Person:
    """Hands in base_link, moved step by step. ``u``: the right hand's part, as it was put in,
    against the other part: s, x, y [mm], tilt x, tilt y, turn [deg]."""

    def __init__(self, lab: Lab) -> None:
        self.lab, self.places = lab, places(lab, TcpKinematics())
        self.rng = np.random.default_rng(lab.seed + 4)
        self.truth: dict | None = None
        self.phase = "rest"
        self.closed = {"left": 1.0, "right": 1.0}
        self.left, self.right = self.places.left.copy(), self.places.right.copy()
        self._fixed = self.places.fixed_in_base.copy()
        self._mend = np.zeros(6)
        self._wander = np.zeros(6)
        self._turn = 0.0
        self._felt = np.zeros(3)  # s of the part, s of the hand [mm], push [N]

    def seen(self) -> np.ndarray:
        """``u`` as it really is."""
        assert self.truth is not None
        hand = se3.from_pose(self.truth["hands"]["right"])
        fixed = se3.from_pose(self.truth["parts"][self.lab.kind["fixed"]])
        u = poses.mating((se3.inv(fixed) @ hand @ self.places.moving_in_right)[None])[0]
        self._turn += (u[5] - self._turn + 180.0) % 360.0 - 180.0
        u[5] = self._turn
        return u

    def part(self) -> np.ndarray:
        """The part itself: s, x, y [mm], tilt x, tilt y, turn [rad]."""
        assert self.truth is not None
        return np.array(self.truth["coordinates"])

    def push(self) -> float:
        """How far ahead of the part the hand goes now [mm]: less the harder it already pushes."""
        assert self.truth is not None
        firm = FIRM[self.lab.kind["kind"]]
        return float(np.clip(PUSH * (1.0 + self._felt[2] / firm), -PUSH, PUSH))

    def _feel(self) -> None:
        """Nobody answers at once what they see and feel; a hand that did would shake the arms."""
        assert self.truth is not None
        now = np.array([self.part()[0], self.seen()[0], self.truth["force"][2]])
        self._felt += (now - self._felt) / (HZ * FEELS_S)

    def aim(self, u: np.ndarray, mend: tuple[bool, ...]) -> None:
        """One step: the right hand's target so that ``u`` comes true, corrected by eye."""
        assert self.truth is not None
        self._feel()
        dt = 1.0 / HZ
        fixed = se3.from_pose(self.truth["parts"][self.lab.kind["fixed"]])
        self._fixed[:3, 3] += (fixed[:3, 3] - self._fixed[:3, 3]) * dt / 0.2
        way = se3.rotation_vectors(self._fixed[:3, :3].T @ fixed[:3, :3])
        self._fixed[:3, :3] = (
            self._fixed[:3, :3] @ se3.from_rotvec(way * dt / 0.2, np.zeros(3))[:3, :3]
        )
        calm = np.array([0.0, 0.2, 0.2, 0.4, 0.4, 0.0])
        self._wander += -self._wander * dt / 1.0
        self._wander += calm * np.sqrt(2 * dt) * self.rng.normal(size=6)
        error = u - self.seen()
        error -= np.clip(error, -SEEN, SEEN)
        self._mend += 2.0 * dt * np.where(mend, np.clip(error, -5.0, 5.0), 0.0)
        self._mend = np.clip(self._mend, -MOST, MOST)
        goal = self._fixed @ poses.from_mating(u + self._mend + self._wander)
        self.right = goal @ se3.inv(self.places.moving_in_right)

    # ------------------------------------------------------------- the phases

    def _for(self, seconds: float) -> Iterator[float]:
        """0 to 1 over ``seconds``, a step at a time."""
        steps = max(int(seconds * HZ), 1)
        for k in range(1, steps + 1):
            yield k / steps

    FREE = (True, True, True, True, True, True)
    PUSHING = (False, True, True, True, True, True)
    TURNING = (False, True, True, True, True, False)

    def reach(self, start: dict[str, list[float]], apart: float = APART) -> Iterator[None]:
        """From wherever the hands are to where a trial starts, or further ``apart`` [mm]."""
        self.phase = "reaching"
        a = {arm: se3.from_pose(start[arm]) for arm in ARMS}
        u = np.array([apart, 0, 0, 0, 0, STROKE if self.lab.task == "bolt" else 0.0])
        away = self.places.fixed_in_base @ poses.from_mating(u)
        b = {"left": self.places.left, "right": away @ se3.inv(self.places.moving_in_right)}
        far = max(np.linalg.norm(b[arm][:3, 3] - a[arm][:3, 3]) for arm in ARMS)
        for w in self._for(max(far / 0.15, 1.0)):
            w = w * w * (3 - 2 * w)
            for arm in ARMS:
                turn = se3.rotation_vectors(se3.inv(a[arm]) @ b[arm])
                here = a[arm] @ se3.from_rotvec(w * turn, np.zeros(3))
                here[:3, 3] = (1 - w) * a[arm][:3, 3] + w * b[arm][:3, 3]
                setattr(self, arm, here)
            yield
        for _ in self._for(1.0):
            yield

    def trial(self) -> Iterator[None]:
        kind = self.lab.kind
        start = STROKE if self.lab.task == "bolt" else 0.0
        u = np.array([APART, 0.0, 0.0, 0.0, 0.0, start])
        self._mend[:] = 0.0
        self._turn = start
        self._fixed = se3.from_pose(self.truth["parts"][kind["fixed"]])  # type: ignore[index]
        self.phase = "waving"
        for w in self._for(3.0):
            swing = np.sin(2 * np.pi * 1.3 * 3.0 * w) * min(1.0, 6 * w, 6 * (1 - w))
            self.left = self.places.left @ poses.about_z(np.radians(12.0 * swing))
            self.aim(u + np.array([0, 0, 0, 0, 0, 20.0 * swing]), (False,) * 6)
            yield
        self.left = self.places.left.copy()
        self.phase = "still"
        for _ in self._for(1.2):
            self.aim(u, (False,) * 6)
            yield
        self.phase = "approaching"
        for w in self._for(2.0):
            self.aim(u + np.array([w * (-4.0 - APART), 0, 0, 0, 0, 0]), self.FREE)
            yield
        u[0] = -4.0
        for _ in self._for(6.0):
            self.aim(u, self.FREE)
            yield
            seen = self.seen()
            if np.hypot(*seen[1:3]) < 0.4 and np.hypot(*seen[3:5]) < 1.0:
                break
        yield from self._turn_on(u) if kind["kind"] == "helix" else self._push_in(u)
        self.phase = "letting go"
        for _ in self._for(0.6):
            self.aim(np.r_[self._felt[1], u[1:]], self.PUSHING)
            yield
        self.closed["right"] = 0.0
        for _ in self._for(1.0):
            self.aim(np.r_[self._felt[1], u[1:]], self.PUSHING)
            yield
        self.phase = "backing off"
        s = self.seen()[0]
        for w in self._for(2.0):
            self.aim(np.r_[(1 - w) * s + w * APART, u[1:]], self.TURNING)
            yield

    def _push_in(self, u: np.ndarray) -> Iterator[None]:
        self.phase, depth = "pushing", self.lab.kind["depth"]
        best, stuck, search = -10.0, 0, 0.0
        for _ in self._for(25.0):
            s = self.part()[0]
            if s > best + 0.1:
                best, stuck = s, 0
            stuck += 1
            if s > depth - 0.3 or stuck > 8.0 * HZ:
                break
            if stuck > 1.5 * HZ and s < 1.0:  # it sits on the face: feel for the hole
                search += 1.0 / HZ
            r = min(0.25 * search, 1.2)
            u[1:3] = r * np.array([np.cos(4.0 * search), np.sin(4.0 * search)])
            u[0] = min(self._felt[0], depth) + self.push()
            self.aim(u, self.PUSHING)
            yield
        for _ in self._for(0.8):
            self.aim(u, self.PUSHING)
            yield

    def _turn_on(self, u: np.ndarray) -> Iterator[None]:
        def turning(goal: float, rate: float) -> Iterator[None]:
            begun, stuck = u[5], 0
            for w in self._for(abs(goal - begun) / rate):
                u[5] = begun + w * (goal - begun)
                u[0] = self._felt[1] + self.push()
                self.aim(u, self.TURNING)
                yield
                stuck = stuck + 1 if abs(u[5] - self.seen()[5]) > 25.0 else 0
                if stuck > 1.0 * HZ:
                    return

        self.phase = "pushing"
        for _ in self._for(0.8):
            u[0] = self._felt[1] + self.push()
            self.aim(u, self.PUSHING)
            yield
        self.phase = "turning back"
        yield from turning(-STROKE, TURNING)
        for stroke in range(16):
            self.phase = f"stroke {stroke + 1}"
            yield from turning(STROKE, TURNING)
            if self.part()[0] > 4.0 or abs(u[5] - self.seen()[5]) > 25.0:
                break
            if self.truth["mode"] == "face":  # type: ignore[index]
                yield from turning(-STROKE, TURNING)  # the thread did not catch: once more
                continue
            self.closed["right"] = 0.45  # opens just past the nut
            for _ in self._for(0.6):
                u[0] = self._felt[0]
                self.aim(u, self.PUSHING)
                yield
            for w in self._for(2 * STROKE / RETURNING):
                u[0], u[5] = self._felt[0], STROKE - 2 * STROKE * w
                self.aim(u, self.TURNING)
                yield
            self.closed["right"] = 1.0
            for _ in self._for(0.8):
                u[0] = self._felt[0]
                self.aim(u, self.PUSHING)
                yield


class Quest:
    def __init__(self, recorder: Path) -> None:
        self.lab, self._recorder = load(), recorder
        self.person, self._controllers = Person(self.lab), Controllers()
        self._faults, self._truth = Faults(), Truth("quest")
        self._out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._told = ""
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        while True:
            if told := self._truth.next():
                self.person.truth = told

    def _tell(self, trial: str | None, state: str) -> None:
        text = json.dumps({"trial": trial, "state": state, "phase": self.person.phase})
        if text != self._told:
            self._told = text
            partial = lab_folder() / "quest.partial"
            partial.write_text(text)
            partial.replace(lab_folder() / "quest.json")
            print(f"{trial or '-'}: {self.person.phase}", flush=True)

    def run(self) -> None:
        person, controllers = self.person, self._controllers
        done: str | None = None
        trial: str | None = None
        steps: Iterator[None] | None = None
        due = time.monotonic()
        while True:
            due = max(due + 1.0 / HZ, time.monotonic() - 0.1)
            time.sleep(max(due - time.monotonic(), 0.0))
            status = read_status(self._recorder) or {}
            now = status.get("trial") if status.get("state") == "recording" else None
            if now and now != trial and person.truth:
                trial = now
                ask_put_back()
                steps = self._one(person.truth["hands"])
            elif trial and not now and done != trial and person.truth:
                done = trial  # it ended, early or not
                person.closed = {"left": 1.0, "right": 1.0}
                ask_put_back()
                hands = {a: pose_of(getattr(person, a)) for a in ARMS}
                steps = person.reach(hands, WIDE)
            if steps is not None:
                if next(steps, "over") == "over":
                    steps, person.phase = None, "done" if now else "rest"
                else:
                    for arm in ARMS:
                        controllers.move(arm, pose_of(getattr(person, arm)))
            self._tell(trial, "busy" if steps is not None else "idle")
            if not self._faults.on("quest"):
                data = packet(controllers.now, person.closed)
                self._out.sendto(data, ("127.0.0.1", PORT))

    def _one(self, hands: dict[str, list[float]]) -> Iterator[None]:
        self._controllers.hold(hands)
        yield from self.person.reach(hands)
        yield from self.person.trial()


def main() -> None:
    print("PRETENDED QUEST: this is a rehearsal", flush=True)
    recorder = lab_folder() / "controller" / "logs" / "recordings" / "recorder.json"
    Quest(recorder).run()


if __name__ == "__main__":
    sys.exit(main())
