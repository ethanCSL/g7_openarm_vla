"""The arms in MuJoCo, the parts in their hands, and what the parts do to each other.

The arms are the repository's own model with the base standing still. The parts have no body in
MuJoCo: a part in a hand moves with it, and where the two parts touch, a formula gives the
force on the hands (Mating). That is enough to feel a thread, a hole and a connector, and it
says what the truth was, which a rehearsal needs to check the processing. It is no model of
the real parts: every stiffness and friction here is a guess.
"""

from __future__ import annotations

import atexit
import json
import socket
import threading
import time
from dataclasses import dataclass, field

import mujoco
import numpy as np

from g7_openarm_contact.thread import axis_coordinates
from g7_openarm_mujoco.mujoco_node import model_directory
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.gravity import tilt_quat
from g7_openarm_real2sim import poses

from .lab import ARMS, Faults, Lab, Places, places
from .wheels import WHEELS

HZ = 500
TOLD_EVERY = 5  # steps between two reports of the truth
TRUTH_PORTS = {"mocap": 17701, "quest": 17702, "watch": 17703}
JOINTS = [f"{side}_{n}_joint" for side in "LR" for n in range(1, 8)]
FINGERS = [[f"{side}_8_{f}_joint" for f in "LR"] for side in "LR"]
STROKE = 0.045  # m, a finger from closed to open
FINGER_KP, FINGER_KD = 4000.0, 60.0  # N/m, Ns/m: position control behind a current limit
FINGER_N = 15.0
# Of the model's joint friction. With all of it the hands creep and jump by 4 mm under a hand
# that corrects by eye, more than the pretended person can cope with.
FRICTION = 0.3
HELD_OPEN = {"nut": 0.27, "bolt": 0.18, "peg": 0.18, "hole": 0.40, "plug": 0.25, "socket": 0.30}
LET_GO = 0.05  # openness above the part's at which a hand has let go
NEAR_MM = 20.0  # a hand closes around a part this close to where it held it before
GIVES_S = 0.02  # s, in which the pads give way
TABLE = 0.45  # m above base_link, where a part ends that is dropped


@dataclass
class Mating:
    """Force on the moving part, in the fixed part's mating frame. Millimetres, radians, N, Nm."""

    kind: str  # "helix", "free" or "keyed"
    depth: float
    phase: float  # rad, turn at which the thread starts meet, or at which a key fits
    lead: float = 2.0
    k_axial: float = 6.0  # N/mm; much stiffer parts shake at 500 steps a second
    k_side: float = 5.0
    k_tilt: float = 40.0  # Nm/rad
    k_turn: float = 25.0
    side_play: float = 0.08
    tilt_play: float = np.radians(0.4)
    turn_play: float = np.radians(0.6)
    axial_play: float = 0.10
    catch_mm: float = 1.0
    catch_tilt: float = np.radians(4.0)
    chamfer_mm: float = 5.0  # this far off, the chamfers still lead the part to the middle
    catch_turn: float = np.radians(4.0)
    friction: float = 0.25
    insertion_n: float = 1.0  # the least it takes to push it in
    running_nm: float = 0.05
    mated: bool = False
    seated: bool = False  # its chamfer sits in the other's, so it does not slide off any more
    beside: bool = False  # it went past the face, so nothing holds it back any more
    zero: float = 0.0  # rad, where the thread was caught
    jam_at: float | None = None  # rad or mm, where it got stuck
    force: np.ndarray = field(default_factory=lambda: np.zeros(3))
    torque: np.ndarray = field(default_factory=lambda: np.zeros(3))
    mode: str = "no_contact"
    _last: np.ndarray | None = None

    def forget(self) -> None:
        self.mated = self.seated = self.beside = False
        self.jam_at = self._last = None
        self.force, self.torque, self.mode = np.zeros(3), np.zeros(3), "no_contact"

    def fold(self, turn: float) -> float:
        return float((turn - self.phase + np.pi) % (2 * np.pi) - np.pi)

    def step(self, c: np.ndarray, dt: float, jam: bool) -> None:
        """c: s, x, y [mm], tilt x, y, turn [rad]."""
        last = c if self._last is None else self._last
        rate = np.clip((c - last) / dt, -500.0, 500.0)
        self._last = c.copy()
        s, side, tilt, turn = c[0], c[1:3], c[3:5], c[5]
        off, lean = float(np.linalg.norm(side)), float(np.linalg.norm(tilt))
        self.force, self.torque, self.mode = np.zeros(3), np.zeros(3), "no_contact"
        if s <= 0.0:
            self.seated = self.beside = False
        elif off > 12.0 and not self.mated:
            self.beside = True
        if self.beside:
            return
        in_line = (off < self.catch_mm or self.seated) and lean < self.catch_tilt
        if not self.mated:
            if s <= 0.0:
                self.jam_at = None
                return
            if self.kind == "helix":
                turns, before = self.fold(turn), self.fold(last[5])
                caught = in_line and before < 0.0 <= turns and turns - before < 1.0
                self.zero = turn - turns
            else:
                caught = in_line and (self.kind == "free" or abs(self.fold(turn)) < self.catch_turn)
            if not caught:
                push = max(self.k_axial * s + 0.01 * rate[0], 0.0)
                slide = np.linalg.norm(rate[1:3])
                self.force[2] = -push
                if slide > 1e-6:
                    self.force[:2] = -self.friction * push * np.tanh(slide / 10) * rate[1:3] / slide
                self.seated |= in_line
                if self.seated:
                    self._side(side, tilt, rate)
                elif 1e-6 < off < self.chamfer_mm:
                    self.force[:2] -= 0.7 * push * side / off
                self.torque[2] = -0.004 * push * np.tanh(rate[5] / 0.1)
                self.mode = "face"
                return
            self.mated = True
        self._mated(s, side, tilt, turn, rate, jam)

    def _side(self, side: np.ndarray, tilt: np.ndarray, rate: np.ndarray) -> float:
        """The walls push back. Returns how hard the part rubs on them [N]."""
        off, lean = float(np.linalg.norm(side)), float(np.linalg.norm(tilt))
        press = self.k_side * max(off - self.side_play, 0.0)
        if off > 1e-9:
            self.force[:2] -= press * side / off
        self.force[:2] -= 0.01 * rate[1:3]
        bend = self.k_tilt * max(lean - self.tilt_play, 0.0)
        if lean > 1e-9:
            self.torque[:2] -= bend * tilt / lean
        self.torque[:2] -= 0.05 * rate[3:5]
        return press + bend / 0.008

    def _mated(self, s, side, tilt, turn, rate, jam: bool) -> None:
        self.mode = "engaged"
        drag = self.friction * self._side(side, tilt, rate)
        if self.kind == "helix":
            per_rad = self.lead / (2 * np.pi)
            slack = s - per_rad * (turn - self.zero)
            slack -= np.clip(slack, -self.axial_play, self.axial_play)
            axial = -self.k_axial * slack - 0.01 * (rate[0] - per_rad * rate[5])
            self.force[2] = axial
            self.torque[2] = -per_rad * axial / 1e3
            self.torque[2] -= (self.running_nm + 0.008 * drag) * np.tanh(rate[5] / 0.05)
            if self.jam_at is None and jam and turn - self.zero > np.pi:
                self.jam_at = turn
            if self.jam_at is not None:
                over = max(turn - self.jam_at, 0.0)
                self.torque[2] -= self.k_turn * over + 0.05 * rate[5] * (over > 0)
                self.mode = "jammed" if over > np.radians(1.0) else self.mode
            if turn < self.zero - 0.05:
                self.mated = False
            return
        if self.jam_at is None and jam and s > 0.4 * self.depth:
            self.jam_at = s
        self.force[2] = -(self.insertion_n + drag) * np.tanh(rate[0] / 10.0)
        stop = self.depth if self.jam_at is None else self.jam_at
        if s > stop:
            self.force[2] -= self.k_axial * (s - stop) + 0.01 * rate[0]
            if self.jam_at is not None and s > stop + 0.1:
                self.mode = "jammed"
        if self.kind == "keyed":
            over = self.fold(turn)
            over -= np.clip(over, -self.turn_play, self.turn_play)
            self.torque[2] = -self.k_turn * over - 0.05 * rate[5]
        if s < 0.0:
            self.mated = False

    def rests(self, c: np.ndarray) -> np.ndarray:
        """Where the moving part is while its hand is at ``c``: metal does not give way, the
        pads of the fingers do. After ``step``."""
        out = c.copy()
        if self.mode == "face":
            out[0] = min(c[0], 0.0)
        if self.mated or (self.seated and self.mode == "face"):
            for part, play in ((slice(1, 3), self.side_play), (slice(3, 5), self.tilt_play)):
                out[part] *= min(1.0, play / max(float(np.linalg.norm(c[part])), 1e-9))
        if not self.mated:
            return out
        if self.kind == "helix":
            if self.jam_at is not None:
                out[5] = min(c[5], self.jam_at)
            line = self.lead / (2 * np.pi) * (out[5] - self.zero)
            out[0] = line + np.clip(c[0] - line, -self.axial_play, self.axial_play)
            return out
        out[0] = min(c[0], self.depth if self.jam_at is None else self.jam_at)
        if self.kind == "keyed":
            over = self.fold(c[5])
            out[5] = c[5] - over + np.clip(over, -self.turn_play, self.turn_play)
        return out


def start_phase(lab: Lab) -> float:
    """[rad] the nut's turn at which its thread starts on the bolt's; a key fits at 0."""
    helix = lab.kind["kind"] == "helix"
    return float(np.random.default_rng(lab.seed).uniform(-0.4, 0.4)) if helix else 0.0


def pose_of(T: np.ndarray) -> list[float]:
    """se3.to_pose, quickly."""
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, T[:3, :3].reshape(9))
    return [*T[:3, 3].tolist(), *(q if q[0] >= 0 else -q).tolist()]


class World:
    def __init__(self, lab: Lab, where: Places | None = None) -> None:
        self.lab, self.places = lab, where or places(lab)
        kind = lab.kind
        self.mating = Mating(
            kind["kind"],
            kind["depth"],
            phase=start_phase(lab),
        )
        with model_directory() as folder:
            spec = mujoco.MjSpec.from_file((folder / "scene.xml").as_posix())
        for joint in list(spec.body("AMR_base_link").joints):
            spec.delete(joint)
        spec.option.timestep = 1.0 / HZ
        level = se3.from_pose(np.r_[np.zeros(3), tilt_quat(*lab.base_tilt)])[:3, :3]
        spec.option.gravity = level.T @ [0.0, 0.0, -9.81]
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._q = [int(self.model.joint(n).qposadr[0]) for n in JOINTS]
        self._v = [int(self.model.joint(n).dofadr[0]) for n in JOINTS]
        self._limit = np.array([self.model.actuator(n[:-5] + "motor").ctrlrange[1] for n in JOINTS])
        self._act = [self.model.actuator(n[:-5] + "motor").id for n in JOINTS]
        self._fq = np.array([[int(self.model.joint(n).qposadr[0]) for n in f] for f in FINGERS])
        self._fv = np.array([[int(self.model.joint(n).dofadr[0]) for n in f] for f in FINGERS])
        self._fj = np.array([[self.model.joint(n).id for n in f] for f in FINGERS])
        self._fa = np.array(
            [[self.model.actuator(n[:-5] + "motor").id for n in f] for f in FINGERS]
        )
        self.model.dof_frictionloss[self._v] *= FRICTION
        self._hand = [self.model.body(n).id for n in ("L_tcp", "R_tcp")]
        self._base = self.model.body("AMR_base_link").id
        self.data.qpos[[self._q[6], self._q[13]]] = 0.2  # where the real arms hang

        # One MIT command per arm joint in true joint angles, and an opening per gripper.
        self.kp, self.kd = np.zeros(14), np.zeros(14)
        self.q_des, self.dq_des, self.tau_ff = np.zeros(14), np.zeros(14), np.zeros(14)
        self.opening: list[float | None] = [None, None]
        self.torque = np.zeros(14)

        self.moving_held = True
        self.fixed_held = lab.held_by == "left"
        self._moving_in_hand = self.places.moving_in_right.copy()
        self._moving_in_fixed: np.ndarray | None = None  # let go, and on the fixed part
        self._lying: np.ndarray | None = None  # let go, and fallen
        self._fixed_lying: np.ndarray | None = None
        self.moving, self.fixed = np.eye(4), np.eye(4)
        self.coordinates = np.zeros(6)
        self._in_fixed = np.eye(4)
        self.hung: tuple[str, float] | None = None  # arm, kg: a weight on its gripper
        self._given = np.zeros(6)  # how far the part is from where its hand would have it
        self._turn = 0.0
        self.steps = 0
        self.lock = threading.Lock()
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ state

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[self._q].copy()

    @property
    def dq(self) -> np.ndarray:
        return self.data.qvel[self._v].copy()

    def openness(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.data.qpos[self._fq].mean(axis=1) / STROKE,
            self.data.qvel[self._fv].mean(axis=1) / STROKE,
        )

    def hand(self, i: int) -> np.ndarray:
        """TCP in base_link: 0 left, 1 right."""
        d, k, out = self.data, self._hand[i], np.eye(4)
        base = d.xmat[self._base].reshape(3, 3).T
        out[:3, :3] = base @ d.xmat[k].reshape(3, 3)
        out[:3, 3] = base @ (d.xpos[k] - d.xpos[self._base])
        return out

    # ------------------------------------------------------------------- step

    def step(self, jam: bool = False) -> None:
        d = self.data
        self.torque = np.clip(
            self.kp * (self.q_des - d.qpos[self._q])
            + self.kd * (self.dq_des - d.qvel[self._v])
            + self.tau_ff,
            -self._limit,
            self._limit,
        )
        d.ctrl[self._act] = self.torque
        for i, goal in enumerate(self.opening):
            if goal is not None:
                pull = FINGER_KP * (goal * STROKE - d.qpos[self._fq[i]])
                pull -= FINGER_KD * d.qvel[self._fv[i]]
                d.ctrl[self._fa[i]] = np.clip(pull, -FINGER_N, FINGER_N)
        left, right = self.hand(0), self.hand(1)
        self._carry(left, right)
        self._touch(right, jam)
        mujoco.mj_step(self.model, d)
        self.steps += 1

    def _carry(self, left: np.ndarray, right: np.ndarray) -> None:
        """Which part goes with which hand, and where both are."""
        now = self.openness()[0]
        kind = self.lab.kind
        if self.lab.held_by == "fixture":
            self.fixed = self.places.fixed_in_base
        elif self.fixed_held:
            self.fixed = left @ self.places.fixed_in_left
            if self._opened(0, now, kind["fixed"]):
                self.fixed_held, self._fixed_lying = False, self.fixed.copy()
        else:
            assert self._fixed_lying is not None
            self.fixed = self._fixed_lying
            self.fixed[2, 3] = max(self.fixed[2, 3] - 1.0 / HZ, TABLE)
        if self.moving_held:
            self.moving = right @ self._moving_in_hand
            if self._opened(1, now, kind["moving"]):
                self.moving_held = False
                if self.mating.mated:
                    self._moving_in_fixed = self._in_fixed
                    self.moving = self.fixed @ self._in_fixed
                else:
                    self._lying = self.moving.copy()
        elif self._moving_in_fixed is not None:
            self.moving = self.fixed @ self._moving_in_fixed
        else:
            assert self._lying is not None
            self.moving = self._lying
            self.moving[2, 3] = max(self.moving[2, 3] - 1.0 / HZ, TABLE)
        self._block(0, kind["fixed"], self.fixed_held)
        near = self.moving_held
        if not near:
            place = se3.inv(right) @ self.moving
            away = np.linalg.norm(place[:3, 3] - self.places.moving_in_right[:3, 3]) * 1e3
            near = away < NEAR_MM
            if near and now[1] < HELD_OPEN[kind["moving"]] + 0.02:
                self.moving_held, self._moving_in_hand = True, place
                self._moving_in_fixed = self._lying = None
        self._block(1, kind["moving"], near)

    def _opened(self, i: int, now: np.ndarray, part: str) -> bool:
        """The hand was told to open, and has: a push on the fingers does not drop the part."""
        told = self.opening[i]
        enough = HELD_OPEN[part] + LET_GO
        return told is not None and told > enough and bool(now[i] > enough)

    def _block(self, i: int, part: str, there: bool) -> None:
        """The fingers cannot close further than the part between them lets them."""
        least = HELD_OPEN[part] * STROKE if there else 0.0
        self.model.jnt_range[self._fj[i], 0] = least

    def _touch(self, right: np.ndarray, jam: bool) -> None:
        self._in_fixed = se3.inv(self.fixed) @ self.moving
        pose = axis_coordinates(self._in_fixed[None])
        turn = float(pose.theta[0])
        self._turn += (turn - self._turn + np.pi) % (2 * np.pi) - np.pi
        c = np.r_[pose.s[0], pose.lateral[0], np.radians(pose.tilt[0]), self._turn]
        self.data.xfrc_applied[self._hand] = 0.0
        if self.hung:
            k, pull = self._hand[ARMS.index(self.hung[0])], np.array([0, 0, -9.81 * self.hung[1]])
            lever = self.data.xpos[k] - self.data.xipos[k]
            self.data.xfrc_applied[k] = np.r_[pull, np.cross(lever, pull)]
        if not self.moving_held:
            # Nothing pushes on a part that lies on its thread or in its hole.
            self.mating.force, self.mating.torque = np.zeros(3), np.zeros(3)
            self.mating.mode = "engaged" if self.mating.mated else "no_contact"
            self.mating._last = None
            self.coordinates, self._given[:] = c, 0.0
            return
        self.mating.step(c, 1.0 / HZ, jam)
        self._given += (self.mating.rests(c) - c - self._given) / (HZ * GIVES_S)
        self.coordinates = c + self._given
        if np.abs(self._given).max() > 1e-4:
            u = self.coordinates.copy()
            u[3:] = np.degrees(u[3:])
            self._in_fixed = poses.from_mating(u)
            self.moving = self.fixed @ self._in_fixed
        force, torque = self.mating.force, self.mating.torque
        if not (force.any() or torque.any()):
            return
        base = self.data.xmat[self._base].reshape(3, 3)
        turned = base @ self.fixed[:3, :3]
        point = self.data.xpos[self._base] + base @ self.moving[:3, 3]
        sides = [(1, 1.0)] + ([(0, -1.0)] if self.fixed_held else [])
        for i, sign in sides:
            arm = point - self.data.xipos[self._hand[i]]
            f = sign * turned @ force
            self.data.xfrc_applied[self._hand[i]] += np.r_[
                f, sign * turned @ torque + np.cross(arm, f)
            ]

    def put_back(self) -> None:
        """The person puts both parts back into the hands."""
        self.moving_held, self.fixed_held = True, self.lab.held_by == "left"
        self._moving_in_hand = self.places.moving_in_right.copy()
        self._moving_in_fixed = self._lying = self._fixed_lying = None
        self.mating.forget()

    def colliding(self) -> list[list[str]]:
        """Bodies of the arms that press on something. Parts are not in here (Mating)."""
        found = set()
        for c in self.data.contact:
            pair = [self.model.body(self.model.geom_bodyid[g]).name for g in (c.geom1, c.geom2)]
            sides = {name[:2] for name in pair} & {"L_", "R_"}
            if sides and c.dist < 0.0 and (len(sides) == 2 or not all("_8_" in n for n in pair)):
                found.add(tuple(sorted(pair)))
        return [list(pair) for pair in sorted(found)]

    def truth(self) -> dict:
        kind = self.lab.kind
        return {
            "t": time.time(),
            "q": self.q.tolist(),
            "openness": self.openness()[0].tolist(),
            "hands": {arm: pose_of(self.hand(i)) for i, arm in enumerate(ARMS)},
            "parts": {
                kind["moving"]: pose_of(self.moving),
                kind["fixed"]: pose_of(self.fixed),
            },
            "held": [self.fixed_held, self.moving_held],
            "coordinates": self.coordinates.tolist(),
            "mode": self.mating.mode,
            "force": self.mating.force.tolist(),
            "torque": self.mating.torque.tolist(),
            "colliding": self.colliding(),
            "base": WHEELS.pose.tolist(),
        }


class Running:
    """The world in real time, in a thread, telling the other pretended devices the truth."""

    def __init__(self, world: World, faults: Faults) -> None:
        self.world, self._faults = world, faults
        self._out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._in = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._in.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._in.bind(("127.0.0.1", TRUTH_PORTS["watch"] + 1))
        self._in.setblocking(False)
        self.late = 0
        self._over = threading.Event()
        self._thread = threading.Thread(target=self._run, name="world", daemon=True)
        self._thread.start()
        # MuJoCo crashes or hangs when Python is taken down under it.
        atexit.register(self.stop)

    def stop(self) -> None:
        self._over.set()
        self._thread.join(2.0)

    def _run(self) -> None:
        due = time.monotonic()
        while not self._over.is_set():
            jam, hung = self._faults.on("jam"), self._faults.of("weight")
            self.world.hung = (hung[0], float(hung[1])) if hung else None
            with self.world.lock:
                for _ in range(TOLD_EVERY):
                    self.world.step(jam)
                WHEELS.step(TOLD_EVERY / HZ)
                told = json.dumps(self.world.truth()).encode()
            for port in TRUTH_PORTS.values():
                self._out.sendto(told, ("127.0.0.1", port))
            try:
                if self._in.recv(64) == b"put back":
                    with self.world.lock:
                        self.world.put_back()
            except BlockingIOError:
                pass
            due += TOLD_EVERY / HZ
            wait = due - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            elif wait < -0.1:
                self.late += 1
                due = time.monotonic()


def ask_put_back() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.sendto(b"put back", ("127.0.0.1", TRUTH_PORTS["watch"] + 1))


class Truth:
    """The newest report, for a device that listens on its own port."""

    def __init__(self, who: str) -> None:
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind(("127.0.0.1", TRUTH_PORTS[who]))
        self._socket.settimeout(0.5)

    def close(self) -> None:
        self._socket.close()

    def next(self) -> dict | None:
        """The next report, None when none came for half a second."""
        try:
            return json.loads(self._socket.recv(8192))
        except TimeoutError:
            return None
