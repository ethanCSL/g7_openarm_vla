"""The same replays without a GPU: MuJoCo for the arms and the grasp, a formula for the coupling.

The arms are the repository's MuJoCo model, commands, friction and delay included. The pads and
the part they hold are boxes that touch, slip and give. What the two parts do to each other is
not computed from their surfaces, though: the moving part hangs in six joints at the fixed one,
whose limits are the play of the coupling, and

    helix   s - lead / 360 turn is limited to the axial play on either side (a tendon)
            friction: torque = mu radius / cos(flank) |axial force| + mu radius |side force|
    others  friction: force along the axis = mu (|side force| + the two forces that hold a tilt)

It is there to try programmes and settings quickly, on any computer, and as a second opinion with
other physics behind it. For numbers about surfaces (chamfers, jamming, cross-threading) use
isaac/world.py.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from . import poses
from .kinematics import ArmKinematics
from .programme import Programme
from .rehearsal import HOME, Host, Played
from .residual import Acting, Answer, Probe, Residual, Trace
from .simulator import COMMANDS, Batch, Motion, command_rows
from .task import HANDS, Task
from .unmodelled import Unmodelled

ARM = [f"{side}_{j}_joint" for side in "LR" for j in range(1, 8)]
SIDE = {"left": "L", "right": "R"}
STEEL = 7850.0  # kg/m^3
PAD = (0.003, 0.010, 0.017)  # m, half sizes of a pad: closing, across, along the hand
PAD_AT = 0.045  # m from the TCP to the pads' middle
ROUND = 16  # sides of the prism that stands for a round part
IMPEDANCE = 0.95  # of the pads' contacts, MuJoCo's d
AT_TENDON = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON)
AT_JOINT = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
CONE = np.array([[np.cos(a), np.sin(a)] for a in 2 * np.pi * np.arange(8) / 8])
CLOSING_SPEED = 0.1  # m/s of a finger that meets nothing
EXTRA_CLOSED = 6e-4  # m from the middle to a pad with the finger joint at 0


@dataclass(frozen=True)
class Shape:
    """What the formula needs of the parts, [mujoco] of the task file."""

    model: str  # MJCF of the robot, below the assets folder or the repository
    across: float  # mm over the flats or the diameter of the moving part
    length: float  # mm of the moving part along its axis
    axial_play: float  # mm
    radial_play: float  # mm to every side
    tilt_play: float  # deg
    radius: float  # mm at which the coupling rubs
    flank: float = 0.0  # deg between the axis and the normal of the rubbing surface
    touch: float = 0.0  # mm depth at which the parts meet when their starts are in line, and how
    # far beside the axis the chamfers of 45 deg still guide one into the other
    climb: float = 0.0  # mm a helix part is higher just before it drops onto the start
    meets: float | None = None  # deg of turn at which the starts of a helix meet, once in a turn;
    # without it where a part resting at ``touch`` would be on the helix
    face: float = 20.0  # mm beside the axis from where one part passes the other without touching
    dt: float = 0.001


def _pad_poses(m: Any, task: Task, kin: ArmKinematics) -> list[np.ndarray]:
    """The pads face each other across the TCP, ``EXTRA_CLOSED`` from it when closed. (7,) in
    the finger bodies."""
    d, hand, out = mujoco.MjData(m), kin.fk(np.zeros(7)), []
    c = np.array(task.robot.closing_axis)
    names = task.moving_hand
    for body, joint in zip(task.robot.pads[names], task.robot.fingers[names], strict=True):
        d.qpos[:] = 0.0
        mujoco.mj_kinematics(m, d)
        at = poses.compose(d.body(body).xmat.reshape(3, 3), d.body(body).xpos)
        d.joint(joint).qpos[0] = 0.01
        mujoco.mj_kinematics(m, d)
        side = np.sign(hand[:3, :3].T @ (d.body(body).xpos - at[:3, 3]) @ c)
        pad = poses.compose(np.eye(3), side * c * (EXTRA_CLOSED + PAD[0]) + [0, 0, PAD_AT])
        out.append(poses.to_pose(poses.inv(at) @ hand @ pad))
    return out


def _xml(
    shape: Shape,
    task: Task,
    model: Path,
    pads: Sequence[np.ndarray] | None,
    alone: bool,
    holder: str = "",
) -> str:
    """``pads``: their poses in the finger bodies; None: a robot without. ``alone``: without the
    other arm. ``holder``: the body that carries the fixed part; empty: it stands in the world."""
    hand = task.moving_hand
    drop = ("AMR_F", "AMR_R", "HEAD") + ((SIDE[task.other_hand] + "_",) if alone else ())
    root = ET.parse(model).getroot()
    for name in ("asset", "actuator", "sensor", "contact", "equality", "keyframe", "tendon"):
        for section in root.findall(name):
            root.remove(section)
    for parent in root.iter():
        for child in list(parent):
            other = child.tag == "body" and child.attrib["name"].startswith(drop)
            if other or child.tag in ("geom", "freejoint", "site", "light", "camera"):
                parent.remove(child)
    for joint in root.iter("joint"):
        if "name" in joint.attrib:  # the recordings are the judge of where joints can be
            joint.attrib.pop("range", None)
    world = root.find("worldbody")
    assert world is not None
    base = world[0]
    base.attrib["pos"] = "0 0 0"
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(  # noslip: without it a held part creeps out of the fingers
        noslip_iterations="4",
        timestep=str(shape.dt),
        integrator="implicitfast",
        cone="elliptic",
        impratio="100",
    )
    bodies = {b.attrib["name"]: b for b in root.iter("body")}
    for i, at in enumerate(pads or ()):
        ET.SubElement(
            bodies[task.robot.pads[hand][i]],
            "geom",
            name=f"pad{i}",
            type="box",
            size=" ".join(f"{x:.6f}" for x in PAD),
            pos=" ".join(f"{x:.9f}" for x in at[:3]),
            quat=" ".join(f"{x:.9f}" for x in at[3:]),
            contype="0",
            conaffinity="0",
            mass="0",
        )
    part = task.parts[task.moving]
    a, h = shape.across / 2e3, shape.length / 2e3
    volume = 2 * h * (np.sqrt(3) * 2 * a * a if part.fold == 6 else np.pi * a * a)
    mass = 0.6 * volume * STEEL  # about what is left of a nut with its hole
    inertia = [mass * (a * a / 4 + h * h / 3)] * 2 + [mass * a * a / 2]
    hole = ET.SubElement(bodies.get(holder, world), "body", name="fixed", pos="0 0 0")
    body = ET.SubElement(hole, "body", name="moving", pos="0 0 0")
    ET.SubElement(
        body,
        "inertial",
        pos=f"0 0 {-h:.6f}",
        mass=f"{mass:.6f}",
        diaginertia=" ".join(f"{x:.4e}" for x in inertia),
    )
    solid = {"solreflimit": "0.003 1", "solimplimit": "0.95 0.99 0.0001"}
    for name, kind, axis in (
        ("x", "slide", "1 0 0"),
        ("y", "slide", "0 1 0"),
        ("s", "slide", "0 0 1"),
        ("tilt_x", "hinge", "1 0 0"),
        ("tilt_y", "hinge", "0 1 0"),
        ("turn", "hinge", "0 0 1"),
    ):
        ET.SubElement(
            body,
            "joint",
            name=name,
            type=kind,
            axis=axis,
            limited="false",
            range="-1 1",
            armature="1e-6" if kind == "hinge" else "0",
            damping="1e-5" if kind == "hinge" else "0",
            solreffriction="0.003 1",
            # MuJoCo's default is meant for joints that carry more than a nut: there dry friction
            # is a damper that gives 0.08 N m at most, however much is asked for.
            solimpfriction="0.999 0.999 0.001",
            **solid,
        )
    # Boxes across each other: they touch the pads' boxes along lines and faces, where MuJoCo
    # finds a single point for a cylinder and the part turns out of the hand.
    fold = part.fold or ROUND
    side = a * np.tan(np.pi / fold)
    contact = ET.SubElement(root, "contact")
    for k in range(fold // 2):
        angle = np.radians(part.flat_angle) + 2 * np.pi * k / fold
        ET.SubElement(
            body,
            "geom",
            name=f"side{k}",
            type="box",
            size=f"{a:.6f} {side:.6f} {h:.6f}",
            pos=f"0 0 {-h:.6f}",
            euler=f"0 0 {angle:.6f}",
            contype="0",
            conaffinity="0",
            mass="0",
        )
        # As pairs, because only those have a time constant of their own for friction. MuJoCo
        # leaves out how a contact is accelerated by the turning of the hand, and what sticks
        # creeps by that acceleration times this constant: with the pads' own, 6 mm/s in a hand
        # that is waved about.
        for i in range(len(pads or ())):
            ET.SubElement(
                contact,
                "pair",
                geom1=f"pad{i}",
                geom2=f"side{k}",
                condim="4",
                friction="0.5 0.5 0.002 0.0001 0.0001",
                solreffriction=f"{2 * shape.dt:g} 1",
            )
    tendons = ET.SubElement(root, "tendon")
    tendon = ET.SubElement(tendons, "fixed", name="helix", limited="false")
    tendon.attrib.update(solid | {"range": "-1 1"})
    ET.SubElement(tendon, "joint", joint="s", coef="1")
    per_rad = task.coupling.lead / 1e3 / (2 * np.pi)
    ET.SubElement(tendon, "joint", joint="turn", coef=f"{-per_rad:.9g}")
    # The chamfers: a cone of 45 deg, as eight planes, that guides one part into the other.
    for i, across in enumerate(CONE):
        plane = ET.SubElement(tendons, "fixed", name=f"cone{i}", limited="false")
        plane.attrib.update(solid | {"range": "-1 1"})
        for name, coef in zip("sxy", (1.0, *across), strict=True):
            ET.SubElement(plane, "joint", joint=name, coef=f"{coef:.6f}")
    a_, b_ = task.robot.fingers[hand]
    both = ET.SubElement(ET.SubElement(root, "equality"), "joint", joint1=a_, joint2=b_)
    both.attrib.update(polycoef="0 1 0 0 0", solref="0.005 1")
    return ET.tostring(root, encoding="unicode")


def _slice(index: np.ndarray) -> Any:
    """The same index as a slice where it can be one, which is a view and fast."""
    if len(index) and np.all(np.diff(index) == 1):
        return slice(int(index[0]), int(index[-1]) + 1)
    return index.copy()


class _World:
    """One robot, in one process."""

    def __init__(
        self,
        task: Task,
        shape: Shape,
        model: Path,
        urdf: Path,
        alone: bool = False,
        holder: str = "",
    ) -> None:
        self.task, self.shape, hand = task, shape, task.moving_hand
        # Compiled twice: where the pads go can only be read off the compiled robot.
        plain = mujoco.MjModel.from_xml_string(_xml(shape, task, model, None, alone, holder))
        pads = _pad_poses(plain, task, ArmKinematics(urdf, task.robot.hands[hand]))
        self.m = m = mujoco.MjModel.from_xml_string(_xml(shape, task, model, pads, alone, holder))
        self.d = mujoco.MjData(m)

        def joints(names: Sequence[str]) -> tuple[Any, Any]:
            ids = [m.joint(n).id for n in names]
            return tuple(_slice(x[ids]) for x in (m.jnt_qposadr, m.jnt_dofadr))

        # Columns of the 14 joints that are there; the others stay where they were put.
        right = 7 if hand == "right" else 0
        self.has = np.arange(right, right + 7) if alone else np.arange(14)
        self.at_rest = np.zeros(14)
        self.arm_q, self.arm_v = joints([ARM[i] for i in self.has])
        self.nut_q, self.nut_v = joints(["x", "y", "s", "tilt_x", "tilt_y", "turn"])
        assert isinstance(self.nut_v, slice)  # so that parts of it can be written
        self.finger_q, self.finger_v = joints(task.robot.fingers[hand])
        self.other_q, _ = joints(() if alone else task.robot.fingers[task.other_hand])
        self.nut_joints = {n: m.joint(n).id for n in ("x", "y", "s", "tilt_x", "tilt_y")}
        self.friction = m.dof_frictionloss.copy()
        self.damping = m.dof_damping.copy()
        self.fixed, self.moving = m.body("fixed").id, m.body("moving").id
        ends = np.stack([m.pair_geom1, m.pair_geom2])
        pads = [m.geom(f"pad{i}").id for i in range(2)]
        self.finger_of = m.geom_bodyid[np.where(np.isin(ends[0], pads), *ends)]  # of every pair
        self.held = [i for i in range(m.ngeom) if m.geom_bodyid[i] == self.moving]
        self.effort = np.tile([40.0, 40.0, 27.0, 27.0, 7.0, 7.0, 7.0], 2)[self.has]

    # -------------------------------------------------------- parameters, state

    def set_parameters(
        self,
        values: Mapping[str, float],
        uneven: np.ndarray | None = None,
        beyond: Unmodelled | None = None,
    ) -> None:
        m, task = self.m, self.task
        self.beyond = beyond
        factor = np.ones(14)
        self.grip = 15.0
        self.delay, clearance, self.mu, pad_mu, stiffness = 0.0, 0.0, 0.15, 0.6, 3e4
        pads = f"{task.moving_hand}_pads"
        for p in task.space.all:
            v = float(values[p.name])
            if p.kind == "joint_friction":
                for j in p.joints:
                    factor[ARM.index(j)] = v
            elif p.kind == "grip_force" and p.hand == task.moving_hand:
                self.grip = v
            elif p.kind == "delay":
                self.delay = v
            elif p.kind == "clearance":
                clearance = v
            elif p.kind == "friction" and set(p.between) == {task.moving, task.fixed}:
                self.mu = v
            elif p.kind == "friction" and pads in p.between:
                pad_mu = v
            elif p.kind == "stiffness" and pads in p.between:
                stiffness = v
        factor = factor[self.has]
        m.dof_frictionloss[self.arm_v] = (
            self.friction[self.arm_v] * factor * (1.0 if uneven is None else uneven)
        )
        self.viscous = self.damping[self.arm_v] * factor
        m.pair_friction[:, :2] = pad_mu
        # MuJoCo's spring is per contact and on an acceleration: a force F per contact presses in
        # by (1 - d) A F / k, with A the inverse mass MuJoCo reckons with. A flat on a pad has 8,
        # an edge of a round one half as many.
        A = m.body_invweight0[self.moving, 0] + m.body_invweight0[self.finger_of, 0]
        k = stiffness * (1.0 - IMPEDANCE) * A / (8.0 if task.parts[task.moving].fold else 4.0)
        self.squeeze = self.grip / stiffness
        m.pair_solref[:] = np.stack([-k, -2.0 * np.sqrt(k)], axis=1)
        m.pair_solimp[:] = [IMPEDANCE, IMPEDANCE, 1e-4, 0.5, 2.0]
        flank = np.cos(np.radians(self.shape.flank))
        self.half_axial = self.shape.axial_play / 2 + clearance / flank  # mm
        self.half_radial = max(self.shape.radial_play + clearance, 1e-3)
        self.rub = self.mu * self.shape.radius / 1e3 / flank
        self.rub_side = self.mu * self.shape.radius / 1e3

    def put(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        opening: np.ndarray,
        moving: np.ndarray,
        fixed: np.ndarray,
        mated: bool | None = None,
    ) -> None:
        """``moving``, ``fixed``: mating frames in the base."""
        m, d, c = self.m, self.d, self.task.coupling
        mujoco.mj_resetData(m, d)
        m.dof_frictionloss[self.nut_v] = 0.0  # what the last replay left
        pose = poses.to_pose(fixed)
        m.body_pos[self.fixed], m.body_quat[self.fixed] = pose[:3], pose[3:]
        s, x, y, tilt_x, tilt_y, turn = poses.mating((poses.inv(fixed) @ moving)[None])[0]
        self.at_rest = q.copy()
        d.qpos[self.arm_q], d.qvel[self.arm_v] = q[self.has], dq[self.has]
        other = HANDS.index(self.task.other_hand)
        d.qpos[self.finger_q], d.qpos[self.other_q] = opening[1 - other], opening[other]
        d.qpos[self.nut_q] = [x / 1e3, y / 1e3, s / 1e3, *np.radians([tilt_x, tilt_y, turn])]
        self.per_deg = c.lead / 360.0
        off = s - self.per_deg * turn - c.phase
        near = c.pitch * np.round(off / c.pitch) if c.kind == "helix" else 0.0
        if mated is None:
            deep, begins = s, self.shape.touch
            if self.shape.meets is not None:  # the thread begins a little above the rest there
                deep, begins = s - (off - near), c.on_helix(self.shape.meets, begins)
            mated = deep > begins - 0.05 and (c.kind != "helix" or abs(off - near) < 0.3)
        self.level = c.phase + near
        self.couple(bool(mated))
        self.round = self._ahead(turn)
        self.press = 0.0
        self.brake = np.zeros(2)

    def _ahead(self, turn: float) -> float:
        """Whole and part turns since the starts last met (helix)."""
        return (self.level_turn() + turn) / 360.0 if self.task.coupling.kind == "helix" else 0.0

    def level_turn(self) -> float:
        if self.shape.meets is not None:
            return -self.shape.meets
        return -(self.shape.touch - self.task.coupling.phase) / self.per_deg

    def couple(self, on: bool) -> None:
        m, kind = self.m, self.task.coupling.kind
        self.mated = on
        for name in ("x", "y", "tilt_x", "tilt_y"):
            j = self.nut_joints[name]
            half = self.half_radial / 1e3 if name in "xy" else np.radians(self.shape.tilt_play)
            m.jnt_limited[j], m.jnt_range[j] = on, (-half, half)
        s = self.nut_joints["s"]
        m.jnt_limited[s], m.jnt_range[s] = not on, (-1.0, self.shape.touch / 1e3)
        m.tendon_limited[1:9] = not on
        m.tendon_range[1:9] = (-1.0, (self.shape.touch + self.half_radial) / 1e3)
        m.tendon_limited[0] = on and kind == "helix"
        m.tendon_range[0] = (
            (self.level - self.half_axial) / 1e3,
            (self.level + self.half_axial) / 1e3,
        )

    def step(self, row: Sequence[np.ndarray], closed: bool) -> None:
        """``row``: q, dq, tau, kp, kd the motors have, for ``has``; one time step."""
        m, d, task = self.m, self.d, self.task
        q_cmd, dq_cmd, tau, kp, kd = row
        now, rate = d.qpos[self.arm_q], d.qvel[self.arm_v]
        torque = tau + kp * (q_cmd - now) + kd * (dq_cmd - rate)
        self.torque = np.minimum(np.maximum(torque, -self.effort), self.effort)
        # The damping part goes in implicitly.
        d.qfrc_applied[self.arm_v] = self.torque + kd * rate
        m.dof_damping[self.arm_v] = self.viscous + kd
        if closed:
            d.qfrc_applied[self.finger_v] = -self.grip
            m.dof_damping[self.finger_v] = self.grip / CLOSING_SPEED
        else:
            m.dof_damping[self.finger_v] = 8.0
            wide = task.parts[task.moving].finger_at + 0.02
            d.qfrc_applied[self.finger_v] = 400.0 * np.clip(
                wide - d.qpos[self.finger_q], -0.01, 0.01
            )
        turn = float(np.degrees(d.qpos[self.nut_q][5]))
        if not self.mated:
            self._start(turn)
        if not self.mated:
            self._faces()
        mujoco.mj_step(m, d)
        # The load of this step sets the friction of the next one.
        axial = side = 0.0
        if d.nefc:
            kinds, ids, force = d.efc_type, d.efc_id, np.abs(d.efc_force)
            axial = float(force[kinds == AT_TENDON].sum())
            at_joint = kinds == AT_JOINT
            axial += float(force[at_joint & (ids == self.nut_joints["s"])].sum())
            x, y, *tilt = (
                force[at_joint & (ids == self.nut_joints[n])].sum()
                for n in ("x", "y", "tilt_x", "tilt_y")
            )
            side = float(np.hypot(x, y))
            if self.mated and task.coupling.kind != "helix":
                deep = max(float(d.qpos[self.nut_q][2]) * 1e3 - self.shape.touch, 2.0)
                side += 2e3 * float(np.hypot(*tilt)) / deep
        self.press = axial
        along, turning = self.mu * side, self.rub * axial + self.rub_side * side
        if task.coupling.kind == "helix":
            along = 0.0
        if self.beyond is not None:
            kind, i = task.coupling.kind, 5 if task.coupling.kind == "helix" else 2
            depth, turned = float(d.qpos[self.nut_q][2]) * 1e3, np.degrees(d.qpos[self.nut_q][5])
            speed = np.degrees(d.qvel[self.nut_v][5]) if i == 5 else d.qvel[self.nut_v][2] * 1e3
            past = depth - self.shape.touch
            more, push = 0.0, 0.0
            if self.mated:
                more = float(self.beyond.rubbing(kind, past, depth, turned, speed))
                push = float(self.beyond.pushing(kind, past, depth, turned))
            along, turning = (along, turning + more) if i == 5 else (along + more, turning)
            d.qfrc_applied[self.nut_v.start + i] = push
        m.dof_frictionloss[self.nut_v][[2, 5]] = along + self.brake[0], turning + self.brake[1]

    def add(self, moving: np.ndarray, answer: Answer) -> None:
        """What a residual does to the moving part, whose mating frame is at ``moving``, until the
        next call. The fixed part gets the opposite, but it is part of the world here."""
        force = answer.force[0]
        middle = moving[:3, 3] - moving[:3, 2] * self.shape.length / 2e3
        applied = self.d.xfrc_applied[self.moving]
        applied[:3] = force
        applied[3:] = answer.torque[0] + np.cross(answer.point[0] - middle, force)
        self.brake = answer.brake[0]

    def _start(self, turn: float) -> None:
        """In front of the thread: how deep it can go, and whether the starts just met."""
        c, shape = self.task.coupling, self.shape
        s = self.nut_joints["s"]
        x, y, depth = self.d.qpos[self.nut_q][:3] * 1e3
        in_line = np.hypot(x, y) < 0.7
        if c.kind != "helix":
            if in_line and depth > shape.touch - 0.1:
                self.couple(True)
            return
        ahead = self._ahead(turn)
        if np.floor(ahead) > np.floor(self.round) and self.press > 0.3 and in_line:
            self.level = c.phase + c.pitch * np.round(
                (shape.touch - self.per_deg * turn - c.phase) / c.pitch
            )
            self.couple(True)
        else:
            down = shape.climb * (1.0 - (ahead - np.floor(ahead)))
            self.m.jnt_range[s, 1] = (shape.touch - down) / 1e3
        self.round = ahead

    def _faces(self) -> None:
        """Beside the chamfers the parts meet face to face, at a depth of 0, and further out not
        at all."""
        m, shape, s = self.m, self.shape, self.nut_joints["s"]
        *beside, depth = self.d.qpos[self.nut_q][:3] * 1e3
        off = float(np.max(CONE @ beside))
        guided = off < shape.touch + self.half_radial
        m.tendon_limited[1:9] = guided
        if not guided:
            m.jnt_range[s, 1] = 0.0
        elif self.task.coupling.kind != "helix":
            m.jnt_range[s, 1] = shape.touch / 1e3
        # A part that got next to the other one from the side is not thrown out.
        m.jnt_limited[s] = guided or (off < shape.face and depth < 0.5)

    # -------------------------------------------------------- answers

    def state(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.d
        coords = np.zeros(6)
        x, y, s, *angles = d.qpos[self.nut_q]
        T = np.eye(4)
        cx, sx = np.cos(angles[0]), np.sin(angles[0])
        cy, sy = np.cos(angles[1]), np.sin(angles[1])
        tilt = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array(
            [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
        )
        T[:3, :3] = tilt @ poses.about_z(angles[2])[:3, :3]
        T[:3, 3] = x, y, s
        del coords
        q = self.at_rest.copy()
        q[self.has] = d.qpos[self.arm_q]
        return q, T


_replaying: _World | None = None
_performing: _World | None = None


def _make(*args: Any) -> None:
    global _replaying, _performing
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    _replaying, _performing = _World(*args, alone=True), _World(*args)


@dataclass
class _Extras:
    """What is not a parameter: the same for all replays of a batch, but for the exploration."""

    residual: Residual | None = None
    probe: Probe | None = None
    beyond: Unmodelled | None = None


def _replay(
    job: tuple[Batch, dict[str, float], np.ndarray, np.ndarray, _Extras],
) -> tuple[np.ndarray, np.ndarray, Trace | None]:
    batch, values, moving, fixed, extras = job
    w = _replaying
    assert w is not None
    w.set_parameters(values, beyond=extras.beyond)
    # Already squeezed: a hand that still has to close lets the part slip first.
    opening = batch.opening[0].copy()
    hand = HANDS.index(w.task.moving_hand)
    opening[hand] = w.task.parts[w.task.moving].finger_at - w.squeeze
    w.put(batch.q[0], batch.dq[0], opening, moving, fixed)
    delay, dt = np.array([w.delay]), w.shape.dt
    every = round(1.0 / batch.hz / dt)
    command = [batch.command[k][0][:, w.has] for k in COMMANDS]
    out = [w.state()]
    steps = (batch.ticks - 1) * every
    a, b, share = command_rows(np.arange(steps) * dt, dt, delay, batch)
    x = share[:, None]
    rows = [c[a] * (1 - x) + c[b] * x for c in command]
    acting = None
    if extras.residual is not None:
        acting = Acting(extras.residual, np, batch.lever, batch.hz, extras.probe)
    goal = batch.q[0].copy()
    for k in range(steps):
        if acting is not None and k % every == 0:
            q_now, T = out[-1]
            goal[w.has] = rows[0][k]
            at = fixed @ T
            w.add(at, acting(at[None], fixed[None], q_now[None], goal[None]))
        w.step([row[k] for row in rows], True)
        if (k + 1) % every == 0:
            out.append(w.state())
    q, T = (np.stack(v) for v in zip(*out, strict=True))
    return q, fixed @ T, None if acting is None else Trace.of(acting, 1)


def _perform(
    job: tuple[Programme, dict[str, float], np.ndarray, float, np.ndarray, Unmodelled | None],
) -> tuple:
    p, values, hole, spin, uneven, beyond = job
    w = _performing
    assert w is not None
    task, shape = w.task, w.shape
    part = task.parts[task.moving]
    fixed = hole @ poses.about_z(np.radians(spin))
    moving = hole @ poses.from_mating(p.coords[0])
    w.set_parameters(values, uneven, beyond)
    w.put(np.r_[HOME, p.q[0]], np.zeros(14), np.array([0.03, part.finger_at]), moving, fixed, False)
    m, d, every = w.m, w.d, round(1.0 / p.hz / shape.dt)
    full = np.zeros((m.nv, m.nv))
    sent: list[list[np.ndarray]] = []
    seen = []
    host = Host(1, p.hz, task.robot.kp_max, task.robot.kd_max)
    for tick in range(len(p.q)):
        mujoco.mj_forward(m, d)
        if hasattr(d, "qM"):  # an older MuJoCo than the one in uv.lock
            mujoco.mj_fullM(m, full, d.qM)
        else:
            mujoco.mj_fullM(m, d, full)
        q, dq = d.qpos[w.arm_q], d.qvel[w.arm_v]
        ref = [np.r_[a, b][None] for a, b in ((HOME, p.q[tick]), (np.zeros(7), p.dq[tick]))]
        ref.append(np.r_[np.zeros(7), p.ddq[tick]][None])
        M, bias = full[w.arm_v][:, w.arm_v], d.qfrc_bias[w.arm_v]
        row = host(M[None], bias[None], q[None], dq[None], ref, p.free[tick : tick + 1])
        sent.append([x[0] for x in row])
        for sub in range(every):
            late = tick + (sub * shape.dt - w.delay) * p.hz
            step = shape.dt * p.hz
            a, b = np.floor(late + 1e-9), np.floor(late + step + 1e-9)
            x = (late + step - b) / step if b > a else 1.0
            i, j = (int(np.clip(v, 0, tick)) for v in (a, b))
            if sub % 2 == 0:  # as it is now, with the torque that comes next
                q_now, T = w.state()
                before = q_now, d.qvel[w.arm_v].copy()
                opening = [d.qpos[w.other_q].mean(), d.qpos[w.finger_q].mean()]
                after = opening, poses.to_pose(fixed @ T @ poses.inv(part.mating_frame))
            w.step(
                [u * (1 - x) + v * x for u, v in zip(sent[i], sent[j], strict=True)],
                bool(p.closed[tick]),
            )
            if sub % 2 == 0:
                seen.append((*before, w.torque.copy(), *after))
    columns = tuple(np.array(v) for v in zip(*seen, strict=True))
    return *columns, [np.stack(v) for v in zip(*sent, strict=True)]


class MujocoSimulator:
    """A simulator.Simulator and a rehearsal.Player on the processor's cores."""

    def __init__(self, task: Task, shape: Shape, folders: Sequence[Path], workers: int) -> None:
        def find(name: str) -> Path:
            for folder in folders:
                if (path := Path(folder).expanduser() / name).exists():
                    return path
            raise FileNotFoundError(f"{name} is in none of {[str(f) for f in folders]}")

        self.task, self.shape, self.size = task, shape, 4096
        self.beyond: Unmodelled | None = None  # for made-up robots, see unmodelled.py
        self.pool = ProcessPoolExecutor(
            workers,
            initializer=_make,
            initargs=(task, shape, find(shape.model), find(task.robot.urdf)),
        )
        self.workers = workers

    def close(self) -> None:
        self.pool.shutdown()

    def run(
        self,
        batch: Batch,
        values: Mapping[str, np.ndarray],
        residual: Residual | None = None,
        probe: Probe | None = None,
    ) -> Motion:
        nut, bolt = (self.task.parts[k].mating_frame for k in (self.task.moving, self.task.fixed))
        jobs = [
            (
                batch.pick(np.array([i])),
                {k: float(v[i]) for k, v in values.items()},
                batch.moving[i] @ nut,
                batch.fixed[i] @ bolt,
                _Extras(
                    residual,
                    None if probe is None else probe.pick(np.array([i])),
                    self.beyond,
                ),
            )
            for i in range(len(batch))
        ]
        done = list(self.pool.map(_replay, jobs, chunksize=max(len(jobs) // self.workers // 4, 1)))
        q, moving = (np.stack([d[i] for d in done]) for i in range(2))
        fixed = np.repeat(batch.fixed[:, None], q.shape[1], axis=1)
        traces = [d[2] for d in done if d[2] is not None]
        trace = Trace.joined(traces) if traces else None
        return Motion(q, moving @ poses.inv(nut), fixed, trace)

    def play(
        self,
        programmes: Sequence[Programme],
        values: Mapping[str, np.ndarray],
        hole: np.ndarray,
        spin: np.ndarray,
        uneven: np.ndarray,
    ) -> Played:
        jobs = [
            (
                p,
                {k: float(v[i]) for k, v in values.items()},
                hole,
                float(spin[i]),
                uneven[i],
                self.beyond,
            )
            for i, p in enumerate(programmes)
        ]
        done = list(self.pool.map(_perform, jobs))
        q, dq, tau, opening, moving = (np.stack([d[i] for d in done]) for i in range(5))
        bolt = self.task.parts[self.task.fixed].mating_frame
        fixed = np.stack(
            [
                np.repeat(
                    poses.to_pose(hole @ poses.about_z(np.radians(s)) @ poses.inv(bolt))[None],
                    q.shape[1],
                    axis=0,
                )
                for s in spin
            ]
        )
        command = {k: np.stack([d[5][i] for d in done]) for i, k in enumerate(COMMANDS)}
        return Played(
            0.5 / self.shape.dt, q, dq, tau, opening, moving, fixed, programmes[0].hz, command
        )


def shape_from(data: Mapping[str, Any]) -> Shape:
    known = {f.name for f in fields(Shape)}
    if wrong := sorted(set(data) - known):
        raise ValueError(f"[mujoco]: unknown keys {wrong}")
    return Shape(**data)
