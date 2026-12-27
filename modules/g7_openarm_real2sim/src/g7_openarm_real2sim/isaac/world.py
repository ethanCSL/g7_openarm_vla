"""The task's robot and parts in Isaac Sim, many copies side by side, each with its own parameters.

Import this only after isaaclab.app.AppLauncher has started the app.

How the parameters reach PhysX (each checked in the simulation, see README.md):

friction        PhysX takes the mean of the two materials' coefficients, so the materials are
                solved for: the pads get 2 mu(pads, part) - mu(part).
stiffness       compliant contact: a negative restitution is a spring constant per contact point.
clearance       the rest offset of the fixed part, negative for more room.
grip_force      the fingers' springs are kept stretched by it, equally on both.
joint_friction  a factor on what joint_params.json says, static, dynamic and viscous.
delay           every replay reads its commands that much later.

A residual's push is an external force on both parts, given anew in every step, and so is its
brake: a bristle between the parts that bends as they move and slips at the force it is given.
A joint with a drive would be the solver's own dry friction, and it works on a part that is let
go. In a hand it does nothing: a nut has a thousandth of the hand's inertia, and in the 64
iterations of a step the solver gets no torque through it. The bristle on a part that light would
rattle where the part slips in the hand, so its moments of inertia are raised to what the time
step can follow, still far below the hand's.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import Articulation, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix

from g7_openarm_real2sim import poses
from g7_openarm_real2sim.params import Parameter
from g7_openarm_real2sim.programme import Programme
from g7_openarm_real2sim.rehearsal import HOME, Host, Played
from g7_openarm_real2sim.residual import BRAKES, Acting, Answer, Probe, Residual, Trace
from g7_openarm_real2sim.simulator import COMMANDS, Batch, Motion, command_rows
from g7_openarm_real2sim.task import HANDS, Task

ARM = [f"{side}_{j}_joint" for side in "LR" for j in range(1, 8)]
CONTACT_OFFSET = 5e-4  # m, threads need it small
AWAY = 3.0  # m, where the parts wait for a moment so that no old contact lives on
BRISTLE = ((3e4, 10.0), (20.0, 0.05))  # BRAKES: N/m and N s/m, N m/rad and N m s/rad


def _robot_module(task: Task, assets: Path) -> Any:
    sys.path.insert(0, str(assets / task.robot.package))
    import g7_robot  # the import package of the robot, not part of this repository

    return g7_robot


def _motor_robot(base: type) -> type:
    class MotorRobot(base):  # type: ignore[misc]
        """The arms' motors get an MIT command, whoever computed it."""

        def drive(
            self, q: torch.Tensor, dq: torch.Tensor, tau: torch.Tensor, kp: Any, kd: Any
        ) -> None:
            self.data.joint_pos_target[:, self._arm_ids] = q
            self.data.joint_vel_target[:, self._arm_ids] = dq
            self.arm_tau_ff[:], self.arm_kp[:], self.arm_kd[:] = tau, kp, kd

        def _apply_actuator_model(self) -> None:
            self._act.stiffness[:] = self.arm_kp[:, self._to_act]
            self._act.damping[:] = self.arm_kd[:, self._to_act]
            self._data.joint_effort_target[:, self._arm_ids] = self.arm_tau_ff
            Articulation._apply_actuator_model(self)

    return MotorRobot


class IsaacWorld:
    """A Simulator (simulator.py). ``held_by``: "fixture" or the hand that holds the fixed part."""

    def __init__(self, task: Task, assets: str | Path, size: int, held_by: str = "fixture") -> None:
        self.task, self.size, self.held_by = task, size, held_by
        self.assets = Path(assets).expanduser()
        self.dt = task.sim.dt
        g7 = _robot_module(task, self.assets)
        self.joint_params = g7.PARAMS
        rigid = {
            "max_depenetration_velocity": 1.0,
            "linear_damping": 0.0,
            "angular_damping": 0.0,
            "max_angular_velocity": 36000.0,
            "enable_gyroscopic_forces": True,
            "solver_position_iteration_count": task.sim.solver_iterations,
            "solver_velocity_iteration_count": 1,
            "sleep_threshold": 0.0,
            "stabilization_threshold": 0.0,
        }

        def part(name: str, prim: str, kinematic: bool, y: float) -> RigidObjectCfg:
            return RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/" + prim,
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(self.assets / task.parts[name].usd),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        kinematic_enabled=kinematic, **rigid
                    ),
                    collision_props=sim_utils.CollisionPropertiesCfg(
                        contact_offset=CONTACT_OFFSET, rest_offset=0.0
                    ),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(AWAY, y, 1.0)),
            )

        robot_cfg = g7.make_g7_cfg(
            self_collisions=False, contact_sensors=False, gripper_effort=80.0
        )
        robot_cfg.class_type = _motor_robot(g7.G7Articulation)

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            robot = robot_cfg
            fixed = part(task.fixed, "Fixed", held_by == "fixture", 0.0)
            moving = part(task.moving, "Moving", False, 0.3)

        material = sim_utils.RigidBodyMaterialCfg(
            compliant_contact_damping=task.sim.pad_damping,
            compliant_contact_stiffness=0.0,
        )
        self.sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=self.dt,
                device="cuda:0",
                physics_material=material,
                physx=sim_utils.PhysxCfg(
                    max_position_iteration_count=192,
                    max_velocity_iteration_count=4,
                    bounce_threshold_velocity=0.2,
                    friction_offset_threshold=0.01,
                    friction_correlation_distance=0.00625,
                    enable_external_forces_every_iteration=True,
                    gpu_max_rigid_contact_count=2**22,
                    gpu_max_rigid_patch_count=2**19,
                    gpu_collision_stack_size=2**29,
                    gpu_max_num_partitions=1,
                ),
            )
        )
        self.scene = InteractiveScene(SceneCfg(num_envs=size, env_spacing=task.sim.spacing))
        self.sim.reset()
        self.robot = self.scene["robot"]
        self.parts = {"fixed": self.scene["fixed"], "moving": self.scene["moving"]}
        self.device = self.robot.device
        joints = self.robot.joint_names
        self.arm = [joints.index(n) for n in ARM]
        self.fingers = {h: [joints.index(n) for n in task.robot.fingers[h]] for h in HANDS}
        self.finger_stiffness = float(self.robot.actuators["gripper"].stiffness[0, 0])
        self.origin = self.robot.data.default_root_state[:, :3] + self.scene.env_origins
        self.gripping = {task.moving_hand: task.moving}
        if held_by != "fixture":
            self.gripping[held_by] = task.fixed
        if missing := set(self.gripping) - {p.hand for p in self._of("grip_force")}:
            raise ValueError(
                f"the {' and '.join(missing)} hand holds a part: the task file needs its grip_force"
            )
        self.pad_shapes = {h: self._shapes(task.robot.pads[h]) for h in HANDS}
        self.grip = {h: torch.zeros(size, device=self.device) for h in HANDS}
        self.mating_axis = self.tensor(task.parts[task.fixed].mating_frame[:3, 2])
        self.bristle, self.damper = self.tensor(BRISTLE).T
        self.bent = torch.zeros((size, len(BRAKES)), device=self.device)
        if task.residual is not None and "turn" in task.residual.brakes:
            for part in self.gripping.values():
                view = self.parts["moving" if part == task.moving else "fixed"].root_physx_view
                inertias = view.get_inertias()
                inertias[:, [0, 4, 8]] += 4.0 * BRISTLE[BRAKES.index("turn")][0] * self.dt**2
                view.set_inertias(inertias, torch.arange(size))

    # ------------------------------------------------------------ what a residual adds

    def _add(self, answer: Answer) -> None:
        """A residual's answer, for the next step only."""
        z = self._frame(self.pose("fixed"))[:, :3, :3] @ self.mating_axis
        moving, fixed = (
            self.parts[p].root_physx_view.get_velocities().view(self.size, 2, 3) @ z[..., None]
            for p in ("moving", "fixed")
        )
        rate = (moving - fixed)[..., 0]  # (size, 2) m/s along and rad/s about the axis: BRAKES
        # A bristle between the parts: it bends as they move and slips where it would pull more.
        self.bent = self.bent + rate * self.dt
        most = answer.brake
        self.bent = torch.clamp(self.bent, -most / self.bristle, most / self.bristle)
        rub = -torch.clamp(self.bristle * self.bent + self.damper * rate, -most, most)
        force, torque = answer.force + rub[:, :1] * z, answer.torque + rub[:, 1:] * z
        ids = torch.arange(self.size, dtype=torch.int32, device=self.device)
        for name, sign in (("moving", 1.0), ("fixed", -1.0)):
            if self.parts[name].cfg.spawn.rigid_props.kinematic_enabled:
                continue
            self.parts[name].root_physx_view.apply_forces_and_torques_at_position(
                force_data=sign * force,
                torque_data=sign * torque,
                position_data=answer.point + self.origin,
                indices=ids,
                is_global=True,
            )

    # ------------------------------------------------------------ parameters

    def _shapes(self, bodies: tuple[str, ...]) -> list[int]:
        """Indices of the collision shapes of ``bodies`` among all of the robot's."""
        view, start = self.robot.root_physx_view, 0
        out: list[int] = []
        for path in view.link_paths[0]:
            count = self.robot._physics_sim_view.create_rigid_body_view(path).max_shapes
            if path.rsplit("/", 1)[-1] in bodies:
                out += range(start, start + count)
            start += count
        if start != view.max_shapes or not out:
            raise RuntimeError(f"cannot find the collision shapes of {bodies}")
        return out

    def tensor(self, x: Any) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)

    def _all(self, x: np.ndarray, fill: float | None = None) -> np.ndarray:
        """Rows for the replays that are not used: like the first one."""
        x = np.asarray(x, dtype=np.float64)
        if len(x) == self.size:
            return x
        rest = np.repeat(x[:1], self.size - len(x), axis=0)
        return np.concatenate([x, rest if fill is None else np.full_like(rest, fill)])

    def _rows(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._all(x), dtype=np.int64)

    def _of(self, kind: str) -> list[Parameter]:
        return [p for p in self.task.space.all if p.kind == kind]

    def set_parameters(
        self, values: Mapping[str, np.ndarray], uneven: np.ndarray | None = None
    ) -> None:
        task, v = self.task, {k: self._all(x) for k, x in values.items()}
        pads = {h: f"{h}_pads" for h in HANDS}
        wanted = {frozenset(p.between): v[p.name] for p in self._of("friction")}
        parts = wanted[frozenset((task.moving, task.fixed))]
        stiff = {p.between: v[p.name] for p in self._of("stiffness")}
        for name in ("moving", "fixed"):
            view = self.parts[name].root_physx_view
            m = view.get_material_properties()
            m[..., :2] = torch.as_tensor(parts, dtype=torch.float32)[:, None, None]
            m[..., 2] = 0.0
            view.set_material_properties(m, torch.arange(self.size))
        view = self.robot.root_physx_view
        m = view.get_material_properties()
        for hand, body in pads.items():
            shapes = self.pad_shapes[hand]
            for part in (task.moving, task.fixed):
                if (mu := wanted.get(frozenset((body, part)))) is not None:
                    material = 2.0 * mu - parts
                    if np.any(material < 0):
                        raise ValueError(
                            f"PhysX cannot give {body} less than half the friction of the parts"
                        )
                    m[:, shapes, :2] = torch.as_tensor(material, dtype=torch.float32)[:, None, None]
            for between, k in stiff.items():
                if body in between:
                    m[:, shapes, 2] = -torch.as_tensor(k, dtype=torch.float32)[:, None]
        view.set_material_properties(m, torch.arange(self.size))
        for p in self._of("clearance"):
            view = self.parts["fixed"].root_physx_view
            offsets = view.get_rest_offsets()
            offsets[:] = -torch.as_tensor(v[p.name] * 1e-3, dtype=torch.float32)[:, None]
            view.set_rest_offsets(offsets, torch.arange(self.size))
        factor = np.ones((self.size, len(self.robot.joint_names)))
        for p in self._of("joint_friction"):
            for j in p.joints:
                factor[:, self.robot.joint_names.index(j)] = v[p.name]
        if uneven is not None:
            factor[:, self.arm] *= self._all(uneven)
        names = self.robot.joint_names
        loss = factor * [self.joint_params[n]["frictionloss"] for n in names]
        viscous = factor * [self.joint_params[n]["damping"] for n in names]
        self.robot.write_joint_friction_coefficient_to_sim(
            self.tensor(loss), self.tensor(loss), self.tensor(viscous)
        )
        for p in self._of("grip_force"):
            self.grip[p.hand] = self.tensor(v[p.name])
        delay = [v[p.name] for p in self._of("delay")]
        self.delay = np.asarray(delay[0] if delay else np.zeros(self.size))

    # ------------------------------------------------------------ state

    def put(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        opening: np.ndarray,
        poses: Mapping[str, np.ndarray],
        velocities: Mapping[str, np.ndarray],
    ) -> None:
        away = self.origin + torch.tensor([AWAY, 0.0, 1.0], device=self.device)
        flat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).repeat(self.size, 1)
        for i, part in enumerate(self.parts.values()):
            side = torch.tensor([0.0, 0.3 * i, 0.0], device=self.device)
            part.write_root_pose_to_sim(torch.cat([away + side, flat], 1))
            if not part.cfg.spawn.rigid_props.kinematic_enabled:
                part.write_root_velocity_to_sim(torch.zeros(self.size, 6, device=self.device))
        self.sim.step(render=False)
        pos = self.robot.data.default_joint_pos.clone()
        vel = torch.zeros_like(pos)
        pos[:, self.arm], vel[:, self.arm] = self.tensor(q), self.tensor(dq)
        for i, hand in enumerate(HANDS):
            pos[:, self.fingers[hand]] = self.tensor(opening[:, i, None])
        self.robot.write_joint_state_to_sim(pos, vel)
        self.robot.write_root_pose_to_sim(
            torch.cat([self.origin, self.robot.data.default_root_state[:, 3:7]], 1)
        )
        self.robot.write_root_velocity_to_sim(torch.zeros(self.size, 6, device=self.device))
        self.scene.reset()
        self.target, self.still = pos.clone(), torch.zeros_like(pos)
        for name, part in self.parts.items():
            T = self.tensor(poses[name])
            quat = quat_from_matrix(T[:, :3, :3])
            part.write_root_pose_to_sim(torch.cat([T[:, :3, 3] + self.origin, quat], 1))
            if not part.cfg.spawn.rigid_props.kinematic_enabled:
                part.write_root_link_velocity_to_sim(self.tensor(velocities[name]))
        self.sim.forward()
        self.scene.update(0.0)

    def hold(self, closed: Mapping[str, torch.Tensor | bool]) -> None:
        """Both fingers of a closed hand press with its grip force; an open one keeps the
        opening in ``self.target``."""
        for hand, on in closed.items():
            ids = self.fingers[hand]
            middle = self.robot.data.joint_pos[:, ids].mean(1, keepdim=True)
            press = middle - self.grip[hand][:, None] / self.finger_stiffness
            if isinstance(on, bool):
                if on:
                    self.target[:, ids] = press
            else:
                self.target[:, ids] = torch.where(on[:, None], press, self.target[:, ids])

    def step(self, answer: Answer | None = None) -> None:
        fingers = self.fingers["left"] + self.fingers["right"]
        self.robot.set_joint_position_target(self.target[:, fingers], joint_ids=fingers)
        self.scene.write_data_to_sim()
        if answer is not None:
            self._add(answer)
        self.sim.step(render=False)
        self.scene.update(self.dt)

    def pose(self, name: str) -> torch.Tensor:
        """(size, 7): x y z qw qx qy qz in the robot's base."""
        state = self.parts[name].root_physx_view.get_transforms()
        return torch.cat([state[:, :3] - self.origin, state[:, [6, 3, 4, 5]]], 1)

    def joints(self) -> torch.Tensor:
        return self.robot.data.joint_pos[:, self.arm]

    # ------------------------------------------------------------ replay

    def run(
        self,
        batch: Batch,
        values: Mapping[str, np.ndarray],
        residual: Residual | None = None,
        probe: Probe | None = None,
    ) -> Motion:
        task, n = self.task, len(batch)
        self.set_parameters(values)
        self.bent[:] = 0.0
        self.put(
            self._all(batch.q),
            self._all(batch.dq),
            self._all(batch.opening),
            {"moving": self._all(batch.moving), "fixed": self._all(batch.fixed)},
            {
                "moving": self._all(batch.moving_velocity),
                "fixed": self._all(batch.fixed_velocity),
            },
        )
        command = {k: self.tensor(self._all(batch.command[k])) for k in COMMANDS}
        rows = np.arange(self.size)
        every = round(1.0 / batch.hz / self.dt)
        closed = dict.fromkeys(self.gripping, True)
        seen = [(self.joints().clone(), self.pose("moving"), self.pose("fixed"))]
        acting, answer = None, None
        if residual is not None:
            if probe is not None:
                probe = Probe(self._all(probe.extra), probe.ticks)
            assert batch.lever is not None
            lever = self._all(batch.lever)
            acting = Acting(residual, torch, lever, batch.hz, probe, self.tensor)
            mates = [self.tensor(task.parts[p].mating_frame) for p in (task.moving, task.fixed)]
        for k in range((batch.ticks - 1) * every):
            a, b, share = command_rows(k * self.dt, self.dt, self.delay[:n], batch)
            a, b, part = self._rows(a), self._rows(b), self.tensor(self._all(share))[:, None]
            told = [command[c][rows, a] * (1 - part) + command[c][rows, b] * part for c in COMMANDS]
            self.robot.drive(*told)
            self.hold(closed)
            if acting is not None and k % every == 0:
                q_now, moving, fixed = seen[-1]
                at = self._frame(moving) @ mates[0], self._frame(fixed) @ mates[1]
                answer = acting(at[0], at[1], q_now, told[0])
            self.step(answer)
            if (k + 1) % every == 0:
                seen.append((self.joints().clone(), self.pose("moving"), self.pose("fixed")))
        q, moving, fixed = (torch.stack(x, 1)[:n] for x in zip(*seen))  # noqa: B905
        trace = None
        if acting is not None:
            trace = Trace.of(acting, n, lambda x: x.double().cpu().numpy())
        return Motion(q.double().cpu().numpy(), self._matrix(moving), self._matrix(fixed), trace)

    @staticmethod
    def _frame(pose: torch.Tensor) -> torch.Tensor:
        """(N, 4, 4) of (N, 7), on the same device."""
        T = torch.zeros((len(pose), 4, 4), device=pose.device)
        T[:, :3, :3], T[:, :3, 3], T[:, 3, 3] = matrix_from_quat(pose[:, 3:]), pose[:, :3], 1.0
        return T

    # ------------------------------------------------------------ rehearsal

    def play(
        self,
        programmes: Sequence[Programme],
        values: Mapping[str, np.ndarray],
        hole: np.ndarray,
        spin: np.ndarray,
        uneven: np.ndarray,
    ) -> Played:
        """See rehearsal.Player. Every programme is one replay; the left arm stays at home."""
        task, n = self.task, len(programmes)
        if task.moving_hand != "right" or self.held_by != "fixture":
            raise NotImplementedError("the rehearsal plays the right hand at a fixture")
        hz, ticks = programmes[0].hz, len(programmes[0].q)
        nut, bolt = (task.parts[k] for k in (task.moving, task.fixed))
        refs = [
            np.concatenate(
                [
                    np.tile(HOME if name == "q" else np.zeros(7), (n, ticks, 1)),
                    np.stack([getattr(p, name) for p in programmes]),
                ],
                axis=2,
            )
            for name in ("q", "dq", "ddq")
        ]
        refs = [self._all(r) for r in refs]
        closed = self._all(np.stack([p.closed for p in programmes])) > 0.5
        free = self._all(np.stack([p.free for p in programmes])) > 0.5
        host = Host(self.size, hz, task.robot.kp_max, task.robot.kd_max)
        start = np.stack([p.coords[0] for p in programmes])
        turned = hole @ poses.about_z(np.radians(spin))
        moving = hole @ poses.from_mating(start) @ poses.inv(nut.mating_frame)
        self.set_parameters(values, uneven)
        self.put(
            refs[0][:, 0],
            np.zeros((self.size, 14)),
            np.tile([0.03, nut.finger_at + 2e-4], (self.size, 1)),
            {
                "moving": self._all(moving),
                "fixed": self._all(turned @ poses.inv(bolt.mating_frame)),
            },
            {"moving": np.zeros((self.size, 6)), "fixed": np.zeros((self.size, 6))},
        )
        armature = torch.diag_embed(self.robot.data.joint_armature[:, self.arm])
        view, every = self.robot.root_physx_view, round(1.0 / hz / self.dt)
        ids, wide = self.fingers["right"], nut.finger_at + 0.02
        sent: dict[str, list[np.ndarray]] = {k: [] for k in COMMANDS}
        seen: list[list[torch.Tensor]] = []
        for tick in range(ticks):
            M = view.get_generalized_mass_matrices()[:, self.arm][:, :, self.arm] + armature
            bias = view.get_gravity_compensation_forces()
            bias = bias + view.get_coriolis_and_centrifugal_compensation_forces()
            q, dq = self.joints(), self.robot.data.joint_vel[:, self.arm]
            row = host(
                *(x.double().cpu().numpy() for x in (M, bias[:, self.arm], q, dq)),
                [r[:, tick] for r in refs],
                free[:, tick],
            )
            for k, x in zip(COMMANDS, row):  # noqa: B905
                sent[k].append(x)
            shut = torch.as_tensor(closed[:, tick], device=self.device)
            for sub in range(every):
                # The motors get this tick's command ``delay`` after it was sent.
                late = (tick + sub * self.dt * hz) - self.delay * hz
                a = np.clip(np.floor(late + 1e-9), 0, tick).astype(int)
                b = np.clip(np.floor(late + self.dt * hz + 1e-9), 0, tick).astype(int)
                share = np.where(b > a, (late + self.dt * hz - b) / (self.dt * hz), 1.0)[:, None]
                drive = []
                for k in COMMANDS:
                    x = np.stack(sent[k][-6:])
                    back = len(sent[k]) - len(x)
                    rows = np.arange(self.size)
                    drive.append(x[a - back, rows] * (1 - share) + x[b - back, rows] * share)
                self.robot.drive(*(self.tensor(x) for x in drive))
                middle = self.robot.data.joint_pos[:, ids].mean(1, keepdim=True)
                self.target[:, ids] = torch.clamp(middle + 4e-4, max=wide)
                self.hold({"right": shut})
                now = [self.joints().clone(), self.robot.data.joint_vel[:, self.arm].clone()]
                opening = [self.robot.data.joint_pos[:, self.fingers[h]].mean(1) for h in HANDS]
                then = [torch.stack(opening, 1), self.pose("moving"), self.pose("fixed")]
                self.step()
                seen.append([*now, self.robot.data.applied_torque[:, self.arm].clone(), *then])
        columns = [torch.stack(x, 1)[:n].double().cpu().numpy() for x in zip(*seen)]  # noqa: B905
        return Played(1.0 / self.dt, *columns, hz, {k: np.stack(v, 1)[:n] for k, v in sent.items()})

    @staticmethod
    def _matrix(pose: torch.Tensor) -> np.ndarray:
        T = torch.zeros((*pose.shape[:-1], 4, 4), dtype=torch.float64)
        p = pose.double().cpu()
        T[..., :3, :3], T[..., :3, 3], T[..., 3, 3] = matrix_from_quat(p[..., 3:]), p[..., :3], 1.0
        return T.numpy()
