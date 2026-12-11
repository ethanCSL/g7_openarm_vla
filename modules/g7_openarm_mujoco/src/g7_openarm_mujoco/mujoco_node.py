from __future__ import annotations

import atexit
import contextlib
import os
import time
from g7_openarm_idl.odom import Odom_default
import mujoco
import mujoco.viewer
import numpy as np

from contextlib import contextmanager
from g7_openarm_config import general_config
from g7_openarm_config.config import Topics
from g7_openarm_idl import (
    Target,
    Odom,
    WBCLowCmd,
    Target_default,
)
from g7_openarm_utils import (
    ChannelFactoryInitialize,
    build_pub,
    build_sub,
    build_thread,
    force_kill,
)
from g7_openarm_utils.hardware_link import (
    GROUPS_SLOT,
    STATUS_CMD_ACTIVE,
    STATUS_IMU_OK,
    STATUS_SLOT,
    TICK_MASK,
    enabled_groups,
)
from g7_openarm_utils.layout import (
    IndexRegister,
    Joint,
    BASE_ENABLED,
    RIGHT_ARM_ENABLED,
    LEFT_ARM_ENABLED,
    BASE_JOINT,
    LEFT_ARM_JOINT,
    RIGHT_ARM_JOINT,
    ARM_JOINT,
    KinBody,
    low_idx,
)
from g7_openarm_utils.layout.gripper import (
    openness_to_qpos,
    qpos_to_openness,
    openness_rate_to_qvel,
    qvel_to_openness_rate,
)
from g7_openarm_idl import (
    pose_to_array,
    array_to_pose,
    point_to_array,
    array_to_point,
)
from importlib.resources import as_file, files
import signal
from typing import TYPE_CHECKING, Tuple
from unitree_sdk2py.idl.default import (
    HGIMUState_,
    HGLowCmd_,
    HGLowState_,
    Point_,
    unitree_hg_msg_dds__IMUState_ as HGIMUState_default,
    unitree_hg_msg_dds__LowState_ as HGLowState_default,
)

from .config import config

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


@contextmanager
def model_directory() -> "Generator[Path]":
    resource = files("g7_openarm_mujoco").joinpath("model")

    if not resource.is_dir():
        raise FileNotFoundError(f"Packaged MuJoCo model directory not found: {resource}")

    with as_file(resource) as path:
        yield path


def load_hand_default_pose(qpos_index_register: IndexRegister | None = None) -> Target:
    """Load the default target, applying configured initial joints when a register is provided."""
    with model_directory() as model_dir:
        model = mujoco.MjModel.from_xml_path((model_dir / "scene.xml").as_posix())
    data = mujoco.MjData(model)
    if qpos_index_register is not None:
        for joint_config, qpos in general_config.initial_pos.items():
            joint = Joint.name_to_joint(joint_config)
            if joint is Joint.R8 or Joint is Joint.L8:
                continue
            if not RIGHT_ARM_ENABLED and joint in RIGHT_ARM_JOINT:
                continue
            if not LEFT_ARM_ENABLED  and joint in LEFT_ARM_JOINT:
                continue
            data.qpos[qpos_index_register.get(joint)] = qpos

    mujoco.mj_forward(model, data)

    head       = data.body(KinBody.HEAD)
    left_hand  = data.body(KinBody.L_TCP)
    right_hand = data.body(KinBody.R_TCP)

    head_pos   = np.asarray(head.xpos, dtype=np.float64)
    left_pose  = np.concatenate((left_hand.xpos, left_hand.xquat), dtype=np.float64)
    right_pose = np.concatenate((right_hand.xpos, right_hand.xquat), dtype=np.float64)

    result = Target_default()
    result.left_target   = array_to_pose(left_pose)
    result.right_target  = array_to_pose(right_pose)
    result.look_at_point = Point_(x=head_pos[0]+0.1, y=head_pos[1], z=head_pos[2])
    return result


# G7_MUJOCO_HEADLESS=1: run without the viewer window (e.g. the automatic
# OptiTrack calibration in simulation over SSH, where there is no display).
HEADLESS_ENV = "G7_MUJOCO_HEADLESS"


class _NoViewer:
    """Stands in for mujoco.viewer's passive handle: nothing is drawn."""

    def lock(self):
        return contextlib.nullcontext()

    def sync(self, state_only: bool = False) -> None:
        pass


class MujocoNode:
    def __init__(
        self,
        is_sim: bool,
        is_vr: bool,
        is_hommi: bool,
        fixed: bool,
        target_topic: str = Topics.target,
        display_source=None,
        operator_prefix=None,
    ) -> None:
        self.is_sim   = is_sim
        self.is_vr    = is_vr
        self.is_hommi = is_hommi
        self.fixed    = fixed

        self.qpos_index_register = IndexRegister()
        self.dof_index_register  = IndexRegister()
        self.ctrl_index_register = IndexRegister()
        self.init_index_register()

        assert self.qpos_index_register.is_full()
        assert self.dof_index_register.is_full()
        assert self.ctrl_index_register.is_full()

        self.target: Target | None = None
        self.imustate: HGIMUState_ | None = None
        self.lowcmd: HGLowCmd_ | None = None
        self.lowstate: HGLowState_ | None = None
        self.odom : Odom | None = None
        self.wbclowcmd: WBCLowCmd | None = None

        self.model, self.data = self.build_model()
        if os.environ.get(HEADLESS_ENV):
            self.viewer = _NoViewer()
        else:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.left_target_mocap_id  = self.model.body_mocapid[self.model.body("left_target").id]
        self.right_target_mocap_id = self.model.body_mocapid[self.model.body("right_target").id]
        self.look_at_mocap_id = (
            self.model.body_mocapid[self.model.body("look_at_point").id]
            if general_config.head_enabled
            else None
        )

        self.acc_slice:  slice | None = None
        self.gyro_slice: slice | None = None
        self.quat_slice: slice | None = None
        self.init_imu()

        # VR and HoMMI publish rt/target themselves; MuJoCo then only displays it.
        external_target = self.is_vr or self.is_hommi
        self.target_pub  = build_pub(target_topic, Target, not external_target)
        self.target_sub  = build_sub(target_topic, Target, self.target_handler, external_target)
        self.display_source = display_source
        self.last_display_source = b"mujoco"
        self.external_targets = {}
        self.display_subs = []
        if display_source is not None:
            if operator_prefix is None:
                operator_prefix = target_topic.rsplit("/", 1)[0]
            for source in ("vr", "hommi", "keyboard"):
                topic = Topics.operator_target(operator_prefix, source)
                self.display_subs.append(build_sub(
                    topic, Target, lambda msg, name=source.encode("ascii"): self.external_targets.update({name: msg})
                ))
        self.imustate_pub  = build_pub(Topics.imustate, HGIMUState_, self.is_sim)
        self.lowstate_pub  = build_pub(Topics.lowstate, HGLowState_, self.is_sim)
        self.lowstate_sub  = build_sub(Topics.lowstate, HGLowState_, self.lowstate_handler, not self.is_sim)
        self.lowcmd_sub    = build_sub(Topics.lowcmd, HGLowCmd_, self.lowcmd_handler, self.is_sim)
        self.odom_sub      = build_sub(Topics.odom, Odom, self.odom_handler, not self.is_sim)
        self.wbclowcmd_sub = build_sub(Topics.wbclowcmd, WBCLowCmd, self.wbclowcmd_handler)

        self.lowstate_out: HGLowState_ | None = HGLowState_default() if self.lowstate_pub is not None else None
        if self.lowstate_out is not None:
            # Stand in for the hardware interface (see g7_openarm_utils.hardware_link).
            self.lowstate_out.reserve[GROUPS_SLOT] = enabled_groups()
            self.lowstate_out.reserve[STATUS_SLOT] = STATUS_IMU_OK | STATUS_CMD_ACTIVE
        self.imustate_out: HGIMUState_ | None = HGIMUState_default() if self.imustate_pub is not None else None

        self.target_thread = build_thread(config.target_hz, self.write_target, not external_target)
        self.sim_thread      = build_thread(config.hz, self.sim_loop)
        self.lowstate_thread = build_thread(config.hz, self.write_lowstate, self.is_sim)
        self.imustate_thread = build_thread(config.imu_hz, self.write_imustate, self.is_sim)
        self.viewer_thread   = build_thread(config.fps, self.viewer_loop)

    def target_handler(self, msg: Target):
        self.target = msg

    def lowstate_handler(self, msg: HGLowState_):
        self.lowstate = msg

    def lowcmd_handler(self, msg: HGLowCmd_):
        self.lowcmd = msg

    def odom_handler(self, msg: Odom):
        self.odom = msg

    def wbclowcmd_handler(self, msg: WBCLowCmd):
        self.wbclowcmd = msg

    def write_target(self):
        if self.target_pub is None:
            return

        with self.viewer.lock():
            if self.display_source is not None and (
                self.display_source.value != b"mujoco" or self.last_display_source != b"mujoco"
            ):
                return
            left_target = self.data.body("left_target")
            right_target = self.data.body("right_target")
            look_at_point = self.data.body("look_at_point") if general_config.head_enabled else None

        left_pose = np.concatenate((left_target.xpos, left_target.xquat), dtype=np.float64)
        right_pose = np.concatenate((right_target.xpos, right_target.xquat), dtype=np.float64)
        look_at_point = np.asarray(look_at_point.xpos if look_at_point is not None else [0.0, 0.0, 0.0], dtype=np.float64)
        msg = Target_default()
        msg.left_target  = array_to_pose(left_pose)
        msg.right_target = array_to_pose(right_pose)
        msg.look_at_point = array_to_point(look_at_point)
        self.target_pub.Write(msg)

    def write_lowstate(self):
        if self.lowstate_pub is None or self.lowstate_out is None:
            return

        with self.viewer.lock():
            qpos = self.data.qpos.copy()
            qvel = self.data.qvel.copy()
            qfrc_actuator = self.data.qfrc_actuator.copy()

        for joint in Joint:
            qposadr = self.qpos_index_register.get(joint)
            dofadr  = self.dof_index_register.get(joint)
            if Joint.is_gripper(joint):
                self.lowstate_out.motor_state[low_idx(joint)].q  = qpos_to_openness(qpos[qposadr])
                self.lowstate_out.motor_state[low_idx(joint)].dq = qvel_to_openness_rate(qvel[dofadr])
                self.lowstate_out.motor_state[low_idx(joint)].tau_est = 0.0
            else:
                self.lowstate_out.motor_state[low_idx(joint)].q  = qpos[qposadr]
                self.lowstate_out.motor_state[low_idx(joint)].dq = qvel[dofadr]
                self.lowstate_out.motor_state[low_idx(joint)].tau_est = qfrc_actuator[dofadr]
        self.lowstate_out.tick = (self.lowstate_out.tick + 1) & TICK_MASK
        self.lowstate_pub.Write(self.lowstate_out)

    def write_imustate(self):
        if self.imustate_pub is None or self.imustate_out is None:
            return

        with self.viewer.lock():
            sensordata = self.data.sensordata.copy()

        sensordata_list = sensordata.tolist()
        self.imustate_out.accelerometer = sensordata_list[self.acc_slice]
        self.imustate_out.gyroscope     = sensordata_list[self.gyro_slice]
        self.imustate_out.quaternion    = sensordata_list[self.quat_slice]
        self.imustate_pub.Write(self.imustate_out)

    def sim_loop(self):
        with self.viewer.lock():
            if self.display_source is not None:
                source = self.display_source.value
                if source == b"mujoco" and self.last_display_source != source:
                    # The mocap widgets displayed the preceding source's targets.
                    # Seed dragging from measured poses when returning to manual input.
                    for marker, body in ((self.left_target_mocap_id, KinBody.L_TCP),
                                         (self.right_target_mocap_id, KinBody.R_TCP)):
                        pose = self.data.body(body)
                        self.data.mocap_pos[marker] = pose.xpos
                        self.data.mocap_quat[marker] = pose.xquat
                    if self.look_at_mocap_id is not None:
                        head = self.data.body(KinBody.HEAD)
                        self.data.mocap_pos[self.look_at_mocap_id] = (
                            head.xpos + 0.5 * head.xmat.reshape(3, 3)[:, 0]
                        )
                self.target = self.external_targets.get(source)
                self.last_display_source = source
            if self.target is not None:
                left_pose  = pose_to_array(self.target.left_target)
                right_pose = pose_to_array(self.target.right_target)
                self.data.mocap_pos[self.left_target_mocap_id]   = left_pose[:3]
                self.data.mocap_quat[self.left_target_mocap_id]  = left_pose[3:]
                self.data.mocap_pos[self.right_target_mocap_id]  = right_pose[:3]
                self.data.mocap_quat[self.right_target_mocap_id] = right_pose[3:]
                if self.look_at_mocap_id is not None:
                    self.data.mocap_pos[self.look_at_mocap_id] = point_to_array(
                        self.target.look_at_point
                    )

            # if self.lowstate is not None:
            #     for joint in Joint:
            #         if Joint.is_gripper(joint):
            #             qpos_idx = self.qpos_index_register.get(joint)
            #             qpos = openness_to_qpos(self.lowstate.motor_state[low_idx(joint)].q)
            #             self.data.qpos[qpos_idx] = qpos
            #             self.data.qpos[qpos_idx+1] = qpos
            #         else:
            #             self.data.qpos[self.qpos_index_register.get(joint)] = \
            #                 self.lowstate.motor_state[low_idx(joint)].q

            if self.odom is not None:
                self.data.qpos[0] = self.odom.position.x
                self.data.qpos[1] = self.odom.position.y
                self.data.qpos[2] = self.odom.position.z
                self.data.qpos[3] = self.odom.quaternion.w
                self.data.qpos[4] = self.odom.quaternion.x
                self.data.qpos[5] = self.odom.quaternion.y
                self.data.qpos[6] = self.odom.quaternion.z
                self.data.qvel[:6] = 0.0

            if self.lowcmd is not None and self.is_sim:
                for joint in Joint:
                    motor_cmd = self.lowcmd.motor_cmd[low_idx(joint)]
                    if not Joint.is_enabled(joint, general_config.control_mode):
                        continue
                    if Joint.is_gripper(joint):
                        qpos = openness_to_qpos(motor_cmd.q)
                        qvel = openness_rate_to_qvel(motor_cmd.dq)
                    else:
                        qpos = motor_cmd.q
                        qvel = motor_cmd.dq

                    q_err  = qpos - self.data.qpos[self.qpos_index_register.get(joint)]
                    dq_err = qvel - self.data.qvel[self.dof_index_register.get(joint)]
                    self.data.ctrl[self.ctrl_index_register.get(joint)] = \
                        q_err * motor_cmd.kp + \
                        dq_err * motor_cmd.kd + \
                        motor_cmd.tau
                    if Joint.is_gripper(joint):
                        q_err  = qpos - self.data.qpos[self.qpos_index_register.get(joint)+1]
                        dq_err = qvel - self.data.qvel[self.dof_index_register.get(joint)+1]
                        self.data.ctrl[self.ctrl_index_register.get(joint)+1] = \
                            q_err  * motor_cmd.kp + \
                            dq_err * motor_cmd.kd + \
                            motor_cmd.tau
            elif self.lowstate is not None and self.lowstate_sub is not None:
                for joint in Joint:
                    # clone lowstate -> data.qpos not ctrl
                    if not Joint.is_enabled(joint, general_config.control_mode):
                        continue
                    if Joint.is_gripper(joint):
                        qpos = openness_to_qpos(self.lowstate.motor_state[low_idx(joint)].q)
                        qvel = 0.0
                    else:
                        qpos = self.lowstate.motor_state[low_idx(joint)].q
                        qvel = 0.0
                    self.data.qpos[self.qpos_index_register.get(joint)] = qpos
                    self.data.qvel[self.dof_index_register.get(joint)] = qvel

            if self.fixed:
                self.data.qpos[:7] = 0.0
                self.data.qpos[2]  = 0.160631
                self.data.qpos[3]  = 1.0
                self.data.qvel[:6] = 0.0
                self.data.qacc[:6] = 0.0

            mujoco.mj_step(self.model, self.data)

    def viewer_loop(self):
        with self.viewer.lock():
            self.viewer.sync(state_only=True)

    def init_index_register(self):
        with model_directory() as model_dir:
            model = mujoco.MjModel.from_xml_path((model_dir / "scene.xml").as_posix())

        for i in range(model.njnt):
            model_joint = model.joint(i)
            name = model_joint.name
            if "floating_base" in name:
                continue
            joint = Joint.name_to_joint(name)
            qposadr = int(model.jnt_qposadr[model_joint.id])
            dofadr  = int(model.jnt_dofadr[model_joint.id])
            
            if self.qpos_index_register.is_registered(joint):
                continue
            self.qpos_index_register.register(joint, qposadr)
            self.dof_index_register.register(joint, dofadr)

        for i in range(model.nactuator):
            name  = model.actuator(i).name
            ctrl_adr = int(model.actuator_ctrladr[i])
            ctrl_num = int(model.actuator_ctrlnum[i])

            if ctrl_num != 1:
                raise RuntimeError(
                    f"Actuator {name} has {ctrl_num} controls; "
                    "current control layout only supports scalar actuators."
                )

            if not (0 <= ctrl_adr < model.nu):
                raise RuntimeError(
                    f"Invalid ctrl address {ctrl_adr} for actuator {name}"
                )

            joint = Joint.name_to_joint(name)
            if self.ctrl_index_register.is_registered(joint):
                continue
            self.ctrl_index_register.register(joint, ctrl_adr)

    def init_imu(self):
        for i in range(self.model.nsensor):
            sensor = self.model.sensor(i)
            if sensor.type == mujoco.mjtSensor.mjSENS_ACCELEROMETER:
                if self.acc_slice is not None:
                    raise RuntimeError("multiple accelerometer found.")
                self.acc_slice = slice(sensor.adr[0], sensor.adr[0] + sensor.dim[0])
            elif sensor.type == mujoco.mjtSensor.mjSENS_GYRO:
                if self.gyro_slice is not None:
                    raise RuntimeError("multiple gyro found.")
                self.gyro_slice = slice(sensor.adr[0], sensor.adr[0] + sensor.dim[0])
            elif sensor.type == mujoco.mjtSensor.mjSENS_FRAMEQUAT:
                if self.quat_slice is not None:
                    raise RuntimeError("multiple quat found.")
                self.quat_slice = slice(sensor.adr[0], sensor.adr[0] + sensor.dim[0])

        if self.acc_slice is None:
            raise RuntimeError("accelerometer not found.")
        if self.gyro_slice is None:
            raise RuntimeError("gyro not found.")
        if self.quat_slice is None:
            raise RuntimeError("quat not found.")

    def build_model(self) -> Tuple[mujoco.MjModel, mujoco.MjData]:
        with model_directory() as model_dir:
            model_path = (model_dir / "scene.xml").as_posix()
        default_pose = load_hand_default_pose(None if self.is_vr else self.qpos_index_register)
        
        spec = mujoco.MjSpec.from_file(model_path)
        spec.option.timestep = 1.0 / config.hz

        left_arr = pose_to_array(default_pose.left_target)
        left_target = spec.worldbody.add_body(
            name="left_target",
            mocap=True,
            pos=left_arr[:3],
            quat=left_arr[3:],
        )
        left_target.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.05],
            rgba=[1, 0, 0, 0.3],
            contype=0,
            conaffinity=0,
        )

        right_arr = pose_to_array(default_pose.right_target)
        right_target = spec.worldbody.add_body(
            name="right_target",
            mocap=True,
            pos=right_arr[:3],
            quat=right_arr[3:],
        )
        right_target.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.05],
            rgba=[0, 0, 1, 0.3],
            contype=0,
            conaffinity=0,
        )

        if general_config.head_enabled:
            look_at_point = spec.worldbody.add_body(
                name="look_at_point",
                mocap=True,
                pos=point_to_array(default_pose.look_at_point),
                quat=[ 1.0, 0.0, 0.0, 0.0 ],
            )
            look_at_point.add_geom(
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[0.03],
                rgba=[0, 1, 0, 0.3],
                contype=0,
                conaffinity=0,
            )

        model = spec.compile()
        data  = mujoco.MjData(model)
        # Boot pose like the real robot (arms down, J7 = 0.2); the lowlevel then
        # drives the arms to general.initial_pos before unlocking the WBC.
        data.qpos[self.qpos_index_register.get(Joint.L7)] = 0.2
        data.qpos[self.qpos_index_register.get(Joint.R7)] = 0.2

        return model, data

def main(is_sim=True, is_vr=False, is_hommi=False, fixed=False, *, target_topic=Topics.target,
         display_source=None, ready=None, operator_prefix=None):
    atexit.register(force_kill)
    signal.signal(signal.SIGINT, force_kill)
    ChannelFactoryInitialize(config.dds.domain_id, config.dds.interface)
    node = MujocoNode(is_sim, is_vr, is_hommi, fixed, target_topic, display_source, operator_prefix)
    if ready is not None:
        ready.set()
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main(is_sim=True, is_vr=False, is_hommi=False, fixed=False)
