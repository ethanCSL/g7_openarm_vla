import time
import mujoco
import mujoco.viewer

from pathlib import Path

from g7_openarm_idl import EETarget, EETarget_default, Odom
from unitree_sdk2py.utils.thread import RecurrentThread
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.unitree_go.msg.dds_ import IMUState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
from unitree_sdk2py.idl.default import (
    unitree_go_msg_dds__IMUState_ as IMUState_default,
    unitree_hg_msg_dds__LowCmd_,
    unitree_hg_msg_dds__LowState_,
)


DEFAULT_MODEL_XML_PATH = Path(__file__).resolve().parent.parent.parent.parent.parent / "model" / "scene.xml"

HARDWARE_JOINT_STATE_MAP = (
    ("L_1_joint", 8),
    ("L_2_joint", 9),
    ("L_3_joint", 10),
    ("L_4_joint", 11),
    ("L_5_joint", 12),
    ("L_6_joint", 13),
    ("L_7_joint", 14),
    ("gripper_LL_joint", 15),
    ("gripper_LR_joint", 15),
    ("R_1_joint", 16),
    ("R_2_joint", 17),
    ("R_3_joint", 18),
    ("R_4_joint", 19),
    ("R_5_joint", 20),
    ("R_6_joint", 21),
    ("R_7_joint", 22),
    ("gripper_RL_joint", 23),
    ("gripper_RR_joint", 23),
)


class SimulationNode:
    def __init__(self):
        self.spec = mujoco.MjSpec.from_file(DEFAULT_MODEL_XML_PATH.as_posix())
        left_target = self.spec.worldbody.add_body(
            name='left_target',
            mocap=True,
            pos=[0.0, 0.0, 0.0],
            quat=[1.0, 0.0, 0.0, 0.0],
        )
        left_target.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.05],
            rgba=[1, 0, 0, 0.3],
            contype=0,
            conaffinity=0,
        )

        right_target = self.spec.worldbody.add_body(
            name='right_target',
            mocap=True,
            pos=[0.0, 0.0, 0.0],
            quat=[1.0, 0.0, 0.0, 0.0],
        )
        right_target.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.05],
            rgba=[0, 0, 1, 0.3],
            contype=0,
            conaffinity=0,
        )

        self.model = self.spec.compile()
        self.data  = mujoco.MjData(self.model)
        
        mujoco.mj_forward(self.model, self.data)

        left_hand_pos = self.data.body("L_gripper_tcp_link").xpos.copy()
        right_hand_pos = self.data.body("R_gripper_tcp_link").xpos.copy()
        left_hand_quat = self.data.body("L_gripper_tcp_link").xquat.copy()
        right_hand_quat = self.data.body("R_gripper_tcp_link").xquat.copy()

        self.left_target_mocap_id = self.model.body_mocapid[self.model.body('left_target').id]
        self.right_target_mocap_id = self.model.body_mocapid[self.model.body('right_target').id]

        self.data.mocap_pos[self.left_target_mocap_id] = left_hand_pos
        self.data.mocap_quat[self.left_target_mocap_id] = left_hand_quat
        self.data.mocap_pos[self.right_target_mocap_id] = right_hand_pos
        self.data.mocap_quat[self.right_target_mocap_id] = right_hand_quat

        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        
        self.motor_names = [
            "AMR_FL",
            "AMR_FLW",
            "AMR_FR",
            "AMR_FRW",
            "AMR_RL",
            "AMR_RLW",
            "AMR_RR",
            "AMR_RRW",
            "L_1",
            "L_2",
            "L_3",
            "L_4",
            "L_5",
            "L_6",
            "L_7",
            "gripper_L",
            "R_1",
            "R_2",
            "R_3",
            "R_4",
            "R_5",
            "R_6",
            "R_7",
            "gripper_R",
        ]
        self.pos_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name + "_pos")
            for sensor_name in self.motor_names
        ]
        self.vel_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name + "_vel")
            for sensor_name in self.motor_names
        ]
        self.torque_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name + "_torque")
            for sensor_name in self.motor_names
        ]
        self.quat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")
        self.gyro_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        self.acc_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_acc")
        
        self.msg = unitree_hg_msg_dds__LowState_()
        self.imu_state = IMUState_default()
        self.lowcmd = unitree_hg_msg_dds__LowCmd_()
        
        self.simulation_thread = RecurrentThread(
            name="simulation_loop",
            interval=0.002,
            target=self.simulation_loop,
        )
        self.simulation_thread.Start()
        
        self.viewer_thread = RecurrentThread(
            name="viewer_loop",
            interval=0.02,
            target=self.viewer_loop,
        )
        self.viewer_thread.Start()
        
        self.lowstate_publisher = ChannelPublisher("rt/lowstate", LowState_)
        self.lowstate_publisher.Init()
        self.imustate_publisher = ChannelPublisher("rt/imustate", IMUState_)
        self.imustate_publisher.Init()
        self.write_lowstate_thread = RecurrentThread(
            name="write_lowstate",
            interval=0.002,
            target=self.write_lowstate,
        )
        self.write_lowstate_thread.Start()
        
        self.eetarget = EETarget_default()
        self.eetarget_publisher = ChannelPublisher("rt/eetarget", EETarget)
        self.eetarget_publisher.Init()
        self.write_eetarget_thread = RecurrentThread(
            name="write_eetarget",
            interval=0.002,
            target=self.write_eetarget,
        )
        self.write_eetarget_thread.Start()
        
        self.lowcmd_subscriber = ChannelSubscriber("rt/lowcmd", LowCmd_)
        self.lowcmd_subscriber.Init(self.lowcmd_handler, 10)
    
    def lowcmd_handler(self, msg: LowCmd_):
        self.lowcmd = msg

    def write_lowstate(self):
        with self.viewer.lock():
            for i, _ in enumerate(self.motor_names):
                pos_id = self.pos_ids[i]
                vel_id = self.vel_ids[i]
                torque_id = self.torque_ids[i]
                
                self.msg.motor_state[i].q  = self.data.sensordata[pos_id]
                self.msg.motor_state[i].dq = self.data.sensordata[vel_id]
                self.msg.motor_state[i].tau_est = self.data.sensordata[torque_id]
            self.msg.imu_state.quaternion[0]    = self.data.sensordata[self.quat_id]
            self.msg.imu_state.quaternion[1]    = self.data.sensordata[self.quat_id+1]
            self.msg.imu_state.quaternion[2]    = self.data.sensordata[self.quat_id+2]
            self.msg.imu_state.quaternion[3]    = self.data.sensordata[self.quat_id+3]
            self.msg.imu_state.gyroscope[0]     = self.data.sensordata[self.gyro_id]
            self.msg.imu_state.gyroscope[1]     = self.data.sensordata[self.gyro_id+1]
            self.msg.imu_state.gyroscope[2]     = self.data.sensordata[self.gyro_id+2]
            self.msg.imu_state.accelerometer[0] = self.data.sensordata[self.acc_id]
            self.msg.imu_state.accelerometer[1] = self.data.sensordata[self.acc_id+1]
            self.msg.imu_state.accelerometer[2] = self.data.sensordata[self.acc_id+2]
            self.imu_state.quaternion[:] = self.msg.imu_state.quaternion
            self.imu_state.gyroscope[:] = self.msg.imu_state.gyroscope
            self.imu_state.accelerometer[:] = self.msg.imu_state.accelerometer
        self.lowstate_publisher.Write(self.msg)
        self.imustate_publisher.Write(self.imu_state)

    def write_eetarget(self):
        with self.viewer.lock():
            self.eetarget.left_target.position.x = self.data.mocap_pos[self.left_target_mocap_id][0]
            self.eetarget.left_target.position.y = self.data.mocap_pos[self.left_target_mocap_id][1]
            self.eetarget.left_target.position.z = self.data.mocap_pos[self.left_target_mocap_id][2] - self.data.qpos[2]
            self.eetarget.left_target.orientation.w = self.data.mocap_quat[self.left_target_mocap_id][0]
            self.eetarget.left_target.orientation.x = self.data.mocap_quat[self.left_target_mocap_id][1]
            self.eetarget.left_target.orientation.y = self.data.mocap_quat[self.left_target_mocap_id][2]
            self.eetarget.left_target.orientation.z = self.data.mocap_quat[self.left_target_mocap_id][3]
            self.eetarget.right_target.position.x = self.data.mocap_pos[self.right_target_mocap_id][0]
            self.eetarget.right_target.position.y = self.data.mocap_pos[self.right_target_mocap_id][1]
            self.eetarget.right_target.position.z = self.data.mocap_pos[self.right_target_mocap_id][2] - self.data.qpos[2]
            self.eetarget.right_target.orientation.w = self.data.mocap_quat[self.right_target_mocap_id][0]
            self.eetarget.right_target.orientation.x = self.data.mocap_quat[self.right_target_mocap_id][1]
            self.eetarget.right_target.orientation.y = self.data.mocap_quat[self.right_target_mocap_id][2]
            self.eetarget.right_target.orientation.z = self.data.mocap_quat[self.right_target_mocap_id][3]
        self.eetarget_publisher.Write(self.eetarget)

    def simulation_loop(self):
        with self.viewer.lock():
            for i, _ in enumerate(self.motor_names):
                pos_id = self.pos_ids[i]
                vel_id = self.vel_ids[i]

                q_err  = self.lowcmd.motor_cmd[i].q  - self.data.sensordata[pos_id]
                dq_err = self.lowcmd.motor_cmd[i].dq - self.data.sensordata[vel_id]
                
                idx = i if i < 16 else i + 1
                self.data.ctrl[idx] = q_err * self.lowcmd.motor_cmd[i].kp + dq_err * self.lowcmd.motor_cmd[i].kd + self.lowcmd.motor_cmd[i].tau
                
                if i == 15 or i == 23:
                    q_err  = self.lowcmd.motor_cmd[i].q  - self.data.sensordata[pos_id+1]
                    dq_err = self.lowcmd.motor_cmd[i].dq - self.data.sensordata[vel_id+1]
                    self.data.ctrl[idx+1] = q_err * self.lowcmd.motor_cmd[i].kp + dq_err * self.lowcmd.motor_cmd[i].kd + self.lowcmd.motor_cmd[i].tau
            
            # self.data.qvel[3:5] = 0.0
            mujoco.mj_step(self.model, self.data)

    def viewer_loop(self):
        with self.viewer.lock():
            self.viewer.sync(state_only=True)


class HardwareViewerNode:
    """Mirror real hardware and publish draggable MuJoCo hand targets."""

    def __init__(
        self,
        fixed_base: bool = False,
        fixed_base_z: float = 0.2,
    ):
        self.fixed_base = fixed_base
        self.fixed_base_z = fixed_base_z
        self.lowstate = None
        self.odom = None
        self.targets_initialized = False

        self.spec = mujoco.MjSpec.from_file(DEFAULT_MODEL_XML_PATH.as_posix())
        left_target = self.spec.worldbody.add_body(
            name="left_target",
            mocap=True,
            pos=[0.0, 0.0, 0.0],
            quat=[1.0, 0.0, 0.0, 0.0],
        )
        left_target.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.05],
            rgba=[1, 0, 0, 0.3],
            contype=0,
            conaffinity=0,
        )
        right_target = self.spec.worldbody.add_body(
            name="right_target",
            mocap=True,
            pos=[0.0, 0.0, 0.0],
            quat=[1.0, 0.0, 0.0, 0.0],
        )
        right_target.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.05],
            rgba=[0, 0, 1, 0.3],
            contype=0,
            conaffinity=0,
        )

        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:7] = [
            0.0,
            0.0,
            self.fixed_base_z,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        self.joint_state_addresses = []
        for joint_name, state_idx in HARDWARE_JOINT_STATE_MAP:
            joint_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_name,
            )
            if joint_id < 0:
                raise RuntimeError(f"MuJoCo joint not found: {joint_name}")
            self.joint_state_addresses.append(
                (
                    int(self.model.jnt_qposadr[joint_id]),
                    int(self.model.jnt_dofadr[joint_id]),
                    state_idx,
                )
            )
        mujoco.mj_forward(self.model, self.data)

        self.left_target_mocap_id = self.model.body_mocapid[
            self.model.body("left_target").id
        ]
        self.right_target_mocap_id = self.model.body_mocapid[
            self.model.body("right_target").id
        ]

        self.eetarget = EETarget_default()
        self.eetarget_publisher = ChannelPublisher("rt/eetarget", EETarget)
        self.eetarget_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self.lowstate_handler, 10)
        if not self.fixed_base:
            self.odom_subscriber = ChannelSubscriber("rt/odom", Odom)
            self.odom_subscriber.Init(self.odom_handler, 10)

        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.update_thread = RecurrentThread(
            name="hardware_viewer_loop",
            interval=0.02,
            target=self.update,
        )
        self.update_thread.Start()

    def lowstate_handler(self, msg: LowState_):
        self.lowstate = msg

    def odom_handler(self, msg: Odom):
        self.odom = msg

    def update(self):
        lowstate = self.lowstate
        odom = self.odom
        if lowstate is None or (not self.fixed_base and odom is None):
            self.viewer.sync(state_only=True)
            return

        with self.viewer.lock():
            if self.fixed_base:
                self.data.qpos[:7] = [
                    0.0,
                    0.0,
                    self.fixed_base_z,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ]
            else:
                assert odom is not None
                self.data.qpos[:7] = [
                    odom.position.x,
                    odom.position.y,
                    self.fixed_base_z,
                    odom.quaternion.w,
                    odom.quaternion.x,
                    odom.quaternion.y,
                    odom.quaternion.z,
                ]
            self.data.qvel[:6] = 0.0
            for qpos_addr, dof_addr, state_idx in self.joint_state_addresses:
                state = lowstate.motor_state[state_idx]
                self.data.qpos[qpos_addr] = state.q
                self.data.qvel[dof_addr] = state.dq

            mujoco.mj_forward(self.model, self.data)

            if not self.targets_initialized:
                self.data.mocap_pos[self.left_target_mocap_id] = (
                    self.data.body("L_gripper_tcp_link").xpos
                )
                self.data.mocap_quat[self.left_target_mocap_id] = (
                    self.data.body("L_gripper_tcp_link").xquat
                )
                self.data.mocap_pos[self.right_target_mocap_id] = (
                    self.data.body("R_gripper_tcp_link").xpos
                )
                self.data.mocap_quat[self.right_target_mocap_id] = (
                    self.data.body("R_gripper_tcp_link").xquat
                )
                self.targets_initialized = True

        self.viewer.sync(state_only=True)

        with self.viewer.lock():
            self._copy_targets_to_message()

        self.eetarget_publisher.Write(self.eetarget)

    def _copy_targets_to_message(self):
        left_pos = self.data.mocap_pos[self.left_target_mocap_id]
        left_quat = self.data.mocap_quat[self.left_target_mocap_id]
        right_pos = self.data.mocap_pos[self.right_target_mocap_id]
        right_quat = self.data.mocap_quat[self.right_target_mocap_id]

        self.eetarget.left_target.position.x = left_pos[0]
        self.eetarget.left_target.position.y = left_pos[1]
        self.eetarget.left_target.position.z = left_pos[2]
        self.eetarget.left_target.orientation.w = left_quat[0]
        self.eetarget.left_target.orientation.x = left_quat[1]
        self.eetarget.left_target.orientation.y = left_quat[2]
        self.eetarget.left_target.orientation.z = left_quat[3]
        self.eetarget.right_target.position.x = right_pos[0]
        self.eetarget.right_target.position.y = right_pos[1]
        self.eetarget.right_target.position.z = right_pos[2]
        self.eetarget.right_target.orientation.w = right_quat[0]
        self.eetarget.right_target.orientation.x = right_quat[1]
        self.eetarget.right_target.orientation.y = right_quat[2]
        self.eetarget.right_target.orientation.z = right_quat[3]

    def run(self):
        while self.viewer.is_running():
            time.sleep(0.1)

    def close(self):
        self.viewer.close()


def main():
    ChannelFactoryInitialize(0, 'lo')
    node = SimulationNode()
    while True:
        t0_1 = node.data.time
        t0_2 = time.perf_counter()
        time.sleep(5)
        t1_1 = node.data.time
        t1_2 = time.perf_counter()
        dt_1 = t1_1 - t0_1
        dt_2 = t1_2 - t0_2
        print(dt_1 - dt_2)


def hardware_viewer_main(
    fixed_base: bool = False,
    fixed_base_z: float = 0.2,
):
    ChannelFactoryInitialize(0, "lo")
    node = HardwareViewerNode(
        fixed_base=fixed_base,
        fixed_base_z=fixed_base_z,
    )
    try:
        node.run()
    finally:
        node.close()


if __name__ == "__main__":
    main()
