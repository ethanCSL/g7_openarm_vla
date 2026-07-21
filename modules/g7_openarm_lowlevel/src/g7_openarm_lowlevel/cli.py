import time

from typing import Optional

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, LowCmd_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.utils.hz_sample import RecurrentThread

from g7_openarm_idl import        \
    WBCLowCmd, WBCLowCmd_default, \
    Odom

from .controller import Controller


ARM_POSITION_LOOKAHEAD_S = 0.05

LEFT_ARM_KPS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
LEFT_ARM_KDS = [4.0, 3.0, 1.2, 1.2, 0.5, 0.3, 0.5]

RIGHT_ARM_KPS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
RIGHT_ARM_KDS = [4.0, 3.0, 1.2, 1.2, 0.5, 0.3, 0.5]


class LowLevelNode():
    def __init__(self):
        self.wbc_lowcmd = WBCLowCmd_default()
        self.has_wbc_lowcmd = False
        self.wbc_lowcmd_subscriber = ChannelSubscriber("rt/wbclowcmd", WBCLowCmd)
        self.wbc_lowcmd_subscriber.Init(self.wbc_lowcmd_handler, 10)
        
        self.lowstate: Optional[LowState_] = None
        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self.lowstate_handler, 10)
        
        self.odom: Optional[Odom] = None
        self.odom_subscriber = ChannelSubscriber("rt/odom", Odom)
        self.odom_subscriber.Init(self.odom_handler, 10)
        
        self.lowcmd = unitree_hg_msg_dds__LowCmd_()
        self.lowcmd_publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_publisher.Init()
        
        self.controller = Controller()
        
        self.write_lowcmd_thread = RecurrentThread(
            name="write_lowcmd",
            target=self.write_lowcmd,
            interval=0.002,
        )
        self.write_lowcmd_thread.Start()
        
    def write_lowcmd(self):
        if self.lowstate is None or self.odom is None:
            return
        
        steer_pos_des, wheel_vel_des, tau_act_cmd = self.controller.update(
            lowstate=self.lowstate,
            odom=self.odom,
            amr_cmd=self.wbc_lowcmd.amr,
            openarm_cmd=self.wbc_lowcmd.openarm,
        )
        
        for i, motor in enumerate(self.lowcmd.motor_cmd[:8:2]):
            motor.q   = steer_pos_des[i]
            motor.dq  = 0.0
            motor.kp  = 100.0
            motor.kd  = 1.0
            motor.tau = 0.0
        
        for i, motor in enumerate(self.lowcmd.motor_cmd[1:8:2]):
            motor.dq  = wheel_vel_des[i]
            motor.kp  = 0.0
            motor.kd  = 6.0
            motor.tau = 0.0
        
        self.write_arm_commands(
            command_offset=8,
            wbc_offset=0,
            torque_offset=0,
            kps=LEFT_ARM_KPS,
            kds=LEFT_ARM_KDS,
            tau_act_cmd=tau_act_cmd,
        )
        self.write_arm_commands(
            command_offset=16,
            wbc_offset=8,
            torque_offset=8,
            kps=RIGHT_ARM_KPS,
            kds=RIGHT_ARM_KDS,
            tau_act_cmd=tau_act_cmd,
        )
        
        left_gripper = self.lowcmd.motor_cmd[15]
        left_gripper.q = (
            self.wbc_lowcmd.openarm.data[7]
            if self.has_wbc_lowcmd
            else self.lowstate.motor_state[15].q
        )
        left_gripper.dq  = 0.0
        left_gripper.kp  = 100.0
        left_gripper.kd  = 1.0
        left_gripper.tau = 0.0
        
        right_gripper = self.lowcmd.motor_cmd[23]
        right_gripper.q = (
            self.wbc_lowcmd.openarm.data[15]
            if self.has_wbc_lowcmd
            else self.lowstate.motor_state[23].q
        )
        right_gripper.dq  = 0.0
        right_gripper.kp  = 100.0
        right_gripper.kd  = 1.0
        right_gripper.tau = 0.0
        
        self.lowcmd_publisher.Write(self.lowcmd)

    def write_arm_commands(
        self,
        command_offset,
        wbc_offset,
        torque_offset,
        kps,
        kds,
        tau_act_cmd,
    ):
        assert self.lowstate is not None
        for joint_idx in range(7):
            command_idx = command_offset + joint_idx
            velocity_idx = wbc_offset + joint_idx
            torque_idx = torque_offset + joint_idx

            motor = self.lowcmd.motor_cmd[command_idx]
            velocity_des = float(
                self.wbc_lowcmd.openarm.data[velocity_idx]
            )
            position = float(self.lowstate.motor_state[command_idx].q)

            motor.q = position + velocity_des * ARM_POSITION_LOOKAHEAD_S
            motor.dq = velocity_des
            motor.kp = float(kps[joint_idx])
            motor.kd = float(kds[joint_idx])
            motor.tau = float(tau_act_cmd[torque_idx])
    
    def wbc_lowcmd_handler(self, msg: WBCLowCmd):
        self.wbc_lowcmd = msg
        self.has_wbc_lowcmd = True
    
    def lowstate_handler(self, msg: LowState_):
        self.lowstate = msg

    def odom_handler(self, msg: Odom):
        self.odom = msg


def main():
    ChannelFactoryInitialize(0, 'lo')
    node = LowLevelNode()
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
