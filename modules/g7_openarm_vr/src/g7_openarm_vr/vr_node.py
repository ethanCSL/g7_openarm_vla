from __future__ import annotations

import time

import numpy as np
import numpy.typing as npt
from unitree_sdk2py.core.channel import ChannelPublisher
from unitree_sdk2py.utils.hz_sample import RecurrentThread

from g7_openarm_config.config import Topics
from g7_openarm_idl import Target, VRJoy, array_to_pose, pose_to_array
from g7_openarm_mujoco.mujoco_node import load_hand_default_pose
from g7_openarm_utils import ChannelFactoryInitialize

from .config import config
from .pose_mapping import RelativePoseMapper
from .udp_receiver import JsonUdpReceiver
from .udp_response import VRUDPResponse, trigger_to_gripper_openness


class VRNode:
    def __init__(self, target_topic=Topics.target, joy_topic=Topics.vrjoy) -> None:
        self.target_publisher = ChannelPublisher(target_topic, Target)
        self.target_publisher.Init()

        self.vrjoy_publisher = ChannelPublisher(joy_topic, VRJoy)
        self.vrjoy_publisher.Init()
        self.last_joy_message: VRUDPResponse | None = None

        print("waiting 5 seconds for zero state pose...")
        time.sleep(5.0)
        print("Done!")

        self.udp_receiver = JsonUdpReceiver()
        self.udp_receiver.drain_recv_timestamps()
        while self.udp_receiver.latest() is None:
            print("waiting for first message...")
            time.sleep(1.0)
        message = self.udp_receiver.latest()

        hand_default_pose = load_hand_default_pose()
        self.look_at_point = hand_default_pose.look_at_point

        self.left_origin_pose = pose_to_array(hand_default_pose.left_target)
        self.right_origin_pose = pose_to_array(hand_default_pose.right_target)
        left_first_pose, right_first_pose = self._controller_poses(message)
        self.left_pose_mapper = RelativePoseMapper.from_poses(
            left_first_pose, self.left_origin_pose
        )
        self.right_pose_mapper = RelativePoseMapper.from_poses(
            right_first_pose, self.right_origin_pose
        )

        self.target_thread = RecurrentThread(
            name="target_thread",
            target=self.write_target,
            interval=config.interval,
        )
        self.target_thread.Start()

    def _wait_for_message(self) -> VRUDPResponse:
        while True:
            message = self.udp_receiver.latest()
            if message is not None:
                return message
            print("waiting...")
            time.sleep(1.0)

    @staticmethod
    def _controller_poses(
        message: VRUDPResponse,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        return (
            message.left_controller.as_mujoco_pose(),
            message.right_controller.as_mujoco_pose(),
        )

    def write_target(self) -> None:
        message = self.udp_receiver.latest()
        if message is None:
            return

        left_pose, right_pose = self._controller_poses(message)
        left_target = self.left_pose_mapper.map(left_pose)
        right_target = self.right_pose_mapper.map(right_pose)

        self.target_publisher.Write(
            Target(
                array_to_pose(left_target),
                array_to_pose(right_target),
                trigger_to_gripper_openness(message.left_trigger),
                trigger_to_gripper_openness(message.right_trigger),
                self.look_at_point,
            )
        )

        # Republish the arm target at the configured rate, but only send a
        # joystick sample once so WBC can detect a lost Quest stream.
        if message is self.last_joy_message:
            return
        self.last_joy_message = message
        self.vrjoy_publisher.Write(
            VRJoy(
                lx=float(np.clip(message.lsx, -1.0, 1.0)),
                ly=float(np.clip(message.lsy, -1.0, 1.0)),
                rx=float(np.clip(message.rsx, -1.0, 1.0)),
                ry=float(np.clip(message.rsy, -1.0, 1.0)),
            )
        )


def main(target_topic=Topics.target, joy_topic=Topics.vrjoy, ready=None) -> None:
    ChannelFactoryInitialize(config.dds.domain_id, config.dds.interface)
    _ = VRNode(target_topic, joy_topic)
    if ready is not None:
        ready.set()
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
