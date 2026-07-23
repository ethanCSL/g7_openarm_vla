from __future__ import annotations

import time
from collections.abc import MutableSequence
from typing import cast

from g7_openarm_idl.odom import Odom, Odom_default
from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.default import (
    unitree_go_msg_dds__IMUState_ as IMUState_default,
    unitree_go_msg_dds__SportModeState_ as SportModeState_default,
)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import (
    IMUState_,
    SportModeState_,
)
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.utils.hz_sample import RecurrentThread

from .amr_ekf import AMREKF, WorldState


UPDATE_INTERVAL_S = 0.01
STATE_TIMEOUT_S = 0.2


class OdomNode:
    def __init__(
        self,
        arms_only: bool = False,
        fixed_base_z: float = 0.2,
    ) -> None:
        self.arms_only = arms_only
        self.fixed_base_z = fixed_base_z
        self.ekf = AMREKF()

        self.lowstate: LowState_ | None = None
        self.imu_state: IMUState_ | None = None
        self.last_lowstate_time: float | None = None
        self.last_imu_time: float | None = None
        self.last_update_time: float | None = None

        self.lowstate_subscriber = ChannelSubscriber(
            "rt/lowstate",
            LowState_,
        )
        self.lowstate_subscriber.Init(self.lowstate_handler, 10)

        if not self.arms_only:
            self.imu_subscriber = ChannelSubscriber(
                "rt/imustate",
                IMUState_,
            )
            self.imu_subscriber.Init(self.imu_handler, 10)

        self.odom = Odom_default()
        self.odom.position.z = self.fixed_base_z
        self.odom_publisher = ChannelPublisher("rt/odom", Odom)
        self.odom_publisher.Init()

        self.sport_mode_state = SportModeState_default()
        self.sport_mode_state_publisher = ChannelPublisher(
            "rt/sportmodestate",
            SportModeState_,
        )
        self.sport_mode_state_publisher.Init()

        if self.arms_only:
            self.odom.quaternion.w = 1.0
            self.imu_state = IMUState_default()
            self.imu_state.quaternion[0] = 1.0

        self.update_thread = RecurrentThread(
            name="state_estimator",
            target=self.update_state,
            interval=UPDATE_INTERVAL_S,
        )
        self.update_thread.Start()

    def lowstate_handler(self, msg: LowState_) -> None:
        self.lowstate = msg
        self.last_lowstate_time = time.monotonic()

    def imu_handler(self, msg: IMUState_) -> None:
        self.imu_state = msg
        self.last_imu_time = time.monotonic()

    def inputs_are_fresh(self, now: float) -> bool:
        return (
            self.lowstate is not None
            and self.imu_state is not None
            and self.last_lowstate_time is not None
            and self.last_imu_time is not None
            and now - self.last_lowstate_time <= STATE_TIMEOUT_S
            and now - self.last_imu_time <= STATE_TIMEOUT_S
        )

    def update_state(self) -> None:
        if self.lowstate is None:
            return

        if self.arms_only:
            assert self.imu_state is not None
            self.publish(self.imu_state)
            return

        now = time.monotonic()
        if not self.inputs_are_fresh(now):
            self.last_update_time = None
            return

        if self.last_update_time is None:
            self.last_update_time = now
            return

        dt = now - self.last_update_time
        self.last_update_time = now
        assert self.lowstate is not None
        assert self.imu_state is not None
        world_state = self.ekf.update(
            lowstate=self.lowstate,
            imu_state=self.imu_state,
            dt=dt,
        )
        self.copy_world_state(world_state)
        self.publish(self.imu_state)

    def copy_world_state(self, state: WorldState) -> None:
        self.odom.position.x = state.x
        self.odom.position.y = state.y
        self.odom.position.z = self.fixed_base_z
        self.odom.quaternion.w = float(state.quat[0])
        self.odom.quaternion.x = float(state.quat[1])
        self.odom.quaternion.y = float(state.quat[2])
        self.odom.quaternion.z = float(state.quat[3])
        self.odom.velocity.x = state.vx
        self.odom.velocity.y = state.vy
        self.odom.velocity.z = state.vz
        self.odom.angular_velocity.x = float(state.angular_velocity[0])
        self.odom.angular_velocity.y = float(state.angular_velocity[1])
        self.odom.angular_velocity.z = float(state.angular_velocity[2])
        self.odom.vdot.x = float(state.vdot[0])
        self.odom.vdot.y = float(state.vdot[1])
        self.odom.vdot.z = float(state.vdot[2])
        self.odom.angular_vdot.x = float(state.angular_vdot[0])
        self.odom.angular_vdot.y = float(state.angular_vdot[1])
        self.odom.angular_vdot.z = float(state.angular_vdot[2])

    def publish(self, imu_state: IMUState_) -> None:
        self.odom_publisher.Write(self.odom)

        position = cast(
            MutableSequence[float],
            self.sport_mode_state.position,
        )
        velocity = cast(
            MutableSequence[float],
            self.sport_mode_state.velocity,
        )
        position[:] = [
            float(self.odom.position.x),
            float(self.odom.position.y),
            float(self.odom.position.z),
        ]
        velocity[:] = [
            float(self.odom.velocity.x),
            float(self.odom.velocity.y),
            float(self.odom.velocity.z),
        ]
        self.sport_mode_state.yaw_speed = float(
            self.odom.angular_velocity.z
        )
        self.sport_mode_state.imu_state = imu_state
        self.sport_mode_state_publisher.Write(self.sport_mode_state)


def main(arms_only: bool = False, fixed_base_z: float = 0.2) -> None:
    ChannelFactoryInitialize(0, "lo")
    OdomNode(
        arms_only=arms_only,
        fixed_base_z=fixed_base_z,
    )
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
