import numpy as np
import time

from g7_openarm_config.config import Topics
from g7_openarm_config import general_config
from g7_openarm_idl import (
    Target,
    Odom,
    VRJoy,
    WBCLowCmd,
    WBCLowCmd_default,
)
from g7_openarm_idl.wbclowcmd import TrackingCommand
from g7_openarm_utils import (
    ChannelFactoryInitialize,
    build_pub,
    build_sub,
    build_thread,
)
from unitree_sdk2py.idl.default import HGLowState_

from .config import config
from .hold_target import HoldTarget
from .ik_solver import G7OpenArmLQR
from .tracking_log import TrackingLogger


def gripper_openness(value: float) -> float:
    """Target gripper is normalized openness (0=closed, 1=open), passed to the motor q."""
    value = float(value)
    if not np.isfinite(value):
        return float(general_config.initial_gripper)
    return float(np.clip(value, 0.0, 1.0))


def vr_joy_to_body_command(joy: VRJoy):
    axes = np.clip(
        np.array([joy.ly * 0.1, -joy.lx * 0.1, -joy.rx * 0.4], dtype=np.float64),
        -0.3,
        0.3,
    )
    return axes


class WBCNode:
    def __init__(self, is_vr=False, log_tracking=False, track_target=True, *,
                 target_topic=Topics.target, joy_topic=Topics.vrjoy,
                 command_topic=Topics.wbclowcmd, generation=0):
        """is_vr: drive the base from the joystick topic instead of the solver.
        track_target: follow the target topic; otherwise hold the hands where
        they start, relative to the base."""
        self.generation = generation
        self.is_vr = is_vr
        self.solver = G7OpenArmLQR()
        self.tracking_log = TrackingLogger() if log_tracking else None

        self.target: Target | None = None
        self.lowstate: HGLowState_ | None = None
        self.odom: Odom | None = None
        self.vrjoy: tuple[VRJoy, float] | None = None

        self.hold_target = (
            None if track_target else HoldTarget(self.solver.model, self.solver.kin_slice)
        )
        self.target_sub  = build_sub(target_topic, Target, self.target_handler, track_target)
        self.lowstate_sub  = build_sub(Topics.lowstate, HGLowState_, self.lowstate_handler)
        self.odom_sub      = build_sub(Topics.odom, Odom, self.odom_handler)
        self.vrjoy_sub     = build_sub(joy_topic, VRJoy, self.vrjoy_handler, self.is_vr)
        self.wbclowcmd_pub = build_pub(command_topic, TrackingCommand if generation else WBCLowCmd)
        self.wbctarget_pub = build_pub(Topics.wbctarget, Target)

        self.wbclowcmd_thread = build_thread(config.hz, self.control_loop)

    def target_handler(self, msg: Target):
        self.target = msg

    def lowstate_handler(self, msg: HGLowState_):
        self.lowstate = msg

    def odom_handler(self, msg: Odom):
        self.odom = msg

    def vrjoy_handler(self, msg: VRJoy):
        self.vrjoy = (msg, time.monotonic())

    def control_loop(self):
        if self.wbclowcmd_pub is None:
            return
        if self.lowstate is None or self.odom is None:
            return
        if self.hold_target is not None:
            self.target = self.hold_target.target(self.lowstate, self.odom)
        target = self.target  # a newer one may arrive while this one is solved
        if target is None:
            return

        body_cmd = None
        if self.is_vr:
            vrjoy = self.vrjoy
            if vrjoy is None:
                return
            joy, received_at = vrjoy
            if time.monotonic() - received_at <= 0.25:
                body_cmd = vr_joy_to_body_command(joy)
            else:
                body_cmd = (0.0, 0.0, 0.0)

        # With joystick driving, the solver plans the arms around that base
        # motion instead of choosing its own. A held target rides on the base,
        # so relative to it the base does not move at all.
        solver_base = None
        if body_cmd is not None:
            solver_base = (0.0, 0.0, 0.0) if self.hold_target is not None else body_cmd
        result = self.solver.solve_once(
            self.lowstate, self.odom, target, base_velocity=solver_base,
        )
        if self.tracking_log is not None:
            self.tracking_log.write(self.solver.last_target, self.solver.last_state)
        cmd = WBCLowCmd_default()
        cmd.dq_des = result[3:17].tolist()
        base_cmd = body_cmd if body_cmd is not None else result[:3]
        cmd.mobile = [float(v) for v in base_cmd]
        if general_config.head_enabled:
            cmd.head = result[-2:].tolist()
            cmd.head[0] = max(-0.7, cmd.head[0])
        cmd.left_gripper = gripper_openness(target.left_gripper)
        cmd.right_gripper = gripper_openness(target.right_gripper)

        self.wbclowcmd_pub.Write(TrackingCommand(self.generation, cmd) if self.generation else cmd)
        self.wbctarget_pub.Write(target)  # for the recorder: what a policy has to learn


def main(is_vr=False, log_tracking=False, track_target=True, *, target_topic=Topics.target,
         joy_topic=Topics.vrjoy, command_topic=Topics.wbclowcmd, generation=0):
    ChannelFactoryInitialize(config.dds.domain_id, config.dds.interface)
    node = WBCNode(is_vr, log_tracking, track_target, target_topic=target_topic,
                   joy_topic=joy_topic, command_topic=command_topic, generation=generation)
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main(is_vr=False)
