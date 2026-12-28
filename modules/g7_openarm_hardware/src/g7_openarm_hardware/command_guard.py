"""Decide whether the hardware applies rt/lowcmd, holds, or waits for a usable command.

The controllers may run on another computer, so rt/lowcmd can stop at any time
(cable pulled, controller crashed). The Damiao motors keep executing their last
command, which for the wheels means driving on at the last speed. The hardware
therefore switches to a hold command when rt/lowcmd goes quiet: wheels at zero
speed, arm joints at their last target with zero target velocity, everything else
at its last command.

It starts or resumes applying rt/lowcmd only when the command's arm targets are
close to the measured arm joints, so a controller whose reference drifted while
the link was down cannot make the arms jump.

A failing CAN bus also turns an applied rt/lowcmd into the hold command, and no
rt/lowcmd is applied until the buses are back and a command passes the same
closeness check.
"""

from __future__ import annotations

import copy
import math
from enum import Enum
from typing import TYPE_CHECKING

from g7_openarm_utils.layout import Joint, low_idx

if TYPE_CHECKING:
    from collections.abc import Iterable

    from unitree_sdk2py.idl.default import HGLowCmd_, HGLowState_

# Arm joints the hardware drives in MIT mode (the grippers are position/force).
LEFT_ARM_MIT_JOINTS = (Joint.L1, Joint.L2, Joint.L3, Joint.L4, Joint.L5, Joint.L6, Joint.L7)
RIGHT_ARM_MIT_JOINTS = (Joint.R1, Joint.R2, Joint.R3, Joint.R4, Joint.R5, Joint.R6, Joint.R7)


class LinkState(Enum):
    WAITING = "waiting"  # no command applied yet; the motors are sent nothing
    ACTIVE = "active"  # applying rt/lowcmd
    HOLD = "hold"  # rt/lowcmd stopped or was refused after being applied


class CommandWatchdog:
    def __init__(self, timeout: float) -> None:
        self.timeout = timeout
        self.state = LinkState.WAITING

    def step(
        self,
        now: float,
        received_at: float | None,
        command_close: bool,
        motors_ok: bool = True,
    ) -> LinkState:
        """Advance one hardware cycle.

        received_at: time.monotonic() at which the newest command arrived, None if none did.
        command_close: the newest command's arm targets are close to the measured joints.
        motors_ok: every CAN bus takes frames and answers; False holds an active link
            and keeps the link from becoming active.
        """
        fresh = received_at is not None and now - received_at <= self.timeout

        if not motors_ok:
            if self.state is LinkState.ACTIVE:
                self.state = LinkState.HOLD
        elif self.state is LinkState.ACTIVE:
            if not fresh:
                self.state = LinkState.HOLD
        elif fresh and command_close:
            self.state = LinkState.ACTIVE

        return self.state


def command_is_finite(lowcmd: HGLowCmd_, joints: Iterable[Joint]) -> bool:
    for joint in joints:
        cmd = lowcmd.motor_cmd[low_idx(joint)]
        if not all(math.isfinite(v) for v in (cmd.q, cmd.dq, cmd.tau, cmd.kp, cmd.kd)):
            return False
    return True


def largest_joint_error(
    lowcmd: HGLowCmd_,
    lowstate: HGLowState_,
    joints: Iterable[Joint],
) -> tuple[Joint | None, float]:
    """Joint whose commanded position is farthest from its measured position."""
    worst: Joint | None = None
    worst_error = 0.0
    for joint in joints:
        idx = low_idx(joint)
        error = abs(lowcmd.motor_cmd[idx].q - lowstate.motor_state[idx].q)
        if worst is None or error > worst_error:
            worst, worst_error = joint, error
    return worst, worst_error


def hold_command(
    last: HGLowCmd_,
    wheel_joints: Iterable[Joint],
    mit_joints: Iterable[Joint],
) -> HGLowCmd_:
    """The last applied command with the wheels and the MIT joints brought to rest."""
    hold = copy.deepcopy(last)
    for joint in wheel_joints:
        hold.motor_cmd[low_idx(joint)].dq = 0.0
    for joint in mit_joints:
        hold.motor_cmd[low_idx(joint)].dq = 0.0
    return hold
