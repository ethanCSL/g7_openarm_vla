from __future__ import annotations

import numpy as np
import numpy.typing as npt

from g7_openarm_utils.layout.control_layout import (
    Joint,
    low_idx,
)
from unitree_sdk2py.idl.default import HGLowState_

from .base_reference_generator import ACCEL_MAX, BaseReferenceGenerator

# Wheels slower than this keep their steering angle [m/s].
STEER_MIN_SPEED = 0.03
# Steering joints stay within +-STEER_LIMIT. A direction up to STEER_HYSTERESIS
# past it is driven at the limit instead of flipping the wheel by 180 deg.
STEER_LIMIT = np.deg2rad(90.0)
STEER_HYSTERESIS = np.deg2rad(20.0)


class WheelKinematic:
    """Turns the WBC base command into steering angles and wheel speeds.

    The realized base acceleration stays within ACCEL_MAX: the velocity is
    planned by BaseReferenceGenerator, a wheel never flips by 180 deg while
    rolling (the base brakes first), and the slowdown for steering
    misalignment changes no faster than ACCEL_MAX allows.
    """

    def __init__(self):
        self._steer_joint = [Joint.AMR_FL, Joint.AMR_FR, Joint.AMR_RL, Joint.AMR_RR]
        self._wheel_joint = [Joint.AMR_FLW, Joint.AMR_FRW, Joint.AMR_RLW, Joint.AMR_RRW]

        self._wheel_radius_m = 0.052
        self._wheel_xy = np.array(
            [
                ( 0.198,  0.13),
                ( 0.198, -0.13),
                (-0.198,  0.13),
                (-0.198, -0.13),
            ],
            dtype=np.float64,
        )

        self.reference_generator = BaseReferenceGenerator()
        self._steer_cmd: npt.NDArray[np.float64] | None = None
        self._flip_pending = False
        self._speed_scale = 1.0

    def _wheel_velocity(self, twist: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Ground velocity [vx, vy] of each wheel for a body twist [vx, vy, wz]."""
        vx, vy, wz = twist
        x, y = self._wheel_xy.T
        return np.stack([vx - wz * y, vy + wz * x], axis=1)

    @staticmethod
    def _closest_heading(velocity: npt.NDArray[np.float64], steer: float) -> float:
        """Steering angle (forward or reversed wheel) for velocity closest to steer."""
        angle = float(np.arctan2(velocity[1], velocity[0]))
        candidates = [
            angle + k * np.pi for k in (-1, 0, 1)
            if abs(angle + k * np.pi) <= STEER_LIMIT + STEER_HYSTERESIS
        ]
        return min(candidates, key=lambda candidate: abs(candidate - steer))

    def command(
        self,
        lowstate: "HGLowState_",
        mobile: npt.ArrayLike,
    ) -> dict[Joint, float]:
        """Steering position targets and wheel velocity targets for one step."""
        steer = np.array(
            [lowstate.motor_state[low_idx(joint)].q for joint in self._steer_joint],
            dtype=np.float64,
        )
        if self._steer_cmd is None:
            self._steer_cmd = steer.copy()

        target = self.reference_generator.target(mobile)
        # A pending 180 deg flip brakes the base; the flip happens near rest.
        v_ref = self.reference_generator.generate(
            np.zeros(3) if self._flip_pending else target
        )

        wheel_v = self._wheel_velocity(v_ref)
        wheel_target = self._wheel_velocity(target)
        rolling = np.hypot(*wheel_v.T) >= STEER_MIN_SPEED
        self._flip_pending = False
        for i in range(4):
            if rolling[i]:
                heading = self._closest_heading(wheel_v[i], self._steer_cmd[i])
                if abs(heading - self._steer_cmd[i]) > np.pi / 2:
                    self._flip_pending = True
                    continue
            elif not np.any(rolling) and np.hypot(*wheel_target[i]) >= STEER_MIN_SPEED:
                # The base is nearly stopped: pre-steer toward the command,
                # flipping a wheel if needed.
                heading = self._closest_heading(wheel_target[i], self._steer_cmd[i])
            else:
                continue  # the direction of a tiny velocity is mostly noise
            self._steer_cmd[i] = np.clip(heading, -STEER_LIMIT, STEER_LIMIT)

        # Each wheel rolls with the part of its velocity along where it points
        # now, which changes smoothly even when the steering target jumps.
        heading = np.stack([np.cos(steer), np.sin(steer)], axis=1)
        wheel_speed = np.sum(wheel_v * heading, axis=1)

        # Slow all wheels together by the worst steering misalignment (of the
        # rolling wheels, when any roll), changing that scale no faster than
        # the acceleration limit allows.
        alignment = np.maximum(np.cos(self._steer_cmd - steer), 0.0)
        common = float(np.min(alignment[rolling] if np.any(rolling) else alignment))
        peak = float(np.max(np.abs(wheel_speed)))
        step = np.min(ACCEL_MAX[:2]) * self.reference_generator.delta_t / max(peak, 1e-9)
        self._speed_scale = float(np.clip(
            common, self._speed_scale - step, self._speed_scale + step,
        ))
        wheel_speed = wheel_speed * self._speed_scale / self._wheel_radius_m

        result = {}
        for i in range(4):
            result[self._steer_joint[i]] = float(self._steer_cmd[i])
            result[self._wheel_joint[i]] = float(wheel_speed[i])
        return result
