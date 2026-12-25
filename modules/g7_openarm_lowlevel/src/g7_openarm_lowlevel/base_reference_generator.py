"""Jerk-limited velocity reference for the mobile base [vx, vy, wz]."""

import numpy as np
import numpy.typing as npt

from .config import config

# Smaller [vx, vy, wz] commands become 0 [m/s, m/s, rad/s].
DEADBAND  = np.array([0.01, 0.01, 0.02])
VEL_MAX   = np.array(config.base_max_velocity)
ACCEL_MAX = np.array(config.base_max_acceleration)
JERK_MAX  = np.array(config.base_max_jerk)


class BaseReferenceGenerator:
    """Moves [vx, vy, wz] together toward the commanded velocity.

    The axes are synchronized: from rest, or down to rest, the ratio vx:vy:wz
    stays constant. Independent ramps would change that ratio along the way and
    swing the steering joints at low speed.
    """

    def __init__(self):
        self.delta_t = 1.0 / config.hz
        self.v_ref = np.zeros(3)
        self.a_ref = np.zeros(3)

    @staticmethod
    def target(v_des: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The commanded velocity after the deadband and velocity limit."""
        v_des = np.asarray(v_des, dtype=np.float64)
        if v_des.shape != (3,) or not np.all(np.isfinite(v_des)):
            return np.zeros(3)  # invalid command: ramp to a stop
        v_des = np.where(np.abs(v_des) < DEADBAND, 0.0, v_des)
        return v_des / max(1.0, np.max(np.abs(v_des) / VEL_MAX))

    def generate(self, v_des: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """One step toward v_des, which must come from target()."""
        # Work in units of JERK_MAX, so the jerk limit is 1 on every axis.
        dt = self.delta_t
        error = (v_des - self.v_ref) / JERK_MAX
        distance = np.max(np.abs(error))
        a_goal = np.zeros(3)
        if distance > 0.0:
            direction = error / distance
            # Largest acceleration that can still be removed in time to stop at
            # the target (discrete-time form of sqrt(2 * jerk * distance)).
            a_brake = np.sqrt((0.5 * dt) ** 2 + 2.0 * distance) - 0.5 * dt
            a_goal = direction * min(a_brake, distance / dt)
            a_goal /= max(1.0, np.max(np.abs(a_goal) * JERK_MAX / ACCEL_MAX))

        # Scale the step as a whole so jerk limiting keeps its direction.
        delta = a_goal - self.a_ref / JERK_MAX
        delta /= max(1.0, np.max(np.abs(delta)) / dt)

        self.a_ref = self.a_ref + delta * JERK_MAX
        self.v_ref = self.v_ref + self.a_ref * dt
        # Rapid direction changes can overshoot slightly while braking.
        return self.v_ref / max(1.0, np.max(np.abs(self.v_ref) / VEL_MAX))
