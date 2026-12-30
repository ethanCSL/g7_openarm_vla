"""The pretended base: four wheels that steer and roll, and the IMU's view of it.

The arms' world has the base standing still, which is right for them at these speeds. Here the
wheels do what the motor commands say, after the delays of real motors, and the base goes where
all four together take it.
"""

from __future__ import annotations

import threading

import numpy as np

RADIUS = 0.052  # m, as g7_openarm_lowlevel's WheelKinematic
PLACES = np.array([(0.198, 0.13), (0.198, -0.13), (-0.198, 0.13), (-0.198, -0.13)])
STEER_SPEED = 8.0  # rad/s, how fast a wheel turns to a new heading
ROLL_LAG = 0.03  # s, of the wheels' speed behind its command


class Wheels:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.steer_goal, self.roll_goal = np.zeros(4), np.zeros(4)
        self.steer, self.roll = np.zeros(4), np.zeros(4)  # rad, rad/s
        self.twist = np.zeros(3)  # ahead, left [m/s], counterclockwise [rad/s]
        self.pose = np.zeros(3)  # x, y [m], yaw [rad]

    def step(self, dt: float) -> None:
        with self.lock:
            self.steer += np.clip(self.steer_goal - self.steer, -STEER_SPEED * dt, STEER_SPEED * dt)
            self.roll += (self.roll_goal - self.roll) * min(dt / ROLL_LAG, 1.0)
            c, s = np.cos(self.steer), np.sin(self.steer)
            x, y = PLACES.T
            # Each wheel rolls along its heading and does not slide across it.
            along = np.stack([c, s, x * s - y * c], axis=1)
            across = np.stack([-s, c, y * s + x * c], axis=1)
            wanted = np.concatenate([RADIUS * self.roll, np.zeros(4)])
            self.twist = np.linalg.lstsq(np.concatenate([along, across]), wanted, rcond=None)[0]
            vx, vy, wz = self.twist
            yaw = self.pose[2] + 0.5 * dt * wz
            self.pose += dt * np.array(
                [vx * np.cos(yaw) - vy * np.sin(yaw), vx * np.sin(yaw) + vy * np.cos(yaw), wz]
            )


WHEELS = Wheels()  # one base, for its motors and its IMU
