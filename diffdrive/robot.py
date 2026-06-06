"""Ground-truth differential-drive robot model.

This is the *real* robot in the simulation. It integrates the true pose
forward from commanded wheel velocities, and reports the wheel distances
travelled each step so the odometry estimator can consume them (just like
reading encoder ticks on a physical robot).
"""

from __future__ import annotations

import numpy as np

from .util import wrap_angle


class DiffDriveRobot:
    """A two-wheeled differential-drive robot (the ground truth).

    Args:
        track_width: distance between the left and right wheels (meters).
        x, y, theta: initial pose (meters, meters, radians).
    """

    def __init__(self, track_width: float, x: float = 0.0, y: float = 0.0,
                 theta: float = 0.0):
        self.track_width = track_width
        self.x = x
        self.y = y
        self.theta = theta

    @property
    def pose(self) -> np.ndarray:
        """Current true pose as [x, y, theta]."""
        return np.array([self.x, self.y, self.theta])

    def step(self, v_left: float, v_right: float, dt: float) -> tuple[float, float]:
        """Advance the true pose by one timestep.

        Uses the exact arc / midpoint-heading integration so that even with
        large per-step rotation the pose stays accurate.

        Returns:
            (d_left, d_right): the distance each wheel travelled this step.
            These are the *true* encoder deltas, before any sensor noise.
        """
        d_left = v_left * dt
        d_right = v_right * dt

        d_center = 0.5 * (d_left + d_right)
        d_theta = (d_right - d_left) / self.track_width

        # Integrate using the heading at the midpoint of the turn.
        self.x += d_center * np.cos(self.theta + 0.5 * d_theta)
        self.y += d_center * np.sin(self.theta + 0.5 * d_theta)
        self.theta = wrap_angle(self.theta + d_theta)

        return d_left, d_right
