"""Wheel-odometry pose estimator.

This is the robot's *belief* about where it is. It never sees the true pose;
it only integrates (noisy) wheel-distance measurements. Because the noise is
never perfectly zero-mean over a run, the estimate slowly drifts away from the
truth -- which is exactly the problem you fight during a real autonomous
routine. This module reproduces that on purpose so you can study it.
"""

from __future__ import annotations

import numpy as np

from .util import wrap_angle


class Odometry:
    """Dead-reckoning pose estimator from wheel-distance deltas.

    Args:
        track_width: the estimator's model of the wheelbase (meters). On a
            real robot this is a *measured* value and may differ slightly from
            the true track width -- pass a wrong value here to see how a bad
            measurement biases the estimate.
        x, y, theta: initial believed pose.
    """

    def __init__(self, track_width: float, x: float = 0.0, y: float = 0.0,
                 theta: float = 0.0):
        self.track_width = track_width
        self.x = x
        self.y = y
        self.theta = theta

    @property
    def pose(self) -> np.ndarray:
        """Current estimated pose as [x, y, theta]."""
        return np.array([self.x, self.y, self.theta])

    def update(self, d_left: float, d_right: float,
               heading: float | None = None) -> np.ndarray:
        """Fold one pair of (noisy) wheel-distance measurements into the estimate.

        Same arc-integration math as the ground-truth robot -- the estimate is
        only as good as the measurements feeding it.

        Args:
            d_left, d_right: measured wheel-distance deltas (meters).
            heading: if given, an external absolute heading (e.g. from an IMU)
                used for orientation instead of the wheel-derived heading. This
                is the sensor-fusion path: distance comes from the encoders,
                heading comes from the gyro, which kills most of the drift.
        """
        d_center = 0.5 * (d_left + d_right)

        if heading is None:
            # Wheel-only: heading comes from the difference of the two wheels.
            d_theta = (d_right - d_left) / self.track_width
            mid_heading = self.theta + 0.5 * d_theta
            new_theta = wrap_angle(self.theta + d_theta)
        else:
            # Fused: trust the IMU for heading, average across the step for the arc.
            mid_heading = self.theta + 0.5 * wrap_angle(heading - self.theta)
            new_theta = heading

        self.x += d_center * np.cos(mid_heading)
        self.y += d_center * np.sin(mid_heading)
        self.theta = new_theta

        return self.pose
