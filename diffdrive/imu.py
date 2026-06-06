"""Simulated single-axis heading gyro (the 'IMU').

A real inertial sensor (the VEX V5 Inertial Sensor, for instance) measures the
robot's *rate of rotation* directly, rather than inferring heading from a
difference of two wheel encoders. That matters because wheel-derived heading is
the single biggest source of odometry drift: any error in the wheel readings
rotates everything that comes after it.

This model reproduces a gyro's two real error sources:
  * white noise on each reading, and
  * a small constant bias (the gyro's zero-rate offset) that makes heading creep
    slowly over time -- much slower than wheel-odometry heading drifts.

Fusing this heading into the odometry is what lets the estimate stay accurate.
"""

from __future__ import annotations

import numpy as np

from .util import wrap_angle


class HeadingGyro:
    """Integrates measured rotation into a heading estimate.

    Args:
        theta0: initial heading (radians).
        bias: constant zero-rate offset (rad per second) -- models gyro drift.
        noise: std-dev of white noise added to each rotation measurement (rad).
    """

    def __init__(self, theta0: float = 0.0, bias: float = 0.0015,
                 noise: float = 0.0005):
        self.heading = theta0
        self.bias = bias
        self.noise = noise

    def update(self, true_d_theta: float, dt: float,
               rng: np.random.Generator) -> float:
        """Fold one measured rotation increment into the heading estimate.

        Args:
            true_d_theta: the true change in heading this step (rad). The sensor
                measures this, then corrupts it with bias and noise.
            dt: timestep (s), used to apply the per-second bias.
            rng: random generator for reproducible noise.
        """
        measured = true_d_theta + self.bias * dt + rng.normal(0.0, self.noise)
        self.heading = wrap_angle(self.heading + measured)
        return self.heading
