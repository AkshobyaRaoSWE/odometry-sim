"""Ties the pieces together and runs the closed loop.

Each timestep:
  1. The controller picks wheel speeds from the *estimated* pose.
  2. The true robot moves and reports true encoder deltas.
  3. Gaussian noise is added to those deltas (the sensor isn't perfect).
  4. The odometry estimator integrates the noisy deltas -- optionally fusing an
     IMU heading instead of the wheel-derived one.

Recording true vs. estimated pose over the run shows the drift accumulate, and
running it with and without the IMU shows fusion cutting that drift down.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .imu import HeadingGyro
from .odometry import Odometry
from .path import Path
from .pure_pursuit import PurePursuit
from .robot import DiffDriveRobot


@dataclass
class SimResult:
    true_path: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    est_path: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    used_imu: bool = False

    @property
    def final_drift(self) -> float:
        """Distance between true and estimated position at the end (meters)."""
        return float(np.hypot(*(self.true_path[-1, :2] - self.est_path[-1, :2])))

    @property
    def max_drift(self) -> float:
        """Worst true-vs-estimated position gap over the whole run (meters)."""
        gaps = np.hypot(self.true_path[:, 0] - self.est_path[:, 0],
                        self.true_path[:, 1] - self.est_path[:, 1])
        return float(gaps.max())


def run(
    path: Path,
    *,
    track_width: float = 0.30,
    lookahead: float = 0.40,
    cruise_speed: float = 0.6,
    dt: float = 0.02,
    max_time: float = 60.0,
    encoder_noise: float = 0.002,
    use_imu: bool = False,
    seed: int = 0,
) -> SimResult:
    """Run the closed-loop simulation and return the recorded trajectories.

    Args:
        encoder_noise: std-dev of Gaussian noise added to each wheel-distance
            measurement per step (meters). Set 0.0 for perfect odometry.
        use_imu: if True, fuse a simulated gyro heading into the odometry instead
            of deriving heading from the wheels.
        seed: RNG seed so runs are reproducible.
    """
    rng = np.random.default_rng(seed)

    start = path.points[0]
    heading0 = np.arctan2(*(path.points[1] - path.points[0])[::-1])

    robot = DiffDriveRobot(track_width, start[0], start[1], heading0)
    odom = Odometry(track_width, start[0], start[1], heading0)
    controller = PurePursuit(path, lookahead, cruise_speed, track_width)
    gyro = HeadingGyro(heading0) if use_imu else None

    true_hist, est_hist = [robot.pose.copy()], [odom.pose.copy()]

    steps = int(max_time / dt)
    for _ in range(steps):
        v_left, v_right, reached = controller.compute(odom.pose)
        if reached:
            break

        # True motion. d_left/d_right here are the *true* wheel distances.
        d_left, d_right = robot.step(v_left, v_right, dt)

        # The IMU sees the true rotation this step (then corrupts it with its
        # own noise/bias); the encoders see the true distance plus white noise.
        heading = None
        if gyro is not None:
            true_d_theta = (d_right - d_left) / track_width
            heading = gyro.update(true_d_theta, dt, rng)

        d_left += rng.normal(0.0, encoder_noise)
        d_right += rng.normal(0.0, encoder_noise)
        odom.update(d_left, d_right, heading=heading)

        true_hist.append(robot.pose.copy())
        est_hist.append(odom.pose.copy())

    return SimResult(np.asarray(true_hist), np.asarray(est_hist), used_imu=use_imu)
