"""Tests for the odometry, kinematics, and pure-pursuit pieces.

Run with:  python -m pytest    (or just: python tests/test_odometry.py)
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diffdrive import DiffDriveRobot, Odometry, Path  # noqa: E402
from diffdrive.simulator import run  # noqa: E402
from diffdrive.util import wrap_angle  # noqa: E402


def test_straight_drive_goes_straight():
    """Equal wheel speeds move the robot forward with no heading change."""
    robot = DiffDriveRobot(track_width=0.3)
    for _ in range(100):
        robot.step(0.5, 0.5, 0.01)
    assert abs(robot.x - 0.5) < 1e-6   # 0.5 m/s for 1 s
    assert abs(robot.y) < 1e-9
    assert abs(robot.theta) < 1e-9


def test_spin_in_place_conserves_position():
    """Opposite wheel speeds rotate the robot without translating it."""
    robot = DiffDriveRobot(track_width=0.3)
    for _ in range(50):
        robot.step(-0.2, 0.2, 0.01)
    assert math.hypot(robot.x, robot.y) < 1e-9
    assert robot.theta != 0.0


def test_perfect_odometry_has_zero_drift():
    """With no encoder noise, the estimate must track truth exactly."""
    path = Path([(0, 0), (2, 0), (2, 2), (0, 2), (0, 0)])
    result = run(path, encoder_noise=0.0)
    assert result.final_drift < 1e-6
    assert result.max_drift < 1e-6


def test_noise_causes_drift():
    """Adding encoder noise must produce a non-zero estimate error."""
    path = Path([(0, 0), (2, 0), (2, 2), (0, 2), (0, 0)])
    result = run(path, encoder_noise=0.005, seed=1)
    assert result.final_drift > 0.0


def test_imu_fusion_reduces_drift():
    """Fusing a gyro heading must beat wheel-only odometry on the same route."""
    path = Path([(0, 0), (2, 0), (3, 1.5), (2, 3), (0, 3), (-1, 1.5), (0, 0)])
    wheels = run(path, encoder_noise=0.002, use_imu=False, seed=0)
    fused = run(path, encoder_noise=0.002, use_imu=True, seed=0)
    assert fused.final_drift < wheels.final_drift


def test_path_densify_is_ordered_and_dense():
    """The densified path keeps endpoints and adds intermediate points."""
    path = Path([(0, 0), (1, 0)], spacing=0.1)
    assert np.allclose(path.points[0], [0, 0])
    assert np.allclose(path.points[-1], [1, 0])
    assert len(path.points) > 5


def test_wrap_angle_range():
    """Angle wrapping keeps values inside (-pi, pi]."""
    for a in (-10.0, -math.pi, 0.0, math.pi, 10.0):
        assert -math.pi - 1e-9 <= wrap_angle(a) <= math.pi + 1e-9


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
