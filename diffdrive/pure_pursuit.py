"""Pure pursuit path-following controller.

Pure pursuit steers the robot toward a "lookahead point" a fixed distance
ahead on the path. The geometry reduces to a single arc connecting the robot
to that point; its curvature sets the turn rate. It is the same controller
family used in LemLib's `follow` / boomerang routines on VEX.
"""

from __future__ import annotations

import numpy as np

from .path import Path
from .util import wrap_angle


class PurePursuit:
    """Pure pursuit controller producing left/right wheel velocities.

    Args:
        path: the reference Path to follow.
        lookahead: lookahead distance (meters). Larger = smoother but cuts
            corners; smaller = tighter tracking but can oscillate.
        cruise_speed: nominal forward speed (m/s).
        track_width: robot wheelbase (meters), to convert (v, omega) to wheels.
        goal_tolerance: stop when within this distance of the final waypoint.
    """

    def __init__(self, path: Path, lookahead: float, cruise_speed: float,
                 track_width: float, goal_tolerance: float = 0.10):
        self.path = path
        self.lookahead = lookahead
        self.cruise_speed = cruise_speed
        self.track_width = track_width
        self.goal_tolerance = goal_tolerance
        self._last_index = 0

    def _lookahead_point(self, position: np.ndarray) -> np.ndarray:
        """First path point at least `lookahead` ahead of the robot."""
        pts = self.path.points
        for i in range(self._last_index, len(pts)):
            if np.hypot(*(pts[i] - position)) >= self.lookahead:
                return pts[i]
        return pts[-1]  # near the end: aim at the goal

    def compute(self, pose: np.ndarray) -> tuple[float, float, bool]:
        """Compute (v_left, v_right, reached_goal) for the believed `pose`.

        Note the controller acts on the *estimated* pose, never the true one --
        so odometry drift feeds straight into steering, just like real life.
        """
        position = pose[:2]
        heading = pose[2]

        # Track progress along the path by only ever searching forward. This is
        # what lets a closed-loop path (start == end) terminate correctly: we
        # stop only once we've actually travelled to the final waypoint, not
        # because we happen to be sitting on top of the start point.
        self._last_index = self.path.closest_index(position, self._last_index)
        near_path_end = self._last_index >= len(self.path.points) - 2
        if near_path_end and np.hypot(*(self.path.goal - position)) <= self.goal_tolerance:
            return 0.0, 0.0, True

        target = self._lookahead_point(position)

        # Transform the lookahead point into the robot's frame.
        dx, dy = target - position
        x_r = np.cos(-heading) * dx - np.sin(-heading) * dy
        y_r = np.sin(-heading) * dx + np.cos(-heading) * dy

        # Pure-pursuit curvature of the connecting arc.
        dist_sq = x_r ** 2 + y_r ** 2
        curvature = 2.0 * y_r / dist_sq if dist_sq > 1e-9 else 0.0

        v = self.cruise_speed
        omega = v * curvature  # turn rate = speed * curvature

        v_left = v - omega * self.track_width / 2.0
        v_right = v + omega * self.track_width / 2.0
        return v_left, v_right, False
