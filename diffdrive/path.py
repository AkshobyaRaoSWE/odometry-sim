"""Reference path: a list of waypoints, densified for smooth tracking."""

from __future__ import annotations

import numpy as np


class Path:
    """A piecewise-linear path through a list of (x, y) waypoints.

    The raw waypoints are resampled to a fine, roughly evenly spaced set of
    points so the pure-pursuit controller can always find a lookahead target.
    """

    def __init__(self, waypoints: list[tuple[float, float]], spacing: float = 0.05):
        self.waypoints = np.asarray(waypoints, dtype=float)
        self.points = self._densify(self.waypoints, spacing)

    @staticmethod
    def _densify(waypoints: np.ndarray, spacing: float) -> np.ndarray:
        """Linearly interpolate between waypoints at the given spacing."""
        dense: list[np.ndarray] = []
        for a, b in zip(waypoints[:-1], waypoints[1:]):
            seg_len = np.hypot(*(b - a))
            n = max(int(seg_len / spacing), 1)
            for i in range(n):
                dense.append(a + (b - a) * (i / n))
        dense.append(waypoints[-1])
        return np.asarray(dense)

    def closest_index(self, position: np.ndarray, start: int = 0) -> int:
        """Index of the path point nearest to `position`, searching from `start`.

        Searching forward from the last index keeps the robot from snapping back
        to an earlier part of a path that loops near itself.
        """
        seg = self.points[start:]
        dists = np.hypot(seg[:, 0] - position[0], seg[:, 1] - position[1])
        return start + int(np.argmin(dists))

    @property
    def goal(self) -> np.ndarray:
        """The final waypoint."""
        return self.points[-1]
