"""Small math helpers shared across the simulation."""

import numpy as np


def wrap_angle(theta: float) -> float:
    """Wrap an angle to the range (-pi, pi]."""
    return (theta + np.pi) % (2.0 * np.pi) - np.pi
