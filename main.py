"""Entry point: run the odometry / pure-pursuit sim and plot the result.

By default it runs the same route twice -- once with wheel-only odometry and
once with IMU-fused odometry -- and shows them side by side so you can see the
fusion cut the drift down.

Usage:
    python main.py                 # wheels-only vs IMU-fused, save assets/demo.png
    python main.py --animate       # also play a live animation of the wheels-only run
    python main.py --noise 0.01    # crank up encoder noise to exaggerate drift
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

from diffdrive import Path
from diffdrive.simulator import run

# A closed loop with straights and tight corners -- the corners are where
# odometry drift shows up most, because every turn slightly mis-measures heading.
WAYPOINTS = [
    (0.0, 0.0),
    (2.0, 0.0),
    (3.0, 1.5),
    (2.0, 3.0),
    (0.0, 3.0),
    (-1.0, 1.5),
    (0.0, 0.0),
]


def _draw_run(ax, result, path: Path, title: str) -> None:
    ax.plot(path.points[:, 0], path.points[:, 1], "k--", lw=1.2,
            label="Reference path")
    ax.plot(result.true_path[:, 0], result.true_path[:, 1], "tab:green",
            lw=2.0, label="True pose")
    ax.plot(result.est_path[:, 0], result.est_path[:, 1], "tab:red",
            lw=2.0, alpha=0.8, label="Odometry estimate")
    ax.scatter(*path.points[0, :2], c="black", zorder=5, label="Start")
    ax.set_aspect("equal")
    ax.set_title(f"{title}\nfinal drift = {result.final_drift*100:.1f} cm, "
                 f"max drift = {result.max_drift*100:.1f} cm")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)


def plot_comparison(wheels, fused, path: Path, save_to: str) -> None:
    """Two panels: wheel-only odometry vs. IMU-fused odometry, same route."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    _draw_run(axes[0], wheels, path, "Wheel-only odometry")
    _draw_run(axes[1], fused, path, "IMU-fused odometry")
    fig.suptitle("Fusing a gyro heading cuts odometry drift", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_to, dpi=130)
    print(f"saved {save_to}")


def animate(result, path: Path):
    from matplotlib.animation import FuncAnimation

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(path.points[:, 0], path.points[:, 1], "k--", lw=1.2)
    true_line, = ax.plot([], [], "tab:green", lw=2.0, label="True")
    est_line, = ax.plot([], [], "tab:red", lw=2.0, alpha=0.8, label="Estimate")
    dot, = ax.plot([], [], "o", c="tab:green", ms=8)

    ax.set_aspect("equal")
    ax.set_xlim(path.points[:, 0].min() - 1, path.points[:, 0].max() + 1)
    ax.set_ylim(path.points[:, 1].min() - 1, path.points[:, 1].max() + 1)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    def frame(i):
        true_line.set_data(result.true_path[:i, 0], result.true_path[:i, 1])
        est_line.set_data(result.est_path[:i, 0], result.est_path[:i, 1])
        dot.set_data(result.true_path[i - 1:i, 0], result.true_path[i - 1:i, 1])
        return true_line, est_line, dot

    # Keep a reference: if the FuncAnimation object is garbage-collected the
    # animation silently never plays (you'd see only the static path).
    anim = FuncAnimation(fig, frame, frames=len(result.true_path),
                         interval=20, blit=True, repeat=False)
    plt.show()
    return anim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--animate", action="store_true",
                        help="play a live animation of the wheels-only run")
    parser.add_argument("--noise", type=float, default=0.002,
                        help="encoder noise std-dev per step in meters")
    parser.add_argument("--out", default="assets/demo.png",
                        help="where to save the comparison plot")
    args = parser.parse_args()

    path = Path(WAYPOINTS)
    wheels = run(path, encoder_noise=args.noise, use_imu=False)
    fused = run(path, encoder_noise=args.noise, use_imu=True)

    print(f"wheel-only odometry : final drift {wheels.final_drift*100:5.1f} cm, "
          f"max {wheels.max_drift*100:.1f} cm")
    print(f"IMU-fused odometry  : final drift {fused.final_drift*100:5.1f} cm, "
          f"max {fused.max_drift*100:.1f} cm")
    reduction = 100 * (1 - fused.final_drift / wheels.final_drift)
    print(f"fusion cut final drift by {reduction:.0f}%")

    plot_comparison(wheels, fused, path, args.out)
    if args.animate:
        animate(wheels, path)


if __name__ == "__main__":
    main()
