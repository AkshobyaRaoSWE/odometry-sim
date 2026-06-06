# Odometry & Pure Pursuit Simulator

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white)
![Tests](https://img.shields.io/badge/tests-7%20passing-brightgreen?style=for-the-badge)

A from-scratch Python simulation of how a two-wheeled robot estimates where it is
(**wheel odometry**), follows a path (**pure pursuit**), drifts away from the
truth because of sensor noise, and then recovers most of that accuracy by
**fusing an IMU heading** the way a real robot does.

I'm the lead programmer for VEX team 2360C "Clockwork," where I write this same
motion-control stack in C++ (PROS / LemLib) and fuse the V5 Inertial Sensor for
heading. I rebuilt the core of it in Python to understand the math underneath the
library, not just the API calls.

![demo](assets/demo.png)

> Same route, same noise. **Left (wheel-only):** heading is inferred from the
> difference of the two encoders, so errors compound and the true robot (green)
> wanders ~60 cm off the path it thinks it is following (red). **Right
> (IMU-fused):** heading comes from a simulated gyro instead, and final drift
> drops to ~10 cm. The animation below shows the wheel-only case drifting live:

![animation](assets/demo.gif)

## Tech stack

- **Python 3** core
- **NumPy** for the kinematics and vector math
- **Matplotlib** for static plots and the live animation

## Features

- Ground-truth differential-drive robot with exact arc integration
- Dead-reckoning odometry estimator fed by simulated wheel encoders
- Tunable Gaussian encoder noise to watch drift accumulate
- **Simulated heading gyro (IMU) with noise + bias, and sensor fusion** that
  uses gyro heading for orientation and encoders for distance
- Side-by-side comparison reporting how much fusion cuts the drift
- Pure pursuit path follower with adjustable lookahead distance
- Optional live Matplotlib animation
- Unit tests pinning the kinematics, odometry, and fusion behavior

## How it works

**Differential-drive kinematics.** From the two wheel-distance deltas `dL` and
`dR` and the track width `L`, each step advances by

```
d_center = (dL + dR) / 2          # distance the body moved
d_theta  = (dR - dL) / L          # how much it rotated
x += d_center * cos(theta + d_theta/2)
y += d_center * sin(theta + d_theta/2)
```

The ground-truth robot and the odometry estimator use the *same* equations. The
only difference is their inputs: the estimator gets encoder readings with noise
added, so its pose slowly diverges from the truth.

**Why heading is the problem.** A small error in `d_theta` rotates every move
that follows it, so heading error is what dominates long-run drift. That's the
key insight the simulator is built to show.

**The fix: sensor fusion.** A gyro measures rotation *rate* directly instead of
differencing two noisy encoders, so its heading drifts far more slowly. In fused
mode the estimator takes **distance from the encoders** and **heading from the
gyro**, which is exactly what a VEX inertial sensor buys you. Here it cuts final
drift by ~84%.

**Pure pursuit.** The controller looks one "lookahead" distance ahead on the
path, then follows the circular arc connecting the robot to that point; the arc's
curvature sets the turn rate. Crucially it steers on the *estimated* pose, never
the true one, so odometry error feeds straight into the robot's real path.

## What I learned

- Why odometry drift is unavoidable with encoders alone, and why it grows fastest
  through turns (a small heading error rotates everything after it).
- Why fusing a gyro for heading is the single highest-leverage fix, and roughly
  how much it helps (here ~84% less final drift).
- That pure pursuit's lookahead is a direct smoothness-vs-accuracy tradeoff: too
  large cuts corners, too small oscillates.
- Translating control math I'd only used through LemLib into code I wrote line by
  line made the library stop being a black box.

## How to run

```bash
pip install -r requirements.txt

python main.py                 # wheels-only vs IMU-fused comparison -> assets/demo.png
python main.py --animate       # play the wheels-only run live
python main.py --noise 0.01    # crank up encoder noise to exaggerate drift

python -m pytest               # or: python tests/test_odometry.py
```

## How it could be improved

- Replace the "use gyro heading directly" fusion with a proper complementary or
  Kalman filter that weights both sources.
- Model wheel slip and uneven friction, not just Gaussian encoder noise.
- Add a vision/landmark correction to remove the slow residual drift entirely.
