# g7_openarm_optitrack

Measures how far the arm TCP poses from forward kinematics (motor angles through
the URDF) are from the poses OptiTrack measures.

Three Motive rigid bodies are used: `base_link` on the base, `openarm_left` and
`openarm_right` on the end effectors. The
[mocap4ros2 OptiTrack driver](https://github.com/OptiTrack/mocap4ros2_optitrack_demos/tree/main/robot_arm_follower_demo/packages_on_ubuntu_companion)
publishes each as a `geometry_msgs/PoseStamped` on `/pose_stamped/<name>`. This
module reads those topics straight over CycloneDDS (a ROS 2 topic `/x` is the DDS
topic `rt/x`), so it runs in the project's Python 3.12 environment without
rclpy, next to `rt/lowstate` from the robot.

## Setup

1. The driver's `mocap_optitrack_driver_params.yaml` lists the three rigid
   bodies under `rigid_bodies:` with the names used in Motive. Start the driver
   and activate it as usual.
2. `[optitrack]` in `config.toml`:

   | key | meaning |
   | --- | --- |
   | `domain_id` | the driver's `ROS_DOMAIN_ID` |
   | `interface` | NIC for that domain; `""` lets CycloneDDS pick one |
   | `topic_prefix` | `pose_stamped` (the driver's topic is `/pose_stamped/<body>`) |
   | `base_body`, `left_body`, `right_body` | Motive rigid-body names |

3. The robot runs as usual (`viewer.py`, `real.py`, ... or Thor plus
   `--remote-hardware`). This tool only listens to `rt/lowstate`; it sends no
   commands. With the hardware on Thor, set `G7_DDS_INTERFACE` here as for the
   other launchers.

Check both streams: the status line shows every stream's rate, for example
`rt/lowstate: 100 Hz | base_link: 90 Hz | openarm_left: 90 Hz | openarm_right: 90 Hz`.

## 1. Static: fit where the rigid bodies sit

A rigid body's frame is wherever it was created in Motive, not on the URDF link.
So first fit the fixed transforms:

- `X`: base_link in the base rigid body's frame
- `Y_left`, `Y_right`: each end-effector rigid body in its TCP frame (`L_tcp`, `R_tcp`)

```bash
uv run scripts/optitrack.py static
```

Move the arms to a pose, let go, and press **space** in the window when the
status turns green (`STILL`: over the last 0.5 s no joint moved more than
0.3 deg and the markers stayed within 1 mm / 0.3 deg RMS of their mean pose).
The capture averages that 0.5 s. **u** removes the last pose, **s** saves, **q** quits.

From the 4th pose on, the fit is redone after every capture and the window
shows each pose's remaining error. Capture 15 to 30 poses spread over the
workspace, and **turn the wrists about different axes**: the fit needs
TCP orientations that differ by tens of degrees. Keep the markers visible to
the cameras.

On quit it writes, in `logs/optitrack/`:

- `<time>-static.csv`: the captured poses (joint angles and raw OptiTrack poses)
- `<time>-static.calib.json`: the calibration, also copied to `calibration.json`
- `<time>-static_static.png`: error per pose and per base_link axis

The remaining error is the forward-kinematics error plus OptiTrack noise.
Both arms share `X` (one base), so an error in one arm's kinematics also tilts
`X` and shows up in the other arm. The fit therefore also reports **each arm
fitted alone**: an arm whose alone error is near zero has clean kinematics,
whatever its shared error says.

## 2. Dynamic: OptiTrack vs FK while moving

```bash
uv run scripts/optitrack.py dynamic
```

Uses `logs/optitrack/calibration.json` (or `--calib`). The window shows the
last 10 s of x, y, z of each TCP in base_link (OptiTrack orange, FK blue) and
the position and orientation error. Move the arms (VR, HoMMI, by hand), then
press **q**. It writes `<time>-dynamic.csv` and the figures
`<time>-dynamic_left.png`, `_right.png` and `_3d.png`.

Samples are resampled at 100 Hz onto the driver's stamps, which already subtract
Motive's latency. `--arrival-time` uses arrival time instead.

## 3. After recording

```bash
uv run scripts/optitrack.py plot                  # newest recording
uv run scripts/optitrack.py plot logs/optitrack/<time>-dynamic.csv --show
uv run scripts/optitrack.py solve                 # refit from the newest static CSV
uv run scripts/optitrack.py solve a-static.csv b-static.csv
```

`plot` fits a calibration on the recording itself when none exists yet.

`--no-live` runs `static` and `dynamic` in the terminal only (in `static`, Enter
captures); it also falls back to that when there is no display.

## Notes

- FK uses pinnzoo, as the WBC does, with the floating base at the identity, so
  odometry never enters the comparison.
- A rigid body Motive loses (position exactly 0) is skipped; samples resume
  when it is tracked again.
- The CSVs keep only raw data (joint angles, OptiTrack world poses), so old
  recordings can be evaluated again with a new calibration or URDF.
