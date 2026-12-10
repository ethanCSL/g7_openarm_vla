# g7_openarm_optitrack

Measures how far the arm TCP poses from forward kinematics (motor angles through
the URDF) are from the poses OptiTrack measures.

Three Motive rigid bodies are used: `base_link` on the base, `openarm_left` and
`openarm_right` on the end effectors. The
[mocap4ros2 OptiTrack driver](https://github.com/OptiTrack/mocap4ros2_optitrack_demos/tree/main/robot_arm_follower_demo/packages_on_ubuntu_companion)
publishes each as a `geometry_msgs/PoseStamped` on `/pose_stamped/<name>`. This
module reads those topics straight over CycloneDDS (a ROS 2 topic `/x` is the DDS
topic `rt/x`), so it runs in the project's Python 3.12 environment without
rclpy, next to `rt/lowstate` from the robot. It only listens: it sends no
commands to the robot.

## Computers and network

```text
Motive PC (cameras, NatNet server)          e.g. 192.168.0.100
   │  NatNet, unicast
   │                               ┌── one wired switch ──┐
Controller PC (x86)                e.g. 192.168.0.101, NIC enx7cc2c65314b0
   ├─ mocap4ros2 driver            ROS 2, ROS_DOMAIN_ID 23 (optitrack.domain_id)
   ├─ a launcher that moves the arms: real.py --remote-hardware (operator console)
   └─ scripts/optitrack.py         reads both DDS domains
   │  DDS domain 0 (dds.domain_id): rt/lowstate, rt/lowcmd
Jetson Thor                        NIC enP2p6s0
   └─ scripts/real_robot.py        Damiao motors, IMU
```

Two DDS domains meet in `scripts/optitrack.py`:

| | robot | OptiTrack |
| --- | --- | --- |
| data | `rt/lowstate` from Thor | `/pose_stamped/<body>` from the driver |
| domain | `[dds] domain_id` (0) | `[optitrack] domain_id` = the driver's `ROS_DOMAIN_ID` (23) |
| network card | `G7_DDS_INTERFACE` (overrides `[dds] interface`) | `[optitrack] interface`; `""` lets CycloneDDS pick |

The driver runs on the controller PC, so the OptiTrack domain needs no network
setting there. Keep the two domain ids different.

### One-time setup

1. **Thor and the controller PC.** Follow
   [Real robot on two computers](../../README.md#real-robot-on-two-computers)
   in the root README: same commit and `uv sync` on both, wired NICs on the same
   switch, firewall, matching `config.toml`.
2. **Motive PC.** Put it on the same switch, a network separate from the one
   the cameras are on. In Motive's streaming settings, enable streaming with
   rigid bodies and set the local interface to the Motive PC's address on that
   switch ([NatNet documentation](https://docs.optitrack.com/developer-tools/natnet-sdk)).
   The up axis does not matter: the tool only uses poses relative to the
   `base_link` rigid body.
3. **Driver, on the controller PC.** Build the three packages of
   `packages_on_ubuntu_companion` (driver, `mocap_msgs`, `tf_repub`) in a colcon
   workspace (here `~/test/mocap_ws`). In
   `mocap_optitrack_driver/config/mocap_optitrack_driver_params.yaml` set:

   ```yaml
   connection_type: "Unicast"
   server_address: "192.168.0.100"   # Motive PC
   local_address: "192.168.0.101"    # this PC's wired address
   rigid_bodies:
     1:
       name: "openarm_left"           # names exactly as in Motive's Assets pane
     2:
       name: "openarm_right"
     3:
       name: "base_link"
   ```

   Rebuild (`colcon build`) after editing it: the launch file reads the copy in
   `install/`.
4. **`[optitrack]` in `config.toml`:**

   | key | meaning |
   | --- | --- |
   | `domain_id` | the driver's `ROS_DOMAIN_ID` |
   | `interface` | NIC for that domain; `""` lets CycloneDDS pick (fine when the driver runs on this PC) |
   | `topic_prefix` | `pose_stamped` (the driver's topic is `/pose_stamped/<body>`) |
   | `base_body`, `left_body`, `right_body` | Motive rigid-body names |

### Every session

1. **Motive PC.** Motive running, all three rigid bodies tracked.
2. **Thor.** `G7_DDS_INTERFACE=enP2p6s0 uv run scripts/real_robot.py`
3. **Controller PC, terminal 1: the driver.** The launch file configures and
   activates the driver itself.

   ```bash
   source /opt/ros/humble/setup.bash
   source ~/test/mocap_ws/install/setup.bash
   export ROS_DOMAIN_ID=23
   ros2 launch mocap_optitrack_driver optitrack2.launch.py
   ```

   Check it from another terminal (same `source` lines and `ROS_DOMAIN_ID`):
   `ros2 lifecycle get /mocap_optitrack_driver_node` prints `active`, and
   `ros2 topic hz /pose_stamped/base_link` shows about 120 Hz.
4. **Controller PC, terminal 2: something that moves the arms** to each pose.
   This tool sends no commands, and once a controller has driven the arms Thor
   holds them at their last target when it stops. The operator console steps
   through the pose list for the static fit
   ([below](#stepping-through-the-pose-list)) and runs VR for `dynamic`:

   ```bash
   NIC=enx7cc2c65314b0  # this PC's wired NIC, from `ip -br addr`
   G7_DDS_INTERFACE=$NIC uv run scripts/real.py --remote-hardware
   ```

5. **Controller PC, terminal 3: this tool**, with the same `G7_DDS_INTERFACE`:

   ```bash
   NIC=enx7cc2c65314b0
   G7_DDS_INTERFACE=$NIC uv run scripts/optitrack.py static --auto
   G7_DDS_INTERFACE=$NIC uv run scripts/optitrack.py dynamic
   ```

   It first prints which domain and NIC each side uses, then a status line with
   every stream's rate:
   `rt/lowstate: 100 Hz | base_link: 90 Hz | openarm_left: 90 Hz | openarm_right: 90 Hz`.

Stop in reverse order: this tool (**q**), the arm launcher, the driver, Thor.

### Controlling it from another computer

The live windows need a display on the controller PC. From a laptop:

- **Remote desktop** (the controller PC runs an NX server): open a terminal in
  the desktop and run the commands above.
- **SSH with X forwarding:** `ssh -X csl@10.100.4.213`, `cd ~/g7_openarm_vla`,
  then the commands above. The window opens on the laptop. It is slower than
  the desktop but enough for these 10 Hz plots.
- **Plain SSH:** add `--no-live`. `static` then captures with Enter in the
  terminal (`u` + Enter removes the last pose, `q` + Enter quits) and `dynamic`
  prints the error once a second until Ctrl+C. The figures are still written;
  copy them to the laptop:
  `scp 'csl@10.100.4.213:g7_openarm_vla/logs/optitrack/*.png' .`

Run the driver and the arm launcher inside `tmux` so they keep running when the
SSH connection drops. Without a display the tool switches to `--no-live` by
itself and says so.

## 1. Static: fit where the rigid bodies sit

A rigid body's frame is wherever it was created in Motive, not on the URDF link.
So first fit the fixed transforms:

- `X`: base_link in the base rigid body's frame
- `Y_left`, `Y_right`: each end-effector rigid body in its TCP frame (`L_tcp`, `R_tcp`)

```bash
G7_DDS_INTERFACE=$NIC uv run scripts/optitrack.py static
```

Bring the arms to a pose, hold them still, and press **space** in the window
when the status turns green (`STILL`: over the last 0.5 s no joint moved more
than 0.3 deg and the markers stayed within 1 mm / 0.3 deg RMS of their mean
pose). With VR, keep the controllers still until the capture is taken. The
capture averages that 0.5 s. **u** removes the last pose, **s** saves,
**q** quits.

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

### Stepping through the pose list

`optitrack_poses.toml` (next to `config.toml`) holds 22 dual-arm joint poses
made for this fit: consecutive TCP orientations differ by 20-45 deg, about
pitch, swing and forearm twist, every TCP stays within 15 cm of its
`initial_pos` position, both arms move on every step and the grippers do not
move. The operator console steps the arms through them, **one command per
step**; `static --auto` captures each pose by itself.

1. Terminal 2: `G7_DDS_INTERFACE=$NIC uv run scripts/real.py --remote-hardware`,
   then at the `g7>` prompt `home`: the arms go to `initial_pos` and the console
   answers `HOLD`.
2. Terminal 3: `G7_DDS_INTERFACE=$NIC uv run scripts/optitrack.py static --auto`.
3. `pose next` in terminal 2. It answers `POSE: moving to pose 1/22, 3 s left`
   and, once the arms have settled, `HOLD (reached pose 1/22 after 3.1 s (worst
   joint L4 0.4 deg off))`. About 1.5 s after the arms stop, terminal 3 prints
   `auto: captured pose #1 (... samples averaged)`.
4. `pose next` again after each capture, until pose 22. Then **q** in the
   OptiTrack window saves the calibration as usual.

| command | does |
| --- | --- |
| `pose next` / `pose prev` | next / previous pose, counted from the last pose reached |
| `pose N` | pose N; `pose 0` is `initial_pos` |
| `hold` | **HOLD now**: the arms stop where they are, also in the middle of a move |
| `status` | `POSE` while moving (`last stop=` shows the progress), else `HOLD` and why |

Each move is the `home` move, a straight line in joint space, at
`lowlevel.pose_max_speed` (config.toml, 0.2 rad/s, at most 0.3) and never
faster; it ends in HOLD and nothing moves again until the next command. A move
also stops in HOLD by itself, and stays there, when the feedback is lost
(`stopped on the way to pose 5/22: feedback lost`), when a joint is more than
6 deg from its reference (a blocked arm: the reference is moved onto the
measured joints so it does not push on), or when the joint angles are not
finite. A pose counts as reached once the arms have settled; a joint more than
3 deg off is reported (`reached pose 5/22 after 2.9 s (worst joint R4 3.2 deg
off, more than 3)`): gravity and friction leave the real elbows a little short,
and `static` records the measured angles anyway. `pose` stops a running WBC first, like
`home`; after `home` or `wbc start`, `pose next` counts from pose 0 again.

`--auto` captures once a joint has moved more than 5 deg from where the last
capture was taken and the status has then stayed `STILL` for 1 s; the pose the
arms are in when it starts is not captured. The keys still work: **space**
captures by hand (that counts as the capture of this pose), **u** removes the
last capture and `--auto` then takes the current pose again once it is still.
Stopping a move with `hold` and waiting also captures that in-between pose; it
is an ordinary static pose (keep it or press **u**). The tool still sends
nothing to the robot.

After editing the poses (every joint inside the lowlevel's limits, see the
file's header), check them. The lowlevel refuses a file with a joint outside
its allowed range; the check also covers self-collision on every straight path
between any two poses and whether `solve` can fit them:

```bash
uv run scripts/check_optitrack_poses.py   # ends with PASS or FAIL and the reasons
```

Try a new pose list in simulation first: `uv run scripts/sim.py`, then the
same `home` / `pose next` commands.

## 2. Dynamic: OptiTrack vs FK while moving

```bash
G7_DDS_INTERFACE=$NIC uv run scripts/optitrack.py dynamic
```

Uses `logs/optitrack/calibration.json` (or `--calib`). The window shows the
last 10 s of x, y, z of each TCP in base_link (OptiTrack orange, FK blue) and
the position and orientation error. Move the arms (VR, HoMMI), then press
**q**. It writes `<time>-dynamic.csv` and the figures
`<time>-dynamic_left.png`, `_right.png` and `_3d.png`. A second Ctrl+C while
the figures are drawn skips them; the CSV is already saved.

Samples are resampled at 100 Hz onto the driver's stamps, which already subtract
Motive's latency. `--arrival-time` uses arrival time instead.

## 3. After recording

These read only files, so they need neither the robot nor the driver:

```bash
uv run scripts/optitrack.py plot                  # newest recording
uv run scripts/optitrack.py plot logs/optitrack/<time>-dynamic.csv --show
uv run scripts/optitrack.py solve                 # refit from the newest static CSV
uv run scripts/optitrack.py solve a-static.csv b-static.csv
```

`plot` fits a calibration on the recording itself when none exists yet.

## Troubleshooting

| Status or message | Cause and fix |
| --- | --- |
| `rt/lowstate: waiting` | Thor is not running, `G7_DDS_INTERFACE` is not set or names the wrong NIC, or `dds.domain_id` differs from Thor's. The root README's [troubleshooting](../../README.md#troubleshooting) applies. |
| `<body>: waiting` | No driver topic: the driver is not running or not `active`, its `ROS_DOMAIN_ID` differs from `optitrack.domain_id`, or the body is missing from its `rigid_bodies:`. Check with `ROS_DOMAIN_ID=23 ros2 topic list`. |
| `<body>: UNTRACKED in Motive` | The driver sends the body, but Motive is not tracking it: all zeros, or its last pose repeated exactly. Check markers, camera view and the asset in Motive. |
| `waiting for synchronised data` | One of the streams above is not live. |
| Stays `MOVING` | The arms or the markers still move: wait, or check the joint and marker numbers it prints. |
| `too little rotation between samples` / `all rotations are about nearly one axis` | Capture more poses with the wrists turned about different axes. |
| `--auto` never captures, status `waiting for a new pose` | No joint has moved 5 deg since the last capture: step to the next pose (`pose next` in the console). |
| `--auto` stays at `new pose, waiting for 1.0 s STILL` | The arms or markers still move, see `MOVING` above. |
| `HOLD (stopped on the way to pose N/22: feedback lost)` | Thor's `rt/lowstate` paused. Check Thor; the arms stay held. `pose next` goes on to that pose. |
| `cannot use .../optitrack_poses.toml: ... outside the allowed range` | The pose file breaks the joint rules; `scripts/check_optitrack_poses.py` lists every joint. |
| `OptiTrack stamps are ... from this clock: using arrival time instead` | The driver runs on a computer whose clock differs from this one. Harmless; synchronise the clocks (chrony) to keep latency compensation. |
| `no plot window (...); continuing in the terminal` | No display: use remote desktop, `ssh -X`, or `--no-live`. |

The driver on a computer other than the one running this tool is not tested.
Set `optitrack.interface` to the NIC that reaches it.

## Notes

- FK uses pinnzoo, as the WBC does, with the floating base at the identity, so
  odometry never enters the comparison.
- Frames of a rigid body Motive does not track (all zeros, or the same pose
  repeated for 100 ms) are skipped; samples resume when it is tracked again.
- The CSVs keep only raw data (joint angles, OptiTrack world poses), so old
  recordings can be evaluated again with a new calibration or URDF.
