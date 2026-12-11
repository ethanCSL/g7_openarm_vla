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
Jetson Thor                        NIC enP3p6s0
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
2. **Thor.** `G7_DDS_INTERFACE=enP3p6s0 uv run scripts/real_robot.py`. With
   `[dds] peers` in `config.toml` (unicast DDS, see the root README) it prints
   `DDS domain 0: enP3p6s0, unicast peers ...`; the controller's launchers print
   the same peers.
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
- **SSH with X forwarding:** `ssh -X user@controller`, `cd ~/g7_openarm_vla`,
  then the commands above. The window opens on the laptop. It is slower than
  the desktop but enough for these 10 Hz plots.
- **Plain SSH:** add `--no-live`. `static` then captures with Enter in the
  terminal (`u` + Enter removes the last pose, `q` + Enter quits) and `dynamic`
  prints the error once a second until Ctrl+C. The figures are still written;
  copy them to the laptop:
  `scp 'user@controller:g7_openarm_vla/logs/optitrack/*.png' .`

Run the driver and the arm launcher inside `tmux` so they keep running when the
SSH connection drops. Without a display the tool switches to `--no-live` by
itself and says so.

## 0. Automatic: `auto` and `dynamic --drive`

Start Motive and, on Thor, the hardware interface. On the controller PC, run
only this. No `real.py` is needed, and the OptiTrack driver is started if no
rigid body is heard:

```bash
G7_DDS_INTERFACE=enx7cc2c65314b0 uv run scripts/optitrack.py auto
```

It prints the plan and waits for Enter, then:

1. **Checks** Thor's `rt/lowstate`, every rigid body, and that no other
   controller sends `rt/lowcmd` (stop `real.py` first). Then it starts its own
   controller, as `real.py --remote-hardware` would: lowlevel, MuJoCo view and
   odom.
2. **Calibration poses** (`optitrack_poses.toml`, about 8 min). The arms go to
   `initial_pos`, then to every pose in the lowlevel's POSE mode. At each pose
   the tool waits until the arms and markers are STILL for 1 s, then averages
   0.5 s.
   - A pose whose markers are not tracked for 5 s, or that is not still within
     12 s, is skipped and listed.
   - A move stopped by lost feedback is retried once `rt/lowstate` is back.
   - A blocked joint stops the whole run.
   - The base marker moving more than 3 mm stops the run.
3. **Fit**: X, Y and the J2-J6 zero offsets. An arm keeps its offsets only if
   they cut its held-out error (leave one pose out) by 10% or more compared
   with every offset but its own. The shared base transform carries one arm's
   error into the other, so the other arm's offsets are kept in that
   comparison. An offset of at least 1 deg and 3 sigma (Jacobian or jackknife,
   whichever is larger) is listed as a **correction**.
4. **Check run** (`optitrack_check_poses.toml`, about 3 min, none of these
   poses used in the fit). The arms move through them while every sample is
   recorded. The live window shows the error with the corrections (red) and
   without them (grey, dashed), the running RMS of both, and the corrections.
   Then the arms go home.
5. **Report**, in the terminal and in `logs/optitrack/<time>-auto-report.txt`
   (and `.json`):
   - what to correct, joint by joint
   - the held-out errors with and without the offsets
   - the check run's errors before and after
   - skipped poses, stream stalls and untracked bodies
   - joints that settle off their pose (gravity)

   Figures: `_offsets.png`, `_poses.png`, `_check.png`.

While the arms move, type these in the terminal:
- `p` + Enter pauses (HOLD).
- `c` + Enter continues.
- `q` + Enter or Ctrl+C stops; the arms HOLD where they are.

**Stay at the emergency stop.** The poses use the joints up to 5 deg from
their limits, and the model has no table and no cables.

The calibration, with the corrections and the path of the one without them,
becomes `logs/optitrack/calibration.json`. Afterwards:

```bash
# the check run again, live: the arms move by themselves
G7_DDS_INTERFACE=enx7cc2c65314b0 uv run scripts/optitrack.py dynamic --drive
# or move them yourself (VR, real.py): the same window, with and without corrections
G7_DDS_INTERFACE=enx7cc2c65314b0 uv run scripts/optitrack.py dynamic
```

To correct a joint in the hardware, use the report's line for it. It names
`[hardware] <arm>_arm_offset[i]` in Thor's `config.toml`, its value now, and
the new value. The hardware reports `q = direction * (raw + offset)`
(damiao_can `Motor::get_position`, then `hardware_node`), so a correction of
`d` is `offset += <arm>_arm_direction[i] * d`, in rad. After the change,
restart `real_robot.py` and run `auto` again: the joint should come out below
0.5 deg.

The report's "where the motors stopped" lines are something else: how far
each motor stopped from the commanded pose (gravity, friction, a weak joint
near a straight elbow). The fit uses the measured angles, so nothing needs
changing for them. A run that stops early (the report starts with `STOPPED:`)
has no fit and no corrections.

**Try it in simulation first.** With nothing else running on the controller,
`--sim` runs the whole pipeline in MuJoCo, with OptiTrack made up from the
simulated joints and known offsets: left J4 -6 deg, left J5 +2.5 deg, left J2
+1.5 deg, right none. The report should find them.

```bash
G7_DDS_INTERFACE=lo uv run scripts/optitrack.py auto --sim
```

The pose lists come from `scripts/make_optitrack_poses.py`
(`--kind check` for the check list). Check them with
`scripts/check_optitrack_poses.py <file>` after any edit.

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

`optitrack_poses.toml` (next to `config.toml`) holds 50 dual-arm joint poses
made for fitting the joint zero offsets too ([section 4](#4-joint-zero-offsets)):
every joint moves widely (J1 -64..115 deg, J2 -1..124 with 18 poses of raised
arms, J3 -24..53, J4 -128..-11, J5 and J7 about +-83, J6 about +-38), every
joint stays 5 deg or more inside its lowlevel limit (J4 within [-135, -10], J6
within +-39.7; `g7_openarm_lowlevel/poses.py`), any two poses turn each TCP by
more than 10 deg about several axes, and the grippers do not move. The right
arm mirrors the left except J3: the lowlevel limits J3 to [-29.8, 59.6] deg on
both arms, so a mirrored J3 could only cover +-24.8 deg. The order keeps
consecutive poses close; the joint moves are still large (up to about 100 deg),
so a step takes up to 9 s. `optitrack_check_poses.toml` holds 16 more poses,
none near a calibration pose, for the check run of `auto` and `dynamic --drive`
([section 0](#0-automatic-auto-and-dynamic---drive)). `scripts/make_optitrack_poses.py` made the
list (its docstring says how); the earlier wrist-only list (22 poses near
`initial_pos`, J1-J4 hardly moving) is kept as `optitrack_poses_narrow.toml`.
The operator console steps the arms through them, **one command per step**;
`static --auto` captures each pose by itself.

1. Terminal 2: `G7_DDS_INTERFACE=$NIC uv run scripts/real.py --remote-hardware`,
   then at the `g7>` prompt `home`: the arms go to `initial_pos` and the console
   answers `HOLD`.
2. Terminal 3: `G7_DDS_INTERFACE=$NIC uv run scripts/optitrack.py static --auto`.
3. `pose next` in terminal 2. It answers `POSE: moving to pose 1/28, 3 s left`
   and, once the arms have settled, `HOLD (reached pose 1/28 after 3.1 s (worst
   joint L4 0.4 deg off))`. About 1.5 s after the arms stop, terminal 3 prints
   `auto: captured pose #1 (... samples averaged)`.
4. `pose next` again after each capture, until pose 28. Then **q** in the
   OptiTrack window saves the calibration as usual. Make sure every pose is
   captured, the raised-arm ones (`arms raised` in the file) above all: they
   are the poses the earlier recordings lack.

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
(`stopped on the way to pose 5/28: feedback lost`), when a joint is more than
6 deg from its reference (a blocked arm: the reference is moved onto the
measured joints so it does not push on), or when the joint angles are not
finite. A pose counts as reached once the arms have settled; a joint more than
3 deg off is reported (`reached pose 5/28 after 2.9 s (worst joint R4 3.2 deg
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
its allowed range; the check also covers the 15 deg margin to every limit, the
range each joint covers, the rotation between any two poses, self-collision at
every pose and on every straight path between any two poses and `initial_pos`,
and whether `solve` (with the wide list: `solve --joint-offsets`) can fit them:

```bash
uv run scripts/check_optitrack_poses.py   # ends with PASS or FAIL and the reasons
uv run scripts/check_optitrack_poses.py optitrack_poses_narrow.toml   # narrow rules
```

The MuJoCo model has no table. The check lists, as `LOOK`, poses whose hands go
lower than the narrow list's, or further forward below `initial_pos` TCP height
\+ 5 cm; the current list has none, but the table must still be checked by eye.
Neither does it know where the OptiTrack cameras are: a pose whose markers turn
away from them is not captured (the status stays `MOVING` or a body shows
`UNTRACKED`).

Try a new pose list in simulation first. On the controller PC, keep the
simulation's DDS on the loopback interface:

```bash
G7_DDS_INTERFACE=lo uv run scripts/sim.py   # then home, pose next, ... at g7>
```

and watch each pose and each move in the viewer: arms clear of each other, of
the body, and of where the table stands in the lab (the simulation shows no table).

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
uv run scripts/optitrack.py solve --joint-offsets x-static.csv   # section 4
```

`plot` fits a calibration on the recording itself when none exists yet.
`solve` writes `<first CSV>.calib.json` and copies it to `calibration.json`
unless `--no-default`; `--out` names the file; `--plot-dir DIR` writes the
figures there instead of next to the CSVs, `--no-plots` skips them.

Every evaluation (`plot`, `dynamic`, the end of `solve`) checks the joint range:
it prints how many samples lie outside the range of joint angles the
calibration was fitted on (by more than 1 deg) and warns, since the error there
is an extrapolation. Calibrations written before this check existed take that
range from their `sources` recordings, if those are still there.

## 4. Joint zero offsets

The fit can also estimate a zero offset per joint and arm:

```bash
uv run scripts/optitrack.py solve --joint-offsets logs/optitrack/<time>-static.csv --no-default
```

Model and sign: `M = X F(q_measured + d) Y`. The kinematics is evaluated at
the recorded angle plus the offset, so `d = +2 deg` means the joint really sits
2 deg further in its positive direction than the motor reports, and adding `d`
to the reported angle corrects it. `calibration.json` states the same in
`joint_offsets_convention`.

Which joints: J2-J6 by default (`--offset-joints` to change). `X` is one
transform shared by both arms, `Y` one per arm, and that decides what is
visible. J7 turns about an axis fixed in the TCP frame, exactly like a change
of `Y`, so it can never be told apart. Both J1 axes lie on one line (base_link y
through the shoulders), so the same J1 offset on both arms equals turning `X`
about that line; only a left-right difference would be visible, and it is not
fitted. Offsets that are not fitted are written as 0.

What it prints, besides the usual residuals:

- each offset with its standard deviation (Gauss-Newton, from the Jacobian at
  the solution; it takes the samples as independent), the condition number of
  the whole fit and of the offsets once `X` and `Y` are fitted, and per offset
  the share of its effect on the markers that `X` and `Y` cannot imitate
- `WARNING` lines when a joint varies less than 30 deg in the samples, an
  offset's standard deviation exceeds 0.5 deg, an offset sits at its +-15 deg
  bound, or the offsets are ill-conditioned (condition number > 30)
- a validation on held-out samples, with and without the offsets: leave one
  pose out for a static CSV (a still stretch, or a 10 s block of a moving
  recording, is held out whole), plus the jackknife spread of the offsets over
  those folds, which does not assume independent samples

`--still-from x-dynamic.csv` (repeatable) adds the samples of a recording where
both arms were still, by the same test `static` uses before a capture (0.5 s
window: joints within 0.3 deg, markers within 1 mm / 0.3 deg RMS). Stretches of
nearby still samples are one group in the validation. A dynamic recording
usually holds only a handful of distinct still poses; then the offsets trade
off against each other and the validation shows it.

`calibration.json` gains `joint_offsets_deg` (7 per arm), `joint_offsets_std_deg`,
`joint_offsets_estimated`, `joint_offsets_fit` (conditioning, warnings),
`joint_range_deg` (the joint range of the fitted samples) and `validation`.
Older files without them still load, with offsets 0. `dynamic`, `plot` and the
evaluation after `solve` apply the offsets of the calibration they use.

This only estimates. It changes nothing on the robot: the motor zeros, Thor's
bus offsets and `config.toml` stay as they are. An offset also absorbs what the
model lacks that looks like one (link lengths, gravity bending the arm, gear
backlash), so compare offsets from different pose sets before trusting one.

## Troubleshooting

| Status or message | Cause and fix |
| --- | --- |
| `rt/lowstate: waiting` | Thor is not running, `G7_DDS_INTERFACE` is not set or names the wrong NIC, `dds.domain_id` differs from Thor's, or the two computers' `[dds] peers` differ (one unicast, one multicast). The root README's [troubleshooting](../../README.md#troubleshooting) applies. |
| `<body>: waiting` | No driver topic: the driver is not running or not `active`, its `ROS_DOMAIN_ID` differs from `optitrack.domain_id`, or the body is missing from its `rigid_bodies:`. Check with `ROS_DOMAIN_ID=23 ros2 topic list`. |
| `<body>: UNTRACKED in Motive` | The driver sends the body, but Motive is not tracking it: all zeros, or its last pose repeated exactly. Check markers, camera view and the asset in Motive. |
| `waiting for synchronised data` | One of the streams above is not live. |
| Stays `MOVING` | The arms or the markers still move: wait, or check the joint and marker numbers it prints. |
| `too little rotation between samples` / `all rotations are about nearly one axis` | Capture more poses with the wrists turned about different axes. |
| `--auto` never captures, status `waiting for a new pose` | No joint has moved 5 deg since the last capture: step to the next pose (`pose next` in the console). |
| `--auto` stays at `new pose, waiting for 1.0 s STILL` | The arms or markers still move, see `MOVING` above. |
| `HOLD (stopped on the way to pose N/28: feedback lost)` | Thor's `rt/lowstate` paused. Check Thor; the arms stay held. `pose next` goes on to that pose. If it happens a few minutes after a start while Thor still publishes, multicast is being dropped: use `[dds] peers` on both computers and check with `scripts/dds_link_check.py`. |
| `WARNING [arm] ...% of the samples are outside the calibrated joint range` | The calibration was fitted on poses that do not reach these angles, so its error there is extrapolated. Capture a static over the wide pose list. |
| `WARNING ... varies only ... deg in the samples` / `offsets are ill-conditioned` | The samples cannot separate the joint offsets: use the wide pose list. |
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
