# g7_openarm_vla

Joint/motor ordering contract: see [`JOINT_LAYOUT.md`](JOINT_LAYOUT.md).
Pre-deployment checks: see [`DEPLOYMENT_VALIDATION.md`](DEPLOYMENT_VALIDATION.md).

```bash
git clone --recurse-submodules https://github.com/umeow0716/g7_openarm_vla.git
cd g7_openarm_vla
```

```bash
uv sync --all-packages

# If unitree_sdk2py install failed, To setup cyclonedds as unitree_sdk2py README.md (https://github.com/unitreerobotics/unitree_sdk2_python)
# CYCLONEDDS_HOME=~/cyclonedds/install uv sync --all-packages

uv run scripts/sim.py
```


## Robot DDS configuration

[`network.yaml`](network.yaml) names the network card that each computer uses
for the robot's network. The same file goes on every computer: a program takes
the first card of the list that exists on its own computer, so nothing has to be
typed in front of a command. Add a line for another computer, with the name that
`ip -br addr` shows. A computer with none of these cards uses `lo`, i.e. only
itself. Programs that need the robot's network then stop and say so.

`G7_DDS_INTERFACE=<card>` in front of a command still wins over the file, for one
run. The simulations (`sim.py`, `sim_vr.py`, `sim_hommi.py`, `joint_sweep.py run
--sim`) always start on `lo`, so that a simulated robot never sends commands to
the real one. For another program that should talk to a simulation on a computer
of the list, put `G7_DDS_INTERFACE=lo` in front.

The domain is `0`. Change it with `[dds] domain_id` in `config.toml`, the same on
both computers, and restart both launchers. The topic names are in
[config.py](modules/g7_openarm_config/src/g7_openarm_config/config.py).
OptiTrack's external ROS domain is configured separately under `[optitrack]`.

`[dds] peers` makes the robot domain unicast. Otherwise unitree_sdk2py leaves
CycloneDDS multicast on. Discovery then goes to 239.255.0.1, and so does the
data of a topic that several processes read (`rt/lowstate` on the controller).
A switch with IGMP snooping but no querier, or a USB NIC's multicast filter, can
drop that a few minutes after a start while `ping` still works.

List every computer's robot-LAN address in `peers`, this computer's included.
DDS then uses no multicast at all (`g7_openarm_utils/dds.py`). Every computer
must list the same peers: a unicast-only computer and a multicast one do not
find each other.

- `G7_DDS_PEERS="a,b"` overrides the list for one run.
- `G7_DDS_PEERS=none` goes back to multicast.
- The peers are ignored on `lo` (simulation).

Every launcher prints the mode it uses, e.g.
`DDS domain 0: enx7cc2c65314b0, unicast peers 192.168.0.101, 192.168.0.102 (no multicast)`.

## Operator console

Start `uv run scripts/sim.py` for MuJoCo or `uv run scripts/real.py` for the
robot. The controller holds the measured startup pose. At the `g7>` prompt:

```text
status
home
status
wbc start
status
hold
source vr
status
wbc start
quit
```

`home` moves the enabled arms to `general.initial_pos` and opens the grippers
to `general.initial_gripper`. Wait for `status` to report `HOLD` with
`default pose reached` to finish homing. `hold` (also `wbc stop`) can interrupt
homing or tracking. `wbc start` follows the selected source's end-effector
targets and reports `WAITING` until fresh commands reach lowlevel.

`help` lists available sources. `source mujoco` uses the draggable targets;
`source vr` waits for the Quest; `source hommi` loads the model and cameras
(or the simulation inputs); `source policy` connects to a GR00T server (see
[Learned policy](#learned-policy-gr00t)). Every source change enters hold. Check `status`
for readiness or the cause of a loading failure, then use `wbc start`.
HoMMI requires both arms and a local hardware interface for real deployment.
VR and HoMMI launchers preselect their respective sources. In base-only mode
choose `vr` or `keyboard`. During keyboard tracking, `drive w`, `s`, `a`, `d`,
`q`, or `e` (each prefixed with `drive`) sends one 0.6-second pulse.
`drive KEYS SHARE`, e.g. `drive wq 0.5`, says which keys are held at a share
0 to 1 of the full joystick; it expires after 0.3 s, so whoever holds the keys
repeats it. `drive -` lets go. The 底盤 tab of
[the browser page](#operator-console-1) types these lines while keys are held.
When the arms are enabled together with the base, `keyboard` holds the hands
where they are relative to the base while it drives.

If WBC stops sending commands for `[lowlevel].wbclowcmd_timeout` (default
50 ms), lowlevel ramps the base down to zero speed within
`[lowlevel].base_max_acceleration` and `base_max_jerk`, decelerates the arms and
retains the last head and gripper position targets. If the next command comes within
`[lowlevel].wbclowcmd_give_up` (default 0.5 s) the arms go on from where they
stopped, and `lowlevel.log` says how long the gap was. After that they hold: `status`
reports the stop reason, and `wbc start` resumes. Loss of lowstate still suspends motor commands so
the robot's hardware watchdog takes over. Each console run prints its log
directory at startup.

Pass `--auto` to a control launcher to use its previous startup and input
behavior, including the HoMMI monitor prompts or continuous keyboard drive.
The WBC timeout applies in automatic mode too; fresh commands resume tracking.
The standalone hardware and view-only launchers keep their existing interfaces.

## Real robot on two computers

The robot computer (Jetson Thor) runs only the hardware interface: the Damiao CAN
motors and the Xsens IMU. The controller computer (x86) runs everything else:
lowlevel, state estimator, WBC, MuJoCo viewer, monitor and VR. They talk over DDS
through an Ethernet cable or a switch. `real_hommi.py` (cameras) still runs on one
computer.

Without `--remote-hardware` every launcher still runs the whole stack on one
computer, as before.

### One-time setup

1. **Same code on both.** Check out the same commit on both computers and run
   `uv sync`.
2. **Wired network.** Connect both computers with a cable or through a switch,
   not Wi-Fi. Find each computer's wired NIC and its IPv4 address with
   `ip -br addr` (on the G7's Thor it is `enP3p6s0`). If the switch hands out
   addresses (DHCP), keep them. Otherwise give each NIC a static address in the
   same subnet:

   ```bash
   NIC=enP3p6s0  # this computer's wired NIC, from `ip -br addr`
   sudo nmcli con add type ethernet ifname "$NIC" con-name g7-link \
     ipv4.method manual ipv4.addresses 192.168.50.10/24 ipv4.never-default yes \
     ipv6.method disabled connection.autoconnect-priority 10
   sudo nmcli con up g7-link
   ```

   Use `192.168.50.10/24` on Thor and `192.168.50.20/24` on the controller
   computer. `never-default` keeps Wi-Fi as the route to the internet. Do not
   do this on a NIC that already gets its address from DHCP: `g7-link` would
   replace that connection. Check with `ping` in both directions.
3. **Firewall.** If `systemctl is-active ufw` prints `active`, allow the wired
   NIC on that computer: `sudo ufw allow in on "$NIC"`.
4. **Network cards.** Write each computer's wired NIC into
   [`network.yaml`](network.yaml), the same file on both computers.
5. **Cameras.** Write into [`cameras.yaml`](cameras.yaml) which computer they are plugged
   into, and choose on the console's page, by their pictures, which one is where; that is kept in
   `cameras.local.yaml` there, not in git. On Thor they are read, packed and stored by
   `uv run scripts/task_monitor.py cameras`, which the console's page starts over ssh; see
   [the console's README](modules/g7_openarm_monitor/README.md#相機接在-thor-上).
6. **Matching config.** The effective robot DDS domain and the `config.toml`
   values for `general.control_mode` and `general.head_enabled` must match on both computers; the
   controllers refuse to start when the hardware drives other joint groups.
   `G7_CONTROL_MODE` stands in for `general.control_mode` for one run, e.g.
   `G7_CONTROL_MODE=base-only` on both computers to drive the base alone;
   `real_robot.py --base-only` is the same on Thor.
   Pick a `domain_id` that no other robot or ROS 2 machine on the network uses.
7. **Unicast DDS.** Put both computers' wired addresses in `[dds] peers` of
   `config.toml` on both computers, e.g.
   `peers = ["192.168.0.101", "192.168.0.102"]` for the controller and Thor (see
   [Robot DDS configuration](#robot-dds-configuration)). Keep the addresses
   fixed with a DHCP reservation on the router or the static addresses above. If
   an address changes, the two computers no longer find each other.

### Run

Each computer finds its network card in [`network.yaml`](#robot-dds-configuration).

1. **Thor first.** The console's page can start it over ssh (`[robot] ssh` in `console.toml`),
   or type it there. It asks for sudo to set up the CAN interfaces.

   ```bash
   uv run scripts/real_robot.py
   ```

   It prints `DDS domain 0: enP3p6s0, unicast peers ...` (with `[dds] peers`),
   `hardware: driving [...] at 100 Hz, DDS domain ... on 'enP3p6s0'`,
   then a link line every 5 s that stays `rt/lowcmd waiting` until a controller
   sends commands. With the base enabled it first checks the IMU and prints
   `[imu] ... -> PASS`.

   To drive only the base, stop it and start it with `--base-only`. The arms'
   motors are then left alone and hold their last target.

2. **Controller, view only.** The first time, start the viewer: it applies no
   commands, so you can check the state safely.

   ```bash
   uv run scripts/viewer.py --remote-hardware
   ```

   It prints `waiting for the hardware (rt/lowstate) ...` until Thor answers, then
   `hardware found: driving [...]`. The MuJoCo robot should match the real one
   and the monitor should show `rt/lowstate` near 100 Hz.

   To check the link over a longer time, run the link check. It only listens to
   `rt/lowstate`, prints the rate every second and ends with `PASS` when no
   message gap exceeded 50 ms. For every gap it says whether messages were lost
   on the way (hardware ticks skipped) or the hardware itself paused.

   ```bash
   uv run scripts/dds_link_check.py --minutes 10
   ```

3. **Controller, commanding.** With the robot supported, run a controller
   launcher with the same flag: `real.py`, `real_vr.py`, `real_base.py` or
   `control_base.py`.

   ```bash
   uv run scripts/real_vr.py --remote-hardware
   ```

   Lowlevel sends hold commands at startup. Enter `status` to check source readiness
   and `wbc start` when ready to track. Thor prints `rt/lowcmd waiting -> active`, and its 5 s line shows
   `rate` near 100 Hz.

4. **Stop the controller first, then Thor.** When the controller stops or the
   link drops, Thor prints `active -> hold` within 50 ms: the wheels stop and
   the arm joints hold their last target. It resumes (`hold -> active`) when a
   controller sends commands close to the measured pose again. Ctrl+C on Thor
   stops the wheels but leaves the motors enabled and holding, so the arms do
   not drop; support the arms before powering the motors off.

`scripts/real_robot.py --local` runs the hardware interface alone with DDS on
`lo`. See `modules/g7_openarm_hardware/README.md` for the link-loss behaviour,
the IMU check and `g7-imu-probe`.

### Troubleshooting

| Message | Cause and fix |
| --- | --- |
| `channel factory init error` when a launcher starts | DDS could not start on this computer. Check that this computer's NIC in `network.yaml` has an IPv4 address (`ip -br addr`), and that `G7_DDS_INTERFACE`, if set, names an existing NIC exactly (case-sensitive). If `/tmp/cdds.LOG` belongs to another user (`ls -l /tmp/cdds.LOG`), remove it with `sudo rm /tmp/cdds.LOG`. |
| `DDS is bound to 'lo', which the other computer cannot reach` | This computer has none of the NICs in `network.yaml`: the USB adapter is unplugged, or its name is missing there. The message says which. |
| Controller keeps printing `waiting for the hardware` | Thor is not running, or the computers cannot reach each other: check `ping`, the firewall, the NIC names and that `dds.domain_id` matches. |
| `waiting for the hardware` although `ping` works | One computer runs unicast DDS and the other multicast, or `[dds] peers` lists a wrong or changed address. Both launchers must print the same `unicast peers` line; `G7_DDS_PEERS=none` on both goes back to multicast. |
| `rt/lowstate stopped` a few minutes after a start, `ping` fine, Thor still publishing | Multicast is being dropped (IGMP snooping without a querier, or the NIC). Set `[dds] peers` on both computers; `scripts/dds_link_check.py` shows the gaps. |
| `the hardware drives [...] but this computer's config.toml expects [...]` | `general.control_mode`, `G7_CONTROL_MODE` or `general.head_enabled` differ between the computers. |
| Thor repeats `not applying rt/lowcmd, ... rad from its measured position` | The controller's arm targets are far from the real arms. Restart the controller launcher. |
| Thor prints `IMU delivery check failed` and exits | Lower the IMU adapter's USB latency timer; see `modules/g7_openarm_hardware/README.md`. |

To test DDS on its own, run this on the computer that fails; it prints `DDS OK`
when the NIC works:

```bash
uv run python -c "from g7_openarm_config import dds_config; from g7_openarm_utils.unitree import ChannelFactoryInitialize; print(dds_config); ChannelFactoryInitialize(dds_config.domain_id, dds_config.interface); print('DDS OK')"
```


## OptiTrack ground truth

`scripts/optitrack.py` compares the arm TCPs from forward kinematics with OptiTrack.
It reads the mocap4ros2 driver's `/pose_stamped/<body>` topics directly (no rclpy) next
to `rt/lowstate`, and only listens. Rigid bodies and the driver's `ROS_DOMAIN_ID` are in
`[optitrack]` of `config.toml`.

It runs on the controller computer, together with the OptiTrack driver. Thor runs
the hardware as in [Real robot on two computers](#real-robot-on-two-computers), and
the Motive PC streams to the controller computer over the same switch:

```bash
# Thor
uv run scripts/real_robot.py

# controller computer, terminal 1: OptiTrack driver (configures and activates itself)
source /opt/ros/humble/setup.bash && source ~/test/mocap_ws/install/setup.bash
export ROS_DOMAIN_ID=23
ros2 launch mocap_optitrack_driver optitrack2.launch.py

# controller computer, terminal 2: something that moves the arms
uv run scripts/real.py --remote-hardware

# controller computer, terminal 3
uv run scripts/optitrack.py static --auto  # still poses (`pose next` in terminal 2): fit where the rigid bodies sit
uv run scripts/optitrack.py dynamic        # live OptiTrack vs FK while the arms move
uv run scripts/optitrack.py plot                                 # figures of the newest recording
uv run scripts/optitrack.py solve --joint-offsets logs/optitrack/<time>-static.csv --no-default  # joint zero offsets
```

The live windows need a display: run them in the controller computer's desktop
(or remote desktop), over `ssh -X`, or add `--no-live` on a plain SSH session.
Recordings, calibrations and figures go to `logs/optitrack/`. Network diagram,
driver setup, every key and troubleshooting:
[`modules/g7_openarm_optitrack/README.md`](modules/g7_openarm_optitrack/README.md).

`scripts/contact_data.py` records bolt and nut assembly with OptiTrack (it only listens)
and turns the recordings into contact-model training data, offline. Try it on synthetic
recordings with `uv run scripts/contact_data.py demo`; see
[`modules/g7_openarm_contact/README.md`](modules/g7_openarm_contact/README.md).

`scripts/real2sim.py` replays those recordings in Isaac Sim or MuJoCo, never on the robot, and
searches for the friction, stiffness and clearance that make the replays match. The assembly task
is a file in `real2sim/`; see
[`modules/g7_openarm_real2sim/README.md`](modules/g7_openarm_real2sim/README.md).

`scripts/contact_model.py` turns that identified simulation into a small network that says, in a
few milliseconds and without OptiTrack, how the two parts touch and what they do in the next
100 ms under given commands, for a policy or a planner. It never talks to the robot; see
[`modules/g7_openarm_dynamics/README.md`](modules/g7_openarm_dynamics/README.md).

### First thing in the lab

`scripts/lab_check.py` looks at the settings, the network, the cameras, the disk and the
calibrations of this computer and says what to do about what is wrong. It sends nothing to the
arms. `scripts/rehearsal.py` plays a whole day in the lab with pretended motors, OptiTrack,
Quest and cameras and the real programs, without any hardware; see
[`modules/g7_openarm_monitor/README.md`](modules/g7_openarm_monitor/README.md) and
[`modules/g7_openarm_rehearsal/README.md`](modules/g7_openarm_rehearsal/README.md).

### Operator console

`scripts/task_monitor.py console` is a browser page for collecting data of any task: it
starts and stops the OptiTrack driver, the cameras, the recorder, the arms' controller and, over
ssh, Thor's programs instead of one terminal each, chooses which rigid bodies the driver sends,
calibrates the OptiTrack markers when they moved, drives the base alone while keys are held,
records trials with LeRobot's keys, and shows the cameras, every rigid body that the driver
publishes, and the arms. Its panels can be moved and resized. It is not a safety device. `live`
only watches. Without a robot, open the page that
`uv run scripts/task_monitor.py demo --out demo.html` writes; see
[`modules/g7_openarm_monitor/README.md`](modules/g7_openarm_monitor/README.md).

### Learned policy (GR00T)

`scripts/policy.py` turns the console's recordings into a LeRobot dataset and compares a
running GR00T server with held-out demonstrations. `source policy` in the operator console
then lets that server move the hands in place of the Quest; its settings are in `policy.toml`.
Fine-tuning runs in GR00T's own environment. Only tried in simulation so far; see
[`modules/g7_openarm_policy/README.md`](modules/g7_openarm_policy/README.md).

### Residual correction

`scripts/residual_rl.py` trains a small bounded correction on top of a policy that stays as it
is, for the last millimetres of an assembly: in simulation first, then with a few runs of the
robot. `residual ...` in the operator console puts it between the selected source and the WBC and
starts in shadow mode, where nothing changes yet. Only tried in simulation so far; see
[`modules/g7_openarm_residual_rl/README.md`](modules/g7_openarm_residual_rl/README.md).

## HoMMI deployment

The integrated deployment module is `modules/g7_openarm_hommi` (HoMMI
`ego3d_lookat_policy`: bimanual + head look-at). Convert the training checkpoint
and build its TensorRT engines once, then launch:

```bash
uv run python scripts/convert_hommi_ckpt.py ~/Downloads/latest.ckpt
uv run python scripts/build_hommi_engine.py
uv run python scripts/sim_hommi.py
uv run python scripts/real_hommi.py
```

The engines only run on the GPU and TensorRT version that built them, so build them on
every machine and again after converting a new checkpoint. `inference_backend = "torch"`
in `[hommi]` runs the PyTorch policy instead and needs no engines.

The real launcher takes the cameras that were chosen on the console's page, or else needs the
USB port or the serial of every camera in [`cameras.yaml`](cameras.yaml). `uv run scripts/task_monitor.py cameras --list` shows what is
plugged in.

### ZED 2 head camera

With `kind: zed2` for the head in `cameras.yaml` it is a ZED 2 (stereo +
Fast-FoundationStereo) and only the two wrists need a D435i. The camera is found by its USB id, so exactly one
ZED 2 must be attached. Its factory calibration is
`modules/g7_openarm_hommi/src/g7_openarm_hommi/calibration/zed2.conf`; for another camera,
replace it with that camera's file from [calib.stereolabs.com](https://calib.stereolabs.com/).
The stream is fixed at HD720.

Download `onnx/20_30_48/576x960/20_30_48_iters_8_res_576x960.onnx` and its `.yaml` from the
official [Fast-FoundationStereo Google Drive](https://drive.google.com/drive/folders/1HuTt7UIp7gQsMiDvJwVuWmKpvFzIIMap?usp=drive_link)
into `modules/g7_openarm_hommi/model/ffs/`, then build the TensorRT engine once on each
machine (engines only run on the GPU and TensorRT version that built them):

```bash
uv run python scripts/build_ffs_engine.py
```

The camera and the stereo model run in their own process, next to the policy's.

To check the head depth on its own, preview the rectified image next to the depth map:

```bash
uv run python scripts/view_zed_depth.py
```

See `modules/g7_openarm_hommi/README.md` for camera, frame and action details.

## Gripper coordinate convention

The gripper has exactly three coordinate spaces:

1. **Control / transport openness**: `q` is dimensionless in `[0.0, 1.0]`, where
   `0.0 = fully closed` and `1.0 = fully open`. `dq` is openness per second;
   positive velocity means opening.
2. **Model joint space**: each finger prismatic joint uses meters in
   `[0.0, 0.045]`. Model velocity is in m/s; the URDF velocity limit is
   `0.1 m/s`.
3. **Physical gripper motor space**: position is in radians and velocity is in
   rad/s. Open/close calibration endpoints are defined in `[hardware]` in
   `config.toml`.

Conversions between these spaces live in
`modules/g7_openarm_utils/src/g7_openarm_utils/gripper.py`.
