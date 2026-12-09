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

Edit [config.py](modules/g7_openarm_config/src/g7_openarm_config/config.py) to set
`DEFAULT_DOMAIN_ID`, `DEFAULT_INTERFACE`, or the topic names in `Topics`.
The defaults are domain `0` and interface `lo` for a single computer. The
robot and controller must use the same domain and topic names. Restart both
launchers after changing these settings.

A deployment can override either default using `[dds]` in `config.toml`.
For the interface, `G7_DDS_INTERFACE` takes precedence over TOML and Python,
so each computer can select its own Ethernet card. OptiTrack's external ROS
domain is configured separately under `[optitrack]`.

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
(or the simulation inputs). Every source change enters hold. Check `status`
for readiness or the cause of a loading failure, then use `wbc start`.
HoMMI requires both arms and a local hardware interface for real deployment.
VR and HoMMI launchers preselect their respective sources. In base-only mode
choose `vr` or `keyboard`. During keyboard tracking, `drive w`, `s`, `a`, `d`,
`q`, or `e` (each prefixed with `drive`) sends one 0.6-second pulse.

If WBC stops sending commands for `[lowlevel].wbclowcmd_timeout` (default
50 ms), lowlevel requests zero base speed, decelerates the arms and retains the
last head and gripper position targets. `status` reports the stop reason.
Use `wbc start` to resume. Loss of lowstate still suspends motor commands so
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
   `ip -br addr` (on the G7's Thor it is `enP2p6s0`). If the switch hands out
   addresses (DHCP), keep them. Otherwise give each NIC a static address in the
   same subnet:

   ```bash
   NIC=enP2p6s0  # this computer's wired NIC, from `ip -br addr`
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
4. **Matching config.** The effective robot DDS domain and the `config.toml`
   values for `general.control_mode` and `general.head_enabled` must match on both computers; the
   controllers refuse to start when the hardware drives other joint groups.
   Pick a `domain_id` that no other robot or ROS 2 machine on the network uses.

### Run

`G7_DDS_INTERFACE` selects the NIC DDS uses on each computer; it overrides
`dds.interface`, which stays `lo` for a single computer.

1. **Thor first.** It asks for sudo to set up the CAN interfaces.

   ```bash
   G7_DDS_INTERFACE=enP2p6s0 uv run scripts/real_robot.py
   ```

   It prints `hardware: driving [...] at 100 Hz, DDS domain ... on 'enP2p6s0'`,
   then a link line every 5 s that stays `rt/lowcmd waiting` until a controller
   sends commands. With the base enabled it first checks the IMU and prints
   `[imu] ... -> PASS`.

2. **Controller, view only.** The first time, start the viewer: it applies no
   commands, so you can check the state safely.

   ```bash
   NIC=enx7cc2c65314b0  # the controller computer's wired NIC, from `ip -br addr`
   G7_DDS_INTERFACE=enx7cc2c65314b0 uv run scripts/viewer.py --remote-hardware
   ```

   It prints `waiting for the hardware (rt/lowstate) ...` until Thor answers, then
   `hardware found: driving [...]`. The MuJoCo robot should match the real one
   and the monitor should show `rt/lowstate` near 100 Hz.

3. **Controller, commanding.** With the robot supported, run a controller
   launcher with the same flag: `real.py`, `real_vr.py`, `real_base.py` or
   `control_base.py`.

   ```bash
   G7_DDS_INTERFACE=enx7cc2c65314b0 uv run scripts/real_vr.py --remote-hardware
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
| `channel factory init error` when a launcher starts | DDS could not start on this computer. Check that `G7_DDS_INTERFACE` names an existing NIC exactly (case-sensitive) and that the NIC has an IPv4 address. If `/tmp/cdds.LOG` belongs to another user (`ls -l /tmp/cdds.LOG`), remove it with `sudo rm /tmp/cdds.LOG`. |
| `DDS is bound to 'lo', which the other computer cannot reach` | `G7_DDS_INTERFACE` is not set. |
| Controller keeps printing `waiting for the hardware` | Thor is not running, or the computers cannot reach each other: check `ping`, the firewall, the NIC names and that `dds.domain_id` matches. |
| `the hardware drives [...] but this computer's config.toml expects [...]` | `general.control_mode` or `general.head_enabled` differ between the computers. |
| Thor repeats `not applying rt/lowcmd, ... rad from its measured position` | The controller's arm targets are far from the real arms. Restart the controller launcher. |
| Thor prints `IMU delivery check failed` and exits | Lower the IMU adapter's USB latency timer; see `modules/g7_openarm_hardware/README.md`. |

To test DDS on its own, run this on the computer that fails; it prints `DDS OK`
when the NIC works:

```bash
G7_DDS_INTERFACE=$NIC uv run python -c "from g7_openarm_config import dds_config; from g7_openarm_utils.unitree import ChannelFactoryInitialize; print(dds_config); ChannelFactoryInitialize(dds_config.domain_id, dds_config.interface); print('DDS OK')"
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
G7_DDS_INTERFACE=enP2p6s0 uv run scripts/real_robot.py

# controller computer, terminal 1: OptiTrack driver (configures and activates itself)
source /opt/ros/humble/setup.bash && source ~/test/mocap_ws/install/setup.bash
export ROS_DOMAIN_ID=23
ros2 launch mocap_optitrack_driver optitrack2.launch.py

# controller computer, terminal 2: something that moves the arms
NIC=enx7cc2c65314b0  # the controller computer's wired NIC, from `ip -br addr`
G7_DDS_INTERFACE=$NIC uv run scripts/real.py --remote-hardware

# controller computer, terminal 3
NIC=enx7cc2c65314b0
G7_DDS_INTERFACE=$NIC uv run scripts/optitrack.py static    # still poses: fit where the rigid bodies sit
G7_DDS_INTERFACE=$NIC uv run scripts/optitrack.py dynamic   # live OptiTrack vs FK while the arms move
uv run scripts/optitrack.py plot                            # figures of the newest recording
```

The live windows need a display: run them in the controller computer's desktop
(or remote desktop), over `ssh -X`, or add `--no-live` on a plain SSH session.
Recordings, calibrations and figures go to `logs/optitrack/`. Network diagram,
driver setup, every key and troubleshooting:
[`modules/g7_openarm_optitrack/README.md`](modules/g7_openarm_optitrack/README.md).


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

The real launcher needs the D435i serials in `[hommi]` of `config.toml`.

### ZED 2 head camera

With `head_camera = "zed2"` the head is a ZED 2 (stereo + Fast-FoundationStereo) and only
the two wrist D435i serials are needed. The camera is found by its USB id, so exactly one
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
