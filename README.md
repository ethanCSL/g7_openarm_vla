# g7_openarm_vla

```bash
git clone --recurse-submodules https://github.com/umeow0716/g7_openarm_vla.git
cd g7_openarm_vla
```

```bash
uv sync --all-packages

# If unitree_sdk2py install failed, To setup cyclonedds as unitree_sdk2py README.md (https://github.com/unitreerobotics/unitree_sdk2_python)
# CYCLONEDDS_HOME=~/cyclonedds/install uv sync --all-packages

uv run scripts/run_all.py
```

## Real hardware

The hardware bridge uses the same local DDS topics as simulation, then converts
`rt/lowcmd` to DaMiao CAN commands on `can2` (base), `can1` (left arm), and
`can0` (right arm). It publishes motor feedback on `rt/lowstate`.

Configure all three CAN-FD interfaces before deployment, then run:

```bash
uv sync --all-packages
uv run scripts/deploy.py
```

`deploy.py` starts the hardware bridge, Xsens MTi IMU reader, state estimator,
low-level controller, WBC, MuJoCo target viewer, and monitor. The IMU reader
publishes 100 Hz data on `rt/imustate`. The state estimator combines it with the
interleaved base motor feedback and publishes both `rt/odom` and
`rt/sportmodestate`. The viewer mirrors the complete robot pose from
`rt/lowstate` and `rt/odom`, and publishes its draggable hand targets on
`rt/eetarget`. The planar base height remains fixed at `z=0.2` in both odometry
and the viewer. Full deployment stops if the Xsens device cannot be found or
configured, so stale inertial data cannot silently reach the controller.
Stopping deployment disables all three motor groups.

To test both arms without connecting the base, connect the left arm to `can1`
and the right arm to `can0`, configure those two interfaces, then run:

```bash
uv run unlock.py --arms-only
uv run scripts/deploy.py --arms-only
```

In this mode the hardware bridge does not open, initialize, command, or read
feedback from the base. The base fields in `rt/lowstate` remain zero, and the
state estimator publishes stationary `rt/odom` and `rt/sportmodestate` at
`z=0.2`. The Xsens reader is not started. A MuJoCo viewer mirrors the real arm
feedback and publishes its draggable hand targets on `rt/eetarget`; it does not
simulate dynamics, publish `rt/lowstate`, or consume commands. WBC keeps all
base velocity commands at zero in this mode.
