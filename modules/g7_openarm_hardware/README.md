# g7-openarm-hardware

Hardware interface for the G7 OpenArm: the Damiao CAN motors (base, left arm,
right arm, head) and the Xsens MTi IMU. It publishes `rt/lowstate` (motors and
`imu_state`) and `rt/imustate`, and applies `rt/lowcmd`. It runs at
`[hardware] hz` (100 Hz).

The controllers (lowlevel, state estimator, WBC, MuJoCo viewer, monitor, VR) can
run on the same computer or on another one. The two sides exchange the stock
`unitree_hg` LowState/LowCmd over DDS; the fields they agree on are listed in
`g7_openarm_utils/hardware_link.py`.

## Two computers

The robot computer (Thor) runs only the hardware interface; the controller
computer runs everything else.

1. Connect the two computers with an Ethernet cable (not Wi-Fi) and give both a
   static address in the same subnet.
2. Check out the same commit on both. `general.control_mode`,
   `general.head_enabled` and `dds.domain_id` in `config.toml` must match: the
   controllers refuse to start when the hardware drives other joint groups.
   Give every robot on the lab network its own `dds.domain_id`.
3. Pick each computer's network card with `G7_DDS_INTERFACE` (it overrides
   `dds.interface`, which stays `lo` for a single computer).
4. Start the robot computer first:

   ```sh
   G7_DDS_INTERFACE=eth0 uv run scripts/real_robot.py
   ```

5. Then the controllers, with `--remote-hardware`:

   ```sh
   G7_DDS_INTERFACE=enp3s0 uv run scripts/real_vr.py --remote-hardware
   ```

   `real.py`, `real_vr.py`, `real_base.py`, `control_base.py` and `viewer.py`
   take the flag. Without it they start the hardware interface on the same
   computer, as before. `real_hommi.py` (cameras) still runs on one computer.

Replace `eth0` and `enp3s0` with each computer's card (`ip -br addr`). If the
controller keeps printing `waiting for the hardware`, check the cable, the
addresses, the domain ID, and that no firewall drops UDP between the two.

## When the link drops

- **Hardware side.** When no new `rt/lowcmd` arrives for `[hardware] cmd_timeout`
  (50 ms), the interface holds: wheels at zero speed, arm joints at their last
  target with zero target velocity, everything else at its last command. It
  starts and resumes applying `rt/lowcmd` only when every arm target is within
  `[hardware] resume_tolerance` (0.2 rad) of the measured joint. Commands with
  NaN or infinite values for a driven joint are dropped.
- **Controller side.** The lowlevel stops sending `rt/lowcmd` and stops
  integrating its reference when `rt/lowstate` is older than
  `[lowlevel] lowstate_timeout` (50 ms), so the arms resume from where they
  were held.
- **Shutdown.** Ctrl+C or SIGTERM stops the wheels and leaves the motors
  enabled, holding their last target: disabling them would drop the arms.
- **Process crash.** If the hardware interface itself dies, the Damiao motors
  keep executing their last command until they are powered off, unless their
  CAN timeout register is set.

`rt/lowstate.reserve[1]` carries the hardware status (IMU fresh, applying,
holding, motor feedback missing), and the interface prints link statistics every
5 s: command rate, longest gap, how many hardware cycles old the applied
commands were, dropped commands, missed motor replies and stale IMU cycles.

## IMU

With the base enabled the interface opens the MTi, configures acceleration, rate
of turn and quaternion at `[hardware] imu_hz`, and measures delivery for one
second before it enables any motor. It exits without enabling a motor when the
rate is off by more than 10 %, a sample gap exceeds 100 ms, or a quaternion is
invalid. Without the base it publishes an identity orientation and needs no
IMU.

`g7-imu-probe` runs the same check ten times without touching the motors (stop
the hardware interface first, only one process can own the MTi). If the check
fails on gaps, lower the FTDI adapter's latency timer:

```sh
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer
```
