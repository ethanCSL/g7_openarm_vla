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

The robot computer (Thor) runs only the hardware interface
(`scripts/real_robot.py`); the controller computer runs everything else with
`--remote-hardware`. Setup, start order and troubleshooting are in the
[root README](../../README.md#real-robot-on-two-computers).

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
commands were, dropped commands, missed motor replies (`missed:` names the bus
and the motor), stale IMU cycles, cycles without `rt/lowstate` because a CAN bus
failed, and how long the interface asked the motors and waited for their replies
(`poll=` on average, `max_poll=` at most).

## The head motor

Each arm bus has a ninth motor, 0x09, for the head camera (pitch on the left bus,
yaw on the right). Every cycle waits until all registered motors have replied, at
most 8 of its 10 ms, before it publishes `rt/lowstate` and sends the commands. A
head motor that is not there would use up those 8 ms in every cycle, and the
commands would leave right before the motors are asked again. So 0x09 is left out
when `general.head_enabled = false` and `[hardware] arm_ignore_missing_ids` has
0x09; `rt/lowstate` then keeps its offset as the head's angle, as for a motor that
never answers. To read the angle of a head that is there but not driven, take 0x09
out of `arm_ignore_missing_ids`.

## When a CAN bus fails

A bus fails when its frames cannot be written (`No buffer space available`: the
send queue is full because nothing acknowledges the frames, e.g. a pulled CAN
cable or unpowered motors, or the controller is error-passive / bus-off;
`Network is down`; `No such device`: the USB adapter is gone) or when none of
its motors answers (a bus-off controller drops frames without an error). One
silent motor on a working bus is not a bus failure: it is reported as missed
motor replies, as before.

- **While a bus fails** its motor state is stale, so `rt/lowstate` and
  `rt/imustate` are not published, an applied `rt/lowcmd` turns into the hold
  command on the buses that still work, and no `rt/lowcmd` is applied. The
  controller's lowlevel stops sending `rt/lowcmd` when `rt/lowstate` stops.
  Each failing bus prints at most one line per second: the bus, how long it has
  been failing, the error and the kernel's bus state (state, transmit/receive
  error counters, restart-ms, restart and bus-off counts).
- **Bus-off.** `[hardware] can_restart_ms` (100 ms) lets the kernel restart a
  bus-off controller by itself; with 0 it stays off until the hardware
  interface starts again. The interface is set up once at start; it is never
  taken down, re-initialized or re-enabled while running.
- **Recovery.** A bus is back when it takes frames again and every motor on it
  that is checked at start answers. Then the bus prints `recovered`,
  `rt/lowstate` is published again, and the hardware keeps holding until a
  fresh `rt/lowcmd` is within `[hardware] resume_tolerance` of the measured
  joints. A command from before the failure is never applied.
- **Adapter unplugged.** The socket of a vanished interface does not come back:
  reconnect the adapter and restart the launcher.

The startup prints each bus's state, so error counters and earlier
error-passive or bus-off events (counted while the adapter stays plugged in)
are visible before the arms move.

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
