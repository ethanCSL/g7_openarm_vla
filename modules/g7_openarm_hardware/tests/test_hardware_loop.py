"""HardwareNode cycles against a fake CAN group: bus failures, withheld rt/lowstate, recovery."""

import errno
import os

import damiao_can as dc
import pytest
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmd

import g7_openarm_hardware.hardware_node as hn
from g7_openarm_hardware.can_bus import NO_REPLY, BusMonitor
from g7_openarm_hardware.command_guard import LinkState
from g7_openarm_utils.hardware_link import STATUS_MOTOR_LOST, STATUS_SLOT, enabled_groups
from g7_openarm_utils.layout import Joint, low_idx

LEFT, RIGHT = hn.config.left_arm_can, hn.config.right_arm_can
ENOBUFS = f"Socket error: failed to write SocketCAN frame: {os.strerror(errno.ENOBUFS)}"

pytestmark = pytest.mark.skipif(
    not (hn.LEFT_ARM_ENABLED and hn.RIGHT_ARM_ENABLED),
    reason="needs both arms enabled in general.control_mode",
)


class FakeMotor:
    def __init__(self, motor_type):
        self.motor_type = motor_type

    def get_position(self):
        return 0.0

    def get_velocity(self):
        return 0.0

    def get_torque(self):
        return 0.0

    def get_motor_type(self):
        return self.motor_type


class FakeDevice:
    def __init__(self, iface):
        self.send_ids = list(hn.bus_config[iface]["send_ids"])
        self.motors = [FakeMotor(t) for t in hn.bus_config[iface]["motor_types"]]
        self.error = None  # every write raises CANSocketException(error)
        self.write_error = None  # only command writes raise
        self.silent = False  # writes succeed, no motor answers (bus-off)
        self.missing: set[int] = set()
        self.mit: dict[int, dc.MITParam] = {}  # last MIT command per motor index

    def _write(self, error):
        if error is not None:
            raise dc.CANSocketException(error)

    def flush_rx(self):
        return 0

    def refresh_all(self):
        self._write(self.error)

    def get_motors(self):
        return self.motors

    def mit_control_one(self, index, param):
        self._write(self.error or self.write_error)
        self.mit[index] = param

    def posforce_control_one(self, index, param):
        self._write(self.error or self.write_error)

    def posvel_control_one(self, index, param):
        self._write(self.error or self.write_error)

    def vel_control_one(self, index, param):
        self._write(self.error or self.write_error)


class FakeBusResult:
    def __init__(self, iface, missing):
        self.can_interface = iface
        self.missing = sorted(missing)


class FakeGroupResult:
    def __init__(self, buses):
        self.buses = buses

    def size(self):
        return len(self.buses)

    def get(self, index=None, can_id=None):
        return self.buses[index]


class FakeGroup:
    def __init__(self, interfaces):
        self.devices = {iface: FakeDevice(iface) for iface in interfaces}

    def get_device(self, iface):
        return self.devices[iface]

    def recv_all(self, timeout_us):
        buses = []
        for iface, device in self.devices.items():
            down = device.error is not None or device.silent
            buses.append(FakeBusResult(iface, device.send_ids if down else device.missing))
        return FakeGroupResult(buses)


class FakePub:
    def __init__(self):
        self.written = []

    def Write(self, msg):
        self.written.append(msg)


@pytest.fixture
def node():
    n = hn.HardwareNode.__new__(hn.HardwareNode)
    n.groups = enabled_groups()
    n.driven = hn.driven_joints()
    n.mit_joints = hn.mit_arm_joints()
    n.wheel_joints = tuple(j for j in hn.BASE_JOINT if Joint.is_wheel(j)) if hn.BASE_ENABLED else ()
    n.imu = None
    n.can_interfaces = hn.get_enable_interfaces()
    n.group = FakeGroup(n.can_interfaces)
    n._init_loop_state()
    n.lines = []
    n.buses = BusMonitor(n.can_interfaces, describe=lambda iface: "BUS-STATE", log=n.lines.append)
    n.lowstate_pub = FakePub()
    n.imustate_pub = FakePub()
    n.control_thread = None
    n.lowcmd_sub = None
    return n


def command(q=0.05, l1=None):
    """Arm targets q everywhere (the fake motors sit at 0), optionally L1 elsewhere."""
    cmd = LowCmd()
    for joint in hn.LEFT_ARM_JOINT + hn.RIGHT_ARM_JOINT:
        cmd.motor_cmd[low_idx(joint)].q = q
        cmd.motor_cmd[low_idx(joint)].dq = 0.3
        cmd.motor_cmd[low_idx(joint)].kp = 50.0
    if l1 is not None:
        cmd.motor_cmd[low_idx(Joint.L1)].q = l1
    return cmd


def sent_target(n, iface):
    """|q| and dq the motors of iface were last sent at index 0 (direction is ±1)."""
    param = n.group.devices[iface].mit[0]
    return round(abs(param.q), 6), round(abs(param.dq), 6)


def published(n):
    return len(n.lowstate_pub.written)


def run_active(n, t=0.0):
    n._receive(command(0.05), t)
    n._cycle(t)
    assert n.watchdog.state is LinkState.ACTIVE
    assert published(n) == 1


def test_healthy_cycle_publishes_and_applies(node):
    run_active(node)
    assert sent_target(node, LEFT) == (0.05, 0.3)
    assert sent_target(node, RIGHT) == (0.05, 0.3)
    assert len(node.imustate_pub.written) == 1
    assert node.lines == []


def test_write_failure_withholds_lowstate_and_holds_the_other_arm(node):
    run_active(node)
    node.group.devices[LEFT].error = ENOBUFS
    node._receive(command(0.1), 0.01)  # fresh and close, but must not be applied
    node._cycle(0.01)  # no exception escapes

    assert published(node) == 1
    assert len(node.imustate_pub.written) == 1
    assert node.watchdog.state is LinkState.HOLD
    assert node.buses.failing == (LEFT,)
    # The right arm gets the hold of the last applied command, not the new one.
    assert sent_target(node, RIGHT) == (0.05, 0.0)
    assert node.lines[-1].startswith(f"hardware: CAN {LEFT} failing for 0.0s: {ENOBUFS} (")
    assert node.lines[-1].endswith("bus BUS-STATE; rt/lowstate withheld")


def test_failing_bus_logs_once_per_second_and_blocks_commands(node):
    run_active(node)
    node.group.devices[LEFT].error = ENOBUFS
    t = 0.01
    while t < 2.5:
        node._receive(command(0.1), t)
        node._cycle(t)
        t = round(t + 0.01, 2)

    assert published(node) == 1
    assert node.watchdog.state is LinkState.HOLD
    assert sent_target(node, RIGHT) == (0.05, 0.0)
    assert len(node.lines) == 3  # at 0.01, 1.01 and 2.01 s
    assert "failing for 2.0s" in node.lines[-1]
    assert node.window.withheld_cycles == 249


def test_recovery_resumes_lowstate_but_stays_in_hold(node):
    run_active(node)
    left = node.group.devices[LEFT]
    left.error = ENOBUFS
    node._receive(command(0.1), 0.01)
    node._cycle(0.01)

    left.error = None
    node._cycle(0.5)  # the newest command (0.01 s) is stale now
    assert published(node) == 2
    assert node.buses.failing == ()
    assert node.watchdog.state is LinkState.HOLD
    assert sent_target(node, LEFT) == (0.05, 0.0)  # the hold reaches the recovered arm too

    node._cycle(1.1)
    assert node.lines[-1].startswith(f"hardware: CAN {LEFT} recovered after 0.5s")

    # A fresh command far from the measured joints is still refused.
    node._receive(command(0.05, l1=1.0), 1.2)
    node._cycle(1.2)
    assert node.watchdog.state is LinkState.HOLD
    assert sent_target(node, LEFT) == (0.05, 0.0)

    # A fresh command close to them is applied, as after any hold.
    node._receive(command(0.02), 1.3)
    node._cycle(1.3)
    assert node.watchdog.state is LinkState.ACTIVE
    assert sent_target(node, LEFT) == (0.02, 0.3)


def test_silent_bus_is_a_failure_even_without_errors(node):
    run_active(node)
    node.group.devices[LEFT].silent = True  # bus-off: the kernel drops frames silently
    node._cycle(0.01)

    assert published(node) == 1
    assert node.watchdog.state is LinkState.HOLD
    assert f"failing for 0.0s: {NO_REPLY}" in node.lines[-1]
    # Writes still work there, so the hold reaches it as well.
    assert sent_target(node, LEFT) == (0.05, 0.0)


def test_recovering_bus_needs_every_checked_motor(node):
    run_active(node)
    left = node.group.devices[LEFT]
    left.error = ENOBUFS
    node._cycle(0.01)

    left.error = None
    left.missing = {0x03}
    node._cycle(0.02)
    assert node.buses.failing == (LEFT,)
    assert published(node) == 1

    left.missing = set(hn.config.arm_ignore_missing_ids)  # ignored motors do not count
    node._cycle(0.03)
    assert node.buses.failing == ()
    assert published(node) == 2


def test_command_write_failure_is_reported(node):
    run_active(node)
    node.group.devices[LEFT].write_error = ENOBUFS
    node._receive(command(0.05), 0.01)
    node._cycle(0.01)

    assert node.buses.failing == (LEFT,)
    assert f"failing for 0.0s: {ENOBUFS}" in node.lines[-1]


def test_one_silent_motor_keeps_the_old_motor_lost_flag(node):
    run_active(node)
    node.group.devices[RIGHT].missing = {0x03}
    node._receive(command(0.05), 0.01)
    node._cycle(0.01)

    assert node.buses.failing == ()
    assert published(node) == 2
    assert int(node.lowstate_pub.written[-1].reserve[STATUS_SLOT]) & STATUS_MOTOR_LOST
    assert node.watchdog.state is LinkState.ACTIVE


def head_q(n):
    """(pitch, yaw) of the newest rt/lowstate."""
    state = n.lowstate_pub.written[-1].motor_state
    return state[low_idx(Joint.HEAD_pitch)].q, state[low_idx(Joint.HEAD_yaw)].q


@pytest.mark.parametrize(
    "head_enabled, ignored, asked",
    [
        (False, (0x09,), False),  # the head is off and may be missing: nobody waits for it
        (False, (), True),  # it is there: its angle is still read
        (True, (0x09,), True),
        (True, (), True),
        (False, (0x03,), True),
    ],
)
def test_the_head_motor_is_left_out_only_when_off_and_allowed_to_miss(head_enabled, ignored, asked):
    assert hn.head_motor_asked(head_enabled, ignored) is asked


def test_an_arm_bus_without_the_head_motor_keeps_the_joints_and_the_gripper():
    bus = {
        "motor_types": list("abcdefghi"),
        "send_ids": list(range(0x01, 0x0A)),
        "recv_ids": list(range(0x11, 0x1A)),
        "control_modes": list("ABCDEFGHI"),
        "offset": [0.1 * i for i in range(9)],
    }
    left_out = hn.without_head_motor(bus)
    assert left_out["send_ids"] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert left_out == {key: values[:8] for key, values in bus.items()}
    assert len(bus["send_ids"]) == 9  # the original is not changed


@pytest.mark.skipif(hn.HEAD_MOTOR_ASKED, reason="needs config.toml without the head motor")
def test_without_the_head_motor_every_registered_motor_is_checked(node):
    for iface in (LEFT, RIGHT):
        assert hn.bus_config[iface]["send_ids"] == hn._checked_ids(iface) == list(range(1, 9))
        assert {len(values) for values in hn.bus_config[iface].values()} == {8}
    run_active(node)
    # The same head angles as a motor that is registered and never answers: its offset.
    assert head_q(node) == pytest.approx(
        (
            hn.config.left_arm_offset[8] * hn.config.left_arm_direction[8],
            hn.config.right_arm_offset[8] * hn.config.right_arm_direction[8],
        )
    )


def test_with_the_head_motor_its_angle_is_read(node, monkeypatch):
    monkeypatch.setattr(hn, "HEAD_MOTOR_ASKED", True)
    for iface, angle in ((LEFT, 0.2), (RIGHT, 0.4)):
        bus = {key: list(values[:8]) for key, values in hn.bus_config[iface].items()}
        for key, value in (
            ("motor_types", dc.MotorType.DM4310),
            ("send_ids", 0x09),
            ("recv_ids", 0x19),
            ("control_modes", dc.ControlMode.POS_FORCE),
            ("offset", 0.0),
        ):
            bus[key].append(value)
        monkeypatch.setitem(hn.bus_config, iface, bus)
        node.group.devices[iface] = FakeDevice(iface)
        node.group.devices[iface].motors[8].get_position = lambda angle=angle: angle
    run_active(node)
    assert head_q(node) == pytest.approx(
        (0.2 * hn.config.left_arm_direction[8], 0.4 * hn.config.right_arm_direction[8])
    )


def test_the_report_names_the_motors_that_missed(node, capsys):
    run_active(node)
    left, right = node.group.devices[LEFT], node.group.devices[RIGHT]
    for t, left_missing, right_missing in (
        (0.01, {0x07}, set()),
        (0.02, {0x07}, {0x08}),
        (0.03, set(), set()),
    ):
        left.missing, right.missing = left_missing, right_missing
        node._receive(command(0.05), t)
        node._cycle(t)
    capsys.readouterr()

    node._report(node._last_report + 5.0)
    line = capsys.readouterr().out
    assert "motor_misses=2 " in line
    assert f" missed: {LEFT} 0x07 x2, {RIGHT} 0x08 x1;" in line
    assert " poll=0.0ms max_poll=" in line

    node._report(node._last_report + 5.0)  # the next window starts empty
    line = capsys.readouterr().out
    assert "motor_misses=0 " in line
    assert "missed:" not in line


def test_shutdown_holds_the_working_bus_when_one_fails(node, capsys):
    run_active(node)
    node.group.devices[LEFT].error = ENOBUFS
    node._cycle(0.01)

    node.shutdown()

    out = capsys.readouterr().out
    assert "motors left enabled holding the last target" in out
    assert f"could not send the hold command on {LEFT}" in out
    assert sent_target(node, RIGHT) == (0.05, 0.0)
