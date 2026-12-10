import numpy as np
import pytest

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.dataset import CsvLog, Sample
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_optitrack.session import AUTO_STILL_S, AutoCapture, StaticSession

HZ = 100.0
POLL_EVERY = 10  # samples: the live window polls every 100 ms
ARMS = ("left", "right")
A = np.radians([-10.0, 12.0, 0.0, -115.0, 0.0, 0.0, -45.0])
X = se3.from_rotvec([0.1, -0.2, 0.3], [0.5, -0.2, 0.1])
Y = se3.from_rotvec([0.3, 0.1, -0.2], [0.01, 0.02, 0.05])


@pytest.fixture(scope="module")
def kin() -> TcpKinematics:
    return TcpKinematics()


class Rig:
    """Feeds synchronised samples to a StaticSession and polls AutoCapture like the GUI."""

    def __init__(self, kin: TcpKinematics, tmp_path) -> None:
        self.kin = kin
        bodies = {"base": "b", "left": "l", "right": "r"}
        log = CsvLog(tmp_path / "static.csv")
        self.session = StaticSession(kin, ARMS, log, 0.5, HZ, bodies)
        self.auto = AutoCapture(self.session)
        self.t = 0.0
        self.n = 0
        self.q = {arm: A.copy() for arm in ARMS}
        self.capture_times: list[float] = []
        self._marker: dict[bytes, np.ndarray] = {}

    def marker(self, arm: str) -> np.ndarray:
        key = arm.encode() + self.q[arm].tobytes()
        if key not in self._marker:
            self._marker[key] = se3.to_pose(X @ self.kin.tcp(arm, self.q[arm]) @ Y)
        return self._marker[key]

    def sample(self) -> Sample:
        mocap = {"base": np.array([0, 0, 0, 1.0, 0, 0, 0])}
        for arm in ARMS:
            mocap[arm] = self.marker(arm)
        return Sample(self.t, {arm: q.copy() for arm, q in self.q.items()}, mocap)

    def hold(self, seconds: float) -> None:
        for _ in range(round(seconds * HZ)):
            self.session.on_sample(self.sample())
            if self.n % POLL_EVERY == 0 and self.auto.poll(self.t) is not None:
                self.capture_times.append(self.t)
            self.n += 1
            self.t += 1.0 / HZ

    def move(self, arm: str, joint: int, degrees: float, seconds: float = 1.0) -> None:
        steps = round(seconds * HZ)
        for _ in range(steps):
            self.q[arm][joint] += np.radians(degrees) / steps
            self.hold(1.0 / HZ)

    @property
    def captures(self) -> int:
        return len(self.session.captures)


def test_the_start_pose_is_not_captured(kin, tmp_path):
    rig = Rig(kin, tmp_path)
    rig.hold(5.0)
    assert rig.captures == 0
    assert "waiting for a new pose" in rig.auto.status


def test_a_new_pose_is_captured_once_after_a_second_of_still(kin, tmp_path):
    rig = Rig(kin, tmp_path)
    rig.hold(1.0)
    rig.move("left", 3, 10.0)
    stopped = rig.t
    rig.hold(5.0)
    assert rig.captures == 1
    # STILL needs the 0.5 s window, then it must last AUTO_STILL_S.
    delay = rig.capture_times[0] - stopped
    assert 0.5 + AUTO_STILL_S - 0.05 <= delay <= 0.5 + AUTO_STILL_S + 0.25
    assert np.allclose(rig.session.captures[0].q["left"], rig.q["left"])


def test_small_changes_are_not_a_new_pose(kin, tmp_path):
    rig = Rig(kin, tmp_path)
    rig.move("left", 3, 10.0)
    rig.hold(3.0)
    rig.move("right", 0, 4.0)
    rig.hold(3.0)
    assert rig.captures == 1
    rig.move("right", 0, 2.0)  # 6 deg from the last capture now
    rig.hold(3.0)
    assert rig.captures == 2


def test_moving_never_captures(kin, tmp_path):
    rig = Rig(kin, tmp_path)
    for _ in range(10):  # keeps moving, never 1.5 s still
        rig.move("left", 6, 8.0, seconds=0.5)
        rig.hold(1.0)
    assert rig.captures == 0


def test_every_pose_of_a_sequence_is_captured_once(kin, tmp_path):
    rig = Rig(kin, tmp_path)
    rig.hold(2.0)
    for k in range(6):
        rig.move("left", 4, 12.0 if k % 2 else -12.0)
        rig.move("right", 6, 10.0)
        rig.hold(4.0)  # the operator waits for the capture before the next key
    assert rig.captures == 6
    assert rig.session.version == 6  # refit after each capture


def test_undo_takes_the_current_pose_again(kin, tmp_path):
    rig = Rig(kin, tmp_path)
    rig.move("left", 3, 10.0)
    rig.hold(3.0)
    assert rig.captures == 1
    rig.session.undo()
    rig.hold(3.0)
    assert rig.captures == 1
    assert len(rig.capture_times) == 2


def test_a_manual_capture_counts_for_the_pose(kin, tmp_path):
    rig = Rig(kin, tmp_path)
    rig.move("left", 3, 10.0)
    rig.hold(0.7)  # STILL, but not for a second yet
    assert rig.session.capture().startswith("captured")
    rig.hold(3.0)
    assert rig.captures == 1
