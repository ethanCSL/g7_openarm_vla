import copy
from pathlib import Path

import numpy as np
import pytest

from g7_openarm_config.loader import load_config_file
from g7_openarm_lowlevel.config import LowLevelConfig
from g7_openarm_lowlevel.initializer import InitialPoseSequencer
from g7_openarm_lowlevel.pose_mode import (
    ARRIVE_TOLERANCE,
    TRACKING_LIMIT,
    PoseState,
    PoseStepper,
)
from g7_openarm_lowlevel.poses import (
    allowed_range,
    load_poses,
    parse_poses,
    range_errors,
)

REPO = Path(__file__).resolve().parents[3]
DT = 0.01
SPEED = 0.2
HOME = np.deg2rad([-17.2, 0.0, 0.0, -129.9, 0.0, 0.0, -53.3] * 2)
POSES = np.deg2rad(
    [
        [-10.0, 12.0, 2.0, -115.0, 15.0, 0.0, -45.0, -10.0, 12.0, -2.0, -115.0, -15.0, 0.0, -45.0],
        [-15.0, 15.0, 0.0, -110.0, -20.0, 10.0, -30.0] * 2,
        [-5.0, 20.0, 0.0, -112.0, 0.0, -20.0, -60.0] * 2,
    ]
)


def deg_entry(left, right):
    return {"left": list(left), "right": list(right)}


# -- pose file ---------------------------------------------------------------


def test_allowed_range_keeps_margins_and_the_elbow_and_wrist_rules():
    lower, upper = np.degrees(allowed_range())
    for arm in (0, 7):
        # J4: -135, or 5 deg inside the -139.8 limit, whichever is narrower
        assert lower[arm + 3] == pytest.approx(max(-135.0, np.degrees(-2.44) + 5.0))
        assert upper[arm + 3] == pytest.approx(-10.0)
        assert upper[arm + 5] <= 40.0 and lower[arm + 5] >= -40.0  # J6
        assert upper[arm + 5] <= np.degrees(0.78) - 5.0 + 1e-9  # and 5 deg inside its limit
        assert lower[arm + 1] == pytest.approx(np.degrees(-0.17) + 5.0)  # J2: 5 deg margin
        assert lower[arm + 2] == pytest.approx(np.degrees(-0.52) + 5.0)  # J3: lowlevel limit


def test_parse_poses_reads_degrees_in_arm_joint_order():
    left = [-10, 12, 2, -115, 15, 0, -45]
    right = [-11, 13, -2, -116, -15, 1, -44]
    poses = parse_poses({"pose": [deg_entry(left, right)]})
    assert poses.shape == (1, 14)
    assert np.allclose(np.degrees(poses[0]), left + right)


@pytest.mark.parametrize(
    ("joint", "value", "name"),
    [(3, -137.0, "L4"), (5, 41.0, "L6"), (1, -6.0, "L2"), (6, 87.0, "L7")],
)
def test_parse_poses_refuses_a_joint_outside_the_allowed_range(joint, value, name):
    left = [-10.0, 12, 2, -115, 15, 0, -45]
    left[joint] = value
    with pytest.raises(ValueError, match=f"pose 1: {name}"):
        parse_poses({"pose": [deg_entry(left, left)]})


@pytest.mark.parametrize(
    "entry",
    [
        {"left": [0.0] * 7},
        {"left": [0.0] * 6, "right": [0.0] * 7},
        {"left": ["a"] * 7, "right": [0.0] * 7},
        {"left": [True] * 7, "right": [0.0] * 7},
    ],
)
def test_parse_poses_refuses_malformed_entries(entry):
    with pytest.raises(ValueError, match="must be 7 numbers"):
        parse_poses({"pose": [entry]})


def test_parse_poses_needs_poses():
    with pytest.raises(ValueError, match="no \\[\\[pose\\]\\]"):
        parse_poses({})


def test_range_errors_flags_non_finite():
    q = POSES[0].copy()
    q[0] = np.nan
    assert range_errors(q)[0].startswith("pose 1: L1")


def test_shipped_pose_file_loads():
    poses = load_poses(REPO / "optitrack_poses.toml")
    assert 25 <= len(poses) <= 60
    assert not range_errors(poses)
    check = load_poses(REPO / "optitrack_check_poses.toml")  # optitrack.py auto's check run
    assert 8 <= len(check) <= 30
    assert not range_errors(check)


# -- config ------------------------------------------------------------------


def lowlevel_config(**changes):
    data = copy.deepcopy(load_config_file())
    data["lowlevel"].update(changes)
    return LowLevelConfig.from_mapping(data)


def test_pose_speed_defaults_to_a_conservative_value():
    data = copy.deepcopy(load_config_file())
    data["lowlevel"].pop("pose_max_speed", None)
    assert LowLevelConfig.from_mapping(data).pose_max_speed <= 0.3


@pytest.mark.parametrize("speed", [0.0, -0.1, 0.31, float("nan")])
def test_pose_speed_must_be_conservative(speed):
    with pytest.raises(ValueError, match="pose_max_speed"):
        lowlevel_config(pose_max_speed=speed)


def test_sequencer_duration_follows_the_speed():
    start = np.zeros(14)
    goal = start.copy()
    goal[3] = -1.0
    assert InitialPoseSequencer.plan(start, goal, speed=0.2).duration == pytest.approx(5.0)
    assert InitialPoseSequencer.plan(start, goal).duration == pytest.approx(1.0 / 0.3)


# -- stepper -----------------------------------------------------------------


class Arms:
    """Reference integrates the command; the measured joints follow it (plus ``offset``)."""

    def __init__(self, q: np.ndarray = HOME) -> None:
        self.stepper = PoseStepper(POSES, HOME, SPEED)
        self.q_ref = q.copy()
        self.offset = np.zeros(14)
        self.t = 0.0
        self.max_speed = 0.0

    @property
    def q(self) -> np.ndarray:
        return self.q_ref + self.offset

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds / DT)):
            self.step()

    def step(self) -> None:
        dq = self.stepper.command(self.t, self.q_ref, self.q)
        self.max_speed = max(self.max_speed, float(np.max(np.abs(dq))))
        self.q_ref = self.q_ref + dq * DT
        self.t += DT

    def go(self, target) -> str:
        return self.stepper.go(target, self.q_ref)

    def until_hold(self, limit: float = 60.0) -> None:
        for _ in range(round(limit / DT)):
            if self.stepper.state is PoseState.HOLD:
                return
            self.step()
        raise AssertionError("still moving")


def test_nothing_moves_without_a_command():
    arms = Arms()
    arms.run(3.0)
    assert arms.stepper.state is PoseState.HOLD
    assert np.array_equal(arms.q_ref, HOME)


def test_next_moves_one_pose_at_a_time_and_stops_in_hold():
    arms = Arms()
    assert arms.go("next") == ""
    assert arms.stepper.goal == 1 and arms.stepper.state is PoseState.MOVING
    arms.until_hold()
    assert arms.stepper.reached == 1
    assert "reached pose 1/3" in arms.stepper.message
    assert np.allclose(arms.q, POSES[0], atol=np.deg2rad(0.1))
    arms.run(10.0)  # no command: nothing moves
    assert np.allclose(arms.q, POSES[0], atol=np.deg2rad(0.1))
    arms.go("next")
    arms.until_hold()
    assert arms.stepper.reached == 2
    arms.go("prev")
    arms.until_hold()
    assert arms.stepper.reached == 1


def test_moves_stay_under_the_speed_limit():
    arms = Arms()
    arms.go(3)
    arms.until_hold()
    assert arms.stepper.reached == 3
    assert arms.max_speed <= SPEED + 1e-12


def test_catching_up_with_the_path_never_exceeds_the_speed_limit():
    arms = Arms()
    arms.go("next")
    arms.step()
    # The reference has fallen 3 deg behind the path (jerk limits at the start).
    lagging = arms.q_ref - np.sign(POSES[0] - HOME) * np.deg2rad(3.0)
    dq = arms.stepper.command(arms.t + 1.0, lagging, lagging)
    assert np.max(np.abs(dq)) == pytest.approx(SPEED)


def test_stop_interrupts_a_move_and_the_reference_stops():
    arms = Arms()
    arms.go("next")
    arms.run(1.0)
    arms.stepper.stop("operator hold")
    assert arms.stepper.state is PoseState.HOLD
    assert arms.stepper.message == "stopped on the way to pose 1/3: operator hold"
    held = arms.q_ref.copy()
    arms.run(5.0)
    assert np.array_equal(arms.q_ref, held)
    assert arms.stepper.reached is None  # pose 1 was not reached
    arms.go("next")  # goes on to the interrupted pose
    assert arms.stepper.goal == 1
    arms.until_hold()
    assert arms.stepper.reached == 1


def test_a_lagging_joint_stops_the_move_and_is_flagged():
    arms = Arms()
    arms.go("next")
    arms.run(1.0)
    arms.offset[3] = -(TRACKING_LIMIT + np.deg2rad(1.0))  # L4 blocked behind its reference
    arms.step()
    assert arms.stepper.state is PoseState.HOLD and arms.stepper.blocked
    assert "L4 is 7.0 deg from its reference" in arms.stepper.message
    arms.go("next")
    assert not arms.stepper.blocked


def test_non_finite_lowstate_stops_the_move():
    arms = Arms()
    arms.go("next")
    arms.run(0.5)
    arms.offset[0] = np.nan
    arms.step()
    assert arms.stepper.state is PoseState.HOLD
    assert "non-finite" in arms.stepper.message


def test_a_pose_the_arm_settles_short_of_is_reached_with_a_warning():
    arms = Arms()
    arms.go("next")
    for _ in range(round(10.0 / DT)):
        # The measured R4 lags by a growing amount up to 4 deg (< tracking limit).
        arms.offset[10] = min(np.deg2rad(4.0), arms.offset[10] + np.deg2rad(0.1))
        arms.step()
        if arms.stepper.state is PoseState.HOLD:
            break
    assert arms.stepper.state is PoseState.HOLD
    assert arms.stepper.reached == 1
    assert np.rad2deg(ARRIVE_TOLERANCE) < 4.0
    assert "(worst joint R4 4.0 deg off, more than 3)" in arms.stepper.message
    arms.go("next")
    assert arms.stepper.goal == 2


@pytest.mark.parametrize(
    ("target", "error"),
    [(9, "there is no pose 9"), ("prev", "there is no pose -1"), ("up", "not 'up'")],
)
def test_no_move_to_a_pose_that_does_not_exist(target, error):
    arms = Arms()
    assert error in arms.go(target)
    assert arms.stepper.state is PoseState.HOLD
    arms.run(1.0)
    assert np.array_equal(arms.q_ref, HOME)


def test_next_after_the_last_pose_does_not_move():
    arms = Arms()
    arms.go(3)
    arms.until_hold()
    assert "there is no pose 4" in arms.go("next")
    assert arms.stepper.state is PoseState.HOLD and arms.stepper.reached == 3


def test_another_mover_forgets_the_reached_pose():
    arms = Arms()
    arms.go(2)
    arms.until_hold()
    arms.stepper.moved_elsewhere()  # e.g. home or wbc start
    assert arms.stepper.reached is None
    arms.go("next")
    assert arms.stepper.goal == 1


def test_progress_text():
    arms = Arms()
    arms.go("next")
    arms.step()
    assert arms.stepper.progress(arms.t) == "moving to pose 1/3, 2 s left"
    arms.until_hold()
    assert arms.stepper.progress(arms.t).startswith("reached pose 1/3")
