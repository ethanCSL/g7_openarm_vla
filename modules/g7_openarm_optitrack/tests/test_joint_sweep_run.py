"""scripts/joint_sweep.py's drive loop against a fake operator console: the order of
the lowlevel commands, and that anything but "reached" stops the run."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from g7_openarm_lowlevel.poses import allowed_range
from g7_openarm_optitrack.sweep import SweepSpec, make_plan

REPO = Path(__file__).resolve().parents[3]


def _load_script():
    path = REPO / "scripts" / "joint_sweep.py"
    module_spec = importlib.util.spec_from_file_location("joint_sweep_script", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script():
    module = _load_script()
    module.POLL_S = 0.0  # no waiting in the tests
    return module


@pytest.fixture(scope="module")
def plan():
    spec = SweepSpec(
        base=np.radians([25.0, 30.0, 15.0, -90.0, 0.0, 0.0, 0.0] * 2),
        amplitude=np.radians([30.0, 25.0, 30.0, 35.0, 60.0, 25.0, 60.0]),
        joints=(4, 5),
    )
    return make_plan(spec, *allowed_range())


class FakeConsole:
    """Answers like the lowlevel: a command starts a mode, ``status`` polls it."""

    def __init__(self, outcome=None, busy_polls=2):
        self.sent = []
        self.mode, self.reason = "HOLD", "startup"
        self.polls_left = 0
        self.busy_polls = busy_polls
        self.outcome = outcome or {}  # pose index -> (mode, reason) to end with
        self.halted = []
        self.current = None

    def check_core(self):
        pass

    def request(self, command, argument=None):
        self.sent.append((command, argument))
        if command == "home":
            self.mode, self.reason, self.current = "HOME", "homing", "home"
            self.polls_left = self.busy_polls
        elif command == "pose":
            self.mode, self.reason, self.current = "POSE", f"moving to {argument}", argument
            self.polls_left = self.busy_polls
        elif command == "hold":
            self.mode, self.reason = "HOLD", argument
        elif command == "status" and self.mode in ("HOME", "POSE"):
            self.polls_left -= 1
            if self.polls_left <= 0:
                if self.current in self.outcome:
                    self.mode, self.reason = self.outcome[self.current]
                elif self.current == "home":
                    self.mode, self.reason = "HOLD", "default pose reached"
                else:
                    self.mode, self.reason = "HOLD", f"reached pose {self.current}"
        return self.mode, self.reason, None, "", True

    def halt(self, reason="operator hold"):
        self.halted.append(reason)
        self.request("hold", reason)

    def commands(self):
        return [(c, a) for c, a in self.sent if c != "status"]


def test_homes_then_every_pose_then_initial_pos(script, plan):
    console = FakeConsole()
    script.drive(console, plan, 0.15)
    n = len(plan.poses)
    assert console.commands() == [("home", None)] + [("pose", k) for k in range(1, n + 1)] + [
        ("pose", 0)
    ]


def test_stay_ends_at_the_base(script, plan):
    console = FakeConsole()
    script.drive(console, plan, 0.15, stay=True)
    assert console.commands()[-1] == ("pose", len(plan.poses))


@pytest.mark.parametrize(
    "outcome, match",
    [
        (
            {3: ("HOLD", "stopped on the way to pose 3/9: L4 is 6.5 deg from its reference")},
            "pose 3",
        ),
        ({"home": ("HOLD", "lost feedback")}, "home"),
        ({2: ("HOLD", "pose 2/9: arms still moving 5 s after the path ended")}, "pose 2"),
    ],
)
def test_anything_but_reached_stops_the_run(script, plan, outcome, match):
    console = FakeConsole(outcome)
    with pytest.raises(script.Aborted, match=match):
        script.drive(console, plan, 0.15)
    last = (
        max(k for k in outcome if isinstance(k, int))
        if any(isinstance(k, int) for k in outcome)
        else None
    )
    sent_poses = [a for c, a in console.commands() if c == "pose"]
    if last is None:
        assert sent_poses == []
    else:
        assert sent_poses[-1] == last  # nothing sent after the failed move


def test_a_move_that_never_ends_is_held(script, plan, monkeypatch):
    monkeypatch.setattr(script, "_move_timeout", lambda a, b, speed: -1.0)
    console = FakeConsole(busy_polls=10**9)
    console.outcome = {}
    monkeypatch.setattr(script, "HOME_TIMEOUT_S", 1e9)
    console.busy_polls = 1  # home ends at once
    original = console.request

    def request(command, argument=None):
        if command == "pose":
            console.busy_polls = 10**9  # the pose move never ends
        return original(command, argument)

    console.request = request
    with pytest.raises(script.Aborted, match="took longer"):
        script.drive(console, plan, 0.15)
    assert console.halted and console.mode == "HOLD"
