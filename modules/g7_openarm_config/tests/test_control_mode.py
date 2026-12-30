"""The control mode of one run, instead of the one in config.toml."""

import os
import subprocess
import sys

import pytest

from g7_openarm_config import general_config
from g7_openarm_config.config import CONTROL_MODE_ENV


def test_the_environment_wins_for_one_run(monkeypatch):
    kind = type(general_config)
    general = {"control_mode": "arm-only", "initial_pos": [0.0] * 7, "initial_gripper": 0.0}
    deployment = {"general": general}
    monkeypatch.delenv(CONTROL_MODE_ENV, raising=False)
    assert kind.from_mapping(deployment).control_mode == "arm-only"
    monkeypatch.setenv(CONTROL_MODE_ENV, " Base-Only ")
    assert kind.from_mapping(deployment).control_mode == "base-only"
    monkeypatch.setenv(CONTROL_MODE_ENV, "")
    assert kind.from_mapping(deployment).control_mode == "arm-only"


@pytest.mark.parametrize(
    ("mode", "told"),
    [("base-only", "True False False"), ("arm-only", "False True True"), ("wbc", "True True True")],
)
def test_it_switches_the_joints(mode, told):
    done = _layout(mode)
    assert done.stdout.strip() == told, done.stderr


def test_a_name_that_is_no_mode_is_an_error():
    done = _layout("base_only_please")
    assert done.returncode and "base_only_please" in done.stderr


def _layout(mode):
    code = (
        "from g7_openarm_utils.layout import control_layout as c;"
        "print(c.BASE_ENABLED, c.LEFT_ARM_ENABLED, c.RIGHT_ARM_ENABLED)"
    )
    env = dict(os.environ) | {CONTROL_MODE_ENV: mode}
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
