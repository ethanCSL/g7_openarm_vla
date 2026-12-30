"""For every test here: these may run on the lab's computers, where console.toml names the real
robot computer. No test may reach it."""

from dataclasses import replace

import pytest

from g7_openarm_monitor.task import settings

_load = settings.load


def _without_ssh(*args):
    loaded = _load(*args)
    return replace(loaded, robot=replace(loaded.robot, ssh=""))


settings.load = _without_ssh  # also for fixtures that live longer than one test


@pytest.fixture
def as_written():
    return _load
