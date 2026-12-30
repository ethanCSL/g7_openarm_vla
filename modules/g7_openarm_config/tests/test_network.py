"""network.yaml: one file for every computer, and each finds its own card in it."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from g7_openarm_config import config, network
from g7_openarm_config.loader import ConfigError, load_config_file

ROOT = Path(__file__).parents[3]
TWO = "interfaces:\n  controller: enx1 # USB\n  thor: enP3\n"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.delenv(config.INTERFACE_ENV, raising=False)
    monkeypatch.setattr(network, "present", lambda: ["lo", "wlan0", "enP3"])
    (tmp_path / "config.toml").write_text('[dds]\ninterface = "eth9"\npeers = []\n')
    (tmp_path / "network.yaml").write_text(TWO)
    load_config_file.cache_clear()
    yield tmp_path
    load_config_file.cache_clear()


def interface(folder):
    load_config_file.cache_clear()
    return load_config_file(folder / "config.toml")["dds"]["interface"]


def test_each_computer_finds_its_own_card(folder, monkeypatch):
    assert interface(folder) == "enP3"
    monkeypatch.setattr(network, "present", lambda: ["lo", "enx1"])
    assert interface(folder) == "enx1"
    assert network.missing_card(folder / "network.yaml") == ""


def test_without_its_card_config_toml_decides(folder, monkeypatch):
    monkeypatch.setattr(network, "present", lambda: ["lo", "wlan0"])
    assert interface(folder) == "eth9"
    told = network.missing_card(folder / "network.yaml")
    assert "enx1, enP3" in told and "wlan0" in told and str(folder) in told
    monkeypatch.setenv(config.INTERFACE_ENV, "lo")  # somebody wants it so
    assert network.missing_card(folder / "network.yaml") == ""
    monkeypatch.delenv(config.INTERFACE_ENV)
    (folder / "network.yaml").unlink()
    assert interface(folder) == "eth9" and network.missing_card(folder / "network.yaml") == ""


@pytest.mark.parametrize(
    "text", ["", "interfaces: enP3", "interfaces:\n  thor:\n", "interfaces:\n thor: 3", "a: [", "x"]
)
def test_a_file_that_cannot_be_read_is_told(folder, text):
    (folder / "network.yaml").write_text(text)
    with pytest.raises(ConfigError, match=r"network\.yaml"):
        interface(folder)


def test_the_file_of_the_repository_can_be_read():
    assert len(network.listed(ROOT / "network.yaml")) >= 2


@pytest.mark.parametrize(("typed", "used"), [({}, "lo"), ({"G7_DDS_INTERFACE": "eth7"}, "eth7")])
def test_the_environment_still_wins(folder, typed, used):
    """In a fresh Python, as every program reads it; none of the cards is on this computer."""
    env = {k: v for k, v in os.environ.items() if k != config.INTERFACE_ENV} | typed
    (folder / "config.toml").write_text((ROOT / "config.toml").read_text())
    code = "from g7_openarm_config import dds_config; print(dds_config.interface)"
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=folder, env=env, capture_output=True, text=True
    )
    assert done.stdout.strip() == used, done.stderr


def test_a_program_that_needs_the_robot_says_what_is_missing(folder):
    env = {k: v for k, v in os.environ.items() if k != config.INTERFACE_ENV}
    (folder / "config.toml").write_text((ROOT / "config.toml").read_text())
    code = "from g7_openarm_utils.process import require_network_interface as r; r()"
    run = lambda env: subprocess.run(  # noqa: E731
        [sys.executable, "-c", code], cwd=folder, env=env, capture_output=True, text=True
    )
    assert "enx1, enP3" in (missing := run(env)).stderr and missing.returncode
    assert "unset it" in (typed := run(env | {config.INTERFACE_ENV: "lo"})).stderr
    assert typed.returncode and not run(env | {config.INTERFACE_ENV: "eth7"}).returncode
