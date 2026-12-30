import time
from unittest.mock import Mock

import pytest
from operator_console import HELD_FOR_S, Console


@pytest.mark.parametrize("source", ["vr", "hommi", "policy"])
def test_source_handoff_and_restart(tmp_path, monkeypatch, source):
    monkeypatch.chdir(tmp_path)
    console = Console(sim=True, remote=False, replay=None)
    console.sources = ("mujoco", "vr", "hommi", "policy")
    events = []
    workers = []

    def spawn(name, module, **kwargs):
        events.append(name)
        worker = Mock()
        worker.terminate.side_effect = lambda: events.append("terminated " + name)
        worker.is_alive.return_value = True
        workers.append((name, kwargs, worker))
        return worker

    def request(command, generation=0):
        events.append(command)
        return ("HOLD", "operator hold", None, "", True)

    monkeypatch.setattr(console, "spawn", spawn)
    monkeypatch.setattr(console, "request", request)
    console.select(source)
    console.execute("wbc start")
    assert console.wbc is None  # provider still initializing
    workers[0][1]["ready"].set()
    console.execute("wbc start")
    assert workers[-1][1]["target_topic"] == console.prefix + "/" + source
    assert workers[-1][1]["generation"] == 1
    events.clear()
    console.select("mujoco")
    assert (
        events.index("hold") < events.index("terminated wbc") < events.index("terminated " + source)
    )
    assert console.wbc is None and console.run_number.value == 0
    console.mujoco_ready.set()
    console.execute("wbc start")
    assert workers[-1][1]["generation"] == 2
    assert workers[-1][1]["target_topic"] == console.prefix + "/mujoco"


@pytest.mark.parametrize(("source", "tracks"), [("mujoco", True), ("keyboard", False)])
def test_keyboard_drive_holds_the_hands(tmp_path, monkeypatch, source, tracks):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("operator_console.BASE_ENABLED", True)
    console = Console(sim=True, remote=False, replay=None)
    assert source in console.sources
    workers = []
    monkeypatch.setattr(console, "spawn", lambda *_, **kw: workers.append(kw) or Mock())
    monkeypatch.setattr(console, "request", lambda *_: ("HOLD", "", None, "", True))
    console.select(source)
    console.ready.set()
    console.execute("wbc start")
    assert workers[-1]["track_target"] is tracks


def test_residual_correction_sits_between_source_and_wbc(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    console = Console(sim=True, remote=False, replay=None)
    workers = {}

    def spawn(name, module, **kwargs):
        worker = Mock()
        worker.is_alive.return_value = True
        workers[name] = kwargs
        return worker

    monkeypatch.setattr(console, "spawn", spawn)
    monkeypatch.setattr(console, "request", lambda *_: ("HOLD", "", None, "", True))
    console.select("mujoco")
    console.mujoco_ready.set()
    console.execute("residual Setup.toml Axis.json")
    assert "No such file" in capsys.readouterr().out
    for name in ("Setup.toml", "Axis.json", "Net.pt"):
        (tmp_path / name).write_text("")
    console.execute("residual Setup.toml Axis.json")
    assert workers["residual"]["policy_topic"] == console.prefix + "/mujoco"
    assert workers["residual"]["target_topic"] == console.prefix + "/residual"
    assert workers["residual"]["net"] is None
    console.execute("residual live 0.5")  # not without a network
    assert console.residual_mode.value == 0
    console.execute("residual Setup.toml Axis.json Net.pt")
    console.execute("wbc start")
    assert console.wbc is None  # it is still loading
    workers["residual"]["ready"].set()
    console.execute("residual live 0.5")
    assert (console.residual_mode.value, console.residual_scale.value) == (2, 0.5)
    console.execute("residual live 3")
    assert console.residual_scale.value == 0.5
    console.execute("wbc start")
    assert workers["wbc"]["target_topic"] == console.prefix + "/residual"
    console.execute("residual success")  # ends the run, and its log says how it went
    assert console.wbc is None and console.residual_outcome.value == 1
    console.residual_outcome.value = 0
    console.execute("residual failure")  # there is no run that could have failed
    assert console.residual_outcome.value == 0
    console.execute("wbc start")
    console.execute("residual shadow")  # any change puts the arms on hold first
    assert console.wbc is None
    console.execute("residual off")
    console.execute("wbc start")
    assert workers["wbc"]["target_topic"] == console.prefix + "/mujoco"


def test_a_dead_residual_correction_stops_the_arms(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    console = Console(sim=True, remote=False, replay=None)
    (tmp_path / "a").write_text("")
    monkeypatch.setattr(console, "spawn", lambda *_, **__: Mock())
    monkeypatch.setattr(console, "check_core", lambda: None)
    asked = []
    monkeypatch.setattr(
        console, "request", lambda what, *_: asked.append(what) or ("HOLD", "", None, "", True)
    )
    console.select("mujoco")
    console.execute("residual a a")
    console.residual.is_alive.return_value = False
    asked.clear()
    console.check_workers()
    assert "hold" in asked
    assert console.residual is None and not console.residual_files


def test_drive_says_which_keys_are_held_and_for_how_long(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("operator_console.BASE_ENABLED", True)
    console = Console(sim=True, remote=False, replay=None)
    monkeypatch.setattr(console, "spawn", lambda *_, **__: Mock())
    monkeypatch.setattr(console, "request", lambda *_: ("HOLD", "", None, "", True))

    def held(line):
        console.execute(line)
        bits, share, until = console.held[:]
        return int(bits), share, round(until - time.monotonic(), 1)

    console.select("keyboard")
    assert held("drive w 1")[0] == 0  # nothing follows it yet
    assert capsys.readouterr().out.count("does not drive") == 0  # said ten times a second
    console.execute("drive w")
    assert "wbc start" in capsys.readouterr().out
    console.ready.set()
    console.execute("wbc start")
    assert held("drive w") == (0b1, 0.5, 0.6)  # one pulse
    assert held("drive wq 1") == (0b10001, 1.0, HELD_FOR_S)
    assert held("drive ds 0.25") == (0b1010, 0.25, HELD_FOR_S)
    capsys.readouterr()
    for wrong in ("drive x", "drive wx 1", "drive w 2", "drive w nan", "drive w x", "drive"):
        assert held(wrong)[:2] == (0b1010, 0.25)
        assert capsys.readouterr().out
    assert held("drive -")[0] == 0
    held("drive w 1")
    console.stop_tracking()
    assert console.held[0] == 0
