from unittest.mock import Mock

import pytest
from operator_console import Console


@pytest.mark.parametrize("source", ["vr", "hommi"])
def test_source_handoff_and_restart(tmp_path, monkeypatch, source):
    monkeypatch.chdir(tmp_path)
    console = Console(sim=True, remote=False, replay=None)
    console.sources = ("mujoco", "vr", "hommi")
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
