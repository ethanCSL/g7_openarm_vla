"""The recorder: rows to a recording, its checks, the terminal loop, and once over DDS."""

import argparse
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from g7_openarm_contact import cli, config, recording, synthetic
from g7_openarm_contact.recorder import TrialStreams, assemble, inspect, mocap_times
from g7_openarm_optitrack.config import OptiTrackConfig
from g7_openarm_optitrack.kinematics import TcpKinematics

HERE = Path(__file__).parent
META = {"trial": "a"}


@pytest.fixture(scope="module")
def cfg():
    return config.load(HERE.parents[2] / "contact_data.toml")


def rows(seconds: float = 4.0, clock: float = 0.0) -> dict[str, list[tuple]]:
    """What TrialStreams keeps; the OptiTrack driver's clock is ``clock`` s ahead."""
    rng = np.random.default_rng(0)
    out = {}
    t = 1.8e9 + np.arange(int(seconds * 120)) / 120
    for body in ("base", "left", "right", "bolt", "nut"):
        arrival = t + 0.006 + rng.uniform(0, 0.003, len(t))
        place = rng.normal(1.0, 5e-5, (len(t), 3))
        out[f"mocap_{body}"] = [
            (a, stamp + clock, *p, 1.0, 0.0, 0.0, 0.0)
            for a, stamp, p in zip(arrival, t, place, strict=True)
        ]
    t = 1.8e9 + np.arange(int(seconds * 100)) / 100
    state = np.arange(48) + rng.normal(0, 1e-3, (len(t), 48))
    cmd = np.arange(72) + rng.normal(0, 1e-3, (len(t), 72))
    out["state"] = [(a, *state[i], i, 3, 1.0, 0.0, 0.0, 0.0) for i, a in enumerate(t)]
    out["cmd"] = [(a, *cmd[i], i) for i, a in enumerate(t)]
    return out


def test_rows_become_a_recording_the_pipeline_can_load(tmp_path, cfg):
    rec = assemble(rows(), META)
    assert inspect(rec, cfg, robot=True, hands=True) == []
    rec.save(tmp_path / "a.npz")
    assert [p.name for p in tmp_path.iterdir()] == ["a.npz"]  # nothing half-written is left
    back = recording.load(tmp_path / "a.npz")
    first = {k: v[0].round().astype(int).tolist() for k, v in back.state.data.items()}
    assert first["q"] == list(range(14)) and first["grip"] == [14, 15]
    assert first["dq"] == list(range(16, 30)) and first["grip_dq"] == [30, 31]
    assert first["tau"] == list(range(32, 46)) and first["grip_tau"] == [46, 47]
    first = {k: v[0].round().astype(int).tolist() for k, v in back.cmd.data.items()}
    assert first["kp"] == list(range(42, 56)) and first["grip"] == [70, 71]
    assert back.extra["state_tick"][:3].tolist() == [0, 1, 2]
    assert back.meta["mocap_clock"] == "stamp" and back.meta["mocap_clock_offset_s"] == 0.0


def test_hand_targets_and_odometry_are_kept_where_they_are_sent(tmp_path, cfg):
    kept = rows()
    assert not any(k.startswith(("target", "policy", "odom")) for k in assemble(kept, META).extra)
    t = [row[0] for row in kept["cmd"]]
    kept["target"] = [(a, *range(19)) for a in t]
    kept["odom"] = [(a, *range(13)) for a in t]
    rec = assemble(kept, META)
    assert inspect(rec, cfg, robot=True, hands=True) == []
    rec.save(tmp_path / "a.npz")
    extra = recording.load(tmp_path / "a.npz").extra
    assert extra["target_t"].tolist() == t and extra["odom_t"].tolist() == t
    assert extra["target_right"][0].tolist() == list(range(7, 14))
    assert extra["target_grip"][0].tolist() == [14, 15]
    assert extra["target_look_at"][0].tolist() == [16, 17, 18]
    assert extra["odom_pose"][0].tolist() == list(range(7))
    assert extra["odom_twist"][0].tolist() == list(range(7, 13))


def test_a_recording_of_another_task_needs_no_bolt_or_nut(tmp_path, cfg):
    kept = rows()
    kept["mocap_cup"] = kept.pop("mocap_nut")
    del kept["mocap_bolt"]
    rec = assemble(kept, META)
    assert inspect(rec, cfg, True, True, ["left", "cup"]) == []
    assert inspect(rec, cfg, True, True, ["lid"]) == ["lid: no frames"]
    rec.save(tmp_path / "a.npz")
    with pytest.raises(ValueError, match="bolt and nut"):
        recording.load(tmp_path / "a.npz")
    back = recording.load(tmp_path / "a.npz", every_body=True)
    assert set(back.mocap) == {"base", "left", "right", "cup"}


@pytest.mark.parametrize("clock", [0.0, 3600.0, -2.5])
def test_frames_land_on_this_computers_clock(clock):
    rec = assemble(rows(clock=clock), META)
    apart = rec.mocap["nut"].t[0] - rec.state.t[0]
    assert -0.001 < apart < 0.05  # within the range `process` searches
    assert np.std(np.diff(rec.mocap["nut"].t)) < 1e-5  # the stamps' even spacing is kept


def test_stamps_that_are_no_clock_are_not_used():
    arrival = 1.8e9 + np.arange(400) / 120
    assert mocap_times([np.zeros(400)], [arrival]) == ("arrival", 0.0)
    assert mocap_times([arrival[0] + np.arange(400) / 60], [arrival]) == ("arrival", 0.0)
    assert mocap_times([], []) == ("arrival", 0.0)


def test_a_frame_overtaken_on_the_network_is_dropped():
    kept = rows()
    nut = kept["mocap_nut"]
    nut[100], nut[101] = nut[101], nut[100]
    track = assemble(kept, META).mocap["nut"]
    assert np.all(np.diff(track.t) > 0) and len(track.t) == len(nut) - 1


def test_problems_are_named(cfg):
    kept = rows()
    for i in range(200, 260):  # Motive lost the nut and repeats its last pose
        kept["mocap_nut"][i] = (*kept["mocap_nut"][i][:2], *kept["mocap_nut"][199][2:])
    del kept["state"][100:140]
    kept["state"][200] = (*kept["state"][200][:50], 5, *kept["state"][200][51:])
    kept["cmd"] = []
    kept["mocap_left"] = []
    text = "\n".join(inspect(assemble(kept, META), cfg, robot=True, hands=True))
    assert "nut: tracked 88%, longest dropout 0.5 s" in text
    assert "left: no frames" in text
    assert "rt/lowcmd: no messages" in text
    assert "rt/lowstate" in text and "410 ms" in text
    assert "held the joints" in text
    assert "bolt" not in text and "base" not in text


class FakeStreams:
    """TrialStreams without DDS."""

    def __init__(self, problem: str = "") -> None:
        self.bodies = {"bolt": "bolt", "nut": "nut"}
        self.problem, self.running = problem, False

    def status(self):
        return {"nut": self.problem}

    def status_line(self):
        return "nut"

    def start(self):
        self.running = True

    def seconds(self):
        return 4.0 if self.running else 0.0

    def stop(self, meta):
        self.running = False
        kept = rows()
        return assemble({k: kept[k] for k in ("mocap_bolt", "mocap_nut")}, meta)


def loop(tmp_path, cfg, streams, *typed, **changes):
    args = {"kind": "touch", "session": "s", "batch": None, "note": "", "set": [("tilt", "2")]}
    args |= {"bolt": "left", "seconds": None, "out": tmp_path, "cfg": cfg} | changes
    keys = iter(typed)

    def press(_timeout):
        key = next(keys, EOFError)
        if isinstance(key, type):
            raise key
        return key

    cli.record_loop(streams, argparse.Namespace(**args), press)
    return sorted(tmp_path.glob("*.npz")), sorted((tmp_path / "discarded").glob("*.npz"))


def test_loop_records_and_discards(tmp_path, cfg):
    kept, gone = loop(tmp_path, cfg, FakeStreams(), None, "", None, "", "q")
    assert len(kept) == 1 and not gone
    meta = recording.load(kept[0]).meta
    assert meta["conditions"] == {"tilt": "2"} and meta["kind"] == "touch"
    assert meta["bolt_held_by"] == "left"
    kept[0].unlink()
    kept, gone = loop(tmp_path, cfg, FakeStreams(), "", "", "d", "d", "q")
    assert not kept and len(gone) == 1


@pytest.mark.parametrize("end", [KeyboardInterrupt, EOFError])
def test_loop_saves_what_is_running_when_it_is_stopped(tmp_path, cfg, end):
    assert len(loop(tmp_path, cfg, FakeStreams(), "", None, end)[0]) == 1


def test_loop_stops_by_itself_and_does_not_start_without_every_stream(tmp_path, cfg, capsys):
    assert len(loop(tmp_path, cfg, FakeStreams(), "", None, "q", seconds=3.0)[0]) == 1
    out = tmp_path / "other"
    out.mkdir()
    assert loop(out, cfg, FakeStreams("not tracked in Motive"), "", "q") == ([], [])
    assert "nut: not tracked in Motive" in capsys.readouterr().out


def test_over_dds(tmp_path, cfg):
    """The start of a trial, sent by another process on loopback domains, comes back as it was."""
    kin = TcpKinematics()
    world = synthetic.make_world(np.random.default_rng(3), kin, cfg.thread)
    source = synthetic.make_trial("dropped", 3, world, kin, cfg.thread)
    n = len(source.cmd.t)
    for i, name in enumerate(("target_left", "target_right", "odom_pose")):
        source.extra[name] = np.arange(n)[:, None] + np.arange(7) / 10 + i
    source.extra["target_grip"] = np.arange(n)[:, None] / n * [1.0, 0.5]
    source.save(tmp_path / "source.npz")
    opti = OptiTrackConfig.load()
    opti = replace(
        opti, domain_id=98, interface="lo", dds=replace(opti.dds, domain_id=97, interface="lo")
    )
    streams = TrialStreams(opti, cfg)
    assert set(streams.status().values()) == {"nothing arrives"}
    robot = subprocess.Popen(
        [sys.executable, HERE / "fake_dds.py", tmp_path / "source.npz", "97", "98", "4.5"]
    )
    try:
        deadline = time.monotonic() + 20.0
        while any(streams.status().values()):
            assert time.monotonic() < deadline, streams.status_line()
            time.sleep(0.02)
        streams.start()
        assert robot.wait(20.0) == 0
    finally:
        robot.kill()
    rec = streams.stop(META | {"bolt_held_by": "left"})
    streams.close()
    tick, cmd_tick = rec.extra["state_tick"], rec.extra["cmd_tick"]
    assert len(tick) > 300 and np.mean(np.diff(tick) == 1) > 0.98
    for key, value in rec.state.data.items():
        np.testing.assert_allclose(value, source.state.data[key][tick], atol=1e-5)
    for key, value in rec.cmd.data.items():
        np.testing.assert_allclose(value, source.cmd.data[key][cmd_tick], atol=1e-5)
    for name in ("target_left", "target_right", "target_grip", "odom_pose"):
        sent = np.searchsorted(source.extra[name][:, 0], rec.extra[name][:, 0] - 1e-9)
        assert len(sent) > 300
        np.testing.assert_allclose(rec.extra[name], source.extra[name][sent], atol=1e-9)
    assert "policy_t" not in rec.extra
    nut = source.mocap["nut"]
    zero = np.median(rec.state.t - source.state.t[tick])
    at = np.searchsorted(nut.t, rec.mocap["nut"].t - zero - 0.004)
    assert len(at) > 350
    np.testing.assert_allclose(rec.mocap["nut"].pose[50:300], nut.pose[at[50:300]], atol=1e-9)
    text = "\n".join(cli.check_recording(rec, "trial", cfg))
    assert "OptiTrack delay" in text and "rt/low" not in text
    assert "the bolt stayed where it was in the left gripper" in text
    rec.meta["bolt_held_by"] = "fixture"
    text = "\n".join(cli.check_recording(rec, "trial", cfg))
    assert "WARNING recorded with --bolt fixture, but the bolt went with the left hand" in text


@pytest.mark.parametrize(
    ("typed", "holder"),
    [([], "left"), (["--batch", "C"], "fixture"), (["--batch", "C", "--bolt", "left"], "left")],
)
def test_record_says_what_holds_the_bolt(monkeypatch, tmp_path, typed, holder):
    kept = {}
    monkeypatch.setattr(cli, "record_loop", lambda _streams, args: kept.update(vars(args)))
    monkeypatch.setattr("g7_openarm_contact.recorder.TrialStreams", lambda *_a, **_k: Quiet())
    monkeypatch.chdir(HERE.parents[2])
    cli.main(["record", "--out", str(tmp_path), *typed])
    assert kept["bolt"] == holder


class Quiet:
    def describe(self):
        return ""

    def close(self):
        pass
