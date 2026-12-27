"""The monitor: what it says of the robot and OptiTrack, whatever the task, stream health,
the page, and that it can neither command the robot nor be asked to."""

import http.client
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from g7_openarm_contact.recording import BodyTrack, RawRecording, RobotStream
from g7_openarm_monitor.task import demo, export, monitor, server
from g7_openarm_monitor.task.monitor import GAPS, LOST, OK, Monitor, stream_health
from g7_openarm_monitor.task.recorder import read_status
from g7_openarm_monitor.task.sources import ReplaySource

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
SEED = 5


@pytest.fixture(scope="module")
def made():
    names = ["knocked", "hidden", "blocked", "free"]
    recs, arms = demo.recordings(names, SEED, ROOT / "contact_data.toml")
    return dict(zip(names, recs, strict=True)), arms


@pytest.fixture(scope="module")
def trials(made):
    return made[0]


@pytest.fixture(scope="module")
def said(made):
    recs, arms = made
    return {name: export.reports(rec, arms) for name, rec in recs.items()}


def alerts(report, start=0.0, stop=1e3):
    return {a["code"] for s in report["snaps"] if start < s["t"] < stop for a in s["alerts"]}


# ------------------------------------------------------------- mocap and the arms


def test_a_knocked_marker_is_told_from_the_joint_angles(said):
    off = {arm: [] for arm in ("left", "right")}
    for snap in said["knocked"]["snaps"]:
        for arm, far in snap["feed"]["off"].items():
            if far and snap["t"] > 16.0:
                off[arm].append(far[0])
    assert np.median(off["left"]) < 12 and np.median(off["right"]) > monitor.OFF_MM
    assert "off" not in alerts(said["knocked"], stop=15.0)
    (told,) = [
        e["alert"]
        for s in said["knocked"]["snaps"]
        for e in s["events"]
        if e["event"] == "alert" and e["alert"]["code"] == "off"
    ]
    assert told["arm"] == "right"


def test_an_arm_that_is_blocked_is_told(said):
    assert "held_back" in alerts(said["blocked"], start=15.0)
    assert not alerts(said["free"]) & {"held_back", "off", "stream"}


def test_an_object_that_is_not_needed_raises_no_alert(made, said):
    lost = [a for s in said["hidden"]["snaps"] for a in s["alerts"] if a["code"] == "stream"]
    assert lost and {(a["what"], a["why"]) for a in lost} == {("object_2", "untracked")}
    recs, arms = made
    source = ReplaySource(recs["hidden"])
    watch = Monitor(source, arms)
    watch.needed = lambda body: body != "object_2"
    snaps = [watch.step(source.start + t) for t in np.arange(13.0, 18.0, 0.2)]
    assert "stream" not in alerts({"snaps": snaps})
    assert min(s["streams"]["object_2"]["tracked"] for s in snaps) < 0.75  # but it is shown
    assert "stream_lost" in {e["event"] for s in snaps for e in s["events"]}


def test_every_rigid_body_is_shown_under_its_name(said):
    for report in said.values():
        snap = report["snaps"][30]
        assert list(snap["streams"]) == [
            "state",
            "cmd",
            "base",
            "left",
            "right",
            "object_1",
            "object_2",
        ]
        assert set(snap["feed"]["pose"]) == {"left", "right", "object_1", "object_2"}


def test_arms_are_reported_without_any_calibration(trials):
    source = ReplaySource(trials["free"])
    watch = Monitor(source)
    now = source.start + 3.0
    snap = watch.step(now)
    assert {"level": "info", "code": "no_arms"} in snap["alerts"]
    assert snap["feed"]["off"] == {"left": None, "right": None}
    state, cmd = source.rec.state, source.rec.cmd
    q = state.data["q"][np.searchsorted(state.t, now, side="right") - 1]
    lag = cmd.data["q"][np.searchsorted(cmd.t, now, side="right") - 1] - q
    np.testing.assert_allclose(snap["arms"]["q"], np.degrees(q), atol=0.06)
    np.testing.assert_allclose(snap["arms"]["lag"], np.degrees(lag), atol=0.006)


# --------------------------------------------------------------------- streams


def streams(seconds=3.0, **changes):
    t = np.arange(int(seconds * 100)) / 100
    pose = np.concatenate(
        [np.random.default_rng(0).normal(1, 1e-4, (len(t), 3)), np.ones((len(t), 4)) / 2], axis=1
    )
    mocap = {b: BodyTrack(t, pose.copy()) for b in ("base", "left", "right", "cup", "lid")}
    robot = RobotStream(t, {"q": np.zeros((len(t), 14))})
    parts = {"mocap": mocap, "state": robot, "cmd": robot} | changes
    return RawRecording({}, **parts)


def test_stream_health():
    now = 3.0
    rec = streams()
    assert {h["level"] for h in stream_health(rec, now, ["cup", "lid"]).values()} == {OK}
    rec.mocap["lid"].pose[250:] = rec.mocap["lid"].pose[250]  # Motive repeats the last pose
    rec.mocap["cup"].pose[:] = 0.0
    rec.mocap["left"] = BodyTrack(rec.mocap["left"].t[:200], rec.mocap["left"].pose[:200])
    hole = np.r_[0:275, 283:300]
    rec.cmd = RobotStream(rec.cmd.t[hole], {"q": rec.cmd.data["q"][hole]})
    rec.state = None
    health = stream_health(rec, now, ["cup", "lid"])
    assert [health[k]["why"] for k in ("lid", "cup")] == ["untracked"] * 2
    assert [health[k]["why"] for k in ("left", "state")] == ["silent"] * 2
    assert [health[k]["level"] for k in ("lid", "left", "state")] == [LOST] * 3
    assert health["base"]["tracked"] == 1.0 and 0.8 < health["lid"]["tracked"] < 0.85
    assert health["cmd"]["level"] == GAPS and health["base"]["level"] == OK


def test_lost_stream_is_told_once_and_when_it_is_back(trials):
    source = ReplaySource(trials["free"])
    track = source.rec.mocap["object_1"]
    a, b = source.start + 2.0, source.start + 4.0
    keep = (track.t < a) | (track.t > b)
    mocap = source.rec.mocap | {"object_1": BodyTrack(track.t[keep], track.pose[keep])}
    source.rec = RawRecording(source.rec.meta, mocap, source.rec.state, source.rec.cmd)
    watch = Monitor(source)
    events = []
    for now in np.arange(source.start + 1.0, source.start + 6.0, 1 / monitor.UPDATE_HZ):
        events += watch.step(now)["events"]
    told = [(e["event"], e["what"]) for e in events]
    assert told == [("stream_lost", "object_1"), ("stream_back", "object_1")]
    assert 2.0 < events[0]["t"] < 3.3 and 4.0 < events[1]["t"] < 4.6


# -------------------------------------------------------------------- recorder


def test_recorder_state_reaches_the_page(trials, tmp_path):
    file = tmp_path / "recorder.json"
    source = ReplaySource(trials["free"])
    watch = Monitor(source, None, file)

    def step(state=None, **status):
        if state:
            status = {"state": state, "updated": time.time(), "last": None} | status
            file.write_text(json.dumps(status))
        snap = watch.step(source.start + 2.0)
        return snap["recorder"], [e["event"] for e in snap["events"]]

    assert step() == (None, [])
    assert step("ready")[1] == []
    assert step("recording", seconds=1.0)[1] == ["rec_start"]
    assert step("saving")[1] == []
    assert step("ready", last={"file": "a.npz", "checks": ["WARNING gap", "fine"]})[1] == [
        "rec_saved"
    ]
    assert step("recording")[1] == ["rec_start"]
    file.write_text(json.dumps({"state": "recording", "updated": time.time() - 10.0}))
    assert step() == (None, ["rec_gone"])
    file.write_text("{half")
    assert read_status(file) is None


# ---------------------------------------------------------------------- server


@pytest.fixture
def served(trials):
    task, http_server = server.serve(Monitor(ReplaySource(trials["free"])), "127.0.0.1", 0)
    yield task, http_server.server_address[1]
    http_server.shutdown()


def ask(port, method, path):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request(method, path)
    return connection.getresponse()


def events_of(response, count):
    out = []
    while len(out) < count:
        name = response.readline().decode().removeprefix("event: ").strip()
        data = json.loads(response.readline().decode().removeprefix("data: "))
        assert response.readline() == b"\n"
        out.append((name, data))
    return out


def test_a_browser_gets_the_page_and_every_report(served):
    task, port = served
    for path in ("/", "/style.css", "/app.js"):
        assert ask(port, "GET", path).status == 200
    task.update()
    task.update()
    stream = ask(port, "GET", "/events")
    threading.Timer(0.2, task.update).start()
    (a, hello), (b, past), (c, new) = events_of(stream, 3)
    assert (a, b, c) == ("hello", "snaps", "snaps")
    assert len(hello["joints"]) == len(hello["limits"]) == 14
    assert len(past) == 2 and len(new) == 1 and new[0]["t"] > past[-1]["t"]


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH"])
def test_a_browser_cannot_send_anything(served, method):
    assert ask(served[1], method, "/events").status == 501


def test_no_other_file_is_served(served):
    for path in ("/index.html", "/../server.py", "/%2e%2e/server.py", "/logs"):
        assert ask(served[1], "GET", path).status == 404


# ------------------------------------------------------------------- one file


@pytest.mark.parametrize("demo", [False, True])
def test_exported_page_needs_nothing_else(tmp_path, said, demo):
    out = tmp_path / "new" / "page.html"
    one = said["blocked"] | {"name": "</script><b>"}
    export.write_page([one], out, demo=demo)
    page = out.read_text(encoding="utf-8")
    assert not re.search(r"""(?:src|href)=["'](?!#|data:)|url\((?!#|data:)|@import""", page)
    assert page.count("</script>") == 2  # the data did not end its element
    name = "TASK_DEMO" if demo else "TASK_REPLAY"
    data = page.split(f"window.{name}=", 1)[1].split(";</script>", 1)[0]
    assert json.loads(data) == json.loads(json.dumps([one], allow_nan=False))


def test_every_panel_has_a_place():
    page = (server.PAGE / "index.html").read_text(encoding="utf-8")
    script = (server.PAGE / "layout.js").read_text(encoding="utf-8")
    panels = re.findall(r'<section data-panel="(\w+)"', page)
    known, usual = script.split("const PANELS = {", 1)[1].split("const USUAL = ", 1)
    assert sorted(re.findall(r"^  (\w+): \[", known, re.M)) == sorted(panels)
    assert sorted(re.findall(r', "(\w+)"\]', usual.split(");\n\n", 1)[0])) == sorted(panels)


def test_page_draws_its_formulas_from_latex():
    page = (server.PAGE / "index.html").read_text(encoding="utf-8")
    script = "".join(p.read_text(encoding="utf-8") for p in server.PAGE.glob("*.js"))
    drawn = set(re.findall(r'<symbol id="m-([\w-]+)"[^>]*data-tex="[^"]+"', page))
    used = set(re.findall(r'<x-math name="([\w-]+)"', page + script))
    assert used and used | set("xyz") <= drawn  # curves.js draws these on its canvas


# ------------------------------------------------------------------- over DDS


def endpoints(domain, kind, seconds=0.0, until=None):
    """(topic, participant) of every reader or writer on a loopback domain, but this one."""
    from cyclonedds.builtin import (
        BuiltinDataReader,
        BuiltinTopicDcpsPublication,
        BuiltinTopicDcpsSubscription,
    )

    topic = {"readers": BuiltinTopicDcpsSubscription, "writers": BuiltinTopicDcpsPublication}
    reader = BuiltinDataReader(domain, topic[kind])
    found, deadline = set(), time.monotonic() + seconds
    while True:
        new = {(s.topic_name, str(s.participant_key)) for s in reader.take(200)}
        found |= {(name, who) for name, who in new if not name.startswith("DCPS")}
        if time.monotonic() > deadline or (until and until <= {name for name, _ in found}):
            return found
        time.sleep(0.05)


def test_over_dds_it_shows_the_robot_and_has_no_way_to_command_it(tmp_path, made):
    from cyclonedds.domain import Domain, DomainParticipant

    from g7_openarm_optitrack.stream import _domain_xml

    recs, arms = made
    recs["free"].save(tmp_path / "source.npz")
    arms.save(tmp_path / "arms.json")
    domains = [Domain(d, _domain_xml("lo")) for d in (95, 96)]
    robot_side, opti_side = DomainParticipant(95), DomainParticipant(96)
    watch = subprocess.Popen(
        [
            sys.executable,
            "-u",
            HERE / "run_live.py",
            "95",
            "96",
            "live",
            "--port",
            "0",
            "--arms",
            tmp_path / "arms.json",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    robot = None
    try:
        lines = iter(watch.stdout.readline, "")
        port = next(int(m[1]) for x in lines if (m := re.search(r"localhost:(\d+)/", x)))
        robot_sends = {"rt/lowstate", "rt/lowcmd", "rt/wbctarget", "rt/odom"}
        listens = {*robot_sends, "rt/policytarget"}
        reads = endpoints(robot_side, "readers", 10.0, listens)
        assert listens == {name for name, _ in reads}
        roles = ("base_link", "openarm_left", "openarm_right")
        poses = {f"rt/pose_stamped/{b}" for b in roles}
        assert poses == {name for name, _ in endpoints(opti_side, "readers", 10.0, poses)}
        assert (
            endpoints(robot_side, "writers", 1.0) == endpoints(opti_side, "writers", 1.0) == set()
        )
        stream = ask(port, "GET", "/events")
        (_, hello), _ = events_of(stream, 2)
        assert hello["kind"] == "live"

        player = ROOT / "modules/g7_openarm_contact/tests/fake_dds.py"
        robot = subprocess.Popen([sys.executable, player, tmp_path / "source.npz", "95", "96", "6"])
        writes, seen, watchers = set(), [], {who for _, who in reads}
        deadline = time.monotonic() + 25.0
        while robot.poll() is None and time.monotonic() < deadline:
            seen += [snap for _, snaps in events_of(stream, 1) for snap in snaps]
            writes |= endpoints(robot_side, "writers") | endpoints(opti_side, "writers")
        # The monitor's subscriptions and the fake robot's publishers are both seen here, so
        # a publisher of the monitor would be as well.
        poses |= {f"rt/pose_stamped/object_{i}" for i in (1, 2)}
        assert robot_sends | poses == {name for name, _ in writes}
        assert not watchers & {who for _, who in writes}
    finally:
        watch.terminate()
        watch.wait(5.0)
        if robot:
            robot.kill()
    assert seen[0]["arms"] is None and "stream" in {a["code"] for a in seen[0]["alerts"]}
    good = [s for s in seen if all(h["level"] != LOST for h in s["streams"].values())]
    assert len(good) > 15
    # Nobody told it of the objects: it finds them when Motive begins to send them.
    assert "object_1" not in seen[0]["streams"] and "object_1" in good[-1]["streams"]
    assert good[-1]["arms"]["lag"]
    assert any(pose for snap in good[-5:] for pose in snap["feed"]["pose"]["object_2"])
    assert any(snap["feed"]["off"]["left"] for snap in good[-5:])
    del domains
