"""The robot domain's CycloneDDS set-up (g7_openarm_utils.dds).

The last test starts two processes that talk over unicast only, on DDS domain
77 and the loopback by default. To try a real network card instead (nothing
leaves the computer when the peer is its own address):

    G7_DDS_TEST_INTERFACE=enx7cc2c65314b0 G7_DDS_TEST_PEER=192.168.0.101 \\
        uv run pytest modules/g7_openarm_utils/tests/test_dds.py
"""

import os
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET

import pytest

from g7_openarm_utils import dds

TEST_DOMAIN = 77


def test_unicast_configuration_has_no_multicast():
    xml = dds.unicast_config_xml("enp1s0", ["192.168.0.101", "thor1:7410"], trace_file=None)
    domain = ET.fromstring(xml.encode()).find("Domain")
    nic = domain.find("General/Interfaces/NetworkInterface")
    assert nic.get("name") == "enp1s0"
    assert nic.get("multicast") == "false"
    assert domain.find("General/AllowMulticast").text == "false"
    assert domain.find("Discovery/ParticipantIndex").text == "auto"
    assert int(domain.find("Discovery/MaxAutoParticipantIndex").text) == (
        dds.MAX_AUTO_PARTICIPANT_INDEX
    )
    peers = [p.get("Address") for p in domain.findall("Discovery/Peers/Peer")]
    assert peers == ["192.168.0.101", "thor1:7410"]
    assert domain.find("Tracing") is None
    traced = ET.fromstring(dds.unicast_config_xml("e", ["a"], trace_file="/tmp/x&y").encode())
    assert traced.find("Domain/Tracing/OutputFile").text == "/tmp/x&y"


def test_unicast_needs_peers():
    with pytest.raises(ValueError):
        dds.unicast_config_xml("enp1s0", [])


@pytest.mark.parametrize(
    "interface, peers, unicast",
    [
        ("eth0", ("10.0.0.1", "10.0.0.2"), True),
        ("eth0", (), False),
        ("lo", ("127.0.0.1",), False),
        (None, ("10.0.0.1",), False),
    ],
)
def test_initialize_goes_unicast_only_with_peers_off_the_loopback(
    monkeypatch, interface, peers, unicast
):
    from unitree_sdk2py.core import channel

    original = channel.ChannelConfigHasInterface
    seen = []

    def fake_initialize(domain_id, network_interface):
        seen.append((domain_id, network_interface, channel.ChannelConfigHasInterface))

    monkeypatch.setattr(channel, "ChannelFactoryInitialize", fake_initialize)
    monkeypatch.setattr(dds, "_announced", False)
    dds.ChannelFactoryInitialize(3, interface, peers)

    (domain_id, network_interface, template), = seen
    assert (domain_id, network_interface) == (3, interface)
    if unicast:
        assert "<AllowMulticast>false</AllowMulticast>" in template
        assert all(f'Address="{p}"' in template for p in peers)
    else:
        assert template is original
    assert channel.ChannelConfigHasInterface is original


def test_announces_the_mode_once(monkeypatch, capsys):
    from unitree_sdk2py.core import channel

    monkeypatch.setattr(channel, "ChannelFactoryInitialize", lambda *args: None)
    monkeypatch.setattr(dds, "_announced", False)
    dds.ChannelFactoryInitialize(0, "eth0", ("10.0.0.1", "10.0.0.2"))
    dds.ChannelFactoryInitialize(0, "eth0", ("10.0.0.1", "10.0.0.2"))
    out = capsys.readouterr().out.splitlines()
    assert out == ["DDS domain 0: eth0, unicast peers 10.0.0.1, 10.0.0.2 (no multicast)"]


CHILD = textwrap.dedent(
    """
    import sys, time
    from unitree_sdk2py.core import channel
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
    from g7_openarm_utils import dds

    role, domain, nic, peer, trace = sys.argv[1:6]
    dds.TRACE_FILE = trace
    if nic == "lo":
        # the wrapper never goes unicast on the loopback: hand the template over
        channel.ChannelConfigHasInterface = dds.unicast_config_xml(nic, [peer], trace_file=trace)
        channel.ChannelFactoryInitialize(int(domain), nic)
    else:
        dds.ChannelFactoryInitialize(int(domain), nic, [peer])
    if role == "sub":
        got = []
        sub = channel.ChannelSubscriber("rt/g7_dds_unicast_test", String_)
        sub.Init(lambda msg: got.append(msg.data), 0)
        print("ready", flush=True)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and len(got) < 20:
            time.sleep(0.05)
        print(f"received {len(got)}", flush=True)
    else:
        pub = channel.ChannelPublisher("rt/g7_dds_unicast_test", String_)
        pub.Init()
        for i in range(600):
            pub.Write(String_(data=str(i)))
            time.sleep(0.05)
    """
)


def test_two_processes_talk_over_unicast_only(tmp_path):
    nic = os.environ.get("G7_DDS_TEST_INTERFACE", "lo")
    peer = os.environ.get("G7_DDS_TEST_PEER", "127.0.0.1")
    trace = tmp_path / "cdds-sub.log"

    def start(role, log):
        return subprocess.Popen(
            [sys.executable, "-c", CHILD, role, str(TEST_DOMAIN), nic, peer, str(log)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    sub = start("sub", trace)
    pub = None
    try:
        announced = f"DDS domain {TEST_DOMAIN}: {nic}, unicast peers {peer} (no multicast)"
        lines = [sub.stdout.readline().strip()]
        assert lines[-1] in ("ready", announced), lines
        while lines[-1] != "ready":
            lines.append(sub.stdout.readline().strip())
            assert lines[-1], lines
        pub = start("pub", tmp_path / "cdds-pub.log")
        out, _ = sub.communicate(timeout=40)
    finally:
        sub.kill()
        if pub is not None:
            pub.kill()
            pub.wait()
    assert "received 20" in out, out

    # CycloneDDS took the configuration (its trace lists the effective settings).
    log = trace.read_text()
    assert "AllowMulticast" in log, log[:2000]
    allow = [line for line in log.splitlines() if "General/AllowMulticast" in line]
    assert allow and all("false" in line for line in allow), allow
    assert any(peer in line for line in log.splitlines() if "Peer" in line), log[:2000]
