"""CycloneDDS set-up of the robot DDS domain: multicast or unicast to fixed peers.

unitree_sdk2py's ChannelFactory gives CycloneDDS a configuration that only names
the network interface and leaves multicast on. Discovery then goes to
239.255.0.1, and so does the data of a topic that several processes on one
computer read (rt/lowstate on the controller). A switch with IGMP snooping but
no querier, or a network card with a bad multicast filter, drops that after a
few minutes, while ping and everything unicast keep working.

With [dds] peers set (g7_openarm_config.DDSConfig.peers, or G7_DDS_PEERS),
ChannelFactoryInitialize below gives CycloneDDS a configuration without any
multicast: discovery is sent by unicast to every listed address, on the ports of
participant indices 0..MAX_AUTO_PARTICIPANT_INDEX, and the data go by unicast to
whoever matched. Every computer lists every computer's robot-LAN address, its
own included: the processes on one computer find each other through it. Both
computers must use it, a unicast-only computer and a multicast one do not find
each other. Without peers, or on "lo" (simulation), nothing changes.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from xml.sax.saxutils import quoteattr

LOOPBACK = "lo"
# Processes of one computer on the robot domain, each with its own participant
# index (that is, its own unicast ports). CycloneDDS's default is 9; at most 119.
MAX_AUTO_PARTICIPANT_INDEX = 30
# Like unitree_sdk2py's template: the effective configuration of the last
# process that started (grep AllowMulticast /tmp/cdds.LOG).
TRACE_FILE = "/tmp/cdds.LOG"

_lock = threading.Lock()
_announced = False


def uses_unicast(interface: str | None, peers: Sequence[str]) -> bool:
    return bool(peers) and interface not in (None, "", LOOPBACK)


def unicast_config_xml(
    interface: str,
    peers: Sequence[str],
    *,
    max_participant_index: int = MAX_AUTO_PARTICIPANT_INDEX,
    trace_file: str | None = TRACE_FILE,
) -> str:
    """CycloneDDS (0.10) configuration: one interface, no multicast, unicast
    discovery to ``peers``."""
    if not peers:
        raise ValueError("unicast DDS needs at least one peer address")
    if not 0 <= max_participant_index < 120:
        raise ValueError(f"max_participant_index must be 0..119, got {max_participant_index}")
    peer_lines = "\n".join(f"                <Peer Address={quoteattr(p)}/>" for p in peers)
    tracing = ""
    if trace_file:
        tracing = f"""
        <Tracing>
            <Verbosity>config</Verbosity>
            <OutputFile>{_text(trace_file)}</OutputFile>
        </Tracing>"""
    return f"""<?xml version="1.0" encoding="UTF-8" ?>
<CycloneDDS>
    <Domain Id="any">
        <General>
            <Interfaces>
                <NetworkInterface name={quoteattr(interface)} priority="default" multicast="false"/>
            </Interfaces>
            <AllowMulticast>false</AllowMulticast>
        </General>
        <Discovery>
            <ParticipantIndex>auto</ParticipantIndex>
            <MaxAutoParticipantIndex>{int(max_participant_index)}</MaxAutoParticipantIndex>
            <Peers>
{peer_lines}
            </Peers>
        </Discovery>{tracing}
    </Domain>
</CycloneDDS>"""


def _text(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def describe(domain_id: int, interface: str | None, peers: Sequence[str]) -> str:
    if uses_unicast(interface, peers):
        return (
            f"DDS domain {domain_id}: {interface}, unicast peers {', '.join(peers)} "
            "(no multicast)"
        )
    where = interface or "interface chosen by CycloneDDS"
    return f"DDS domain {domain_id}: {where}, multicast"


def ChannelFactoryInitialize(
    id: int = 0,
    networkInterface: str | None = None,
    peers: Sequence[str] | None = None,
) -> None:
    """unitree_sdk2py's ChannelFactoryInitialize, but unicast when peers are set.

    ``peers`` defaults to g7_openarm_config.dds_config.peers (config.toml [dds]
    peers, or G7_DDS_PEERS). Like unitree's, it raises when CycloneDDS refuses
    the configuration, and does nothing once the process has a channel factory.
    """
    from unitree_sdk2py.core import channel

    if peers is None:
        from g7_openarm_config import dds_config

        peers = dds_config.peers
    peers = tuple(peers)
    unicast = uses_unicast(networkInterface, peers)

    global _announced
    with _lock:
        template = channel.ChannelConfigHasInterface
        if unicast:
            assert networkInterface is not None
            # ChannelFactory.Init fills "$__IF_NAME__$" into this module global;
            # the unicast configuration already names the interface.
            channel.ChannelConfigHasInterface = unicast_config_xml(
                networkInterface, peers, trace_file=TRACE_FILE
            )
        try:
            channel.ChannelFactoryInitialize(id, networkInterface)
        finally:
            channel.ChannelConfigHasInterface = template
        if not _announced:
            if networkInterface != LOOPBACK:
                print(describe(id, networkInterface, peers if unicast else ()), flush=True)
            elif why := _card_missing():
                print(f"DDS stays on this computer (lo): {why}.", flush=True)
            _announced = True


def _card_missing() -> str:
    from g7_openarm_config import find_config_path
    from g7_openarm_config.network import NETWORK_FILENAME, missing_card

    return missing_card(find_config_path().with_name(NETWORK_FILENAME))
