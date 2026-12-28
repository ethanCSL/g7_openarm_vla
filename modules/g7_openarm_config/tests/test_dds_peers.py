import pytest

from g7_openarm_config import DDSConfig
from g7_openarm_config.dds_config import PEERS_ENV, parse_peers

INTERFACE_ENV = "G7_DDS_INTERFACE"


def section(**extra):
    return {"dds": {"domain_id": 0, "interface": "eth0", **extra}}


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    monkeypatch.delenv(PEERS_ENV, raising=False)
    monkeypatch.delenv(INTERFACE_ENV, raising=False)


def test_peers_from_the_config_file():
    cfg = DDSConfig.from_mapping(section(peers=["192.168.0.101", "192.168.0.102"]))
    assert cfg.peers == ("192.168.0.101", "192.168.0.102")
    assert cfg.unicast
    assert DDSConfig.from_mapping(section()).peers == ()
    assert not DDSConfig.from_mapping(section()).unicast
    assert not DDSConfig.from_mapping(section(peers=[])).unicast


def test_environment_overrides_the_config_file(monkeypatch):
    data = section(peers=["192.168.0.101"])
    monkeypatch.setenv(PEERS_ENV, "10.0.0.1, 10.0.0.2")
    assert DDSConfig.from_mapping(data).peers == ("10.0.0.1", "10.0.0.2")
    for multicast in ("none", "NONE", "", "multicast"):
        monkeypatch.setenv(PEERS_ENV, multicast)
        assert DDSConfig.from_mapping(data).peers == ()


def test_loopback_is_never_unicast(monkeypatch):
    monkeypatch.setenv(INTERFACE_ENV, "lo")
    cfg = DDSConfig.from_mapping(section(peers=["127.0.0.1"]))
    assert cfg.peers == ("127.0.0.1",)
    assert not cfg.unicast


def test_host_names_ports_and_duplicates():
    assert parse_peers(["thor1", "thor1", "10.0.0.1:7410"]) == ("thor1", "10.0.0.1:7410")


@pytest.mark.parametrize("bad", [[1], ["a b"], ["<x>"], ['x"y'], [""], "a,<b>", {"a": 1}])
def test_invalid_peers_are_rejected(bad):
    with pytest.raises(ValueError):
        DDSConfig.from_mapping(section(peers=bad))
