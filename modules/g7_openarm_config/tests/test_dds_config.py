import pytest

from g7_openarm_config import DDSConfig, config


def test_python_defaults_and_deployment_overrides(monkeypatch):
    monkeypatch.delenv(config.INTERFACE_ENV, raising=False)
    monkeypatch.setattr(config, "DEFAULT_DOMAIN_ID", 21)
    monkeypatch.setattr(config, "DEFAULT_INTERFACE", "robot0")

    assert DDSConfig.from_mapping({}) == DDSConfig(21, "robot0")
    assert DDSConfig.from_mapping({"dds": {"domain_id": 12}}) == DDSConfig(12, "robot0")
    deployment = {"dds": {"interface": "controller0"}}
    assert DDSConfig.from_mapping(deployment) == DDSConfig(21, "controller0")
    monkeypatch.setenv(config.INTERFACE_ENV, "enp2s0")
    assert DDSConfig.from_mapping(deployment) == DDSConfig(21, "enp2s0")


@pytest.mark.parametrize("section", [None, [], {"domain_id": True}, {"domain_id": -1}])
def test_invalid_override_is_rejected(section):
    with pytest.raises(ValueError):
        DDSConfig.from_mapping({"dds": section})
