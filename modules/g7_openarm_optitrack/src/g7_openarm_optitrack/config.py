from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from g7_openarm_config import BaseConfig, DDSConfig


@dataclass(frozen=True, slots=True)
class OptiTrackConfig(BaseConfig):
    domain_id: int
    interface: str
    topic_prefix: str
    base_body: str
    left_body: str
    right_body: str
    dds: DDSConfig

    def __post_init__(self) -> None:
        if type(self.domain_id) is not int or self.domain_id < 0:
            raise ValueError(
                f"optitrack.domain_id must be a non-negative int, got {self.domain_id!r}"
            )
        if not isinstance(self.interface, str):
            raise ValueError(f"optitrack.interface must be str, got {self.interface!r}")
        for name in ("topic_prefix", "base_body", "left_body", "right_body"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip("/ "):
                raise ValueError(f"optitrack.{name} must be a non-empty string")

    def body(self, role: str) -> str:
        """Motive rigid-body name of a role: "base", "left" or "right"."""
        return {"base": self.base_body, "left": self.left_body, "right": self.right_body}[role]

    def topic(self, role: str) -> str:
        """DDS topic of the driver's ROS 2 topic /<topic_prefix>/<body>.

        ROS 2 prefixes every topic name with "rt/" on the wire, so CycloneDDS
        reads the driver's geometry_msgs/PoseStamped without rclpy.
        """
        return f"rt/{self.topic_prefix.strip('/')}/{self.body(role)}"

    def with_overrides(
        self,
        domain_id: int | None = None,
        interface: str | None = None,
        topic_prefix: str | None = None,
    ) -> OptiTrackConfig:
        changes: dict[str, Any] = {}
        if domain_id is not None:
            changes["domain_id"] = domain_id
        if interface is not None:
            changes["interface"] = interface
        if topic_prefix is not None:
            changes["topic_prefix"] = topic_prefix
        return replace(self, **changes)

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any],
    ) -> OptiTrackConfig:
        section = data.get("optitrack")

        if not isinstance(section, Mapping):
            raise ValueError("Missing [optitrack] section")

        return cls(
            domain_id=section.get("domain_id", 0),
            interface=str(section.get("interface", "")).strip(),
            topic_prefix=section.get("topic_prefix", "pose_stamped"),
            base_body=section.get("base_body", "base_link"),
            left_body=section.get("left_body", "openarm_left"),
            right_body=section.get("right_body", "openarm_right"),
            dds=DDSConfig.from_mapping(data),
        )


def enabled_arms() -> tuple[str, ...]:
    """The arms that config.toml's control_mode moves; both where it moves none."""
    from g7_openarm_utils.layout import LEFT_ARM_ENABLED, RIGHT_ARM_ENABLED

    arms = (("left", LEFT_ARM_ENABLED), ("right", RIGHT_ARM_ENABLED))
    return tuple(arm for arm, on in arms if on) or tuple(arm for arm, _ in arms)
