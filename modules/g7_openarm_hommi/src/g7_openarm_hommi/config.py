from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from g7_openarm_config import BaseConfig, DDSConfig, cameras


def _bool(section: Mapping[str, Any], key: str, default: bool) -> bool:
    value = section.get(key, default)
    if type(value) is not bool:
        raise ValueError(f"hommi.{key} must be a TOML boolean, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class HommiConfig(BaseConfig):
    hz: float
    device: str
    camera_fps: int
    camera_timeout_ms: int
    latency_compensation: bool
    inference_precision: str  # "fp32" (as trained) or "fp16" (faster on the GPU)
    inference_backend: str  # "tensorrt" (engines built per machine) or "torch"
    head_camera: str  # "realsense" or "zed2", from cameras.yaml
    trajectory_speed: float  # playback speed of predicted chunks (0.5 = half speed)
    gpu_turns: bool  # policy and ZED stereo take turns on the GPU instead of sharing it
    color_correction: bool  # apply calibration/camera_color.json to head + wrist cameras
    publish_hz: float  # rt/target rate; follows [wbc].hz
    dds: DDSConfig

    def __post_init__(self) -> None:
        if self.hz <= 0.0:
            raise ValueError(f"hommi.hz must be positive, got {self.hz}")
        if self.trajectory_speed <= 0.0:
            raise ValueError(
                f"hommi.trajectory_speed must be positive, got {self.trajectory_speed}"
            )
        if self.publish_hz < self.hz:
            raise ValueError(f"wbc.hz ({self.publish_hz}) must be >= hommi.hz ({self.hz})")
        if not self.device:
            raise ValueError("hommi.device must not be empty")
        if self.camera_fps <= 0:
            raise ValueError(f"hommi.camera_fps must be positive, got {self.camera_fps}")
        if self.camera_timeout_ms <= 0:
            raise ValueError(
                f"hommi.camera_timeout_ms must be positive, got {self.camera_timeout_ms}"
            )
        if self.head_camera not in ("realsense", "zed2"):
            raise ValueError(
                f"hommi.head_camera must be 'realsense' or 'zed2', got {self.head_camera!r}"
            )
        if self.inference_precision not in ("fp32", "fp16"):
            raise ValueError(
                "hommi.inference_precision must be 'fp32' or 'fp16', "
                f"got {self.inference_precision!r}"
            )

        if self.inference_backend not in ("tensorrt", "torch"):
            raise ValueError(
                "hommi.inference_backend must be 'tensorrt' or 'torch', "
                f"got {self.inference_backend!r}"
            )

    @property
    def interval(self) -> float:
        return 1.0 / self.hz

    @property
    def action_interval(self) -> float:
        """Time between executed action steps, stretched by ``trajectory_speed``."""
        return self.interval / self.trajectory_speed

    @property
    def publish_interval(self) -> float:
        return 1.0 / self.publish_hz

    def camera_serials(self) -> dict[str, str]:
        """The serials of the D435i as cameras.yaml has them. Raises CameraError where one is
        not plugged in."""
        names = ("left", "right") if self.head_camera == "zed2" else ("head", "left", "right")
        serials = {name: self.camera_serial(name) for name in names}
        if len(set(serials.values())) != len(serials):
            raise ValueError(f"cameras.yaml: one camera is at two places: {serials}")
        return serials

    @staticmethod
    def camera_serial(name: str) -> str:
        """Of one D435i: head, left or right."""
        return cameras.serial_of(name if name == "head" else f"{name}_wrist")

    @staticmethod
    def camera_rotation(name: str) -> int:
        """Degrees clockwise until the picture of head, left or right is upright."""
        place = cameras.load().places.get(name if name == "head" else f"{name}_wrist")
        return place.rotate if place else 0

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> HommiConfig:
        section = data.get("hommi")
        if not isinstance(section, Mapping):
            raise ValueError("Missing [hommi] section")

        return cls(
            hz=float(section.get("hz", 20.0)),
            device=str(section.get("device", "cuda:0")),
            camera_fps=int(section.get("camera_fps", 30)),
            camera_timeout_ms=int(section.get("camera_timeout_ms", 1000)),
            latency_compensation=_bool(section, "latency_compensation", True),
            inference_precision=str(section.get("inference_precision", "fp16")),
            inference_backend=str(section.get("inference_backend", "tensorrt")),
            head_camera=str(section.get("head_camera", "realsense")),
            trajectory_speed=float(section.get("trajectory_speed", 1.0)),
            gpu_turns=_bool(section, "gpu_turns", True),
            color_correction=_bool(section, "color_correction", True),
            publish_hz=float((data.get("wbc") or {}).get("hz", 100.0)),
            dds=DDSConfig.from_mapping(data),
        )


config = HommiConfig.load()
