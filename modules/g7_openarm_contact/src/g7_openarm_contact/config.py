"""contact_data.toml as typed, validated settings (mm, deg and s, as in the file).

A file may begin with ``include = "other.toml"`` and then only holds what differs. One with an
[insertion] section is about parts that go straight into each other instead of a thread.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path("contact_data.toml")


@dataclass(frozen=True, slots=True)
class ThreadConfig:
    major: float
    pitch: float
    starts: int
    nut_height: float
    axial_play: float
    radial_play: float
    engaged_tilt: float

    @property
    def lead(self) -> float:
        """Axial feed per turn [mm]."""
        return self.pitch * self.starts


@dataclass(frozen=True, slots=True)
class InsertionConfig:
    """A part (``record.nut_body``) that goes straight into another one (``record.bolt_body``)."""

    depth: float
    chamfer: float
    seated: float
    face_radius: float
    origin_to_face: float
    radial_play: float
    tilt_play: float
    turn_play: float
    confirm: float
    jam_mm: float
    jam_free_mm: float
    jam_sigma: float
    stall_speed: float
    search_speed: float


@dataclass(frozen=True, slots=True)
class RecordConfig:
    bolt_body: str
    nut_body: str
    bolt_held_by: str

    def __post_init__(self) -> None:
        if self.bolt_held_by not in ("left", "fixture"):
            raise ValueError(
                f"record.bolt_held_by must be 'left' or 'fixture', got {self.bolt_held_by!r}"
            )


@dataclass(frozen=True, slots=True)
class SyncConfig:
    hz: float
    max_lag: float
    max_delay_std: float


@dataclass(frozen=True, slots=True)
class CleanConfig:
    frozen_repeats: int
    max_marker_error: float
    outlier_window: int
    outlier_mm: float
    outlier_deg: float
    max_speed: float
    max_turn_rate: float
    max_gap: float
    max_partner_gap: float
    partner_mm: float
    partner_deg: float


@dataclass(frozen=True, slots=True)
class SignalConfig:
    use_torque: bool
    torque_sigma: float
    grasp_open: float
    baseline_mm: float


@dataclass(frozen=True, slots=True)
class LabelConfig:
    s_sigma: float
    lateral_sigma: float
    lead_sigma: float
    lead_half_windows: tuple[float, ...]
    lead_std_target: float
    press_sigma: float
    windup_deg: float
    windup_free_deg: float
    slip_windup_deg: float
    windup_sigma: float
    stall_rate: float
    switch_cost: float
    evidence_rate: float
    slip_window: float
    slip_deg: float
    slip_mm: float
    cross_tilt: float
    drop_mm: float
    confirm_deg: float
    success_turns: float
    review_confidence: float


@dataclass(frozen=True, slots=True)
class WindowConfig:
    history: float
    horizon: float
    stride: float
    split: tuple[float, float, float]
    seed: int
    real2sim_stride: float
    real2sim_horizon: float

    def __post_init__(self) -> None:
        if len(self.split) != 3 or min(self.split) < 0 or abs(sum(self.split) - 1.0) > 1e-6:
            raise ValueError(f"windows.split must be three shares that sum to 1, got {self.split}")


@dataclass(frozen=True, slots=True)
class ContactConfig:
    thread: ThreadConfig
    record: RecordConfig
    sync: SyncConfig
    clean: CleanConfig
    signals: SignalConfig
    labels: LabelConfig
    windows: WindowConfig
    insertion: InsertionConfig | None = None

    @property
    def across(self) -> float:
        """How far off the axis [mm] the moving part can still be at the other one."""
        return self.insertion.face_radius if self.insertion else self.thread.major

    @property
    def parts(self) -> dict[str, str]:
        """What the recordings of the console call the two parts."""
        return {"bolt": self.record.bolt_body, "nut": self.record.nut_body}


_SECTIONS = {
    "thread": ThreadConfig,
    "record": RecordConfig,
    "sync": SyncConfig,
    "clean": CleanConfig,
    "signals": SignalConfig,
    "labels": LabelConfig,
    "windows": WindowConfig,
}
_OPTIONAL = {"insertion": InsertionConfig}
_MAY_BE_ZERO = {"seed", "use_torque", "split", "turn_play"}
_ANY_SIGN = {"origin_to_face"}


def _section(cls: type, name: str, data: dict[str, Any]) -> Any:
    known = {f.name for f in fields(cls)}
    if set(data) != known:
        wrong = sorted(set(data) ^ known)
        raise ValueError(f"[{name}] of the contact data config: missing or unknown keys {wrong}")
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
    for key, value in values.items():
        if name == "record":
            if not isinstance(value, str) or not value.strip("/ "):
                raise ValueError(f"{name}.{key} must be a non-empty string, got {value!r}")
            continue
        numbers = value if isinstance(value, tuple) else (value,)
        if key not in _MAY_BE_ZERO | _ANY_SIGN and not all(v > 0 for v in numbers):
            raise ValueError(f"{name}.{key} must be positive, got {value!r}")
    return cls(**values)


def from_mapping(data: dict[str, Any]) -> ContactConfig:
    missing = sorted(set(_SECTIONS) - set(data))
    if missing:
        raise ValueError(f"the contact data config lacks the sections {missing}")
    known = _SECTIONS | {k: v for k, v in _OPTIONAL.items() if k in data}
    return ContactConfig(**{n: _section(cls, n, data[n]) for n, cls in known.items()})


def _read(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        data = tomllib.load(f)
    if (base := data.pop("include", None)) is None:
        return data
    merged = _read(path.parent / base)
    for name, section in data.items():
        merged[name] = merged.get(name, {}) | section
    return merged


def load(path: str | Path = DEFAULT_PATH) -> ContactConfig:
    return from_mapping(_read(Path(path)))
