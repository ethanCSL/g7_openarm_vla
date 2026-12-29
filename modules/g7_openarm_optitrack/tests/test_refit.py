"""Markers and joint zeros told apart, and the change of config.toml on both computers."""

import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.dataset import Recording
from g7_openarm_optitrack.hardware import command_elsewhere, config_offsets, corrected
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_optitrack.refit import moved, refit

ARMS = ("left", "right")
LO = np.radians([-30.0, 5.0, -14.0, -125.0, -60.0, -30.0, -60.0])
HI = np.radians([60.0, 65.0, 44.0, -35.0, 60.0, 30.0, 60.0])
CONFIG = Path(__file__).parents[3] / "config.toml"
KIN = TcpKinematics()


def turned(rng, angle: float, offset: float) -> np.ndarray:
    axis = rng.normal(size=3)
    return se3.from_rotvec(axis * angle / np.linalg.norm(axis), rng.uniform(-1, 1, 3) * offset)


def frames(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"base": turned(rng, 1.5, 0.3), **{arm: turned(rng, 1.0, 0.08) for arm in ARMS}}


def recorded(where: dict[str, np.ndarray], n: int, zeros_deg: float = 0.0) -> Recording:
    """Still poses with the bodies at ``where``; every other joint zero off by ``zeros_deg``."""
    rng = np.random.default_rng(n)
    world, off = turned(rng, 1.0, 1.0), np.radians(zeros_deg) * np.array([0, 1, 0, -1, 0, 1, 0])
    noise = lambda: turned(rng, np.radians(0.03), 1e-4)  # noqa: E731
    q = {arm: rng.uniform(LO, HI, (n, 7)) for arm in ARMS}
    mocap = {"base": np.stack([se3.to_pose(world @ noise()) for _ in range(n)])}
    for arm in ARMS:
        bodies = world @ where["base"] @ KIN.tcp(arm, q[arm] + off) @ where[arm]
        mocap[arm] = np.stack([se3.to_pose(T @ noise()) for T in bodies])
    return Recording(Path("x-static.csv"), np.arange(n, dtype=float), q, mocap)


def test_moved_markers_are_found_and_the_joint_zeros_left_alone():
    where = frames(1)
    old = refit(recorded(where, 28), KIN)
    where["right"] = where["right"] @ se3.from_rotvec(np.radians([0, 0, 8.0]), [0.012, 0, 0])
    new = refit(recorded(where, 24), KIN)
    apart = moved(old.markers, new.markers)
    assert apart["right"] == pytest.approx((12.0, 8.0), abs=0.6)
    assert max(apart["left"][0], apart["base"][0]) < 1.0
    for found in (old, new):
        assert found.zeros.verdict == "fine"
        assert max(found.zeros.before.values()) < 1.0


def test_joint_zeros_that_are_off_are_told_apart_from_the_markers():
    found = refit(recorded(frames(2), 28, zeros_deg=1.5), KIN)
    zeros = found.zeros
    assert zeros.verdict == "off"
    for arm in ARMS:
        assert zeros.before[arm] > 3.0 > 1.0 > zeros.after[arm]
        assert np.degrees(zeros.offsets[arm]) == pytest.approx(
            [0, 1.5, 0, -1.5, 0, 1.5, 0], abs=0.2
        )
        assert {2, 4, 6} <= set(zeros.sure[arm])
        # Typed into config.toml they would count twice if the calibration had them too.
        assert not found.markers.offsets(arm).any()


def test_few_poses_place_the_markers_and_say_nothing_of_the_zeros():
    found = refit(recorded(frames(3), 12), KIN)
    assert found.zeros is None
    assert found.markers.validation["without_offsets"]["left"]["rms_mm"] < 1.0


def shell(command: str) -> str:
    return subprocess.run(["bash", "-c", command], capture_output=True, text=True).stdout


def test_both_computers_get_the_same_offsets(tmp_path):
    text = CONFIG.read_text()
    change = {arm: np.radians([0, 1.25, 0, -0.5, 0, 2.0, 0]) for arm in ARMS}
    rows = config_offsets(change, tomllib.loads(text)["hardware"])
    here = corrected(text, rows)
    before, after = (tomllib.loads(t)["hardware"] for t in (text, here))
    for arm in ARMS:
        for j in range(9):
            expected = before[f"{arm}_arm_offset"][j]
            if j < 7:
                expected += before[f"{arm}_arm_direction"][j] * change[arm][j]
            assert after[f"{arm}_arm_offset"][j] == pytest.approx(expected, abs=1e-6)
    assert [a for a, b in zip(text.splitlines(), here.splitlines(), strict=True) if a != b] == [
        line for line in text.splitlines() if "_arm_offset" in line
    ]

    there = tmp_path / "config.toml"
    there.write_text(text)
    command = command_elsewhere(text, rows, str(tmp_path))
    assert "left_arm_offset" in shell(command)
    assert there.read_text() == here
    assert (tmp_path / "config.toml.before").read_text() == text
    # A second time, or on a computer whose offsets were others, nothing is changed.
    assert "NOT CHANGED" in shell(command)
    assert there.read_text() == here
    with pytest.raises(ValueError, match="left_arm_offset"):
        corrected("[hardware]\n", rows)
