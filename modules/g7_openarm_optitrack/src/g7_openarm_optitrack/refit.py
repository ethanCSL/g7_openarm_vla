"""What one recording of still poses says, in two separate answers.

The markers: where the rigid bodies sit on the robot (X and Y of calibration.py) with the
joint zeros left as they are. That is all there is to find after a marker was moved or stuck
on again, and nothing but calibration.json has to change.

The joint zeros: whether offsets on J2 to J6 as well explain the poses that the fit did not
see clearly better. Only then is a zero off, and only that touches config.toml, on both
computers. This answer never goes into the calibration: offsets that were typed into
config.toml and are in the calibration too would count twice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import se3
from .calibration import DEFAULT_OFFSET_JOINTS, Calibration, cross_validate, solve
from .dataset import Recording
from .kinematics import TcpKinematics

# Fewer poses than this place the markers well, but trade the joints off against each other.
ZEROS_NEED = 20
# Offsets always fit the samples a little better. They have to help on held-out poses, by
# this much and by this share, before the zeros are said to be off.
LEAST_GAIN_MM = 0.5
LEAST_GAIN = 0.1
SIGMAS = 3.0  # an offset smaller than this many standard deviations may be none


@dataclass
class Zeros:
    offsets: dict[str, np.ndarray]  # arm -> (7,) true minus reported joint angle [rad]
    std: dict[str, np.ndarray]  # arm -> (7,) [rad], NaN for a joint that was not solved for
    before: dict[str, float]  # arm -> rms error on held-out poses [mm] with the zeros as they are
    after: dict[str, float]  # ... and with these offsets
    warnings: list[str] = field(default_factory=list)

    @property
    def sure(self) -> dict[str, list[int]]:
        """arm -> the joints (1-based) whose offset is clearly not zero."""
        return {
            arm: [
                j + 1
                for j in range(len(d))
                if np.isfinite(self.std[arm][j]) and abs(d[j]) > SIGMAS * self.std[arm][j]
            ]
            for arm, d in self.offsets.items()
        }

    @property
    def verdict(self) -> str:
        """What to do: `off`, correct them; `fine`, nothing shows that a zero is off; `unsure`,
        something is off, but these poses do not tell well enough which joint."""
        helps = any(
            self.before[arm] - self.after[arm] >= max(LEAST_GAIN_MM, LEAST_GAIN * self.before[arm])
            for arm in self.before
        )
        if not helps or not any(self.sure.values()):
            return "fine"
        return "unsure" if self.warnings else "off"


@dataclass
class Refit:
    markers: Calibration  # validated on held-out poses; no joint offsets in it
    zeros: Zeros | None  # None: too few poses to tell


def refit(rec: Recording, kin: TcpKinematics | None = None) -> Refit:
    """Every sample of ``rec`` is a pose of its own. Raises CalibrationError."""
    kin, arms = kin or TcpKinematics(), rec.arms()
    q = {arm: rec.q[arm] for arm in arms}
    marker = {arm: rec.marker_in_base_marker(arm) for arm in arms}
    screws = {arm: kin.screws(arm, q[arm]) for arm in arms}
    fk = {arm: screws[arm].fk for arm in arms}
    markers = solve(fk, marker, q=q)
    markers.sources = [str(rec.path)]
    poses = np.arange(len(rec))
    if len(rec) < ZEROS_NEED:
        markers.validation = cross_validate(fk, marker, poses)
        return Refit(markers, None)

    joints = DEFAULT_OFFSET_JOINTS
    both = cross_validate(fk, marker, poses, screws, joints)
    without, with_ = both["without_offsets"], both.pop("with_offsets")
    markers.validation = both
    found = solve(fk, marker, screws, joints, q=q)
    std = {}
    for arm in arms:
        # Of the two estimates the larger: neither is sure of what the model leaves out.
        folds = with_[arm]["offset_jackknife_std_deg"]
        std[arm] = found.offset_std[arm].copy()
        for name, degrees in folds.items():
            j = int(name.removeprefix("J")) - 1
            std[arm][j] = max(std[arm][j], np.radians(degrees))
    zeros = Zeros(
        offsets={arm: found.offsets(arm) for arm in arms},
        std=std,
        before={arm: without[arm]["rms_mm"] for arm in arms},
        after={arm: with_[arm]["rms_mm"] for arm in arms},
        warnings=found.offset_fit["warnings"],
    )
    return Refit(markers, zeros)


def moved(old: Calibration, new: Calibration) -> dict[str, tuple[float, float]]:
    """How far each rigid body sits from where the old calibration had it: "base" on
    base_link, "left" and "right" on their gripper. [mm, deg]"""

    def apart(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        rel = se3.inv(a) @ b
        return (
            1000.0 * float(np.linalg.norm(b[:3, 3] - a[:3, 3])),
            float(se3.angle_deg(rel[None])[0]),
        )

    bodies = {
        "base": (se3.inv(old.base_link_in_base_marker), se3.inv(new.base_link_in_base_marker))
    }
    bodies |= {
        arm: (old.marker_in_tcp[arm], new.marker_in_tcp[arm])
        for arm in new.arms
        if arm in old.marker_in_tcp
    }
    return {body: apart(*frames) for body, frames in bodies.items()}
