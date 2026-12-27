"""Known weights on a gripper: the compliance and the torque scale that come out."""

import json

import numpy as np
import pytest

from g7_openarm_contact import weights
from g7_openarm_contact.recording import RawRecording, RobotStream
from g7_openarm_optitrack.kinematics import TcpKinematics

KIN = TcpKinematics()
KP = np.array([70.0, 70.0, 70.0, 60.0, 10.0, 10.0, 10.0])
POSE = np.radians([-16.0, 21.0, -13.0, -115.0, -4.0, -6.0, 0.0])
OWN = np.array([3.0, -2.0, 0.5, 4.0, 0.1, 0.2, 0.0])  # Nm, the arm's own weight


def hung(
    kg, arm="right", scale=1.0, friction=0.0, moving=0.0, slides=0.0, told_arm=None, told_kg=None
):
    """Springs of KP between command and joints, and a weight at the TCP."""
    J = weights.jacobian(KIN, arm, POSE)
    load = J.T @ np.array([0, 0, -kg * weights.GRAVITY])
    q = POSE + (load + friction) / KP
    t = np.arange(0, 4, 0.01)
    side = slice(7, 14) if arm == "right" else slice(0, 7)
    state, cmd = np.zeros((len(t), 14)), np.zeros((len(t), 14))
    tau = np.zeros((len(t), 14))
    state[:, side] = q + moving * t[:, None]
    cmd[:, side] = POSE + slides * t[:, None]
    tau[:, side] = OWN - scale * load
    told = {"arm": told_arm or arm, "kg": told_kg or str(kg)}
    meta = {"trial": f"weight-{kg}", "conditions": told}
    return RawRecording(
        meta, {}, RobotStream(t, {"q": state, "tau": tau}), RobotStream(t, {"q": cmd})
    )


def fit(*recordings):
    return weights.fit([weights.read(r) for r in recordings], KIN)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_a_spring_is_measured(arm):
    (found,) = fit(*(hung(kg, arm) for kg in (0, 0.2, 0.5, 1.0)))
    J = weights.jacobian(KIN, arm, POSE)
    expected = (J @ np.diag(1 / KP) @ J.T)[2, 2] * 1e3
    assert found.mm_per_n == pytest.approx(expected, rel=0.05)
    assert found.scatter_mm < 0.3  # the arm bends far enough for its Jacobian to change
    assert found.friction_n < 0.1
    assert found.torque_ratio == pytest.approx(1.0, abs=0.02)
    assert found.newtons == pytest.approx([1.96, 4.91, 9.81], abs=0.01)
    assert not any("WARNING" in line for line in found.describe())


def test_motors_that_tell_half_are_not_trusted():
    (found,) = fit(*(hung(kg, scale=0.5) for kg in (0, 0.5, 1.0)))
    assert found.torque_ratio == pytest.approx(0.5, abs=0.02)
    assert "WARNING" in found.describe()[-1]


def test_friction_shows_in_the_empty_recordings():
    (found,) = fit(hung(0), hung(0.5), hung(1.0), hung(0, friction=0.5))
    assert found.scatter_mm > 0.5


def test_friction_takes_up_the_first_newtons():
    """A load that friction holds back in part, joint by joint, along the pull."""
    held = 1.5 / weights.GRAVITY  # kg
    loads = [hung(kg - held) for kg in (0.3, 0.5, 0.8)]
    for rec, kg in zip(loads, (0.3, 0.5, 0.8), strict=True):
        rec.meta["conditions"]["kg"] = str(kg)
    (found,) = fit(hung(0), *loads)
    assert found.friction_n == pytest.approx(1.5, abs=0.1)


@pytest.mark.parametrize(
    ("recordings", "says"),
    [
        ([hung(0.5), hung(1.0)], "kg=0"),
        ([hung(0)], "no weight was held"),
        ([hung(0), hung(1.0, moving=0.01, slides=0.01)], "a lighter one"),
        ([hung(0), hung(0.5, moving=0.05)], "moved"),
        ([hung(0, told_arm="middle")], "arm=left"),
        ([hung(0), hung(0.5, told_kg="much")], "kg=0.5"),
    ],
)
def test_what_cannot_be_used_is_refused(recordings, says):
    with pytest.raises(weights.WeightsError, match=says):
        fit(*recordings)


def test_an_arm_that_slides_down_tells_its_limit():
    (found,) = fit(hung(0), hung(0.2), hung(0.5), hung(1.0, moving=0.01, slides=0.01))
    assert len(found.newtons) == 2 and found.too_much_n == pytest.approx(9.81)
    assert any("slid down under 9.8 N" in line for line in found.describe())


def test_saved_by_arm(tmp_path):
    found = fit(*(hung(kg) for kg in (0, 1.0)))
    weights.save(found, tmp_path / "x" / weights.WEIGHTS_FILE)
    assert set(json.loads((tmp_path / "x" / weights.WEIGHTS_FILE).read_text())) == {"right"}
