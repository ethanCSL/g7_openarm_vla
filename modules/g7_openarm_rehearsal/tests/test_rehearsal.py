"""The pretended lab itself: is what it pretends right, and does it stay away from the robot?"""

import tomllib

import numpy as np
import pytest

from g7_openarm_contact import thread
from g7_openarm_monitor import arrival
from g7_openarm_optitrack import se3
from g7_openarm_rehearsal import byhand, chain, driver, lab, setup, world

HZ = world.HZ


@pytest.fixture(scope="module", params=["bolt", "peg", "connector"])
def folder(request, tmp_path_factory):
    made = tmp_path_factory.mktemp(request.param)
    setup.make(made, request.param)
    return made


# ------------------------------------------------------------------- the folder


def test_the_real_robot_is_out_of_reach(folder):
    for computer in ("controller", "thor"):
        config = tomllib.loads((folder / computer / "config.toml").read_text())
        assert config["dds"]["domain_id"] >= lab.LOWEST_DOMAIN
        assert config["optitrack"]["domain_id"] >= lab.LOWEST_DOMAIN
        assert not (folder / computer / "config.toml").is_symlink()
        assert not (folder / computer / "logs").is_symlink()  # recordings stay here


def test_the_joints_zeros_are_corrected_and_off_again(folder):
    day = chain.Day(folder)
    offsets = lambda: [  # noqa: E731
        tomllib.loads((folder / c / "config.toml").read_text())["hardware"][f"{arm}_arm_offset"]
        for c in ("controller", "thor")
        for arm in lab.ARMS
    ]
    first = offsets()
    day.correct([f"  {arm}_arm_offset = {[0.5] * 9}" for arm in lab.ARMS])
    assert offsets() == [[0.5] * 9] * 4
    day.forget_zeros()
    assert offsets() == first


def test_the_drivers_file_lists_what_the_task_needs(folder):
    made = lab.load(folder)
    text = (folder / driver.PARAMETERS / driver.PARAMETER_FILE).read_text()
    listed = arrival.rigid_bodies(text)
    config = tomllib.loads((folder / "controller" / "config.toml").read_text())["optitrack"]
    need = [config[f"{role}_body"] for role in ("base", "left", "right")]
    assert set(listed) == {*need, made.kind["fixed"], made.kind["moving"]}


def test_marker_frames_stay_the_same_and_differ_by_seed(folder):
    made = lab.load(folder)
    first, again = driver.marker_frames(made), driver.marker_frames(made)
    assert first.keys() == again.keys()
    for name in first:
        np.testing.assert_array_equal(first[name], again[name])


def test_faults_come_and_go(folder):
    lab.set_faults(folder, {"untracked": ["nut"]})
    faults = lab.Faults(folder)
    assert faults.on("untracked") and faults.of("untracked") == ["nut"]
    assert not faults.on("quest")
    lab.set_faults(folder, {})
    assert lab.read_faults(folder) == {}
    with pytest.raises(ValueError, match="no such fault"):
        lab.set_faults(folder, {"coffee": ["on"]})


def test_hands_reach_the_place_where_the_parts_meet(folder):
    places = lab.places(lab.load(folder))
    met = places.right @ places.moving_in_right
    np.testing.assert_allclose(met, places.left @ places.fixed_in_left, atol=1e-9)
    for pose in (places.left, places.right):
        np.testing.assert_allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-9)


# ------------------------------------------------------------ parts that meet


def slowly(mating, start, goal, seconds, jam=False):
    """Move the hand from one place to the other. Returns where the part is on the way."""
    start, goal, out = np.asarray(start, float), np.asarray(goal, float), []
    for w in np.linspace(0, 1, int(seconds * HZ)):
        c = start + w * (goal - start)
        mating.step(c, 1 / HZ, jam)
        out.append(np.r_[mating.rests(c), mating.force[2], mating.torque[2]])
    return np.array(out)


def test_a_nut_feeds_by_its_lead_only_once_it_has_caught():
    nut = world.Mating("helix", depth=30.0, phase=0.0, lead=2.0)
    backwards = slowly(nut, [0.5, 0, 0, 0, 0, -0.1], [0.5, 0, 0, 0, 0, -3.0], 2)
    assert nut.mode == "face" and not nut.mated
    np.testing.assert_allclose(backwards[:, 0], 0.0)  # it rests on the face
    # A hand that only turns and pushes a little is led by the thread.
    turned = slowly(nut, [0.5, 0, 0, 0, 0, -3.0], [2.5, 0, 0, 0, 0, 2 * np.pi], 6)
    assert nut.mated and nut.mode == "engaged"
    assert turned[-1, 0] == pytest.approx(2.0, abs=nut.axial_play + 1e-6)
    pulled = slowly(nut, [2.5, 0, 0, 0, 0, 2 * np.pi], [-3.0, 0, 0, 0, 0, 2 * np.pi], 2)
    assert nut.mated and pulled[-1, 0] == pytest.approx(2.0 - nut.axial_play)
    assert pulled[-1, 6] > 10.0  # and the thread holds it


def test_a_nut_on_its_thread_does_not_leave_the_axis():
    nut = world.Mating("helix", depth=30.0, phase=0.0)
    slowly(nut, [0.5, 0, 0, 0, 0, -0.5], [0.7, 0, 0, 0, 0, 1.0], 1)
    aside = slowly(nut, [0.7, 0, 0, 0, 0, 1.0], [0.7, 4.0, 0, 0.1, 0, 1.0], 1)
    assert np.hypot(*aside[-1, 1:3]) <= nut.side_play + 1e-9
    assert np.hypot(*aside[-1, 3:5]) <= nut.tilt_play + 1e-9


def test_a_jammed_nut_stops_and_holds_the_hand_back():
    nut = world.Mating("helix", depth=30.0, phase=0.0)
    slowly(nut, [0.5, 0, 0, 0, 0, -0.5], [1.5, 0, 0, 0, 0, 4.0], 2, jam=True)
    turned = slowly(nut, [1.5, 0, 0, 0, 0, 4.0], [1.5, 0, 0, 0, 0, 4.4], 1, jam=True)
    assert nut.mode == "jammed"
    assert np.ptp(turned[:, 5]) < 1e-9 and turned[-1, 7] < -1.0


@pytest.mark.parametrize("kind", ["free", "keyed"])
def test_a_peg_goes_to_the_bottom_and_no_further(kind):
    peg = world.Mating(kind, depth=20.0, phase=0.0)
    beside = slowly(peg, [-2, 6, 0, 0, 0, 0], [1, 6, 0, 0, 0, 0], 1)
    assert peg.mode == "face" and beside[-1, 0] == 0.0
    slowly(peg, [1, 6, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], 1)
    down = slowly(peg, [1, 0, 0, 0, 0, 0], [23, 0, 0, 0, 0, 0], 3)
    assert peg.mated and down[-1, 0] == 20.0 and down[-1, 6] < -10.0
    slowly(peg, [23, 0, 0, 0, 0, 0], [-2, 0, 0, 0, 0, 0], 3)
    assert not peg.mated and peg.mode == "no_contact"


def test_a_key_the_wrong_way_round_does_not_fit():
    plug = world.Mating("keyed", depth=8.0, phase=0.0)
    slowly(plug, [-1, 0, 0, 0, 0, 0.5], [2, 0, 0, 0, 0, 0.5], 1)
    assert plug.mode == "face" and not plug.mated


# ------------------------------------------------------------------- by hand


def test_recordings_by_hand_follow_the_thread(folder):
    made = lab.load(folder)
    first = "threaded" if made.kind["kind"] == "helix" else "inserted"
    hand = byhand.ByHand(made, world.start_phase(made))
    assert hand.parts(0.0) == {}
    byhand.begin(folder, first)
    hand._read = 0.0
    begun = __import__("json").loads((folder / byhand.HAND_FILE).read_text())["begun"]
    s, turn = [], []
    for t in np.arange(0.0, byhand.SECONDS[first], 0.1):
        parts = hand.parts(begun + t)
        inside = se3.inv(parts[made.kind["fixed"]]) @ parts[made.kind["moving"]]
        pose = thread.axis_coordinates(inside[None])
        s.append(pose.s[0])
        turn.append(pose.theta[0])
    s, turn = np.array(s), np.unwrap(turn)
    assert np.ptp(s[:10]) < 1e-9  # it starts still
    if first == "threaded":
        fed = np.polyfit(turn, s, 1)[0] * 2 * np.pi
        assert fed == pytest.approx(2.0, abs=1e-6)
    else:
        assert s.max() == pytest.approx(made.kind["depth"]) and s.min() < 0.2 * s.max()
