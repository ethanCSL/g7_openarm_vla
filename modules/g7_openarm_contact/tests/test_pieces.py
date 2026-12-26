"""The steps on their own, on small made-up signals."""

import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from g7_openarm_contact import config, recording
from g7_openarm_contact.clean import bridge, valid_frames
from g7_openarm_contact.config import ContactConfig
from g7_openarm_contact.holding import follow, seen_holder
from g7_openarm_contact.labels import (
    ALLOWED,
    ENGAGED,
    FACE,
    INVALID,
    JAMMED,
    NO_CONTACT,
    decode,
    lead_ratio,
    slips,
)
from g7_openarm_contact.recording import BodyTrack, RawRecording, RobotStream
from g7_openarm_contact.signals import friction_state
from g7_openarm_contact.sync import command_age, resample_command
from g7_openarm_contact.thread import axis_coordinates, screw
from g7_openarm_contact.windows import split_trials, window_ends
from g7_openarm_optitrack import se3

CONFIG = Path(__file__).parents[3] / "contact_data.toml"


@pytest.fixture(scope="module")
def cfg() -> ContactConfig:
    return config.load(CONFIG)


# ------------------------------------------------------------------ config


def test_config_rejects_unknown_missing_and_non_positive_values():
    data = tomllib.loads(CONFIG.read_text())
    config.from_mapping(data)
    for change in ({"pitch": -2.0}, {"pich": 2.0}):
        with pytest.raises(ValueError, match="thread"):
            config.from_mapping(data | {"thread": data["thread"] | change})
    for change in ({"bolt_body": ""}, {"bolt_held_by": "right"}):
        with pytest.raises(ValueError, match="record"):
            config.from_mapping(data | {"record": data["record"] | change})
    with pytest.raises(ValueError, match="sections"):
        config.from_mapping({k: v for k, v in data.items() if k != "labels"})
    with pytest.raises(ValueError, match=r"windows\.split"):
        config.from_mapping(data | {"windows": data["windows"] | {"split": [0.7, 0.2, 0.2]}})


# --------------------------------------------------------------- recording


def track(n: int = 240, hz: float = 120.0) -> BodyTrack:
    """A body that moves and turns slowly, with a little noise as every real frame has."""
    t = np.arange(n) / hz
    rng = np.random.default_rng(0)
    T = se3.from_rotvec([0.3, 0.1, -0.2], [0.1, 0.2, 0.3]) @ screw(20 * np.sin(t), 0.4 * t)
    pose = se3.to_pose(T)
    pose[:, :3] += rng.normal(size=(n, 3)) * 3e-5
    return BodyTrack(t, pose)


def test_recording_survives_the_file(tmp_path):
    body = track()
    n = 50
    data = {
        k: np.random.default_rng(1).normal(size=(n, w)) for k, w in recording.STATE_FIELDS.items()
    }
    state = RobotStream(np.arange(n) / 100, data)
    rec = RawRecording({"trial": "a", "note": "螺帽"}, {"bolt": body, "nut": body}, state)
    rec.save(tmp_path / "a.npz")
    back = recording.load(tmp_path / "a.npz")
    assert back.meta == rec.meta
    assert back.cmd is None
    np.testing.assert_array_equal(back.mocap["nut"].pose, body.pose)
    np.testing.assert_array_equal(back.state.data["tau"], data["tau"])


def test_recording_with_a_wrong_shape_is_refused(tmp_path):
    body = track()
    rec = RawRecording({"trial": "a"}, {"bolt": body, "nut": BodyTrack(body.t, body.pose[:, :6])})
    rec.save(tmp_path / "a.npz")
    with pytest.raises(ValueError, match="nut"):
        recording.load(tmp_path / "a.npz")


# ------------------------------------------------------------------- clean


def test_frames_that_are_no_measurement_are_dropped(cfg):
    body = track()
    body.pose[50:70] = body.pose[49]  # Motive repeats the last pose
    body.pose[100:104] = 0.0
    body.pose[150, :3] += 0.02  # one wrong frame
    body.pose[180:200, :3] += [0.0, 0.05, 0.0]  # two markers swapped for a while
    bad = np.zeros(len(body.t), dtype=bool)
    for a, b in ((50, 70), (100, 104), (150, 151), (180, 200)):
        bad[a:b] = True
    np.testing.assert_array_equal(valid_frames(body, cfg.clean), ~bad)


def test_marker_error_limit(cfg):
    body = track()
    body.error = np.full(len(body.t), 2e-4)
    body.error[30:40] = 5e-3
    ok = valid_frames(body, cfg.clean)
    assert not ok[30:40].any() and ok[:30].all() and ok[40:].all()


@pytest.mark.parametrize("moved", [False, True])
def test_dropout_is_bridged_only_when_the_partner_held_the_body(cfg, moved):
    hand = se3.from_pose(track().pose)
    grasp = se3.from_rotvec([0.0, 0.4, 0.0], [0.0, 0.0, 0.05])
    nut = hand @ grasp
    if moved:
        nut[130:] = nut[130:] @ se3.from_rotvec(np.zeros(3), [0.0, 0.0, 0.002])
    truth = nut.copy()
    nut[110:150] = np.eye(4)
    T = {"nut": nut, "right": hand}
    valid = {"nut": np.ones(240, dtype=bool), "right": np.ones(240, dtype=bool)}
    valid["nut"][110:150] = False
    filled = bridge(T, valid, "nut", ("right",), 100.0, cfg.clean)
    assert filled.sum() == (0 if moved else 40)
    if not moved:
        assert np.abs(T["nut"] - truth)[:, :3, 3].max() < 3e-4


def test_a_short_freeze_of_a_moving_body_is_dropped(cfg):
    body = track()
    body.pose[50:56] = body.pose[49]  # 50 ms: a moving bolt would seem to slip in the hand
    ok = valid_frames(body, cfg.clean)
    assert not ok[50:56].any() and ok[:50].all() and ok[56:].all()


# ------------------------------------------------------- what holds the bolt


def moving_hand(n: int = 400) -> np.ndarray:
    t = np.arange(n) / 100.0
    turns = [
        se3.from_rotvec([0.0, 0.3 * np.sin(x), 0.2], [0.05 * np.sin(2 * x), 0, 0.3]) for x in t
    ]
    return np.stack(turns)


def test_the_bolts_holder_is_seen_when_the_left_hand_moves():
    hand = moving_hand()
    held = hand @ se3.from_rotvec([0.1, 0.0, 0.5], [0.0, 0.03, 0.06])
    fixed = np.tile(held[0], (len(hand), 1, 1))
    assert seen_holder(hand, held, 100.0) == "left"
    assert seen_holder(hand, fixed, 100.0) == "fixture"
    assert seen_holder(np.tile(hand[0], (len(hand), 1, 1)), fixed, 100.0) is None
    held[50:200] = np.nan
    assert seen_holder(hand, held, 100.0) == "left"


@pytest.mark.parametrize("way", ["turn", "slide", "tilt"])
def test_each_way_the_bolt_slips_has_its_flag(cfg, way):
    """Between 1 s and 1.5 s: 270 deg about the axis, 5 mm along it, or 10 deg off it."""
    x = np.clip(np.arange(400) / 100.0 - 1.0, 0.0, 0.5) * 2
    in_hand = screw(
        5 * x if way == "slide" else 0 * x, np.radians(270) * x if way == "turn" else 0 * x
    )
    if way == "tilt":
        in_hand = np.stack([se3.from_rotvec([np.radians(10) * a, 0, 0], [0, 0, 0]) for a in x])
    hand = moving_hand()
    before = np.arange(400) < 100
    hold = follow("left", hand @ in_hand, hand, np.ones(400, dtype=bool), before)
    column, size = {"turn": (5, 270.0), "slide": (2, 5.0), "tilt": (3, 10.0)}[way]
    assert hold.moved[-1, column] == pytest.approx(size, abs=1e-6)
    # The same with the grasp given as a pose, seen from the middle of the slip on.
    origin = np.linalg.inv(hand[0]) @ (hand @ in_hand)[0]
    late = follow("left", (hand @ in_hand)[120:], hand[120:], np.ones(280, dtype=bool), origin)
    apart = late.moved - hold.moved[120:]
    apart[:, 5] = (apart[:, 5] + 180) % 360 - 180
    np.testing.assert_allclose(apart, 0.0, atol=1e-6)
    flags = dict(
        zip(("turn", "slide", "tilt"), slips(hold.moved, hold.closed, 100.0, cfg), strict=True)
    )
    assert flags[way][105:145].all() and not flags[way][:90].any() and not flags[way][160:].any()
    assert not any(flag.any() for name, flag in flags.items() if name != way)
    assert not slips(hold.moved, np.zeros(400, dtype=bool), 100.0, cfg)[0].any()


def test_friction_stays_when_a_joint_stops():
    q = np.concatenate([np.linspace(0, 0.1, 50), np.full(50, 0.1), np.linspace(0.1, 0.0, 50)])
    noise = np.random.default_rng(0).normal(0, 2e-4, 150)
    z = friction_state((q + noise)[:, None])[:, 0]
    assert np.all(z[40:100] > 0.95) and np.all(z[140:] < -0.95)
    # A piece of it alone, going on from where the whole was: at rest it must not forget.
    np.testing.assert_allclose(friction_state(q[70:, None], z[70:71])[:, 0], z[70:], atol=0.1)
    assert np.all(np.abs(friction_state(q[70:95, None])) < 0.1)


# --------------------------------------------------------------- bolt axis


def test_axis_coordinates_undo_a_screw_with_offset_and_tilt():
    theta = np.linspace(-7.0, 9.0, 400)  # more than two turns: must come back unwrapped
    s = 2.0 * theta / (2 * np.pi)
    T = screw(s, theta)
    tip = np.radians([1.0, -2.0])
    T[:, :3, :3] = se3.from_rotvec([*tip, 0.0], np.zeros(3))[:3, :3] @ T[:, :3, :3]
    T[:, :2, 3] = [0.3e-3, -0.1e-3]
    nut = axis_coordinates(T)
    np.testing.assert_allclose(nut.s, s, atol=1e-9)
    np.testing.assert_allclose(np.diff(nut.theta), np.diff(theta), atol=1e-6)
    np.testing.assert_allclose(nut.lateral, np.tile([0.3, -0.1], (400, 1)), atol=1e-9)
    np.testing.assert_allclose(nut.tilt, np.tile([1.0, -2.0], (400, 1)), atol=1e-3)


@pytest.mark.parametrize("engaged", [True, False])
def test_lead_ratio_needs_about_a_quarter_turn(cfg, engaged):
    rng = np.random.default_rng(3)
    hz, rate = cfg.sync.hz, np.radians(60.0)
    theta = rate * np.arange(300) / hz
    s = (cfg.thread.lead / (2 * np.pi) * theta if engaged else 0.0) + rng.normal(0, 0.05, 300)
    ratio, std = lead_ratio(s, theta, hz, cfg)
    middle = slice(80, 220)
    np.testing.assert_allclose(ratio[middle], float(engaged), atol=0.25)
    # A window of 100 ms alone would leave the ratio unknown.
    short = replace(cfg, labels=replace(cfg.labels, lead_half_windows=(0.05,)))
    assert np.min(lead_ratio(s, theta, hz, short)[1]) > 1.0
    assert np.max(std[middle]) < 0.3


# ------------------------------------------------------------------ decode


def test_decode_never_uses_an_impossible_change(cfg):
    costs = np.random.default_rng(0).uniform(0, 12, (600, 4))
    # In the air, then on the thread at once: it must have touched the bolt in between.
    costs[:300, NO_CONTACT] = 0.0
    costs[300:, ENGAGED] = 0.0
    valid = np.ones(600, dtype=bool)
    valid[450:460] = False
    mode, confidence = decode(costs, valid, cfg.sync.hz, cfg)
    assert mode[100] == NO_CONTACT and mode[400] == ENGAGED and FACE in mode
    assert np.all(mode[450:460] == INVALID) and np.all(confidence[450:460] == 0.0)
    pairs = np.stack([mode[:-1], mode[1:]], axis=1)
    pairs = pairs[np.all(pairs != INVALID, axis=1)]
    assert np.all(ALLOWED[pairs[:, 0], pairs[:, 1]])
    assert confidence[valid].min() > 0.0 and confidence.max() <= 1.0 + 1e-9


def test_decode_is_unsure_where_the_evidence_is_even(cfg):
    costs = np.full((200, 4), 12.0)
    costs[:, [FACE, JAMMED]] = 0.0
    _, confidence = decode(costs, np.ones(200, dtype=bool), cfg.sync.hz, cfg)
    assert 0.4 < confidence[100] < 0.6


# ----------------------------------------------------------------- windows


def test_split_keeps_trials_whole_and_spreads_every_outcome():
    outcomes = {f"s{i}": "success" for i in range(20)} | {f"j{i}": "jam" for i in range(20)}
    split = split_trials(outcomes, (0.7, 0.15, 0.15), 0)
    assert set(split) == set(outcomes)
    assert split == split_trials(outcomes, (0.7, 0.15, 0.15), 0)
    for kind in "sj":
        names = [split[k] for k in outcomes if k[0] == kind]
        assert [names.count(s) for s in ("train", "val", "test")] == [14, 3, 3]


def test_no_window_reaches_over_a_gap():
    n, history, horizon = 200, 50, 10
    x = np.zeros((n, 3))
    x[60] = np.nan  # a robot message missing
    y = {
        "mode": np.zeros(n, dtype=np.int8),
        "pose_ahead": np.zeros((n, horizon, 6)),
        "feed": np.zeros(n),
        "yield": np.zeros(n),
        "bolt_ahead": np.zeros((n, 6)),
    }
    y["mode"][150] = INVALID  # the nut was hidden
    ends = window_ends(x, y, history, horizon, 1)
    assert ends.min() == history - 1 and ends.max() == n - horizon - 1
    assert not np.any((ends >= 60) & (ends < 60 + history))
    assert not np.any((ends >= 150 - horizon) & (ends <= 150))
    assert 59 in ends and 110 in ends and 139 in ends and 151 in ends


def test_command_age_says_when_the_held_command_was_sent() -> None:
    sent = np.array([0.0, 0.004, 0.013, 0.021])
    stream = RobotStream(sent, {"q": np.repeat(np.arange(4.0)[:, None], 14, axis=1)})
    t = np.array([-0.001, 0.0, 0.01, 0.02, 0.03])
    age = command_age(stream, t)
    assert np.isnan(age[0])  # nothing was sent yet
    np.testing.assert_allclose(age[1:], [0.0, 0.006, 0.007, 0.009], atol=1e-12)
    # It belongs to the very command that the resampled signals hold.
    held = resample_command(stream, t[1:], 0.1)["q"][:, 0].astype(int)
    np.testing.assert_allclose(t[1:] - age[1:], sent[held], atol=1e-12)
