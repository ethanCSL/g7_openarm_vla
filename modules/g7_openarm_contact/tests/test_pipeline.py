"""The whole way, on synthetic trials whose truth is known. These numbers say that the
program does what it should; they are no estimate of how well it does on the robot."""

import json
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from g7_openarm_contact import config, synthetic, thread, windows
from g7_openarm_contact.labels import ENGAGED, JAMMED
from g7_openarm_contact.pipeline import Calibrations, Processed, process
from g7_openarm_contact.signals import FreeMotionModel
from g7_openarm_optitrack.kinematics import TcpKinematics

CONFIG = Path(__file__).parents[3] / "contact_data.toml"
SEED = 7
JAMS = ("jam", "cross_thread", "nut_jam", "bolt_jam")
# What happens, and what holds the bolt meanwhile.
TRIALS = {
    "success": "travel",
    "jam": "still",
    "cross_thread": "counter",
    "spin": "fixture",
    "dropped": "still",
    "nut_jam": "fixture",
    "bolt_slip": "counter",
    "bolt_push": "still",
    "bolt_jam": "travel",
    "bolt_lost": "travel",
}


@pytest.fixture(scope="module")
def cfg():
    return config.load(CONFIG)


@pytest.fixture(scope="module")
def kin():
    return TcpKinematics()


@pytest.fixture(scope="module")
def world(cfg, kin):
    return synthetic.make_world(np.random.default_rng(SEED), kin, cfg.thread)


@pytest.fixture(scope="module")
def hand_turned(cfg, world):
    rng = np.random.default_rng(SEED)
    return synthetic.make_hand_turned(world, cfg.thread, rng, synthetic.Noise())


@pytest.fixture(scope="module")
def free_trial(cfg, kin, world):
    return synthetic.make_trial("free", SEED, world, kin, cfg.thread, support="travel")


@pytest.fixture(scope="module")
def cals(cfg, world, hand_turned, free_trial):
    threaded, touch = hand_turned
    cal = thread.calibrate(threaded, cfg.thread, cfg.clean, cfg.sync.hz, touch)
    free = FreeMotionModel.fit([(free_trial.state.data, free_trial.cmd.data)])
    return Calibrations(cal, synthetic.arm_calibration(world), free)


@pytest.fixture(scope="module")
def recordings(cfg, kin, world):
    return {
        scenario: synthetic.make_trial(scenario, SEED, world, kin, cfg.thread, support=support)
        for scenario, support in TRIALS.items()
    }


@pytest.fixture(scope="module")
def processed(cfg, kin, cals, recordings):
    return {s: process(rec, cals, cfg, kin) for s, rec in recordings.items()}


# -------------------------------------------------------------- calibration


def test_thread_calibration_finds_the_axes_the_lead_and_the_touch_depth(cfg, world, cals):
    cal = cals.thread
    assert cal.measured_lead == pytest.approx(cfg.thread.lead, rel=0.03)
    inv = np.linalg.inv
    for found, true in (
        (cal.axis_in_bolt, world.axis_in_bolt),
        (inv(cal.nut_in_axis), inv(world.nut_in_axis)),
    ):
        assert np.degrees(np.arccos(np.clip(found[:3, 2] @ true[:3, 2], -1, 1))) < 0.2
    assert cal.touch[0] == pytest.approx(world.touch - world.climb, abs=0.3)
    assert cal.touch[1] == pytest.approx(world.touch, abs=0.3)


def test_a_wrong_pitch_is_reported(cfg, hand_turned):
    fine = replace(cfg.thread, pitch=1.5)
    cal = thread.calibrate(hand_turned[0], fine, cfg.clean, cfg.sync.hz)
    assert any("WARNING" in line for line in cal.describe())


def test_calibrations_survive_the_file(tmp_path, cals):
    cals.thread.save(tmp_path / "thread.json")
    back = thread.ThreadCalibration.load(tmp_path / "thread.json")
    np.testing.assert_allclose(back.axis_in_bolt, cals.thread.axis_in_bolt, atol=1e-6)
    assert back.touch == pytest.approx(cals.thread.touch)
    cals.free.save(tmp_path / "free.json")
    back = FreeMotionModel.load(tmp_path / "free.json")
    np.testing.assert_allclose(back.pull, cals.free.pull, atol=1e-5)
    np.testing.assert_allclose(back.torque_sigma, cals.free.torque_sigma, atol=1e-5)
    pickle.dumps(cals)  # `process` hands them to worker processes


# -------------------------------------------------------------------- trials


def test_delay_is_found_without_a_calibration(world, processed):
    for trial in processed.values():
        assert trial.info["delay_ms"] == pytest.approx(world.delay * 1e3, abs=1.5)


@pytest.mark.parametrize("scenario", TRIALS)
def test_outcome_and_modes(scenario, recordings, processed):
    trial = processed[scenario]
    assert trial.info["outcome"] == synthetic.EXPECTED[scenario]
    truth = synthetic.truth_at(recordings[scenario], trial.data["t"])
    seen = trial.data["mode"] >= 0
    assert np.mean(trial.data["mode"][seen] == truth["mode"][seen]) > 0.85
    assert trial.data["cross_thread"].any() == (scenario == "cross_thread")
    assert np.any(trial.data["mode"] == JAMMED) == (scenario in JAMS)
    assert trial.info["bolt_held_by"] == ("fixture" if TRIALS[scenario] == "fixture" else "left")
    assert not trial.info["warnings"]


def test_the_bolt_slipping_in_the_left_gripper_is_seen(recordings, processed):
    for scenario, trial in processed.items():
        d, truth = trial.data, recordings[scenario].truth
        flagged = d["bolt_turn"] | d["bolt_slide"] | d["bolt_tilt"]
        at = np.clip(np.searchsorted(truth["t"], d["t"]), 0, len(truth["t"]) - 1)
        true = (truth["bolt_slip"][at] > 0.5) & (d["t"] >= truth["t"][0])
        if scenario.startswith("bolt_"):
            assert np.mean(flagged[true]) > 0.5, scenario
        assert np.mean(flagged[~true]) < 0.02, scenario
    shift = processed["bolt_push"].info["bolt_shift"]
    assert shift["slid_mm"] == pytest.approx(recordings["bolt_push"].truth["bolt_s"].max(), abs=0.5)
    turned = np.degrees(np.abs(recordings["bolt_jam"].truth["bolt_t"]).max())
    assert processed["bolt_jam"].info["bolt_shift"]["turned_deg"] == pytest.approx(turned, abs=3.0)
    assert "bolt_lost" in {e["event"] for e in processed["bolt_lost"].info["events"]}


def test_a_moving_left_hand_is_no_wind_up(processed):
    """Joint friction makes a moving hand lag; the free-motion recording tells how much."""
    for scenario in ("success", "bolt_slip"):
        d = processed[scenario].data
        turning = (d["mode"] == ENGAGED) & d["grasped"]
        assert np.nanpercentile(np.abs(d["windup"][turning]), 90) < 2.5


def test_the_recording_is_not_believed_about_what_holds_the_bolt(cfg, kin, cals, recordings):
    for scenario, said in (("success", "fixture"), ("nut_jam", "left")):
        rec = recordings[scenario]
        trial = process(replace(rec, meta=rec.meta | {"bolt_held_by": said}), cals, cfg, kin)
        assert trial.info["bolt_held_by"] != said
        assert trial.info["outcome"] == synthetic.EXPECTED[scenario]
        assert any(repr(said) in w for w in trial.info["warnings"])


def test_every_drop_is_found_once(recordings, processed):
    count = 0
    for scenario, rec in recordings.items():
        trial = processed[scenario]
        found = [e["t"] for e in trial.info["events"] if e["event"] == "drop"]
        # Not where Motive lost the nut or the bolt just then.
        t, seen = trial.data["t"], trial.data["mode"] >= 0
        true = [x for x in rec.truth["drops"] if seen[np.abs(t - x) < 0.1].all()]
        np.testing.assert_allclose(found, true, atol=0.1)
        count += len(true)
    assert count >= 8


def test_the_thread_makes_the_feed_more_exact(recordings, processed):
    score = synthetic.Score.empty()
    score.add(recordings["success"], processed["success"])
    fitted, measured = np.sqrt(score.feed[:2] / score.feed[2])
    assert fitted < 0.5 * measured
    assert any("outcome right in 1 of 1" in line for line in score.describe())


def test_a_cross_threaded_nut_is_not_moved_onto_the_thread(processed):
    d = processed["cross_thread"].data
    crossed = d["cross_thread"].astype(bool)
    off = np.abs(d["s"] - d["s_raw"])[crossed]
    assert np.nanmedian(off) < 0.1 and np.nanpercentile(off, 99) < 0.4


def test_without_a_robot_stream_the_thread_is_still_labelled(cfg, kin, cals, recordings):
    rec = replace(recordings["success"], state=None, cmd=None)
    trial = process(rec, replace(cals, delay=0.0), cfg, kin)
    assert np.mean(trial.data["mode"] == ENGAGED) > 0.2
    assert not np.any(trial.data["mode"] == JAMMED)
    assert any("jams" in w for w in trial.info["warnings"])
    assert windows.usable(trial) is not None


def test_torque_can_count_as_evidence(cfg, kin, cals, recordings):
    using = replace(cfg, signals=replace(cfg.signals, use_torque=True))
    trial = process(recordings["success"], cals, using, kin)
    assert trial.info["outcome"] == "success"


# ------------------------------------------------------------------ data sets


def test_data_sets(tmp_path, cfg, processed):
    trials = list(processed.values())
    trials[0].save(tmp_path / "one.npz")
    trials[0] = Processed.load(tmp_path / "one.npz")
    spread = replace(cfg, windows=replace(cfg.windows, split=(0.6, 0.2, 0.2)))
    meta = windows.build(trials, tmp_path, spread)
    assert len(meta["features"]) == 78
    assert len(meta["flags"]) == 7
    assert set(meta["split"]) == {t.trial for t in trials}
    counted = 0
    for part in windows.SPLITS:
        if not meta["counts"][part]["windows"]:
            continue
        data = windows.ContactWindows(tmp_path / "contact" / f"{part}.npz", meta["history"])
        counted += len(data)
        batch = data.batch(np.arange(len(data)))
        assert batch["x"].shape == (len(data), 50, 78)
        assert batch["pose_ahead"].shape == (len(data), 10, 6)
        assert batch["torque_residual_ahead"].shape == (len(data), 10, 14)
        np.testing.assert_allclose(batch["feed"], batch["pose_ahead"][:, -1, 0], atol=1e-5)
        assert batch["bolt_ahead"].shape == (len(data), 6)
        assert batch["bolt_in_hand"].dtype == bool
        for name in ("x", "pose_ahead", "yield", "feed", "bolt_ahead"):
            assert np.all(np.isfinite(batch[name]))
        assert batch["mode"].min() >= 0
        # No window reaches into the trial before its own.
        starts = data.arrays["trial_start"]
        own = starts[np.searchsorted(starts, data.ends, side="right") - 1]
        assert np.all(data.ends - meta["history"] + 1 >= own)
    assert counted > 500

    segments = np.load(tmp_path / "real2sim.npz")
    n = len(segments["trial"])
    assert n > 20 and meta["real2sim_segments"] == n
    assert segments["state_q"].shape == (n, 51, 14) and segments["cmd_kp"].shape == (n, 50, 14)
    in_hand = segments["bolt_in_hand"]
    assert 0 < in_hand.sum() < n
    assert np.all(np.isfinite(segments["nut_in_right"]))
    assert np.all(np.isfinite(segments["bolt_in_left"]) == in_hand[:, None, None])
    lines = [json.loads(x) for x in (tmp_path / "trials.jsonl").read_text().splitlines()]
    assert {x["trial"]: x["outcome"] for x in lines} == {t.trial: t.info["outcome"] for t in trials}
