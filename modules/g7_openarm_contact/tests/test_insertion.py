"""A peg into a hole and a plug into a socket, on synthetic trials whose truth is known."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from g7_openarm_contact import calibrations, cli, config, insertion, recording, synthetic, windows
from g7_openarm_contact import synthetic_insertion as made
from g7_openarm_contact.labels import ENGAGED, FACE, JAMMED, NO_CONTACT
from g7_openarm_contact.pipeline import Calibrations, process
from g7_openarm_contact.thread import ThreadCalibrationError
from g7_openarm_optitrack import se3
from g7_openarm_optitrack.kinematics import TcpKinematics

ROOT = Path(__file__).parents[3]
SEED = 3
TRIALS = {
    "peg": {"search": "travel", "missed": "still", "jam": "fixture", "lost": "travel"},
    "connector": {"straight": "still", "wedged": "travel", "stopped": "fixture", "slip": "still"},
}


@pytest.fixture(scope="module")
def kin():
    return TcpKinematics()


@pytest.fixture(scope="module", params=TRIALS)
def played(request, kin):
    """Settings, world, calibration recordings and trials of one kind of part."""
    cfg = config.load(ROOT / f"contact_{request.param}.toml")
    rng = np.random.default_rng(SEED)
    world = synthetic.make_world(rng, kin, cfg.thread)
    ruler = -1e3 * float(world.nut_in_axis[2, 3]) + 0.5  # half a millimetre off
    cfg = replace(cfg, insertion=replace(cfg.insertion, origin_to_face=ruler))
    by_hand = made.make_hand_inserted(world, cfg.insertion, rng, synthetic.Noise())
    trials = {
        name: made.make_insertion(name, SEED, world, kin, cfg.insertion, support=support)
        for name, support in TRIALS[request.param].items()
    }
    return cfg, world, by_hand, trials


@pytest.fixture(scope="module")
def processed(played, kin):
    cfg, world, by_hand, trials = played
    cal = insertion.calibrate(by_hand[0], cfg.insertion, cfg.clean, cfg.sync.hz, by_hand[1])
    cals = Calibrations(cal, synthetic.arm_calibration(world))
    return cals, {name: process(rec, cals, cfg, kin) for name, rec in trials.items()}


def test_the_axes_and_the_face_are_found(played, processed):
    cfg, world, _, _ = played
    cal = processed[0].thread
    for found, true in (
        (cal.axis_in_bolt, world.axis_in_bolt),
        (se3.inv(cal.nut_in_axis), se3.inv(world.nut_in_axis)),
    ):
        off = np.degrees(np.arccos(np.clip(found[:3, 2] @ true[:3, 2], -1, 1)))
        assert off < (1.0 if cfg.insertion.turn_play else 0.2)
        if not cfg.insertion.turn_play:  # turning showed where the axis is
            assert np.linalg.norm((se3.inv(true) @ found)[:2, 3]) < 0.3e-3
    assert np.mean(cal.touch) == pytest.approx(0.0, abs=0.5)
    assert not any("WARNING" in line for line in cal.describe())


def test_a_wrong_depth_is_reported(played):
    cfg, _, by_hand, _ = played
    wrong = replace(cfg.insertion, depth=cfg.insertion.depth + 3.0)
    cal = insertion.calibrate(by_hand[0], wrong, cfg.clean, cfg.sync.hz, by_hand[1])
    assert any("WARNING" in line and "insertion.depth" in line for line in cal.describe())


def test_a_part_that_hardly_moved_gives_no_calibration(played):
    cfg, _, by_hand, _ = played
    still = {k: replace(v, t=v.t[:150], pose=v.pose[:150]) for k, v in by_hand[0].mocap.items()}
    with pytest.raises(ThreadCalibrationError, match="pull it almost out"):
        insertion.calibrate(replace(by_hand[0], mocap=still), cfg.insertion, cfg.clean, cfg.sync.hz)


def test_outcomes_and_modes(played, processed):
    cfg, _, _, trials = played
    for name, trial in processed[1].items():
        d, truth = trial.data, synthetic.truth_at(trials[name], trial.data["t"])
        assert trial.info["outcome"] == made.EXPECTED[name], name
        seen = d["mode"] >= 0
        assert np.mean(d["mode"][seen] == truth["mode"][seen]) > 0.9, name
        assert np.any(d["mode"] == JAMMED) == (name in ("jam", "wedged")), name
        deep = np.nanmax(d["s"][d["mode"] == ENGAGED]) if np.any(d["mode"] == ENGAGED) else 0
        assert deep <= cfg.insertion.depth + 0.2
        assert d["seated"].any() == (made.EXPECTED[name] == "success"), name
        assert not trial.info["warnings"], name


def test_searching_on_the_face_and_slipping_in_the_hand_are_flagged(processed):
    trials = processed[1]
    if "search" in trials:
        d = trials["search"].data
        assert np.mean(d["spinning"][d["mode"] == FACE]) > 0.3
        assert not d["spinning"][d["mode"] == NO_CONTACT].any()
    if "slip" in trials:
        assert trials["slip"].data["slip_axial"].any()


def test_the_same_data_sets_come_out(tmp_path, played, processed):
    cfg, trials = played[0], list(processed[1].values())
    meta = windows.build(trials, tmp_path, cfg)
    assert sum(c["windows"] for c in meta["counts"].values()) > 200
    assert meta["real2sim_segments"] > 5
    for trial in trials:  # real2sim's names, for the task files of parts of any kind
        assert trial.info["mark_offset_mm"] == 0.0
        np.testing.assert_array_equal(trial.data["moving_pose"], trial.data["nut_pose"])


def test_settings_and_calibration_must_fit(played, processed, kin):
    cfg, _, _, trials = played
    rec = next(iter(trials.values()))
    with pytest.raises(ValueError, match="same kind"):
        process(rec, processed[0], replace(cfg, insertion=None), kin)


def test_console_names_and_a_folder_for_every_calibration(tmp_path, monkeypatch, capsys, kin):
    """A console recording calls the parts what Motive calls them, and says with which
    calibration it was made; a new calibration does not touch the trials of the old one."""
    monkeypatch.chdir(tmp_path)
    cfg = config.load(ROOT / "contact_peg.toml")
    rng = np.random.default_rng(SEED)
    world = synthetic.make_world(rng, kin, cfg.thread)

    def named(rec: recording.RawRecording, **meta) -> recording.RawRecording:
        mocap = dict(rec.mocap)
        mocap["hole"], mocap["peg"] = mocap.pop("bolt"), mocap.pop("nut")
        mocap["bolt"] = mocap["hole"]  # the other task's bolt lies about, seen by Motive
        return replace(rec, mocap=mocap, meta=rec.meta | meta)

    base = ["--config", str(ROOT / "contact_peg.toml")]
    synthetic.arm_calibration(world).save(Path("logs/optitrack/calibration.json"))
    ids = []
    for day in range(2):
        by_hand = made.make_hand_inserted(world, cfg.insertion, rng, synthetic.Noise())
        for name, rec in zip(("inserted", "touch"), by_hand, strict=True):
            named(rec).save(Path(f"{name}.npz"))
        cli.main([*base, "calibrate", "inserted.npz", "--touch", "touch.npz"])
        ids.append(calibrations.keep())
        assert calibrations.keep() == ids[-1]
        rec = made.make_insertion("straight", day, world, kin, cfg.insertion)
        named(rec, trial=f"peg-{day}", calibration=ids[-1]).save(Path(f"raw/peg-{day}.npz"))
    assert len(set(ids)) == 2
    cli.main([*base, "process", "raw/peg-0.npz", "raw/peg-1.npz", "--jobs", "1"])
    found = sorted(Path("logs/contact/processed").glob("*/*.npz"))
    assert [p.stem for p in found] == ["peg-0", "peg-1"]
    assert found[0].parent != found[1].parent
    # With another calibration named, the trial moves; it is never there twice.
    old = Path("logs/calibrations") / ids[0] / "peg.json"
    cli.main([*base, "process", "raw/peg-1.npz", "--thread", str(old), "--jobs", "1"])
    assert len(list(Path("logs/contact/processed").glob("*/peg-1.npz"))) == 1
    cli.main([*base, "dataset"])
    lines = Path("logs/contact/dataset/trials.jsonl").read_text().splitlines()
    assert sorted(json.loads(x)["trial"] for x in lines) == ["peg-0", "peg-1"]
    assert "success" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="record inserted"):
        cli.main([*base, "record", "threaded"])


def test_no_calibration_is_no_reason_to_lose_a_recording(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert calibrations.keep() is None
    Path("logs/contact").mkdir(parents=True)
    Path("logs/contact/thread.json").write_text("{}")
    Path("logs/calibrations").write_text("in the way")
    assert calibrations.keep() is None
    assert "WARNING" in capsys.readouterr().out
