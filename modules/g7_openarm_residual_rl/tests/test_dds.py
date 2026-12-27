"""The programs of the laboratory against a simulated robot on loopback DDS, domain 77."""

import json
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("unitree_sdk2py")
pytest.importorskip("g7_openarm_pinnzoo")
if not sys.platform.startswith("linux"):
    pytest.skip("loopback DDS is set up for Linux", allow_module_level=True)

from g7_openarm_real2sim import poses
from g7_openarm_residual_rl import cli, node, rehearse, robot

ROOT = Path(__file__).resolve().parents[3]
PEG = ROOT / "residual_rl" / "peg.toml"
LOCAL = ["--domain", str(rehearse.DOMAIN), "--interface", "lo"]


def _stand(setup, folders, said, stop):
    """A robot that holds still and talks."""
    from g7_openarm_utils import ChannelFactoryInitialize

    ChannelFactoryInitialize(rehearse.DOMAIN, "lo")
    player = rehearse._Robot(setup, folders)
    env = player.env
    env.queue = env.reach.draws(1, 3, 0.0)
    env.reset()
    still = env.robots.hand.copy()
    for _ in range(100):  # until the motors carry the arms
        env.robots.tick(still, np.ones(1, dtype=bool))
    env._look()
    said.put((env.robots._q[0].copy(), env.robots.hand[0].copy()))
    while not stop.is_set():
        player.speak()
        time.sleep(0.01)


def _run(words, folders):
    more = [w for f in folders for w in ("--assets", str(f))]
    child = mp.get_context("spawn").Process(target=cli.main, args=([*words, *more],))
    child.start()
    child.join(40)
    if child.is_alive():
        child.terminate()
    return child.exitcode


def test_check_and_teach_listen_to_the_robot(setup_of, folders, tmp_path, capfd):
    setup, ctx = setup_of("peg"), mp.get_context("spawn")
    said, stop = ctx.Queue(), ctx.Event()
    talking = ctx.Process(target=_stand, args=(setup, folders, said, stop), daemon=True)
    talking.start()
    try:
        q, _ = said.get(timeout=30)
        assert _run(["check", str(PEG), "--seconds", "0.5", *LOCAL], folders) == 0
        # The peg's simulation does without the left arm, so only the right one can be right.
        said_of = re.search(r"that is ([0-9.]+) N at the right hand", capfd.readouterr().out)
        assert said_of is not None and float(said_of[1]) < 4.0
        out = tmp_path / "axis.json"
        words = ["teach", str(PEG), "--depth", "10", "--seconds", "0.5", "--out", str(out)]
        assert _run([*words, *LOCAL], folders) == 0
        assert re.search(r"\d+ mm and \d+ deg from where the network", capfd.readouterr().out)
        assert _run([*words, "--again", *LOCAL], folders) == 0
        assert "the mean of 2" in capfd.readouterr().out
    finally:
        stop.set()
        talking.join(5)
    hand, _ = robot.hands(node.kinematics_of(setup, folders), q)
    part = hand[1] @ poses.from_mating([setup.task.held_at, 0, 0, 0, 0, 0])
    want = part @ poses.inv(poses.from_mating([10.0, 0, 0, 0, 0, 0]))
    np.testing.assert_allclose(robot.load_axis(out, setup), want, atol=6e-4)
    assert len(robot.taught_at(out, setup).pose["moving"]) == 7


def _rehearse(said, setup, folders, out, trouble):
    said.put(rehearse.rehearse(setup, PEG, None, folders, out, "guard", 1.0, 1, 0.0, 3, trouble))


@pytest.mark.parametrize("trouble", ["", "policy"])
def test_the_node_controls_a_robot(setup_of, folders, tmp_path, trouble):
    ctx = mp.get_context("spawn")
    said = ctx.Queue()
    args = (said, setup_of("peg"), folders, tmp_path, trouble)
    child = ctx.Process(target=_rehearse, args=args)  # one DDS domain for each process
    child.start()
    (report,) = said.get(timeout=60)
    child.join(10)
    logs = list((tmp_path / "logs").glob("*.npz"))
    assert len(logs) == 1
    with np.load(logs[0]) as data:
        assert np.median(np.diff(data["t"])) == pytest.approx(0.01, abs=0.002)
        assert data["seen"].shape[1] > 100
        stopped = data["stopped"].astype(bool)
        if trouble:
            assert stopped[-1] and not stopped[0]
            at = data["measured"][stopped]
            assert np.abs(at[-1] - at[0])[:3].max() < 3.0  # mm: it stays where it is
            assert np.all(data["grip_cmd"][:, 1] < 0.5)  # and holds on
        said = json.loads(str(data["about"]))["outcome"]
    if not trouble:
        assert report["success"] and said == "success"
