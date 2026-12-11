"""The console's pose_file and pose_info requests (used by optitrack.py auto)."""

from multiprocessing import Pipe

# Reuse the lowlevel rig of the command lifecycle tests.
from test_command_lifecycle import rig  # noqa: F401

from g7_openarm_lowlevel import lowlevel_node as ll

POSES = """
[[pose]]
left  = [ -10.0, 12.0, 2.0, -115.0, 15.0, 0.0, -45.0 ]
right = [ -10.0, 12.0, -2.0, -115.0, -15.0, 0.0, -45.0 ]

[[pose]]
left  = [ -20.0, 20.0, 5.0, -100.0, 10.0, 5.0, -30.0 ]
right = [ -20.0, 20.0, -5.0, -100.0, -10.0, -5.0, -30.0 ]
"""


def request(node, ui, command, argument=None):
    ui.send((command, argument))
    node.control_loop()
    return ui.recv()


def test_pose_file_switches_the_list_and_pose_info_describes_it(rig, tmp_path):  # noqa: F811
    path = tmp_path / "two.toml"
    path.write_text(POSES)
    ui, operator = Pipe()
    with ui, operator:
        node = ll.LowLevelNode(operator=operator)
        mode, info, _, error, _ = request(node, ui, "pose_info")
        assert error == "" and info == {"file": None}  # nothing loaded yet
        mode, reason, _, error, _ = request(node, ui, "pose_file", str(path))
        assert error == "" and mode == "HOLD"
        mode, info, _, error, _ = request(node, ui, "pose_info")
        assert info["file"] == str(path) and info["count"] == 2
        assert info["state"] == "hold" and info["reached"] is None
        # the next status reply carries the reason text again
        mode, reason, *_ = request(node, ui, "status")
        assert isinstance(reason, str)
        mode, reason, _, error, _ = request(node, ui, "pose", 2)
        assert (mode, error) == ("POSE", "")
        mode, _, _, error, _ = request(node, ui, "pose_file", str(path))
        assert "hold first" in error


def test_pose_file_refuses_a_bad_list(rig, tmp_path):  # noqa: F811
    path = tmp_path / "bad.toml"
    path.write_text(POSES.replace("-115.0", "-139.0", 1))
    ui, operator = Pipe()
    with ui, operator:
        node = ll.LowLevelNode(operator=operator)
        _, _, _, error, _ = request(node, ui, "pose_file", str(path))
        assert "outside the allowed range" in error
        _, info, *_ = request(node, ui, "pose_info")
        assert info == {"file": None}
