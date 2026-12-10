from unittest.mock import Mock

from operator_console import Console


def test_pose_command_halts_first_and_reports_the_end(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    console = Console(sim=True, remote=False, replay=None)
    console.core = [Mock(is_alive=Mock(return_value=True))]
    sent = []
    replies = {
        "hold": ("HOLD", "operator hold", None, "", True),
        "pose": ("POSE", "moving to pose 1/22, 3 s left", None, "", True),
        "status": ("POSE", "moving to pose 1/22, 1 s left", None, "", True),
    }

    def request(command, argument=None):
        sent.append((command, argument))
        return replies[command]

    monkeypatch.setattr(console, "request", request)
    console.execute("pose next")
    assert sent == [("hold", "operator hold"), ("pose", "next")]
    assert "POSE: moving to pose 1/22" in capsys.readouterr().out
    console.check_workers()
    assert console.posing
    replies["status"] = ("HOLD", "reached pose 1/22 after 3.1 s", None, "", True)
    console.check_workers()
    assert not console.posing
    assert "HOLD (reached pose 1/22 after 3.1 s)" in capsys.readouterr().out
    sent.clear()
    console.execute("pose 12")
    assert sent[-1] == ("pose", 12)


def test_pose_errors_are_printed(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    console = Console(sim=True, remote=False, replay=None)

    def request(command, argument=None):
        if command == "pose":
            error = "there is no pose 40 (0 = initial_pos, 1-22)"
            return ("HOLD", "operator hold", None, error, True)
        return ("HOLD", "operator hold", None, "", True)

    monkeypatch.setattr(console, "request", request)
    console.execute("pose 40")
    assert "there is no pose 40" in capsys.readouterr().out
    assert not console.posing
    console.execute("pose")
    assert "pose next" in capsys.readouterr().out
