"""The programs the console starts and stops, instead of one terminal each.

The page names a program and picks from its options; every command line is made here, so a
browser cannot run anything else. Programs that run in a terminal already are found and
shown, and left alone: whoever started them stops them.

None of these is a safety device. The emergency stop of the robot is its own hardware.
"""

# ruff: noqa: RUF001 (the page is in Chinese)
from __future__ import annotations

import contextlib
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from g7_openarm_config.config import CONTROL_MODE_ENV

from .settings import ConsoleSettings, RobotSettings

SCRIPTS = Path("scripts")
KEEP_LINES = 400
# Three videos are packed while the arms' controller has to answer within 50 ms: the cameras
# wait for the processor, not the controller.
CAMERAS_NICE = 10
ANSWER_S = 4.0  # an answer of the arms' controller that takes longer got lost
ASK_S, HURRY_S = 1.0, 0.3  # how often it is asked, and while somebody waits for the arms
BASE_MODE = "base-only"
OPTIONS: dict[str, dict[str, tuple[str, ...]]] = {
    # mode: instead of general.control_mode of config.toml, which "" keeps.
    "arms": {
        "script": ("real_vr.py", "real.py", "control_base.py"),
        "mode": ("", BASE_MODE, "wbc", "left-arm", "right-arm"),
    },
    "robot": {"mode": ("", BASE_MODE)},
}
# What the page may type into the operator console of scripts/real_vr.py and real.py.
ARM_COMMANDS = (
    "hold",
    "home",
    "wbc start",
    "source vr",
    "source mujoco",
    "pose next",
    "pose prev",
)
NAMES = {
    "robot": "手臂硬體",
    "arms": "手臂控制",
    "mocap": "OptiTrack 驅動",
    "cameras": "相機程式",
    "recorder": "錄檔程式",
    "link": "網路檢查",
}
# Scripts that send commands to the robot: only one of them may run.
ARM_SCRIPTS = (
    "real.py",
    "real_vr.py",
    "real_hommi.py",
    "real_base.py",
    "control_base.py",
    "joint_sweep.py",
    "zero_check.py",
)
_ARM_STATUS = re.compile(
    r"(?P<mode>\w+) \| source=(?P<source>\S+) \((?P<ready>.*)\) \| WBC age=(?P<age>.+?) \| "
    r"feedback=(?P<feedback>\w+) \| last stop=(?P<stop>.*)"
)


def _mode(mode: str) -> str:
    """For the front of a command line."""
    return f"{CONTROL_MODE_ENV}={mode} " if mode else ""


def over_ssh(robot: RobotSettings, script: str) -> list[str]:
    """The command that runs a script on the robot computer."""
    return [
        "ssh",
        *("-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=5"),
        robot.ssh,
        script,
    ]


def start_cameras_there(robot: RobotSettings) -> str:
    """The camera program on the robot computer. It ends by itself when no console needs it.
    Returns why it could not be started."""
    script = (
        f"cd {robot.directory} && mkdir -p logs/console || exit 1\n"
        "(nohup setsid .venv/bin/python -u scripts/task_monitor.py cameras --serve --once "
        "> logs/console/cameras.log 2>&1 < /dev/null &)"
    )
    try:
        done = subprocess.run(over_ssh(robot, script), capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as e:
        return str(e)
    told = (done.stdout + done.stderr).strip().splitlines()
    return (told[-1] if told else f"ssh ended with {done.returncode}") if done.returncode else ""


class ProgramError(RuntimeError):
    """What the person at the page is told, in the page's language."""


class Child:
    """A running program: its output, and stopping it step by step."""

    def __init__(
        self,
        command: list[str],
        log: Path,
        env: dict[str, str] | None = None,
        on_line: Callable[[str], bool] | None = None,
        nice: int = 0,
    ) -> None:
        """``on_line``: sees every line first, and keeps it from the output by returning True.
        ``nice``: how much it steps aside for the others, as the command `nice` does."""
        self.command, self.since = command, time.time()
        self.lines: deque[str] = deque(maxlen=KEEP_LINES)
        self._line, self._on_line = "", on_line
        log.parent.mkdir(parents=True, exist_ok=True)
        self._log = log.open("w", buffering=1)
        # Its own session: Ctrl+C in the console's terminal does not reach it, and stopping it
        # reaches everything it started.
        self.process = subprocess.Popen(
            ["nice", "-n", str(nice), *command] if nice else command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=(env or dict(os.environ)) | {"PYTHONUNBUFFERED": "1"},
            start_new_session=True,
        )
        self.stopping = False
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        assert self.process.stdout
        fd = self.process.stdout.fileno()
        while chunk := os.read(fd, 4096):
            for part in re.split(r"(\n)", chunk.decode(errors="replace")):
                if part == "\n":
                    self._finish()
                else:
                    self._line += part
        self._finish()
        self._log.close()

    def _finish(self) -> None:
        # A status line that is written over and over ends in the text that stayed.
        line = self._line.rstrip("\r").rpartition("\r")[2].rstrip()
        self._line = ""
        while line.startswith("g7> "):
            line = line[4:]
        if line in ("", "g7>") or (self._on_line and self._on_line(line)):
            return
        self.lines.append(line)
        self._log.write(line + "\n")

    def output(self) -> list[str]:
        now = self._line.rpartition("\r")[2].strip()
        return [*self.lines, *([now] if now not in ("", "g7>") else [])]

    @property
    def code(self) -> int | None:
        return self.process.poll()

    def say(self, line: str) -> None:
        assert self.process.stdin
        try:
            self.process.stdin.write(line.encode() + b"\n")
            self.process.stdin.flush()
        except (OSError, ValueError) as e:
            raise ProgramError("程式已經不接受指令了") from e

    def stop(self, steps: list[tuple[Callable[[], None], float]]) -> None:
        """Try each step for its seconds until the program is gone, then kill it."""
        self.stopping = True
        for step, seconds in steps:
            with contextlib.suppress(ProcessLookupError, ProgramError):
                step()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(seconds)
                break
        self.send_signal(signal.SIGKILL)  # whatever is left of its session
        self.process.wait()
        self._reader.join(2.0)

    def send_signal(self, number: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.process.pid, number)

    def close_input(self) -> None:
        assert self.process.stdin
        with contextlib.suppress(OSError):
            self.process.stdin.close()


def _elsewhere(own: set[int]) -> dict[str, str]:
    """Programs of these kinds that somebody else started here: what each one is."""
    found: dict[str, str] = {}
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            words = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")[:-1]
            if not words or os.getsid(int(entry.name)) in own:
                continue
        except (OSError, ValueError):
            continue
        # The script a Python runs, not an editor or a grep that names it.
        names = [Path(word).name for word in words[:4]]
        if not names[0].startswith("python"):
            names = names[:1]
        rest = set(words)
        if script := next((n for n in names if n in ARM_SCRIPTS), None):
            found["arms"] = script
        elif "real_robot.py" in names:
            found["robot"] = "real_robot.py"
        elif "task_monitor.py" in names and "record" in rest:
            found["recorder"] = "task_monitor.py record"
        elif "task_monitor.py" in names and "cameras" in rest and "--serve" not in rest:
            found["cameras"] = "task_monitor.py cameras"
        elif names[0].startswith("mocap_optitrack") or (
            "launch" in rest and "mocap_optitrack_driver" in rest
        ):
            found["mocap"] = "mocap_optitrack_driver"
    return found


class Programs:
    def __init__(self, settings: ConsoleSettings, opti_domain: int, logs: Path) -> None:
        self.settings, self._opti_domain = settings, opti_domain
        self._logs = logs
        self._lock = threading.RLock()
        self._children: dict[str, Child] = {}
        self._options: dict[str, dict[str, str]] = {}
        self.arm_status: dict[str, str] | None = None
        self._arm_status_of = 0.0  # when the question was put that arm_status answers
        self.hurry = False
        self._arm_asked = self._arm_question = 0.0
        self._outside: dict[str, str] = {}
        self._scanned = 0.0

    # -------------------------------------------------------------- commands

    def command(self, name: str, options: dict[str, str]) -> list[str]:
        """The command line of a program. Only the choices in OPTIONS can change it."""
        allowed = OPTIONS.get(name, {})
        if name not in NAMES:
            raise ProgramError(f"沒有 {name!r} 這個程式")
        for key, value in options.items():
            if value not in allowed.get(key, ()):
                raise ProgramError(f"{name} 的 {key} 不能是 {value!r}")
        chosen = {key: choices[0] for key, choices in allowed.items()} | options

        def python(script: str, *more: str) -> list[str]:
            return [sys.executable, str(SCRIPTS / script), *more]

        if name == "arms":
            return python(chosen["script"], "--remote-hardware")
        if name == "recorder":
            return python("task_monitor.py", "record")
        if name == "cameras":
            return python("task_monitor.py", "cameras", "--console")
        if name == "link":
            return python("dds_link_check.py", "--minutes", "1")
        if name == "mocap":
            mocap = self.settings.mocap
            setup = [os.path.expanduser(path) for path in mocap.setup]
            for path in setup:
                if not Path(path).is_file():
                    raise ProgramError(f"找不到 {path}，請檢查 console.toml 的 [mocap]")
            script = "".join(f"source {shlex.quote(path)}\n" for path in setup)
            return ["bash", "-c", f"{script}exec ros2 launch {shlex.join(mocap.launch)}"]
        if not self.settings.robot.ssh:
            raise ProgramError("console.toml 的 [robot] ssh 還沒填，請到 Thor 上啟動")
        return over_ssh(self.settings.robot, self._remote_start(chosen["mode"]))

    _REMOTE_LOG, _REMOTE_PID = "logs/console/robot.log", "logs/console/robot.pid"

    def _remote_start(self, mode: str) -> str:
        """Started so that it outlives the ssh connection, whose loss must not stop it."""
        robot, pid, log = self.settings.robot, self._REMOTE_PID, self._REMOTE_LOG
        return (
            f"cd {robot.directory} && mkdir -p logs/console || exit 1\n"
            f"if ! {self._remote_runs()}; then\n"
            # In a shell that ends at once: tail would never collect it, and wait for it for ever.
            f"  ({_mode(mode)}nohup setsid .venv/bin/python -u "
            f"scripts/real_robot.py > {log} 2>&1 < /dev/null &\n"
            f"  echo $! > {pid})\n"
            "fi\n"
            f"exec tail -n 200 --pid=$(cat {pid}) -f {log}"
        )

    def _remote_runs(self) -> str:
        pid = f"$(cat {self._REMOTE_PID} 2>/dev/null)"
        return f"grep -qa real_robot.py /proc/{pid}/cmdline 2>/dev/null"

    def _remote_stop(self) -> None:
        directory, pid = self.settings.robot.directory, self._REMOTE_PID
        script = f"cd {directory} && {self._remote_runs()} && kill -TERM $(cat {pid})"
        command = over_ssh(self.settings.robot, script)
        subprocess.run(command, capture_output=True, timeout=15, check=False)

    def _remote_alive(self) -> bool:
        script = f"cd {self.settings.robot.directory} && {self._remote_runs()}"
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            command = over_ssh(self.settings.robot, script)
            done = subprocess.run(command, capture_output=True, timeout=15, check=False)
            return done.returncode == 0
        return False

    def _env(self, name: str, options: dict[str, str]) -> dict[str, str] | None:
        if name == "arms" and options.get("mode"):
            return dict(os.environ) | {CONTROL_MODE_ENV: options["mode"]}
        if name != "mocap":
            return None  # as this program, G7_DDS_INTERFACE included
        # ROS brings its own Python: nothing of this project's environment may reach it.
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV"))}
        venv = os.environ.get("VIRTUAL_ENV", sys.prefix)
        kept = [p for p in env.get("PATH", "").split(os.pathsep) if not p.startswith(venv)]
        return env | {"PATH": os.pathsep.join(kept), "ROS_DOMAIN_ID": str(self._opti_domain)}

    # ----------------------------------------------------------- start, stop

    def start(self, name: str, options: dict[str, str] | None = None) -> None:
        with self._lock:
            command = self.command(name, options or {})
            if self.running(name):
                raise ProgramError("已經在執行了")
            self._look(force=True)
            if name in self._outside:
                raise ProgramError(f"{self._outside[name]} 已經在別的終端機執行")
            log = self._logs / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.log"
            on_line = self._arm_line if name == "arms" else None
            if name == "arms":
                self.arm_status, self._arm_asked = None, float("inf")
            try:
                nice = CAMERAS_NICE if name == "cameras" else 0
                self._children[name] = Child(
                    command, log, self._env(name, options or {}), on_line, nice
                )
            except OSError as e:
                raise ProgramError(f"無法啟動 {command[0]}：{e.strerror}") from e
            self._options[name] = options or {}

    def stop(self, name: str) -> None:
        """Returns once it is gone, which takes the arms' console up to half a minute."""
        with self._lock:
            child = self._children.get(name)
            if child is None or child.code is not None:
                raise ProgramError("沒有在執行")
            if child.stopping:
                return
            child.stopping = True

        def send(number: int) -> Callable[[], None]:
            return lambda: child.send_signal(number)

        first: dict[str, tuple[Callable[[], None], float]] = {
            "arms": (lambda: child.say("quit"), 20.0),  # holds the arms, then stops its parts
            "recorder": (child.close_input, 30.0),  # saves what it is recording
            "cameras": (child.close_input, 10.0),
            "mocap": (send(signal.SIGINT), 10.0),
            "robot": (self._remote_stop, 15.0),
        }
        last = (send(signal.SIGTERM), 10.0)
        child.stop([first[name], last] if name in first else [last])
        # What ended is the connection. The program is on the other computer.
        if name == "robot" and self._remote_alive():
            raise ProgramError("真機電腦上的 real_robot.py 還沒結束，請到那台電腦的終端機停掉它")

    def close(self) -> None:
        """The console ends: stop what it started, the robot computer's program excepted."""
        for name in ("link", "recorder", "cameras", "arms", "mocap"):
            if self.running(name):
                print(f"stopping {name} ...", flush=True)
                with contextlib.suppress(ProgramError):
                    self.stop(name)
        if self.running("robot"):
            self._children["robot"].send_signal(signal.SIGTERM)  # only the connection to it
            print("real_robot.py still runs on the robot computer and holds the arms")

    def running(self, name: str) -> bool:
        child = self._children.get(name)
        return child is not None and child.code is None

    def options(self, name: str) -> dict[str, str]:
        """What it was last started with."""
        return self._options.get(name, {})

    def say(self, name: str, line: str) -> None:
        child = self._children.get(name)
        if child is None or not self.running(name) or child.stopping:
            raise ProgramError(f"{NAMES[name]}不是從這一頁啟動的，請到它的終端機操作")
        child.say(line)

    # ------------------------------------------------------------------ arms

    def command_arms(self, command: str) -> None:
        if command not in ARM_COMMANDS:
            raise ProgramError(f"這一頁沒有 {command!r} 這個指令")
        self.say("arms", command)

    def _arm_line(self, line: str) -> bool:
        if line.startswith("status | home") or line.startswith("status | pose"):
            self._arm_asked = 0.0  # it is up, and can be asked
        if m := _ARM_STATUS.fullmatch(line):
            self.arm_status, self._arm_asked = m.groupdict(), time.monotonic()
            self._arm_status_of = self._arm_question
            return True
        return False

    def _ask_arms(self) -> None:
        """Once a second when the last answer has arrived, later when it got lost."""
        pause = HURRY_S if self.hurry else ASK_S
        if self.running("arms") and time.monotonic() - self._arm_asked > pause:
            self._arm_question = time.monotonic()
            self._arm_asked = self._arm_question + ANSWER_S
            with contextlib.suppress(ProgramError):
                self.say("arms", "status")

    def arms_now(self) -> dict[str, str] | None:
        """The arms' last answer, None where this page did not start them."""
        return self.arm_status if self.running("arms") else None

    def arms_after(self, moment: float) -> dict[str, str] | None:
        """The last answer if it was asked for after ``moment`` (time.monotonic): only then
        does it know of a command given at that moment."""
        return self.arms_now() if self._arm_status_of > moment else None

    # ---------------------------------------------------------------- report

    def _look(self, force: bool = False) -> None:
        if force or time.monotonic() - self._scanned > 2.0:
            own = {child.process.pid for child in self._children.values()}
            self._outside, self._scanned = _elsewhere(own), time.monotonic()

    def state(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            self._look()
            self._ask_arms()
            out: dict[str, dict[str, Any]] = {}
            for name in NAMES:
                child = self._children.get(name)
                one: dict[str, Any] = {"state": "off"}
                if name in self._outside and not self.running(name):
                    one = {"state": "outside", "what": self._outside[name]}
                elif child is not None:
                    code = child.code
                    if code is None:
                        one["state"] = "stopping" if child.stopping else "running"
                    elif code != 0 and not child.stopping:
                        one["state"] = "failed"
                    lines = child.output()
                    one |= {
                        "since": round(child.since, 1),
                        "code": code,
                        "options": self._options[name],
                    }
                    one["line"] = lines[-1][:300] if lines else ""
                out[name] = one
            if self.running("arms"):
                out["arms"]["status"] = self.arm_status
            out["robot"]["startable"] = bool(self.settings.robot.ssh)
            return out

    def output(self, name: str) -> list[str]:
        child = self._children.get(name)
        return child.output() if child else []

    def terminal_commands(self) -> dict[str, str]:
        """For a terminal, where the page cannot or should not start a program."""
        return {
            "robot": "uv run scripts/real_robot.py",
            "robot_base": "uv run scripts/real_robot.py --base-only",
            "arms": "uv run scripts/real_vr.py --remote-hardware",
            "cameras": "uv run scripts/task_monitor.py cameras",
        }
