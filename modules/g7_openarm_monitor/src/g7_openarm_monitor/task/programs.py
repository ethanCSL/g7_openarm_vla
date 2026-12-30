"""The programs the console starts and stops, instead of one terminal each.

The page names a program and picks from its options; every command line is made here, so a
browser cannot run anything else. Programs that run in a terminal already are found and
shown, and left alone: whoever started them stops them. The OptiTrack driver is the one
exception, since it moves nothing: one that runs when the console starts is ended, unless
something records with it, and the page can end one at any time.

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
from g7_openarm_monitor.driver_file import DRIVER

from .settings import ConsoleSettings, RobotSettings

SCRIPTS = Path("scripts")
KEEP_LINES = 400
# Three videos are packed while the arms' controller has to answer within 50 ms: the cameras
# wait for the processor, not the controller.
CAMERAS_NICE = 10
ANSWER_S = 4.0  # an answer of the arms' controller that takes longer got lost
ASK_S, HURRY_S = 1.0, 0.3  # how often it is asked, and while somebody waits for the arms
BASE_MODE = "base-only"
SSH_FAILED = 255  # ssh's own exit code: no connection, or one that broke
SEEK_S = 10.0  # how often the robot computer is tried again then
LET_GO_S = 12.0  # the OptiTrack driver of another terminal ends within this
# In front of a program that would run on without the console. The console holds the other end of
# this pipe, and loses it however it ends, also when it is killed. The number of a process group
# is not given away while this one is still in it.
LEASH = """(
  trap '' INT
  cat > /dev/null
  kill -INT $$
  sleep 15
  kill -KILL -- -$$
) <&0 > /dev/null 2>&1 &
"""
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
# What else on this computer records what the OptiTrack driver sends: script -> its commands.
LISTENERS = {
    "task_monitor.py": {"console": "另一個操作台", "record": "錄檔程式"},
    "contact_data.py": {"record": "contact_data.py"},
    "optitrack.py": {"static": "optitrack.py", "dynamic": "optitrack.py"},
}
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
        "nohup setsid .venv/bin/python -u scripts/task_monitor.py cameras --serve --once "
        "> logs/console/cameras.log 2>&1 < /dev/null &\n"
        "sleep 3\n"
        "kill -0 $! 2>/dev/null && exit 0\n"  # it runs; else its last words
        "tail -n 1 logs/console/cameras.log\nexit 1"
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


def _elsewhere(own: set[int]) -> dict[str, dict[int, str]]:
    """Programs of these kinds that somebody else started here: their processes, and what
    each one is."""
    found: dict[str, dict[int, str]] = {}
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
        for script in LISTENERS.keys() & set(names):
            for command in LISTENERS[script].keys() & rest:
                if int(entry.name) != os.getpid():
                    listener = {int(entry.name): LISTENERS[script][command]}
                    found.setdefault("listener", {}).update(listener)
        if script := next((n for n in names if n in ARM_SCRIPTS), None):
            kind, what = "arms", script
        elif "real_robot.py" in names:
            kind, what = "robot", "real_robot.py"
        elif "task_monitor.py" in names and "record" in rest:
            kind, what = "recorder", "task_monitor.py record"
        elif "task_monitor.py" in names and "cameras" in rest and "--serve" not in rest:
            kind, what = "cameras", "task_monitor.py cameras"
        elif names[0].startswith("mocap_optitrack") or _launches_mocap(words):
            kind, what = "mocap", DRIVER
        else:
            continue
        found.setdefault(kind, {})[int(entry.name)] = what
    return found


def _launches_mocap(words: list[str]) -> bool:
    by_ros = bool(words) and Path(words[0]).name.startswith(("python", "ros2"))
    return by_ros and {"launch", DRIVER} <= set(words)


def _words(pid: int) -> list[str]:
    try:
        return (Path("/proc") / str(pid) / "cmdline").read_bytes().decode().split("\0")[:-1]
    except (OSError, ValueError):
        return []


def _began(pid: int) -> float:
    """When a process started, as time.time() tells it."""
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text()
        up = float(Path("/proc/uptime").read_text().split()[0])
    except OSError:
        return time.time()  # it has just ended
    ticks = int(stat.rpartition(")")[2].split()[19])
    return time.time() - up + ticks / os.sysconf("SC_CLK_TCK")


def _end(asked: list[int], gone: list[int]) -> None:
    """Asks OptiTrack drivers to end, more firmly the second time, until all of ``gone`` are."""
    for number, seconds in ((signal.SIGINT, LET_GO_S), (signal.SIGTERM, LET_GO_S / 3)):
        for pid in asked:
            with contextlib.suppress(ProcessLookupError):
                try:
                    os.kill(pid, number)
                except PermissionError as e:
                    raise ProgramError(
                        "OptiTrack 驅動是這台電腦的另一個使用者開的，這一頁關不掉"
                    ) from e
        until = time.monotonic() + seconds
        while gone and time.monotonic() < until:
            time.sleep(0.2)
            gone = [pid for pid in gone if DRIVER in " ".join(_words(pid))]
        if not gone:
            return
        asked = gone
    raise ProgramError("別處的 OptiTrack 驅動沒有結束，請到它的終端機按 Ctrl+C")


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
        self._outside: dict[str, dict[int, str]] = {}
        self._scanned = 0.0
        self._robot_missed, self._robot_sought = False, 0.0
        self._robot_over: Child | None = None
        # An OptiTrack driver that somebody else started, and what became of it.
        self._other: dict[str, Any] | None = None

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
            start = f"exec ros2 launch {shlex.join(mocap.launch)} < /dev/null"
            return ["bash", "-c", script + LEASH + start]
        if not self.settings.robot.ssh:
            raise ProgramError("console.toml 的 [robot] ssh 還沒填，請到 Thor 上啟動")
        return over_ssh(self.settings.robot, self._remote_start(chosen["mode"]))

    _REMOTE_LOG, _REMOTE_PID = "logs/console/robot.log", "logs/console/robot.pid"

    # As somebody starts it in a terminal there, whatever Python and folder.
    _REMOTE_ANY = r"^[^ ]*python[^ ]* (-[^ ]+ )*([^ ]*/)?scripts/real_robot\.py"

    def _remote_start(self, mode: str) -> str:
        """Started so that it outlives the ssh connection, whose loss must not stop it. Never a
        second one: both would command the same motors."""
        robot, pid, log = self.settings.robot, self._REMOTE_PID, self._REMOTE_LOG
        return (
            f"cd {robot.directory} && mkdir -p logs/console || exit 1\n"
            f"if ! {self._remote_runs()}; then\n"
            f"  if pgrep -f '{self._REMOTE_ANY}' > /dev/null; then\n"
            "    echo 'real_robot.py 已經在 Thor 的終端機執行，請先在那裡按 Ctrl+C'\n"
            "    exit 1\n"
            "  fi\n"
            # In a shell that ends at once: tail would never collect it, and wait for it for ever.
            f"  ({_mode(mode)}nohup setsid .venv/bin/python -u "
            f"scripts/real_robot.py > {log} 2>&1 < /dev/null &\n"
            f"  echo $! > {pid})\n"
            "fi\n"
            f"{self._remote_follow()}"
        )

    def _remote_follow(self) -> str:
        return f"exec tail -n 200 --pid=$(cat {self._REMOTE_PID}) -f {self._REMOTE_LOG}"

    def _remote_runs(self) -> str:
        pid = f"$(cat {self._REMOTE_PID} 2>/dev/null)"
        return f"grep -qa real_robot.py /proc/{pid}/cmdline 2>/dev/null"

    def _remote_stop(self) -> None:
        directory, pid = self.settings.robot.directory, self._REMOTE_PID
        script = f"cd {directory} && {self._remote_runs()} && kill -TERM $(cat {pid})"
        command = over_ssh(self.settings.robot, script)
        subprocess.run(command, capture_output=True, timeout=15, check=False)

    def _remote_alive(self) -> bool | None:
        """None when the robot computer does not answer."""
        script = f"cd {self.settings.robot.directory} && {self._remote_runs()}"
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            command = over_ssh(self.settings.robot, script)
            done = subprocess.run(command, capture_output=True, timeout=15, check=False)
            return None if done.returncode == SSH_FAILED else done.returncode == 0
        return None

    def find_robot(self) -> None:
        """The robot computer's program outlives this one, and a connection that broke. If the
        page has started it before, it can be watched and stopped here again."""
        if not self.settings.robot.ssh:
            return
        alive = self._remote_alive()
        self._robot_missed = alive is None
        if not alive:
            if alive is False:
                self._robot_over = self._children.get("robot")
            return
        script = f"cd {self.settings.robot.directory} && {self._remote_runs()} || exit 1\n"
        with self._lock:
            if not self.running("robot"):
                command = over_ssh(self.settings.robot, script + self._remote_follow())
                self._launch("robot", command, self.options("robot"))

    def _find_robot_again(self) -> None:
        """After the connection broke, or while the robot computer does not answer."""
        child = self._children.get("robot")
        broke = child is not None and child.code == SSH_FAILED and not child.stopping
        if broke and child is self._robot_over:
            broke = False  # its program has ended meanwhile
        now = time.monotonic()
        if (broke or self._robot_missed) and now - self._robot_sought > SEEK_S:
            self._robot_sought = now
            threading.Thread(target=self.find_robot, daemon=True).start()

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
                raise ProgramError(f"{self._outside_is(name)} 已經在別的終端機執行")
            self._launch(name, command, options or {})
            if name == "mocap":
                self._other = None

    def _launch(self, name: str, command: list[str], options: dict[str, str]) -> None:
        log = self._logs / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.log"
        on_line = self._arm_line if name == "arms" else None
        if name == "arms":
            self.arm_status, self._arm_asked = None, float("inf")
        nice = CAMERAS_NICE if name == "cameras" else 0
        try:
            self._children[name] = Child(command, log, self._env(name, options), on_line, nice)
        except OSError as e:
            raise ProgramError(f"無法啟動 {command[0]}：{e.strerror}") from e
        self._options[name] = options

    def stop(self, name: str) -> None:
        """Returns once it is gone, which takes the arms' console up to half a minute."""
        if name == "mocap" and self.outside(name):
            self._end_other_mocap()
            self._other = None
            return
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

    def take_over_mocap(self) -> None:
        """Ends the OptiTrack driver of another terminal, and starts it here."""
        self._end_other_mocap()
        self.start("mocap")

    def end_leftover_mocap(self) -> None:
        """As the console starts: a driver that runs already has nobody at this page who could
        stop it. What records with it is not interrupted."""
        with self._lock:
            self._look(force=True)
            if "mocap" not in self._outside or not self.settings.mocap.end_others:
                return
            users = sorted(set(self._outside.get("listener", {}).values()))
            self._other = {"state": "kept", "users": users, "since": self.since("mocap")}
        if not users:
            with contextlib.suppress(ProgramError):  # the page says it
                self._end_other_mocap()

    def _end_other_mocap(self) -> None:
        """As Ctrl+C in its terminal does. Returns once it is gone."""
        with self._lock:
            self._look(force=True)
            there = [*self._outside.get("mocap", {})]
            other: dict[str, Any] = {"state": "ending", "since": self.since("mocap")}
            self._other = other  # until one is started here, which may be sooner than below
        try:
            launchers = [pid for pid in there if _launches_mocap(_words(pid))]
            _end(launchers or there, there)  # a launcher ends what it launched
        except ProgramError as e:
            other |= {"state": "failed", "why": str(e)}
            raise
        with self._lock:
            self._look(force=True)
            other |= {"state": "ended"}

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

    def _outside_is(self, name: str) -> str:
        return next(iter(self._outside[name].values()))

    def outside(self, name: str) -> bool:
        """Whether it runs, started in another terminal."""
        with self._lock:
            self._look()
            return name in self._outside and not self.running(name)

    def since(self, name: str) -> float | None:
        """When the one that runs now was started, here or elsewhere."""
        with self._lock:
            if self.running(name):
                return self._children[name].since
            self._look()
            if processes := self._outside.get(name):
                return min(_began(pid) for pid in processes)
        return None

    def state(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            self._look()
            self._ask_arms()
            self._find_robot_again()
            out: dict[str, dict[str, Any]] = {}
            for name in NAMES:
                child = self._children.get(name)
                one: dict[str, Any] = {"state": "off"}
                if name in self._outside and not self.running(name):
                    one = {"state": "outside", "what": self._outside_is(name)}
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
            stayed = self._other and self._other["state"] in ("kept", "failed")
            if stayed and out["mocap"]["state"] != "outside":
                self._other = None  # it has ended by itself
            out["mocap"]["other"] = self._other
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
